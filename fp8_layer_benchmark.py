import time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from scipy.special import gammainc, gammaincc
from scipy.optimize import minimize_scalar

from ai_quantization_demo import fit_equivalent_gengamma, fit_equivalent_gengamma_fractional

FP8_E4M3_MAX = 448.0


def quantize_fp8_e4m3(tensor: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Реалистичная симуляция FP8 (E4M3) квантования с масштабированием S = 448 / alpha.
    Использует нативный тип torch.float8_e4m3fn (стандарт NVIDIA H100 / TensorRT).
    """
    alpha = max(float(alpha), 1e-8)
    scale = FP8_E4M3_MAX / alpha
    scaled = torch.clamp(tensor * scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)

    if hasattr(torch, "float8_e4m3fn"):
        q_fp8 = scaled.to(torch.float8_e4m3fn).to(tensor.dtype)
    else:
        # Чисто математический fallback для старых версий PyTorch
        abs_s = torch.abs(scaled)
        exp = torch.clamp(torch.floor(torch.log2(torch.clamp(abs_s, min=2.0 ** -9))), min=-6.0, max=8.0)
        step = torch.pow(2.0, exp - 3.0)
        q_fp8 = torch.round(scaled / step) * step

    return q_fp8 / scale


def fp8_quantize_np(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Векторизованная симуляция FP8 E4M3 на NumPy (для поиска по гистограмме)."""
    alpha = max(float(alpha), 1e-8)
    scale = FP8_E4M3_MAX / alpha
    scaled = np.clip(arr * scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    abs_s = np.abs(scaled)
    exp = np.clip(np.floor(np.log2(np.maximum(abs_s, 2.0 ** -9))), -6.0, 8.0)
    step = np.power(2.0, exp - 3.0)
    return (np.round(scaled / step) * step) / scale


def calibrate_fp8_absmax(tensor_np: np.ndarray) -> float:
    return float(np.max(np.abs(tensor_np)))


def calibrate_fp8_percentile(tensor_np: np.ndarray, pct: float = 99.99) -> float:
    """Индустриальная эвристика (NVIDIA TransformerEngine / TensorRT FP8)."""
    return float(np.percentile(np.abs(tensor_np), pct))


def calibrate_fp8_histogram_mse(tensor_np: np.ndarray, num_bins: int = 2048) -> float:
    """Перебор порога alpha по 2048-биновой гистограмме с симуляцией сетки FP8 E4M3."""
    abs_vals = np.abs(tensor_np).ravel()
    max_val = float(np.max(abs_vals))
    if max_val <= 1e-8:
        return 1e-8

    counts, bin_edges = np.histogram(abs_vals, bins=num_bins, range=(0.0, max_val))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    candidate_indices = np.linspace(int(num_bins * 0.15), num_bins - 1, 120, dtype=int)
    best_alpha = max_val
    best_mse = float("inf")

    for idx in candidate_indices:
        alpha = bin_centers[idx]
        quantized = fp8_quantize_np(bin_centers, alpha)
        mse = np.sum(counts * (bin_centers - quantized) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    return float(best_alpha)


def calibrate_fp8_gengamma_analytical(tensor_np: np.ndarray, use_fractional: bool = False, zero_tol: float = 1e-8) -> float:
    """
    Аналитический поиск оптимального порога alpha для FP8 (E4M3) через
    неполные гамма-функции в базисе Меллина (a, b, c).
    """
    abs_vals = np.abs(tensor_np).ravel()
    active_vals = abs_vals[abs_vals > zero_tol]
    if len(active_vals) < 10:
        return calibrate_fp8_absmax(tensor_np)

    m1 = float(np.mean(active_vals))
    m2 = float(np.mean(active_vals ** 2))

    if use_fractional:
        m05 = float(np.mean(np.sqrt(active_vals)))
        a, b, c = fit_equivalent_gengamma_fractional(m05, m1, m2)
    else:
        m4 = float(np.mean(active_vals ** 4))
        a, b, c = fit_equivalent_gengamma(m1, m2, m4)

    p = a / c
    # Для E4M3 (M=3 бита мантиссы): средний коэффициент дисперсии округления в октаве = 1 / 1792
    c_e4m3 = 1.0 / 1792.0
    subnormal_ratio = (2.0 ** -6) / FP8_E4M3_MAX  # граница субнормальных чисел (1/64 от max)
    sub_step_ratio = (2.0 ** -9) / FP8_E4M3_MAX   # шаг в субнормальной зоне (1/512 от max)

    def exact_analytical_mse_fp8(alpha: float) -> float:
        x = b * (alpha ** c)
        x_sub = b * ((alpha * subnormal_ratio) ** c)

        # 1. Шум равномерного округления в субнормальной зоне [0, alpha * 2^-6 / 448]
        delta_sub = alpha * sub_step_ratio
        mse_subnormal = (delta_sub ** 2) / 12.0 * gammainc(p, x_sub)

        # 2. Логарифмический шум мантиссы в нормальных октавах FP8 (неполный 2-й момент!)
        mse_normal = c_e4m3 * m2 * (gammainc(p + 2.0 / c, x) - gammainc(p + 2.0 / c, x_sub))

        # 3. Ошибка отсечения выбросов за пределами FP8_MAX (alpha, inf)
        mse_clip = (
            m2 * gammaincc(p + 2.0 / c, x)
            - 2.0 * alpha * m1 * gammaincc(p + 1.0 / c, x)
            + (alpha ** 2) * gammaincc(p, x)
        )
        return mse_subnormal + mse_normal + mse_clip

    max_abs = float(np.max(active_vals))
    res = minimize_scalar(
        exact_analytical_mse_fp8,
        bounds=(0.1 * np.sqrt(m2), max(max_abs * 1.1, 2.0 * np.sqrt(m2))),
        method="bounded",
    )
    return float(res.x)


def get_calibration_batch(batch_size: int = 16) -> torch.Tensor:
    base = "https://storage.googleapis.com"
    path = "/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz"
    datasets.CIFAR10.url = base + path

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    images, _ = next(iter(loader))
    return images


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    print("=== REALISTIC FP8 (E4M3) LAYER QUANTIZATION BENCHMARK ON RESNET-18 ===\n")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    images = get_calibration_batch(batch_size=16)

    target_layer = model.layer3[0].conv1
    w_fp32 = target_layer.weight.detach()
    b_fp32 = target_layer.bias.detach() if target_layer.bias is not None else None

    captured = {}
    def hook_fn(module, inp, out):
        captured["x_in"] = inp[0].detach()
        captured["y_out"] = out.detach()

    handle = target_layer.register_forward_hook(hook_fn)
    with torch.no_grad():
        _ = model(images)
    handle.remove()

    x_fp32 = captured["x_in"]
    y_fp32 = captured["y_out"]
    w_np = w_fp32.numpy()
    x_np = x_fp32.numpy()

    print(f"Layer: layer3[0].conv1 | Format: FP8 E4M3 (max=448.0) | Sparsity: {np.mean(np.abs(x_np) <= 1e-8) * 100:.1f}%\n")

    methods = {}

    t0 = time.perf_counter()
    methods["AbsMax (Naive FP8)"] = (
        calibrate_fp8_absmax(w_np),
        calibrate_fp8_absmax(x_np),
        (time.perf_counter() - t0) * 1000,
    )

    t0 = time.perf_counter()
    methods["Percentile 99.99%"] = (
        calibrate_fp8_percentile(w_np, 99.99),
        calibrate_fp8_percentile(x_np, 99.99),
        (time.perf_counter() - t0) * 1000,
    )

    t0 = time.perf_counter()
    methods["Histogram MSE (2048 bins)"] = (
        calibrate_fp8_histogram_mse(w_np, 2048),
        calibrate_fp8_histogram_mse(x_np, 2048),
        (time.perf_counter() - t0) * 1000,
    )

    t0 = time.perf_counter()
    methods["GenGamma Analytical (Ours)"] = (
        calibrate_fp8_gengamma_analytical(w_np, use_fractional=True),
        calibrate_fp8_gengamma_analytical(x_np, use_fractional=False),
        (time.perf_counter() - t0) * 1000,
    )

    header = (
        f"{'FP8 Calibration Method':<27} | {'alpha_W':<8} | {'alpha_X':<8} | "
        f"{'Layer Out MSE':<13} | {'Cosine Sim':<10} | {'Calib Time (ms)':<15}"
    )
    print(header)
    print("-" * len(header))

    for name, (aw, ax, cal_time) in methods.items():
        w_q = quantize_fp8_e4m3(w_fp32, aw)
        x_q = quantize_fp8_e4m3(x_fp32, ax)

        y_q = F.conv2d(
            x_q, w_q, bias=b_fp32,
            stride=target_layer.stride,
            padding=target_layer.padding,
            dilation=target_layer.dilation,
            groups=target_layer.groups,
        )

        layer_mse = F.mse_loss(y_q, y_fp32).item()
        cos_sim = F.cosine_similarity(y_q.flatten(), y_fp32.flatten(), dim=0).item()

        print(
            f"{name:<27} | {aw:<8.4f} | {ax:<8.4f} | "
            f"{layer_mse:<13.6f} | {cos_sim:<10.5f} | {cal_time:<15.2f}"
        )
