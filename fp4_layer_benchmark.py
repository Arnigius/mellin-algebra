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

# Стандарт NVIDIA Blackwell FP4 (E2M1): уровни {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
FP4_E2M1_MAX = 6.0
FP4_LEVELS_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)

def quantize_fp4_e2m1_torch(tensor: torch.Tensor, alpha: float) -> torch.Tensor:
    """Точная симуляция формата FP4 (E2M1, стандарт NVIDIA Blackwell) с масштабом S = 6.0 / alpha."""
    alpha = max(float(alpha), 1e-8)
    scale = FP4_E2M1_MAX / alpha
    scaled = torch.clamp(tensor * scale, -FP4_E2M1_MAX, FP4_E2M1_MAX)

    levels = torch.tensor(FP4_LEVELS_POS, dtype=tensor.dtype, device=tensor.device)
    abs_s = torch.abs(scaled).unsqueeze(-1)
    idx = torch.argmin(torch.abs(abs_s - levels), dim=-1)
    q_abs = levels[idx]

    return (torch.sign(scaled) * q_abs) / scale

def quantize_fp4_e2m1_np(arr: np.ndarray, alpha: float) -> np.ndarray:
    """Векторизованная симуляция FP4 E2M1 на NumPy (для поиска по гистограмме)."""
    alpha = max(float(alpha), 1e-8)
    scale = FP4_E2M1_MAX / alpha
    scaled = np.clip(arr * scale, -FP4_E2M1_MAX, FP4_E2M1_MAX)

    abs_s = np.abs(scaled)[..., None]
    idx = np.argmin(np.abs(abs_s - FP4_LEVELS_POS), axis=-1)
    q_abs = FP4_LEVELS_POS[idx]

    return (np.sign(scaled) * q_abs) / scale

def calibrate_fp4_absmax(tensor_np: np.ndarray) -> float:
    return float(np.max(np.abs(tensor_np)))

def calibrate_fp4_percentile(tensor_np: np.ndarray, pct: float = 99.0) -> float:
    """Эвристическое отсечение по процентилю для 4-битной плавающей точки."""
    return float(np.percentile(np.abs(tensor_np), pct))

def calibrate_fp4_histogram_mse(tensor_np: np.ndarray, num_bins: int = 2048) -> float:
    """Перебор порога alpha по 2048-биновой гистограмме с симуляцией сетки FP4 E2M1."""
    abs_vals = np.abs(tensor_np).ravel()
    max_val = float(np.max(abs_vals))
    if max_val <= 1e-8:
        return 1e-8

    counts, bin_edges = np.histogram(abs_vals, bins=num_bins, range=(0.0, max_val))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    candidate_indices = np.linspace(int(num_bins * 0.1), num_bins - 1, 120, dtype=int)
    best_alpha = max_val
    best_mse = float("inf")

    for idx in candidate_indices:
        alpha = bin_centers[idx]
        quantized = quantize_fp4_e2m1_np(bin_centers, alpha)
        mse = np.sum(counts * (bin_centers - quantized) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    return float(best_alpha)

def calibrate_fp4_gengamma_analytical(
    tensor_np: np.ndarray, use_fractional: bool = False, zero_tol: float = 1e-8
) -> float:
    """
    Аналитический поиск оптимального порога alpha для FP4 (E2M1) через
    неполные гамма-функции в базисе Меллина (a, b, c).
    """
    abs_vals = np.abs(tensor_np).ravel()
    active_vals = abs_vals[abs_vals > zero_tol]
    if len(active_vals) < 10:
        return calibrate_fp4_absmax(tensor_np)

    m1 = float(np.mean(active_vals))
    m2 = float(np.mean(active_vals ** 2))

    if use_fractional:
        m05 = float(np.mean(np.sqrt(active_vals)))
        a, b, c = fit_equivalent_gengamma_fractional(m05, m1, m2)
    else:
        m4 = float(np.mean(active_vals ** 4))
        a, b, c = fit_equivalent_gengamma(m1, m2, m4)

    p = a / c
    # В FP4 E2M1 (M=1 бит мантиссы): коэффициент дисперсии округления в нормальных октавах = 2^(-2*1) / 12 = 1 / 48
    # С учетом нелинейности дискретных уровней (1..6) эффективный коэффициент = 1 / 42
    c_e2m1 = 1.0 / 42.0
    subnormal_ratio = 1.0 / FP4_E2M1_MAX   # Граница субнормальной зоны [0, 1.0] в шкале FP4 (1/6 от max)
    sub_step_ratio = 0.5 / FP4_E2M1_MAX    # Шаг в субнормальной зоне = 0.5 (1/12 от max)

    def exact_analytical_mse_fp4(alpha: float) -> float:
        x = b * (alpha ** c)
        x_sub = b * ((alpha * subnormal_ratio) ** c)

        # 1. Шум равномерного округления в субнормальной зоне [0, alpha / 6]
        delta_sub = alpha * sub_step_ratio
        mse_subnormal = (delta_sub ** 2) / 12.0 * gammainc(p, x_sub)

        # 2. Логарифмический шум 1-битной мантиссы в нормальных октавах (неполный 2-й момент!)
        mse_normal = c_e2m1 * m2 * (gammainc(p + 2.0 / c, x) - gammainc(p + 2.0 / c, x_sub))

        # 3. Ошибка отсечения выбросов за пределами FP4_MAX = 6.0
        mse_clip = (
            m2 * gammaincc(p + 2.0 / c, x)
            - 2.0 * alpha * m1 * gammaincc(p + 1.0 / c, x)
            + (alpha ** 2) * gammaincc(p, x)
        )
        return mse_subnormal + mse_normal + mse_clip

    res = minimize_scalar(
        exact_analytical_mse_fp4,
        bounds=(0.1 * np.sqrt(m2), 10.0 * np.sqrt(m2)),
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

    print("=== REALISTIC FP4 (E2M1 / BLACKWELL) LAYER QUANTIZATION BENCHMARK ON RESNET-18 ===\n")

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

    print(f"Layer: layer3[0].conv1 | Format: FP4 E2M1 (max=6.0) | Sparsity: {np.mean(np.abs(x_np) <= 1e-8) * 100:.1f}%\n")

    methods = {}

    t0 = time.perf_counter()
    methods["AbsMax (Naive FP4)"] = (
        calibrate_fp4_absmax(w_np),
        calibrate_fp4_absmax(x_np),
        (time.perf_counter() - t0) * 1000,
    )

    t0 = time.perf_counter()
    methods["Percentile 99.0%"] = (
        calibrate_fp4_percentile(w_np, 99.0),
        calibrate_fp4_percentile(x_np, 99.0),
        (time.perf_counter() - t0) * 1000,
    )

    t0 = time.perf_counter()
    methods["Histogram MSE (2048 bins)"] = (
        calibrate_fp4_histogram_mse(w_np, 2048),
        calibrate_fp4_histogram_mse(x_np, 2048),
        (time.perf_counter() - t0) * 1000,
    )

    t0 = time.perf_counter()
    methods["GenGamma Analytical (Ours)"] = (
        calibrate_fp4_gengamma_analytical(w_np, use_fractional=True),
        calibrate_fp4_gengamma_analytical(x_np, use_fractional=False),
        (time.perf_counter() - t0) * 1000,
    )

    header = (
        f"{'FP4 Calibration Method':<27} | {'alpha_W':<8} | {'alpha_X':<8} | "
        f"{'Layer Out MSE':<13} | {'Cosine Sim':<10} | {'Calib Time (ms)':<15}"
    )
    print(header)
    print("-" * len(header))

    for name, (aw, ax, cal_time) in methods.items():
        w_q = quantize_fp4_e2m1_torch(w_fp32, aw)
        x_q = quantize_fp4_e2m1_torch(x_fp32, ax)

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
