import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from ai_quantization_demo import fit_equivalent_gengamma, analytical_optimal_threshold
from moments import GeneralizedGammaRV


def quantize_symmetric_int4(tensor: torch.Tensor, alpha: float) -> torch.Tensor:
    """Честное симметричное INT4 квантование (диапазон [-7, 7], 15 уровней)."""
    levels = 7.0
    step = alpha / levels
    clipped = torch.clamp(tensor, -alpha, alpha)
    return torch.round(clipped / step) * step


def calibrate_minmax(tensor_np: np.ndarray) -> float:
    return float(np.max(np.abs(tensor_np)))


def calibrate_aciq_laplace(tensor_np: np.ndarray, bits: int = 4) -> float:
    """Классический ACIQ для распределения Лапласа (Banner et al., 2019)."""
    # Для INT4 (4 бита, знаковое) оптимальный коэффициент ACIQ-Laplace ≈ 5.03 * b_scale
    b_scale = np.mean(np.abs(tensor_np))
    aciq_mult = {2: 2.83, 3: 3.89, 4: 5.03, 8: 9.89}.get(bits, 5.03)
    return float(aciq_mult * b_scale)


def calibrate_histogram_mse(tensor_np: np.ndarray, num_bins: int = 2048, bits: int = 4) -> float:
    """Индустриальный стандарт (аналог PyTorch HistogramObserver / TensorRT)."""
    abs_vals = np.abs(tensor_np).ravel()
    max_val = np.max(abs_vals)
    if max_val == 0:
        return 1e-8

    counts, bin_edges = np.histogram(abs_vals, bins=num_bins, range=(0.0, max_val))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    levels = (2 ** (bits - 1)) - 1

    # Перебираем кандидатов порога по сетке гистограммы (от 20% до 100% max_val)
    candidate_indices = np.linspace(int(num_bins * 0.1), num_bins - 1, 150, dtype=int)
    best_alpha = max_val
    best_mse = float("inf")

    for idx in candidate_indices:
        alpha = bin_centers[idx]
        step = alpha / levels
        clipped = np.minimum(bin_centers, alpha)
        quantized = np.round(clipped / step) * step
        mse = np.sum(counts * (bin_centers - quantized) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    return float(best_alpha)


def calibrate_gengamma_analytical(tensor_np: np.ndarray, bits: int = 4, zero_tol: float = 1e-8):
    """
    Ваш метод: аппроксимация активных величин базисом (a, b, c) по моментам m1, m2, m4
    и минимизация аналитической функции MSE через неполные гамма-функции.
    Примечание: нули (например, после ReLU) не дают вклада ни в гранулярный шум (0 квантуется в 0),
    ни в ошибку отсечения, поэтому оптимизация по условному распределению |X| > 0 математически точна.
    """
    abs_vals = np.abs(tensor_np).ravel()
    active_vals = abs_vals[abs_vals > zero_tol]

    m1 = float(np.mean(active_vals))
    m2 = float(np.mean(active_vals ** 2))
    m4 = float(np.mean(active_vals ** 4))

    a, b, c = fit_equivalent_gengamma(m1, m2, m4)
    rv = GeneralizedGammaRV(a, b, c)
    alpha, _, _ = analytical_optimal_threshold(rv, bits=bits)
    return float(alpha), (a, b, c)


def get_calibration_batch(batch_size: int = 16) -> torch.Tensor:
    """Загружает реальные изображения (CIFAR-10 -> 224x224) для честного прогона активаций."""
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

    print("=== HONEST LAYER-WISE INT4 BENCHMARK ON REAL RESNET-18 ===\n")

    # 1. Загружаем предобученную ResNet-18 и реальные изображения
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    images = get_calibration_batch(batch_size=16)

    # Целевой свёрточный слой: layer3[0].conv1
    target_layer = model.layer3[0].conv1
    w_fp32 = target_layer.weight.detach()
    b_fp32 = target_layer.bias.detach() if target_layer.bias is not None else None

    # Захватываем реальные входные активации X и эталонный выход Y слоя
    captured = {}
    def hook_fn(module, inp, out):
        captured["x_in"] = inp[0].detach()
        captured["y_out"] = out.detach()

    handle = target_layer.register_forward_hook(hook_fn)
    with torch.no_grad():
        logits_fp32 = model(images)
    handle.remove()

    x_fp32 = captured["x_in"]
    y_fp32 = captured["y_out"]

    w_np = w_fp32.numpy()
    x_np = x_fp32.numpy()

    print(f"Layer: layer3[0].conv1 | Weights shape: {tuple(w_fp32.shape)} | Input shape: {tuple(x_fp32.shape)}")
    print(f"Sparsity (zeros in post-ReLU input X): {np.mean(np.abs(x_np) <= 1e-8) * 100:.1f}%\n")

    # 2. Калибровка разными методами
    methods = {}

    # A. MinMax
    t0 = time.perf_counter()
    aw_mm = calibrate_minmax(w_np)
    ax_mm = calibrate_minmax(x_np)
    t_mm = (time.perf_counter() - t0) * 1000
    methods["MinMax (AbsMax)"] = (aw_mm, ax_mm, t_mm)

    # B. ACIQ Laplace
    t0 = time.perf_counter()
    aw_aciq = calibrate_aciq_laplace(w_np, bits=4)
    ax_aciq = calibrate_aciq_laplace(x_np, bits=4)
    t_aciq = (time.perf_counter() - t0) * 1000
    methods["ACIQ (Laplace prior)"] = (aw_aciq, ax_aciq, t_aciq)

    # C. Histogram MSE (2048 bins - стандарт индустрии)
    t0 = time.perf_counter()
    aw_hist = calibrate_histogram_mse(w_np, num_bins=2048, bits=4)
    ax_hist = calibrate_histogram_mse(x_np, num_bins=2048, bits=4)
    t_hist = (time.perf_counter() - t0) * 1000
    methods["Histogram MSE (2048 bins)"] = (aw_hist, ax_hist, t_hist)

    # D. Ваш метод: Generalized Gamma Analytical
    t0 = time.perf_counter()
    aw_gg, w_abc = calibrate_gengamma_analytical(w_np, bits=4)
    ax_gg, x_abc = calibrate_gengamma_analytical(x_np, bits=4)
    t_gg = (time.perf_counter() - t0) * 1000
    methods["GenGamma Analytical (Ours)"] = (aw_gg, ax_gg, t_gg)

    print(f"Fitted GenGamma Weights (W):     a={w_abc[0]:.3f}, b={w_abc[1]:.3f}, c={w_abc[2]:.3f} (heavy-tailed!)")
    print(f"Fitted GenGamma Activations (X): a={x_abc[0]:.3f}, b={x_abc[1]:.3f}, c={x_abc[2]:.3f}\n")

    # 3. Оценка качества на реальной операции Conv2D(X_q, W_q)
    header = (
        f"{'Calibration Method':<27} | {'alpha_W':<8} | {'alpha_X':<8} | "
        f"{'Layer Out MSE':<13} | {'Cosine Sim':<10} | {'Calib Time (ms)':<15}"
    )
    print(header)
    print("-" * len(header))

    for name, (aw, ax, cal_time) in methods.items():
        w_q = quantize_symmetric_int4(w_fp32, aw)
        x_q = quantize_symmetric_int4(x_fp32, ax)

        # Реальная свёртка квантованных тензоров!
        y_q = F.conv2d(
            x_q, w_q, bias=b_fp32,
            stride=target_layer.stride,
            padding=target_layer.padding,
            dilation=target_layer.dilation,
            groups=target_layer.groups
        )

        layer_mse = F.mse_loss(y_q, y_fp32).item()
        cos_sim = F.cosine_similarity(y_q.flatten(), y_fp32.flatten(), dim=0).item()

        print(
            f"{name:<27} | {aw:<8.4f} | {ax:<8.4f} | "
            f"{layer_mse:<13.6f} | {cos_sim:<10.5f} | {cal_time:<15.2f}"
        )
