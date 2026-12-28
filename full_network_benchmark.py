import copy
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from ai_quantization_demo import (
    fit_equivalent_gengamma,
    fit_equivalent_gengamma_fractional,
    analytical_optimal_threshold,
)
from moments import GeneralizedGammaRV

# Оригинальные индексы 10 классов Imagenette внутри 1000 классов ImageNet-1K
IMAGENETTE_TO_IMAGENET_IDX = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]

# Счетчик срабатываний резервного переключения на гистограмму (для полной прозрачности)
FALLBACK_STATS = {"total_calls": 0, "fallbacks": 0}


def quantize_symmetric_int4_per_tensor(tensor: torch.Tensor, alpha: float) -> torch.Tensor:
    """Симметричное INT4 квантование (per-tensor, для активаций)."""
    levels = 7.0
    step = alpha / levels
    clipped = torch.clamp(tensor, -alpha, alpha)
    return torch.round(clipped / step) * step


def quantize_symmetric_int4_per_channel(tensor: torch.Tensor, alphas: np.ndarray) -> torch.Tensor:
    """Поканальное/построчное симметричное INT4 квантование (ось 0 — выходные каналы)."""
    levels = 7.0
    shape = [tensor.shape[0]] + [1] * (tensor.ndim - 1)
    alpha_t = torch.tensor(alphas, dtype=tensor.dtype, device=tensor.device).view(*shape)
    alpha_t = torch.clamp(alpha_t, min=1e-8)

    step = alpha_t / levels
    clipped = torch.clamp(tensor, -alpha_t, alpha_t)
    return torch.round(clipped / step) * step


# --- Калибраторы для 1D/ND среза (активации или один канал весов) ---

def calibrate_minmax_1d(arr: np.ndarray) -> float:
    val = float(np.max(np.abs(arr)))
    return val if val > 1e-8 else 1e-8


def calibrate_aciq_laplace_1d(arr: np.ndarray, bits: int = 4, zero_tol: float = 1e-8) -> float:
    """Классический ACIQ с фильтрацией нулей (после ReLU) для честного сравнения."""
    abs_vals = np.abs(arr).ravel()
    active_vals = abs_vals[abs_vals > zero_tol]
    if len(active_vals) == 0:
        return 1e-8
    b_scale = float(np.mean(active_vals))
    aciq_mult = {2: 2.83, 3: 3.89, 4: 5.03, 8: 9.89}.get(bits, 5.03)
    val = aciq_mult * b_scale
    return val if val > 1e-8 else 1e-8


def calibrate_histogram_mse_1d(arr: np.ndarray, num_bins: int = 2048, bits: int = 4) -> float:
    abs_vals = np.abs(arr).ravel()
    max_val = float(np.max(abs_vals))
    if max_val <= 1e-8:
        return 1e-8

    counts, bin_edges = np.histogram(abs_vals, bins=num_bins, range=(0.0, max_val))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    levels = (2 ** (bits - 1)) - 1

    candidate_indices = np.linspace(int(num_bins * 0.1), num_bins - 1, 120, dtype=int)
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


def calibrate_gengamma_1d(arr: np.ndarray, bits: int = 4, zero_tol: float = 1e-8) -> float:
    """Калибровка больших тензоров (активаций) по целым моментам (m_1, m_2, m_4)."""
    FALLBACK_STATS["total_calls"] += 1
    abs_vals = np.abs(arr).ravel()
    active_vals = abs_vals[abs_vals > zero_tol]
    if len(active_vals) < 10:
        return calibrate_minmax_1d(arr)

    m1 = float(np.mean(active_vals))
    m2 = float(np.mean(active_vals ** 2))
    m4 = float(np.mean(active_vals ** 4))

    try:
        a, b, c = fit_equivalent_gengamma(m1, m2, m4)
        if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)) or c < 0.08:
            FALLBACK_STATS["fallbacks"] += 1
            return calibrate_histogram_mse_1d(arr, bits=bits)
        rv = GeneralizedGammaRV(a, b, c)
        alpha, _, _ = analytical_optimal_threshold(rv, bits=bits, abc=(a, b, c), moments=(m1, m2))
        if not np.isfinite(alpha) or alpha <= 1e-8:
            FALLBACK_STATS["fallbacks"] += 1
            return calibrate_histogram_mse_1d(arr, bits=bits)
        return float(alpha)
    except Exception:
        FALLBACK_STATS["fallbacks"] += 1
        return calibrate_histogram_mse_1d(arr, bits=bits)


# --- Поканальная (per-channel) калибровка весов ---

def calibrate_weights_per_channel(weight_np: np.ndarray, method: str, bits: int = 4) -> np.ndarray:
    """
    Возвращает вектор порогов alpha размера [out_channels].
    Для GenGamma использует дробные моменты Меллина (m_0.5, m_1, m_2),
    устойчивые к выбросам на малых выборках отдельных фильтров.
    """
    out_channels = weight_np.shape[0]
    w_flat = weight_np.reshape(out_channels, -1)
    abs_w = np.abs(w_flat)

    if method == "minmax":
        return np.maximum(np.max(abs_w, axis=1), 1e-8)

    if method == "aciq":
        aciq_mult = {2: 2.83, 3: 3.89, 4: 5.03, 8: 9.89}.get(bits, 5.03)
        return np.maximum(aciq_mult * np.mean(abs_w, axis=1), 1e-8)

    if method == "hist":
        return np.array(
            [calibrate_histogram_mse_1d(w_flat[i], num_bins=2048, bits=bits) for i in range(out_channels)],
            dtype=np.float32,
        )

    if method == "gengamma":
        m05_vec = np.mean(np.sqrt(abs_w), axis=1)
        m1_vec = np.mean(abs_w, axis=1)
        m2_vec = np.mean(abs_w ** 2, axis=1)

        alphas = np.zeros(out_channels, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in range(out_channels):
                FALLBACK_STATS["total_calls"] += 1
                m05, m1, m2 = float(m05_vec[i]), float(m1_vec[i]), float(m2_vec[i])
                if m1 <= 1e-8 or m2 <= 1e-16:
                    alphas[i] = 1e-8
                    continue

                try:
                    a, b, c = fit_equivalent_gengamma_fractional(m05, m1, m2)
                    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)) or c < 0.08:
                        FALLBACK_STATS["fallbacks"] += 1
                        alphas[i] = calibrate_histogram_mse_1d(w_flat[i], num_bins=512, bits=bits)
                        continue

                    rv = GeneralizedGammaRV(a, b, c)
                    alpha, _, _ = analytical_optimal_threshold(rv, bits=bits, abc=(a, b, c), moments=(m1, m2))
                    if not np.isfinite(alpha) or alpha <= 1e-8:
                        FALLBACK_STATS["fallbacks"] += 1
                        alphas[i] = calibrate_histogram_mse_1d(w_flat[i], num_bins=512, bits=bits)
                    else:
                        alphas[i] = float(alpha)
                except Exception:
                    FALLBACK_STATS["fallbacks"] += 1
                    alphas[i] = calibrate_histogram_mse_1d(w_flat[i], num_bins=512, bits=bits)
        return alphas

    raise ValueError(f"Unknown method: {method}")


class QuantizedWrapper(nn.Module):
    """Обертка для симуляции Per-Channel INT4 весов и Per-Tensor INT4 активаций."""
    def __init__(self, layer: nn.Module, alphas_w: np.ndarray, alpha_x: float):
        super().__init__()
        self.layer = layer
        self.alpha_x = alpha_x
        with torch.no_grad():
            self.layer.weight.copy_(quantize_symmetric_int4_per_channel(self.layer.weight, alphas_w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = quantize_symmetric_int4_per_tensor(x, self.alpha_x)
        return self.layer(x_q)


def get_target_layers(model: nn.Module):
    layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            layers[name] = mod
    return layers


def replace_layers_with_quantized(model: nn.Module, thresholds: dict, skip_layers=None) -> nn.Module:
    skip_layers = set(skip_layers or [])
    q_model = copy.deepcopy(model)
    for name, (aw, ax) in thresholds.items():
        if name in skip_layers:
            continue
        parts = name.split(".")
        parent = q_model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        orig_layer = getattr(parent, parts[-1])
        setattr(parent, parts[-1], QuantizedWrapper(orig_layer, aw, ax))
    return q_model


def get_imagenette_loaders(calib_size: int = 16, val_size: int = 400):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = datasets.Imagenette(root="./data", split="val", size="320px", download=True, transform=transform)

    calib_subset = torch.utils.data.Subset(dataset, list(range(calib_size)))
    val_indices = np.linspace(calib_size, len(dataset) - 1, val_size, dtype=int).tolist()
    val_subset = torch.utils.data.Subset(dataset, val_indices)

    calib_loader = torch.utils.data.DataLoader(calib_subset, batch_size=calib_size, shuffle=False)
    val_loader = torch.utils.data.DataLoader(val_subset, batch_size=64, shuffle=False)
    return calib_loader, val_loader


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, val_loader, device: torch.device, ref_logits_list=None):
    model.eval()
    correct_top1 = 0
    correct_top5 = 0
    total = 0
    cos_sims = []
    all_logits = []

    idx_tensor = torch.tensor(IMAGENETTE_TO_IMAGENET_IDX, device=device)

    for batch_idx, (images, targets) in enumerate(val_loader):
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        all_logits.append(logits.cpu())

        if ref_logits_list is not None:
            ref = ref_logits_list[batch_idx].to(device)
            cos = F.cosine_similarity(logits.flatten(), ref.flatten(), dim=0).item()
            cos_sims.append(cos)

        imagenet_targets = idx_tensor[targets]
        _, pred_top5 = logits.topk(5, dim=1, largest=True, sorted=True)

        correct_top1 += (pred_top5[:, 0] == imagenet_targets).sum().item()
        correct_top5 += (pred_top5 == imagenet_targets.unsqueeze(1)).any(dim=1).sum().item()
        total += targets.size(0)

    top1 = 100.0 * correct_top1 / total
    top5 = 100.0 * correct_top5 / total
    mean_cos = float(np.mean(cos_sims)) if cos_sims else 1.0
    return top1, top5, mean_cos, all_logits


def print_benchmark_table(title: str, fp32_top1: float, fp32_top5: float, results: list):
    header = (
        f"{title:<31} | {'Top-1 Acc':<10} | {'Top-5 Acc':<10} | "
        f"{'Logits Cos':<10} | {'Total Calib (ms)':<16}"
    )
    print(header)
    print("-" * len(header))
    print(f"{'FP32 Original Model':<31} | {fp32_top1:>8.2f}% | {fp32_top5:>8.2f}% | {'1.00000':<10} | {'-':<16}")
    for method_name, top1, top5, cos_sim, calib_ms in results:
        print(
            f"{method_name:<31} | {top1:>8.2f}% | {top5:>8.2f}% | "
            f"{cos_sim:<10.5f} | {calib_ms:<16.2f}"
        )
    print()


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== PER-CHANNEL WEIGHTS + PER-TENSOR ACTIVATIONS INT4 PTQ (Device: {device}) ===\n")

    model_fp32 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device)
    model_fp32.eval()

    calib_loader, val_loader = get_imagenette_loaders(calib_size=16, val_size=400)
    calib_images, _ = next(iter(calib_loader))
    calib_images = calib_images.to(device)

    fp32_top1, fp32_top5, _, ref_logits = evaluate_accuracy(model_fp32, val_loader, device)
    print(f"FP32 Baseline (21 layers) -> ImageNet-1K Top-1: {fp32_top1:.2f}% | Top-5: {fp32_top5:.2f}%\n")

    target_layers = get_target_layers(model_fp32)
    act_stats = {}
    hooks = []

    for name, mod in target_layers.items():
        def make_hook(layer_name):
            def hook_fn(m, inp, out):
                act_stats[layer_name] = inp[0].detach().cpu().numpy()
            return hook_fn
        hooks.append(mod.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        _ = model_fp32(calib_images)
    for h in hooks:
        h.remove()

    weight_stats = {name: mod.weight.detach().cpu().numpy() for name, mod in target_layers.items()}

    calibrators = {
        "MinMax (AbsMax)": ("minmax", calibrate_minmax_1d),
        "ACIQ (Laplace, non-zero)": ("aciq", lambda x: calibrate_aciq_laplace_1d(x, bits=4)),
        "Histogram MSE (2048 bins)": ("hist", lambda x: calibrate_histogram_mse_1d(x, num_bins=2048, bits=4)),
        "GenGamma Analytical (Ours)": ("gengamma", lambda x: calibrate_gengamma_1d(x, bits=4)),
    }

    calibrated_thresholds = {}
    calib_times = {}
    for method_name, (w_key, act_fn) in calibrators.items():
        thresholds = {}
        t0 = time.perf_counter()
        for name in target_layers.keys():
            aw = calibrate_weights_per_channel(weight_stats[name], method=w_key, bits=4)
            ax = act_fn(act_stats[name])
            thresholds[name] = (aw, ax)
        calib_times[method_name] = (time.perf_counter() - t0) * 1000.0
        calibrated_thresholds[method_name] = thresholds

    # Режим А: Все 21 слоев в INT4
    results_all_int4 = []
    for method_name in calibrators.keys():
        q_model = replace_layers_with_quantized(
            model_fp32, calibrated_thresholds[method_name], skip_layers=None
        ).to(device)
        top1, top5, cos_sim, _ = evaluate_accuracy(q_model, val_loader, device, ref_logits_list=ref_logits)
        results_all_int4.append((method_name, top1, top5, cos_sim, calib_times[method_name]))

    print_benchmark_table("Per-Channel PTQ (All 21 INT4)", fp32_top1, fp32_top5, results_all_int4)

    # Режим Б: Mixed-Precision (19 слоев в INT4 + conv1 и fc в FP32)
    results_mixed = []
    for method_name in calibrators.keys():
        q_model = replace_layers_with_quantized(
            model_fp32, calibrated_thresholds[method_name], skip_layers={"conv1", "fc"}
        ).to(device)
        top1, top5, cos_sim, _ = evaluate_accuracy(q_model, val_loader, device, ref_logits_list=ref_logits)
        results_mixed.append((method_name, top1, top5, cos_sim, calib_times[method_name]))

    print_benchmark_table("Mixed PTQ (19 INT4 + conv1/fc)", fp32_top1, fp32_top5, results_mixed)

    fb_pct = 100.0 * FALLBACK_STATS["fallbacks"] / max(FALLBACK_STATS["total_calls"], 1)
    print(
        f"Solver Diagnostics: Histogram fallback triggered on "
        f"{FALLBACK_STATS['fallbacks']}/{FALLBACK_STATS['total_calls']} slices ({fb_pct:.2f}%)."
    )
