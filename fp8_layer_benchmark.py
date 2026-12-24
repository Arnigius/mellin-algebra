import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import gammainc, gammaincc
from scipy.optimize import minimize_scalar

from ai_quantization_demo import fit_equivalent_gengamma, fit_equivalent_gengamma_fractional

FP8_E4M3_MAX = 448.0  # Максимальное нормальное число в формате NVIDIA FP8 E4M3

def quantize_fp8_e4m3_exact(tensor: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Точная побитовая симуляция формата FP8 E4M3 (1 знак, 4 экспонента, 3 мантисса, bias=7)
    с учетом субнормальной зоны (|scaled| < 2^-6) и масштабирования S = 448 / alpha.
    """
    alpha = max(float(alpha), 1e-8)
    scale = FP8_E4M3_MAX / alpha
    scaled = torch.clamp(tensor * scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)

    abs_s = torch.abs(scaled)
    # В E4M3 минимальная нормальная экспонента = -6 (шаг в субнормальной зоне = 2^-9)
    exp = torch.clamp(torch.floor(torch.log2(torch.clamp(abs_s, min=2.0 ** -9))), min=-6.0, max=8.0)
    step = torch.pow(2.0, exp - 3.0)
    q_scaled = torch.round(scaled / step) * step

    return q_scaled / scale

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

def calibrate_fp8_percentile(tensor_np: np.ndarray, pct: float = 99.95) -> float:
    """Стандартная эвристика NVIDIA TransformerEngine / TensorRT FP8."""
    return float(np.percentile(np.abs(tensor_np), pct))

def calibrate_fp8_histogram_mse(tensor_np: np.ndarray, num_bins: int = 2048) -> float:
    """Перебор порога alpha по 2048-биновой гистограмме с симуляцией сетки FP8 E4M3."""
    abs_vals = np.abs(tensor_np).ravel()
    max_val = float(np.max(abs_vals))
    if max_val <= 1e-8:
        return 1e-8

    counts, bin_edges = np.histogram(abs_vals, bins=num_bins, range=(0.0, max_val))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # Используем логарифмическую + линейную сетку кандидатов, чтобы не пропустить оптимум при больших выбросах
    candidates = np.unique(
        np.concatenate([
            np.geomspace(max_val * 1e-3, max_val, 80),
            np.linspace(max_val * 0.05, max_val, 60),
        ])
    )

    best_alpha = max_val
    best_mse = float("inf")

    for alpha in candidates:
        quantized = fp8_quantize_np(bin_centers, alpha)
        mse = np.sum(counts * (bin_centers - quantized) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    return float(best_alpha)

def calibrate_fp8_gengamma_analytical(
    tensor_np: np.ndarray, use_fractional: bool = False, zero_tol: float = 1e-8
) -> float:
    """
    Аналитический поиск оптимального порога alpha для FP8 (E4M3) через
    неполные гамма-функции в базисе Меллина (a, b, c).
    Учитывает баланс между:
      1) Провалом ядра в субнормальную зону (mse_subnormal)
      2) Логарифмическим шумом 3-битной мантиссы (mse_normal via incomplete m_2)
      3) Отсечением редких супер-выбросов (mse_clip via incomplete m_1, m_2)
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
    c_e4m3 = 1.0 / 1792.0  # Коэффициент дисперсии округления 3-битной мантиссы в октаве
    subnormal_ratio = (2.0 ** -6) / FP8_E4M3_MAX  # Граница субнормальных чисел (1/64 от max)
    sub_step_ratio = (2.0 ** -9) / FP8_E4M3_MAX   # Шаг в субнормальной зоне (1/512 от max)

    def exact_analytical_mse_fp8(alpha: float) -> float:
        x = b * (alpha ** c)
        x_sub = b * ((alpha * subnormal_ratio) ** c)

        # 1. Шум равномерного округления в субнормальной зоне
        delta_sub = alpha * sub_step_ratio
        mse_subnormal = (delta_sub ** 2) / 12.0 * gammainc(p, x_sub)

        # 2. Логарифмический шум мантиссы в нормальных октавах FP8 (неполный 2-й момент!)
        mse_normal = c_e4m3 * m2 * (gammainc(p + 2.0 / c, x) - gammainc(p + 2.0 / c, x_sub))

        # 3. Ошибка отсечения выбросов за пределами FP8_MAX
        mse_clip = (
            m2 * gammaincc(p + 2.0 / c, x)
            - 2.0 * alpha * m1 * gammaincc(p + 1.0 / c, x)
            + (alpha ** 2) * gammaincc(p, x)
        )
        return mse_subnormal + mse_normal + mse_clip

    max_abs = float(np.max(active_vals))
    res = minimize_scalar(
        exact_analytical_mse_fp8,
        bounds=(0.05 * np.sqrt(m2), max(max_abs * 1.1, 2.0 * np.sqrt(m2))),
        method="bounded",
    )
    return float(res.x)

def generate_llm_layer_tensors(batch_tokens: int = 256, hidden_dim: int = 2048):
    """
    Генерирует реалистичные веса и активации Transformer / LLM Linear-слоя:
    - Веса W: субэкспоненциальное распределение с тяжелым хвостом (c ~ 0.38)
    - Активации X: компактное ядро + 0.05% экстремальных выбросов (Emergent Outliers),
      характерных для LLM (Llama / Qwen / GPT) перед FP8 GEMM.
    """
    # 1. Веса с тяжелым хвостом (Обобщенное гамма-распределение с c = 0.38)
    signs_w = np.random.choice([-1.0, 1.0], size=(hidden_dim, hidden_dim))
    mag_w = (np.random.gamma(shape=3.2 / 0.38, scale=1.0 / 38.0, size=(hidden_dim, hidden_dim))) ** (1.0 / 0.38)
    w_np = (signs_w * mag_w).astype(np.float32)

    # 2. Активации LLM: плотное ядро + редкие экстремальные спайки в отдельных каналах
    x_np = np.random.normal(loc=0.0, scale=0.08, size=(batch_tokens, hidden_dim)).astype(np.float32)
    # Имитируем ~35% разреженность после SiLU/GELU gating
    mask_zero = np.random.rand(batch_tokens, hidden_dim) < 0.35
    x_np[mask_zero] = 0.0

    # Добавляем 0.05% редких выбросов (амплитуда 40..120), которые ломают AbsMax в FP8
    outlier_mask = np.random.rand(batch_tokens, hidden_dim) < 0.0005
    num_outliers = int(np.sum(outlier_mask))
    outlier_vals = np.random.choice([-1.0, 1.0], size=num_outliers) * np.random.uniform(45.0, 120.0, size=num_outliers)
    x_np[outlier_mask] = outlier_vals.astype(np.float32)

    return torch.from_numpy(w_np), torch.from_numpy(x_np)

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    print("=== REALISTIC FP8 (E4M3) TRANSFORMER/LLM LAYER BENCHMARK (WITH EMERGENT OUTLIERS) ===\n")

    w_fp32, x_fp32 = generate_llm_layer_tensors(batch_tokens=256, hidden_dim=2048)
    y_fp32 = F.linear(x_fp32, w_fp32)

    w_np = w_fp32.numpy()
    x_np = x_fp32.numpy()

    print(f"Layer: Linear(2048 -> 2048) | Format: FP8 E4M3 (max=448.0)")
    print(f"Activations X -> Core std: ~0.08 | Max Outlier: {np.max(np.abs(x_np)):.2f} | Sparsity: {np.mean(x_np == 0) * 100:.1f}%\n")

    methods = {}

    t0 = time.perf_counter()
    methods["AbsMax (Naive FP8)"] = (
        calibrate_fp8_absmax(w_np),
        calibrate_fp8_absmax(x_np),
        (time.perf_counter() - t0) * 1000,
    )

    t0 = time.perf_counter()
    methods["Percentile 99.95%"] = (
        calibrate_fp8_percentile(w_np, 99.95),
        calibrate_fp8_percentile(x_np, 99.95),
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
        calibrate_fp8_gengamma_analytical(x_np, use_fractional=True),
        (time.perf_counter() - t0) * 1000,
    )

    header = (
        f"{'FP8 Calibration Method':<27} | {'alpha_W':<8} | {'alpha_X':<8} | "
        f"{'Layer Out MSE':<13} | {'Cosine Sim':<10} | {'Calib Time (ms)':<15}"
    )
    print(header)
    print("-" * len(header))

    for name, (aw, ax, cal_time) in methods.items():
        w_q = quantize_fp8_e4m3_exact(w_fp32, aw)
        x_q = quantize_fp8_e4m3_exact(x_fp32, ax)
        y_q = F.linear(x_q, w_q)

        layer_mse = F.mse_loss(y_q, y_fp32).item()
        cos_sim = F.cosine_similarity(y_q.flatten(), y_fp32.flatten(), dim=0).item()

        print(
            f"{name:<27} | {aw:<8.4f} | {ax:<8.4f} | "
            f"{layer_mse:<13.6f} | {cos_sim:<10.5f} | {cal_time:<15.2f}"
        )
