import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import gammainc, gammaincc, gammaln
from scipy.optimize import minimize_scalar, least_squares
from transformers import AutoModelForCausalLM, AutoTokenizer

FP8_E4M3_MAX = 448.0

def quantize_fp8_e4m3(tensor: torch.Tensor, alpha: float) -> torch.Tensor:
    scale = alpha / FP8_E4M3_MAX
    if scale <= 1e-12:
        return torch.zeros_like(tensor)
    scaled = torch.clamp(tensor / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    q_fp8 = scaled.to(torch.float8_e4m3fn)
    return q_fp8.to(tensor.dtype) * scale

def fit_gengamma_stable(m1: float, m2: float, m4: float):
    """
    Численно устойчивая подгонка параметров (a, b, c) через gammaln
    для экстремальных эксцессов (kurtosis > 50, как в активациях LLM).
    """
    log_r1_target = np.log(m2 / (m1 ** 2))
    log_r2_target = np.log(m4 / (m2 ** 2))

    def residuals(log_params):
        p = np.exp(log_params[0])
        c = np.exp(log_params[1])
        inv_c = 1.0 / c
        lg0 = gammaln(p)
        lg1 = gammaln(p + inv_c)
        lg2 = gammaln(p + 2.0 * inv_c)
        lg4 = gammaln(p + 4.0 * inv_c)

        log_r1 = lg2 + lg0 - 2.0 * lg1
        log_r2 = lg4 + lg0 - 2.0 * lg2
        return [log_r1 - log_r1_target, log_r2 - log_r2_target]

    # Старт с субэкспоненциального хвоста (p=1.0, c=0.5), устойчивого к высоким эксцессам
    res = least_squares(
        residuals,
        x0=[0.0, np.log(0.5)],
        bounds=([-7.0, np.log(0.05)], [4.0, np.log(10.0)]),
        ftol=1e-12,
        xtol=1e-12,
    )
    p = float(np.exp(res.x[0]))
    c = float(np.exp(res.x[1]))
    a = p * c
    log_b = c * (gammaln(p + 1.0 / c) - gammaln(p) - np.log(m1))
    b = float(np.exp(np.clip(log_b, -50.0, 50.0)))
    return a, b, c

def fp8_e4m3_analytical_mse(alpha: float, params: tuple, m1: float, m2: float) -> float:
    if alpha <= 1e-12:
        return m2

    a, b, c = params
    p0 = a / c
    p1 = (a + 1.0) / c
    p2 = (a + 2.0) / c

    # 1. Субнормальная зона
    x_sub = alpha * (2.0 ** -6) / FP8_E4M3_MAX
    delta_sub = alpha * (2.0 ** -9) / FP8_E4M3_MAX
    gran_mse = ((delta_sub ** 2) / 12.0) * gammainc(p0, b * (x_sub ** c))

    # 2. 15 нормальных октав E4M3FN
    exps = np.arange(-6, 9, dtype=np.float64)
    x_low = alpha * (2.0 ** exps) / FP8_E4M3_MAX
    x_high = alpha * (2.0 ** (exps + 1.0)) / FP8_E4M3_MAX
    x_high[-1] = alpha
    deltas = alpha * (2.0 ** (exps - 3.0)) / FP8_E4M3_MAX

    cdf_low = gammainc(p0, b * (x_low ** c))
    cdf_high = gammainc(p0, b * (x_high ** c))
    octave_probs = np.maximum(0.0, cdf_high - cdf_low)

    gran_mse += float(np.sum(((deltas ** 2) / 12.0) * octave_probs))

    # 3. Ошибка отсечения выбросов |x| > alpha
    z_alpha = b * (alpha ** c)
    clip_mse = (
        m2 * gammaincc(p2, z_alpha)
        - 2.0 * alpha * m1 * gammaincc(p1, z_alpha)
        + (alpha ** 2) * gammaincc(p0, z_alpha)
    )
    return float(gran_mse + clip_mse)

def calibrate_fp8_gengamma(tensor_np: np.ndarray, zero_tol: float = 1e-8):
    # Быстрое векторизованное вычисление моментов в float64 (без медленного оператора **)
    v = np.abs(tensor_np).ravel()
    v = v[v > zero_tol].astype(np.float64)
    max_val = float(np.max(v))

    v2 = v * v
    v4 = v2 * v2
    m1 = float(np.mean(v))
    m2 = float(np.mean(v2))
    m4 = float(np.mean(v4))

    a, b, c = fit_gengamma_stable(m1, m2, m4)

    res = minimize_scalar(
        fp8_e4m3_analytical_mse,
        bounds=(0.25 * max_val, 1.05 * max_val),
        args=((a, b, c), m1, m2),
        method="bounded",
        options={"xatol": 1e-6}
    )
    return float(res.x), (a, b, c)

def calibrate_fp8_histogram(tensor_np: np.ndarray, num_bins: int = 2048) -> float:
    abs_vals = np.abs(tensor_np).ravel()
    max_val = float(np.max(abs_vals))
    counts, bin_edges = np.histogram(abs_vals, bins=num_bins, range=(0.0, max_val))
    bin_centers = torch.tensor(0.5 * (bin_edges[:-1] + bin_edges[1:]), dtype=torch.float32)
    counts_t = torch.tensor(counts, dtype=torch.float32)

    candidates = np.linspace(0.25 * max_val, max_val, 100)
    best_alpha = max_val
    best_mse = float("inf")

    for alpha in candidates:
        q_centers = quantize_fp8_e4m3(bin_centers, float(alpha))
        mse = torch.sum(counts_t * (bin_centers - q_centers) ** 2).item()
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)

    return best_alpha

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    model_id = "Qwen/Qwen2.5-1.5B"
    print(f"=== FP8 (E4M3FN) ANALYTICAL BENCHMARK ON REAL LLM ({model_id}) ===\n")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.eval()

    prompts = [
        "Explain the mathematical connection between the Mellin transform, Meijer G-functions, and heavy-tailed distributions in deep neural networks.",
        "In low-bit floating-point quantization such as FP8 E4M3, piecewise-uniform mantissa steps scale exponentially across octaves while extreme outliers dominate clipping error."
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)

    target_layer = model.model.layers[14].mlp.gate_proj
    w_fp32 = target_layer.weight.detach()

    captured = {}
    def hook_fn(mod, inp, out):
        captured["x_in"] = inp[0].detach()
        captured["y_out"] = out.detach()

    handle = target_layer.register_forward_hook(hook_fn)
    with torch.no_grad():
        _ = model(**inputs)
    handle.remove()

    x_fp32 = captured["x_in"]
    y_fp32 = captured["y_out"]

    w_np = w_fp32.numpy()
    x_np = x_fp32.numpy()

    print(f"Layer: layers[14].mlp.gate_proj | W shape: {tuple(w_fp32.shape)} | X shape: {tuple(x_fp32.shape)}")
    print(f"Activation kurtosis (m4/m2^2): {np.mean(x_np**4) / (np.mean(x_np**2)**2):.2f} (extreme LLM outliers!)\n")

    methods = {}

    t0 = time.perf_counter()
    aw_mm = float(np.max(np.abs(w_np)))
    ax_mm = float(np.max(np.abs(x_np)))
    t_mm = (time.perf_counter() - t0) * 1000
    methods["AbsMax (Standard FP8)"] = (aw_mm, ax_mm, t_mm)

    t0 = time.perf_counter()
    aw_hist = calibrate_fp8_histogram(w_np, num_bins=2048)
    ax_hist = calibrate_fp8_histogram(x_np, num_bins=2048)
    t_hist = (time.perf_counter() - t0) * 1000
    methods["Histogram MSE (2048 bins)"] = (aw_hist, ax_hist, t_hist)

    t0 = time.perf_counter()
    aw_gg, w_abc = calibrate_fp8_gengamma(w_np)
    ax_gg, x_abc = calibrate_fp8_gengamma(x_np)
    t_gg = (time.perf_counter() - t0) * 1000
    methods["GenGamma FP8 Analytical (Ours)"] = (aw_gg, ax_gg, t_gg)

    print(f"Fitted GenGamma Weights (W):     a={w_abc[0]:.3f}, b={w_abc[1]:.3f}, c={w_abc[2]:.3f}")
    print(f"Fitted GenGamma Activations (X): a={x_abc[0]:.3f}, b={x_abc[1]:.3f}, c={x_abc[2]:.3f}\n")

    header = (
        f"{'FP8 Calibration Method':<30} | {'alpha_W':<8} | {'alpha_X':<8} | "
        f"{'Linear Out MSE':<14} | {'Cosine Sim':<10} | {'Calib Time (ms)':<15}"
    )
    print(header)
    print("-" * len(header))

    for name, (aw, ax, cal_time) in methods.items():
        w_q = quantize_fp8_e4m3(w_fp32, aw)
        x_q = quantize_fp8_e4m3(x_fp32, ax)
        y_q = F.linear(x_q, w_q)

        layer_mse = F.mse_loss(y_q, y_fp32).item()
        cos_sim = F.cosine_similarity(y_q.flatten(), y_fp32.flatten(), dim=0).item()

        print(
            f"{name:<30} | {aw:<8.4f} | {ax:<8.4f} | "
            f"{layer_mse:<14.8f} | {cos_sim:<10.6f} | {cal_time:<15.2f}"
        )
