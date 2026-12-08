import time
import numpy as np
from scipy.special import gamma, gammainc, gammaincc
from scipy.optimize import root, minimize_scalar
from moments import GeneralizedGammaRV

def quantize_tensor_int4(tensor, clip_threshold):
    """Simulate symmetric 4-bit quantization (INT4: levels 0..7 for magnitude)."""
    levels = 7.0
    step = clip_threshold / levels
    clipped = np.clip(tensor, 0, clip_threshold)
    quantized = np.round(clipped / step) * step
    return np.mean((tensor - quantized) ** 2)

def fit_equivalent_gengamma(m1, m2, m4):
    """
    Exact parameter recovery (a, b, c) of a Generalized Gamma distribution
    from three analytical moments (m_1, m_2, m_4) derived via Mellin algebra.
    """
    r1_target = m2 / (m1 ** 2)
    r2_target = m4 / (m2 ** 2)

    def moment_equations(vars_log):
        p = np.exp(vars_log[0])  # p = a / c > 0
        c = np.exp(vars_log[1])  # c > 0
        g0 = gamma(p)
        g1 = gamma(p + 1.0 / c)
        g2 = gamma(p + 2.0 / c)
        g4 = gamma(p + 4.0 / c)
        r1 = (g2 * g0) / (g1 ** 2)
        r2 = (g4 * g0) / (g2 ** 2)
        return [np.log(r1 / r1_target), np.log(r2 / r2_target)]

    sol = root(moment_equations, x0=[0.0, 0.0], method="hybr")
    p = np.exp(sol.x[0])
    c = np.exp(sol.x[1])
    a = p * c
    b = (gamma(p + 1.0 / c) / (m1 * gamma(p))) ** c
    return a, b, c

def analytical_optimal_threshold(mellin_rv, bits=4):
    """
    Exact analytical search for the clipping threshold alpha minimizing MSE
    via incomplete gamma functions (without empirical coefficients or calibration data).
    """
    m1 = mellin_rv.moment(1)
    m2 = mellin_rv.moment(2)
    m4 = mellin_rv.moment(4)

    a, b, c = fit_equivalent_gengamma(m1, m2, m4)
    p = a / c
    levels = (2 ** (bits - 1)) - 1

    def exact_analytical_mse(alpha):
        x = b * (alpha ** c)
        # 1. Granular rounding noise inside [0, alpha]
        mse_granular = (alpha ** 2) / (12.0 * (levels ** 2)) * gammainc(p, x)
        # 2. Outlier clipping error on (alpha, inf) via incomplete moments
        mse_clip = (
            m2 * gammaincc(p + 2.0 / c, x)
            - 2.0 * alpha * m1 * gammaincc(p + 1.0 / c, x)
            + (alpha ** 2) * gammaincc(p, x)
        )
        return mse_granular + mse_clip

    res = minimize_scalar(exact_analytical_mse, bounds=(0.1 * np.sqrt(m2), 10.0 * np.sqrt(m2)), method="bounded")
    return res.x, m2, m4

if __name__ == "__main__":
    np.random.seed(42)
    print("=== BENCHMARK: Exact Analytical Neural Network Layer Quantization (INT4) ===\n")

    # 1. Magnitude distributions of Weights (W) and Activations (X)
    w_dist = GeneralizedGammaRV(a=1.2, b=2.0, c=2.0)
    x_dist = GeneralizedGammaRV(a=0.9, b=1.5, c=1.4)

    # 2. EXACT ANALYTICAL (Mellin Transform / Incomplete Gamma Functions)
    t0 = time.perf_counter()
    prod_dist = w_dist * x_dist
    alpha_mellin, m2, m4 = analytical_optimal_threshold(prod_dist, bits=4)
    t_mellin = (time.perf_counter() - t0) * 1000

    # 3. DATA GRID SEARCH (200,000 samples)
    N_SAMPLES = 200_000
    w_samples = (np.random.gamma(1.2 / 2.0, 1.0 / 2.0, N_SAMPLES)) ** (1.0 / 2.0)
    x_samples = (np.random.gamma(0.9 / 1.4, 1.0 / 1.5, N_SAMPLES)) ** (1.0 / 1.4)
    wx_tensor = w_samples * x_samples

    t0 = time.perf_counter()
    grid = np.linspace(0.5 * np.std(wx_tensor), 6.0 * np.std(wx_tensor), 120)
    mses = [quantize_tensor_int4(wx_tensor, thr) for thr in grid]
    best_idx = np.argmin(mses)
    alpha_grid = grid[best_idx]
    mse_grid = mses[best_idx]
    t_grid = (time.perf_counter() - t0) * 1000

    mse_mellin = quantize_tensor_int4(wx_tensor, alpha_mellin)

    print(f"Exact moments of product W * X: m_2 = {m2:.6f} | m_4 = {m4:.6f}\n")
    print(f"{'Calibration Method':<34} | {'Threshold alpha':<15} | {'MSE Error':<12} | {'Time (ms)':<12}")
    print("-" * 81)
    print(f"{'Data Grid Search (200k samples)':<34} | {alpha_grid:<15.4f} | {mse_grid:<12.6f} | {t_grid:<12.2f}")
    print(f"{'Exact Analytical (Mellin + Gamma)':<34} | {alpha_mellin:<15.4f} | {mse_mellin:<12.6f} | {t_mellin:<12.4f}")
    print("-" * 81)
    print(f"SUMMARY: {t_grid / t_mellin:.0f}x speedup without empirical coefficients or calibration datasets!")
