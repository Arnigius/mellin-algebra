import time
import numpy as np
from scipy.special import gammaln, gammainc, gammaincc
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
    from integer moments (m_1, m_2, m_4) derived via Mellin algebra.
    Uses gammaln in log-space to prevent float64 overflow on heavy-tailed distributions.
    """
    log_r1_target = np.log(m2) - 2.0 * np.log(m1)
    log_r2_target = np.log(m4) - 2.0 * np.log(m2)

    def moment_equations(vars_log):
        p = np.exp(np.clip(vars_log[0], -12.0, 12.0))  # p = a / c > 0
        c = np.exp(np.clip(vars_log[1], -6.0, 6.0))    # c > 0

        lg0 = gammaln(p)
        lg1 = gammaln(p + 1.0 / c)
        lg2 = gammaln(p + 2.0 / c)
        lg4 = gammaln(p + 4.0 / c)

        log_r1 = lg2 + lg0 - 2.0 * lg1
        log_r2 = lg4 + lg0 - 2.0 * lg2
        return [log_r1 - log_r1_target, log_r2 - log_r2_target]

    sol = root(moment_equations, x0=[0.0, 0.0], method="hybr")
    p = np.exp(np.clip(sol.x[0], -12.0, 12.0))
    c = np.exp(np.clip(sol.x[1], -6.0, 6.0))
    a = p * c

    log_b = c * (gammaln(p + 1.0 / c) - gammaln(p) - np.log(m1))
    b = np.exp(log_b)
    return float(a), float(b), float(c)


def fit_equivalent_gengamma_fractional(m05, m1, m2):
    """
    Low-variance parameter recovery (a, b, c) of a Generalized Gamma distribution
    from fractional/lower-order Mellin moments (m_0.5, m_1, m_2).
    Avoids 4th-moment outlier sensitivity on small per-channel weight slices.
    """
    log_r1_target = np.log(m1) - 2.0 * np.log(m05)
    log_r2_target = np.log(m2) - 2.0 * np.log(m1)

    def moment_equations(vars_log):
        p = np.exp(np.clip(vars_log[0], -12.0, 12.0))  # p = a / c > 0
        c = np.exp(np.clip(vars_log[1], -6.0, 6.0))    # c > 0

        lg0 = gammaln(p)
        lg05 = gammaln(p + 0.5 / c)
        lg1 = gammaln(p + 1.0 / c)
        lg2 = gammaln(p + 2.0 / c)

        log_r1 = lg1 + lg0 - 2.0 * lg05
        log_r2 = lg2 + lg0 - 2.0 * lg1
        return [log_r1 - log_r1_target, log_r2 - log_r2_target]

    sol = root(moment_equations, x0=[0.0, 0.0], method="hybr")
    p = np.exp(np.clip(sol.x[0], -12.0, 12.0))
    c = np.exp(np.clip(sol.x[1], -6.0, 6.0))
    a = p * c

    log_b = c * (gammaln(p + 1.0 / c) - gammaln(p) - np.log(m1))
    b = np.exp(log_b)
    return float(a), float(b), float(c)


def analytical_optimal_threshold(mellin_rv, bits=4, abc=None, moments=None):
    """
    Exact analytical search for the clipping threshold alpha minimizing MSE
    via incomplete gamma functions (without empirical coefficients or calibration data).
    """
    if moments is not None:
        m1, m2 = moments
        m4 = None
    else:
        m1 = mellin_rv.moment(1)
        m2 = mellin_rv.moment(2)
        m4 = mellin_rv.moment(4)

    if abc is not None:
        a, b, c = abc
    else:
        a, b, c = fit_equivalent_gengamma(m1, m2, m4)

    p = a / c
    levels = (2 ** (bits - 1)) - 1

    def exact_analytical_mse(alpha):
        x = b * (alpha ** c)
        mse_granular = (alpha ** 2) / (12.0 * (levels ** 2)) * gammainc(p, x)
        mse_clip = (
            m2 * gammaincc(p + 2.0 / c, x)
            - 2.0 * alpha * m1 * gammaincc(p + 1.0 / c, x)
            + (alpha ** 2) * gammaincc(p, x)
        )
        return mse_granular + mse_clip

    res = minimize_scalar(
        exact_analytical_mse,
        bounds=(0.1 * np.sqrt(m2), 10.0 * np.sqrt(m2)),
        method="bounded",
    )
    return float(res.x), float(m2), (float(m4) if m4 is not None else 0.0)


def histogram_grid_search(tensor, num_bins=2048, bits=4):
    """Standard fast histogram-based MSE search (2048 bins)."""
    max_val = float(np.max(tensor))
    counts, bin_edges = np.histogram(tensor, bins=num_bins, range=(0.0, max_val))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    levels = (2 ** (bits - 1)) - 1

    grid = np.linspace(0.5 * np.std(tensor), 6.0 * np.std(tensor), 120)
    best_alpha = max_val
    best_mse = float("inf")
    for thr in grid:
        step = thr / levels
        q = np.round(np.minimum(bin_centers, thr) / step) * step
        mse = np.sum(counts * (bin_centers - q) ** 2)
        if mse < best_mse:
            best_mse = mse
            best_alpha = thr
    return float(best_alpha)


if __name__ == "__main__":
    np.random.seed(42)
    print("=== SYNTHETIC DEMO: Analytical vs Empirical Threshold Search (INT4) ===\n")

    # 1. Magnitude distributions of Weights (W) and Activations (X)
    w_dist = GeneralizedGammaRV(a=1.2, b=2.0, c=2.0)
    x_dist = GeneralizedGammaRV(a=0.9, b=1.5, c=1.4)

    N_SAMPLES = 200_000
    w_samples = (np.random.gamma(1.2 / 2.0, 1.0 / 2.0, N_SAMPLES)) ** (1.0 / 2.0)
    x_samples = (np.random.gamma(0.9 / 1.4, 1.0 / 1.5, N_SAMPLES)) ** (1.0 / 1.4)
    wx_tensor = w_samples * x_samples

    # 2A. DATA-FREE ANALYTICAL (From known Mellin priors W * X, O(1))
    t0 = time.perf_counter()
    prod_dist = w_dist * x_dist
    alpha_mellin_prior, m2, m4 = analytical_optimal_threshold(prod_dist, bits=4)
    t_mellin_prior = (time.perf_counter() - t0) * 1000

    # 2B. EMPIRICAL ANALYTICAL (1-pass moment collection O(N) + O(1) solver)
    t0 = time.perf_counter()
    emp_m1 = float(np.mean(wx_tensor))
    emp_m2 = float(np.mean(wx_tensor ** 2))
    emp_m4 = float(np.mean(wx_tensor ** 4))
    a_emp, b_emp, c_emp = fit_equivalent_gengamma(emp_m1, emp_m2, emp_m4)
    alpha_mellin_emp, _, _ = analytical_optimal_threshold(
        GeneralizedGammaRV(a_emp, b_emp, c_emp), bits=4, abc=(a_emp, b_emp, c_emp), moments=(emp_m1, emp_m2)
    )
    t_mellin_emp = (time.perf_counter() - t0) * 1000

    # 3A. FAST HISTOGRAM SEARCH (2048 bins)
    t0 = time.perf_counter()
    alpha_hist = histogram_grid_search(wx_tensor, num_bins=2048, bits=4)
    t_hist = (time.perf_counter() - t0) * 1000

    # 3B. BRUTE-FORCE SAMPLE GRID SEARCH (200k samples x 120 steps)
    t0 = time.perf_counter()
    grid = np.linspace(0.5 * np.std(wx_tensor), 6.0 * np.std(wx_tensor), 120)
    mses = [quantize_tensor_int4(wx_tensor, thr) for thr in grid]
    alpha_grid = float(grid[np.argmin(mses)])
    t_grid = (time.perf_counter() - t0) * 1000

    mse_grid = quantize_tensor_int4(wx_tensor, alpha_grid)
    mse_hist = quantize_tensor_int4(wx_tensor, alpha_hist)
    mse_mellin_emp = quantize_tensor_int4(wx_tensor, alpha_mellin_emp)
    mse_mellin_prior = quantize_tensor_int4(wx_tensor, alpha_mellin_prior)

    print(f"Exact moments of product W * X: m_2 = {m2:.6f} | m_4 = {m4:.6f}\n")
    print(f"{'Calibration Method':<38} | {'Threshold alpha':<15} | {'MSE Error':<12} | {'Time (ms)':<12}")
    print("-" * 85)
    print(f"{'Brute-Force Sample Grid (200k x 120)':<38} | {alpha_grid:<15.4f} | {mse_grid:<12.6f} | {t_grid:<12.2f}")
    print(f"{'Fast Histogram Search (2048 bins)':<38} | {alpha_hist:<15.4f} | {mse_hist:<12.6f} | {t_hist:<12.2f}")
    print(f"{'Empirical Moments + Mellin Solver':<38} | {alpha_mellin_emp:<15.4f} | {mse_mellin_emp:<12.6f} | {t_mellin_emp:<12.2f}")
    print(f"{'Data-Free Analytical (Known Priors)':<38} | {alpha_mellin_prior:<15.4f} | {mse_mellin_prior:<12.6f} | {t_mellin_prior:<12.4f}")
    print("-" * 85)
