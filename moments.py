import math
import time
import numpy as np
from scipy.special import gamma

class MellinRV:
    """
    Direct implementation of the matrix notation Gamma[numerator / denominator].
    Each element is a tuple (coeff_k, shift) representing Gamma(coeff_k * k + shift).
    """
    def __init__(self, scale_terms, num_gammas, den_gammas):
        self.scale_terms = scale_terms  # [(base, power_k), ...] -> base ** (power_k * k)
        self.num_gammas = num_gammas    # [(coeff_k, shift), ...] in numerator
        self.den_gammas = den_gammas    # [(coeff_k, shift), ...] in denominator

    def moment(self, k):
        res = 1.0
        for base, power_k in self.scale_terms:
            res *= base ** (power_k * k)
        for coeff_k, shift in self.num_gammas:
            res *= gamma(coeff_k * k + shift)
        for coeff_k, shift in self.den_gammas:
            res /= gamma(coeff_k * k + shift)
        return res

    def __mul__(self, other):
        return MellinRV(
            scale_terms=self.scale_terms + other.scale_terms,
            num_gammas=self.num_gammas + other.num_gammas,
            den_gammas=self.den_gammas + other.den_gammas
        )

    def __truediv__(self, other):
        # For division X / Y, simply negate the sign of k (k -> -k) without inverting gamma functions!
        inv_scales = [(base, -power_k) for base, power_k in other.scale_terms]
        inv_num = [(-coeff_k, shift) for coeff_k, shift in other.num_gammas]
        inv_den = [(-coeff_k, shift) for coeff_k, shift in other.den_gammas]
        return MellinRV(
            scale_terms=self.scale_terms + inv_scales,
            num_gammas=self.num_gammas + inv_num,
            den_gammas=self.den_gammas + inv_den
        )

def GeneralizedGammaRV(a, b, c):
    # m_k = b^(-k/c) * Gamma(k/c + a/c) / Gamma(0*k + a/c)
    return MellinRV(
        scale_terms=[(b, -1.0 / c)],
        num_gammas=[(1.0 / c, a / c)],
        den_gammas=[(0.0, a / c)]
    )

def ChiSquareRV(n):
    return GeneralizedGammaRV(a=n / 2.0, b=0.5, c=1.0)

def NakagamiRV(m, sigma):
    return GeneralizedGammaRV(a=2.0 * m, b=m / (2.0 * sigma**2), c=2.0)

def WeibullRV(k_shape, lam_scale):
    return GeneralizedGammaRV(a=k_shape, b=lam_scale ** (-k_shape), c=k_shape)


# --- ACCURACY AND SPEED BENCHMARK (ANALYTICAL vs MONTE CARLO) ---

if __name__ == "__main__":
    N_MC = 1_000_000  # 1 million random realizations for verification
    np.random.seed(42)

    print("=== TEST 1: Product of Two Nakagami Distributions ===")
    x1 = NakagamiRV(m=1.5, sigma=1.0)
    x2 = NakagamiRV(m=2.5, sigma=1.2)
    z_prod = x1 * x2

    t0 = time.perf_counter()
    m1_analyt = z_prod.moment(1)
    m4_analyt = z_prod.moment(4)
    t_analyt = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    s1 = np.sqrt(np.random.gamma(1.5, (2 * 1.0**2) / 1.5, N_MC))
    s2 = np.sqrt(np.random.gamma(2.5, (2 * 1.2**2) / 2.5, N_MC))
    z_mc = s1 * s2
    m1_mc = np.mean(z_mc)
    m4_mc = np.mean(z_mc**4)
    t_mc = (time.perf_counter() - t0) * 1000

    print(f"Moment m_1: Analytical = {m1_analyt:.6f} | Monte Carlo = {m1_mc:.6f}")
    print(f"Moment m_4: Analytical = {m4_analyt:.6f} | Monte Carlo = {m4_mc:.6f}")
    print(f"Runtime: Analytical = {t_analyt:.4f} ms | Monte Carlo = {t_mc:.1f} ms ({t_mc/t_analyt:.0f}x speedup)\n")

    print("=== TEST 2: Ratio of Two Chi-Squared Distributions (n1=4, n2=10) ===")
    chi1 = ChiSquareRV(n=4)
    chi2 = ChiSquareRV(n=10)
    z_ratio = chi1 / chi2

    t0 = time.perf_counter()
    m2_ratio_an = z_ratio.moment(2)
    t_ratio_an = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    c1_mc = np.random.chisquare(4, N_MC)
    c2_mc = np.random.chisquare(10, N_MC)
    m2_ratio_mc = np.mean((c1_mc / c2_mc)**2)
    t_ratio_mc = (time.perf_counter() - t0) * 1000

    print(f"Moment m_2: Analytical = {m2_ratio_an:.6f} | Monte Carlo = {m2_ratio_mc:.6f} (exact: 0.500000)")
    print(f"Runtime: Analytical = {t_ratio_an:.4f} ms | Monte Carlo = {t_ratio_mc:.1f} ms ({t_ratio_mc/t_ratio_an:.0f}x speedup)\n")

    print("=== TEST 3: Complex Cascade (Nakagami * Weibull / Chi-Squared) ===")
    w1 = WeibullRV(k_shape=2.0, lam_scale=1.5)
    cascade = (x1 * w1) / chi2

    t0 = time.perf_counter()
    m1_casc = cascade.moment(1)
    m05_casc = cascade.moment(0.5)
    t_casc_an = (time.perf_counter() - t0) * 1000

    print(f"Moment m_1 of complex cascade: {m1_casc:.6f}")
    print(f"Fractional moment m_0.5:       {m05_casc:.6f}")
    print(f"Analytical runtime:            {t_casc_an:.4f} ms")
