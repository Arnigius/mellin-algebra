import time
import numpy as np
from scipy.special import gamma, gammaln, gammaincc, gammainccinv
from scipy.optimize import root

class MellinRV:
    """
    Algebraic representation of a continuous positive random variable via its
    Multiplicative Characteristic Function (Mellin Transform of PDF):
        A(p) = E[X^(p-1)] = prod_i (base_i)^(power_i * (p-1)) * prod_j Gamma(alpha_j * (p-1) + beta_j) / ...
    """
    def __init__(self, scale_terms=None, num_gammas=None, den_gammas=None, abc=None):
        self.scale_terms = list(scale_terms) if scale_terms else []
        self.num_gammas = list(num_gammas) if num_gammas else []
        self.den_gammas = list(den_gammas) if den_gammas else []
        # Если объект соответствует базовому 3-параметрическому распределению (a, b, c)
        self.abc = abc

    def moment(self, k):
        """
        Exact analytical moment m_k = E[X^k] = A(k + 1) of any integer or fractional order k
        evaluated in O(1) without numerical integration.
        """
        log_res = 0.0
        for base, power_k in self.scale_terms:
            log_res += (power_k * k) * np.log(base)
        for coeff_k, shift in self.num_gammas:
            log_res += gammaln(coeff_k * k + shift)
        for coeff_k, shift in self.den_gammas:
            log_res -= gammaln(coeff_k * k + shift)
        return float(np.exp(log_res))

    def __mul__(self, other):
        if isinstance(other, MellinRV):
            return MellinRV(
                scale_terms=self.scale_terms + other.scale_terms,
                num_gammas=self.num_gammas + other.num_gammas,
                den_gammas=self.den_gammas + other.den_gammas,
                abc=None,
            )
        if isinstance(other, (int, float)) and other > 0:
            return MellinRV(
                scale_terms=self.scale_terms + [(float(other), 1.0)],
                num_gammas=self.num_gammas,
                den_gammas=self.den_gammas,
                abc=None,
            )
        raise TypeError("Unsupported operand type for MellinRV multiplication")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
      if isinstance(other, MellinRV):
        inv_scales = [(b, -p) for b, p in other.scale_terms]
        inv_num = [(-c, s) for c, s in other.num_gammas]
        inv_den = [(-c, s) for c, s in other.den_gammas]
        return MellinRV(
            scale_terms=self.scale_terms + inv_scales,
            num_gammas=self.num_gammas + inv_num,
            den_gammas=self.den_gammas + inv_den,
            abc=None,
        )
      if isinstance(other, (int, float)) and other > 0:
        return self.__mul__(1.0 / float(other))
      raise TypeError("Unsupported operand type for MellinRV division")


    def __pow__(self, power):
        p = float(power)
        return MellinRV(
            scale_terms=[(b, pk * p) for b, pk in self.scale_terms],
            num_gammas=[(ck * p, s) for ck, s in self.num_gammas],
            den_gammas=[(ck * p, s) for ck, s in self.den_gammas],
            abc=None,
        )

    def project_to_gengamma(self, fractional=True):
        """
        Projects any composite cascade MellinRV onto an equivalent 3-parameter
        Generalized Gamma basis (a, b, c) via exact analytical moments.
        """
        if self.abc is not None:
            return GeneralizedGammaRV(*self.abc)

        if fractional:
            m05, m1, m2 = self.moment(0.5), self.moment(1.0), self.moment(2.0)
            a, b, c = fit_gengamma_from_moments(m05, m1, m2, fractional=True)
        else:
            m1, m2, m4 = self.moment(1.0), self.moment(2.0), self.moment(4.0)
            a, b, c = fit_gengamma_from_moments(m1, m2, m4, fractional=False)
        return GeneralizedGammaRV(a, b, c)

    @classmethod
    def from_data(cls, data, fractional=True, zero_tol=1e-8):
        """
        Compresses an empirical tensor of any size into a 3-parameter Multiplicative
        Characteristic Function A(p) in O(N) single pass, enabling O(1) moment
        extrapolation, tail risk estimation, and quantile calculation.
        """
        abs_vals = np.abs(np.asarray(data, dtype=np.float64)).ravel()
        active = abs_vals[abs_vals > zero_tol]
        if len(active) < 10:
            raise ValueError("Not enough non-zero elements to fit MellinRV.")

        if fractional:
            m05 = float(np.mean(np.sqrt(active)))
            m1 = float(np.mean(active))
            m2 = float(np.mean(active ** 2))
            a, b, c = fit_gengamma_from_moments(m05, m1, m2, fractional=True)
        else:
            m1 = float(np.mean(active))
            m2 = float(np.mean(active ** 2))
            m4 = float(np.mean(active ** 4))
            a, b, c = fit_gengamma_from_moments(m1, m2, m4, fractional=False)

        return GeneralizedGammaRV(a, b, c)

    def tail_prob(self, threshold):
        """
        Exact analytical tail risk P(|X| > threshold) = Q(a/c, b * threshold^c)
        evaluated in O(1) via regularized upper incomplete gamma function.
        """
        if self.abc is None:
            return self.project_to_gengamma(fractional=True).tail_prob(threshold)
        a, b, c = self.abc
        if threshold <= 0:
            return 1.0
        return float(gammaincc(a / c, b * (float(threshold) ** c)))

    def quantile(self, q):
        """
        Exact analytical quantile x_q such that P(|X| <= x_q) = q
        evaluated in O(1) without O(N log N) array sorting.
        """
        if self.abc is None:
            return self.project_to_gengamma(fractional=True).quantile(q)
        if not (0.0 < q < 1.0):
            raise ValueError("Quantile q must be strictly between 0 and 1.")
        a, b, c = self.abc
        x_inv = gammainccinv(a / c, 1.0 - float(q))
        return float((x_inv / b) ** (1.0 / c))


def fit_gengamma_from_moments(m_low, m_mid, m_high, fractional=True):
    """
    Recovers (a, b, c) from either fractional moments (m_0.5, m_1, m_2)
    or integer moments (m_1, m_2, m_4) in log-gamma space.
    """
    log_r1_target = np.log(m_mid) - 2.0 * np.log(m_low)
    log_r2_target = np.log(m_high) - 2.0 * np.log(m_mid)

    k1, k2, k3 = (0.5, 1.0, 2.0) if fractional else (1.0, 2.0, 4.0)

    def equations(vars_log):
        p = np.exp(np.clip(vars_log[0], -12.0, 12.0))
        c = np.exp(np.clip(vars_log[1], -6.0, 6.0))

        lg0 = gammaln(p)
        lg1 = gammaln(p + k1 / c)
        lg2 = gammaln(p + k2 / c)
        lg3 = gammaln(p + k3 / c)

        log_r1 = lg2 + lg0 - 2.0 * lg1
        log_r2 = lg3 + lg0 - 2.0 * lg2
        return [log_r1 - log_r1_target, log_r2 - log_r2_target]

    sol = root(equations, x0=[0.0, 0.0], method="hybr")
    p = np.exp(np.clip(sol.x[0], -12.0, 12.0))
    c = np.exp(np.clip(sol.x[1], -6.0, 6.0))
    a = p * c

    m1 = m_mid if fractional else m_low
    log_b = c * (gammaln(p + 1.0 / c) - gammaln(p) - np.log(m1))
    b = np.exp(log_b)
    return float(a), float(b), float(c)


# --- 3-Parameter Generalized Gamma Basis and Classical Special Cases ---

def GeneralizedGammaRV(a, b, c):
    """
    W(x) = c * b^(a/c) / Gamma(a/c) * x^(a-1) * exp(-b * x^c)
    Mellin characteristic function: A(p) = b^(-(p-1)/c) * Gamma((a + p - 1)/c) / Gamma(a/c)
    """
    return MellinRV(
        scale_terms=[(float(b), -1.0 / float(c))],
        num_gammas=[(1.0 / float(c), float(a) / float(c))],
        den_gammas=[(0.0, float(a) / float(c))],
        abc=(float(a), float(b), float(c)),
    )

def NakagamiRV(m, omega=None, sigma=None):
  if omega is None and sigma is not None:
    omega = 2.0 * (float(sigma) ** 2)
  elif omega is None:
    omega = 1.0
  return GeneralizedGammaRV(a=2.0 * m, b=m / float(omega), c=2.0)

def WeibullRV(k, lam):
    return GeneralizedGammaRV(a=k, b=1.0 / (lam ** k), c=k)

def RayleighRV(sigma):
    return GeneralizedGammaRV(a=2.0, b=1.0 / (2.0 * (sigma ** 2)), c=2.0)

def GammaRV(alpha, beta):
    return GeneralizedGammaRV(a=alpha, b=beta, c=1.0)

def ChiSquaredRV(n):
    return GammaRV(alpha=n / 2.0, beta=0.5)

def ExponentialRV(lam):
    return GammaRV(alpha=1.0, beta=lam)


if __name__ == "__main__":
    np.random.seed(42)
    N = 1_000_000

    # TEST 1: Product of Two Nakagami Distributions
    print("=== TEST 1: Product of Two Nakagami Distributions ===")
    X1 = NakagamiRV(m=2.0, omega=1.5)
    X2 = NakagamiRV(m=3.5, omega=2.5)
    Y = X1 * X2

    t0 = time.perf_counter()
    m1_exact = Y.moment(1)
    m4_exact = Y.moment(4)
    t_exact = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    s1 = np.sqrt(np.random.gamma(2.0, 1.5 / 2.0, N))
    s2 = np.sqrt(np.random.gamma(3.5, 2.5 / 3.5, N))
    prod_s = s1 * s2
    m1_mc = np.mean(prod_s)
    m4_mc = np.mean(prod_s ** 4)
    t_mc = (time.perf_counter() - t0) * 1000

    print(f"Moment m_1: Analytical = {m1_exact:.6f} | Monte Carlo = {m1_mc:.6f}")
    print(f"Moment m_4: Analytical = {m4_exact:.6f} | Monte Carlo = {m4_mc:.6f}")
    print(f"Runtime: Analytical = {t_exact:.4f} ms | Monte Carlo = {t_mc:.1f} ms ({t_mc / t_exact:.0f}x speedup)\n")

    # TEST 2: Ratio of Two Chi-Squared Distributions
    print("=== TEST 2: Ratio of Two Chi-Squared Distributions (n1=4, n2=10) ===")
    C1 = ChiSquaredRV(4)
    C2 = ChiSquaredRV(10)
    Z = C1 / C2

    t0 = time.perf_counter()
    m2_z = Z.moment(2)
    t_z = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    z_mc = np.random.chisquare(4, N) / np.random.chisquare(10, N)
    m2_z_mc = np.mean(z_mc ** 2)
    t_z_mc = (time.perf_counter() - t0) * 1000

    print(f"Moment m_2: Analytical = {m2_z:.6f} | Monte Carlo = {m2_z_mc:.6f} (exact: 0.500000)")
    print(f"Runtime: Analytical = {t_z:.4f} ms | Monte Carlo = {t_z_mc:.1f} ms ({t_z_mc / t_z:.0f}x speedup)\n")

    # TEST 3: Complex Cascade (Nakagami * Weibull / Chi-Squared)
    print("=== TEST 3: Complex Cascade (Nakagami * Weibull / Chi-Squared) ===")
    W_rv = WeibullRV(k=1.8, lam=2.0)
    cascade = (X1 * W_rv) / C2
    t0 = time.perf_counter()
    m1_casc = cascade.moment(1)
    m05_casc = cascade.moment(0.5)
    t_casc = (time.perf_counter() - t0) * 1000

    print(f"Moment m_1 of complex cascade: {m1_casc:.6f}")
    print(f"Fractional moment m_0.5:       {m05_casc:.6f}")
    print(f"Analytical runtime:            {t_casc:.4f} ms\n")

    # TEST 4: Data-Driven MCF Fitting -> O(1) Moment Extrapolation & Quantiles
    print("=== TEST 4: Empirical Tensor -> MCF Fitting -> O(1) Extrapolation & Quantiles ===")
    w_tensor = (np.random.gamma(3.5 / 0.35, 1.0 / 42.0, 500_000)) ** (1.0 / 0.35)
    x_tensor = (np.random.gamma(1.4 / 0.98, 1.0 / 4.4, 500_000)) ** (1.0 / 0.98)

    # 1. Fit 3-parameter MCF from lower-order moments
    rv_w = MellinRV.from_data(w_tensor, fractional=True)
    rv_x = MellinRV.from_data(x_tensor, fractional=False)

    # 2. Instant O(1) higher-order moment & product cascade prediction without touching arrays
    t0 = time.perf_counter()
    m6_w_mcf = rv_w.moment(6)
    m4_wx_mcf = (rv_w * rv_x).moment(4)
    q9999_w_mcf = rv_w.quantile(0.9999)
    t_mcf_ops = (time.perf_counter() - t0) * 1000

    # Compare against brute-force array sorting & element-wise product
    t0 = time.perf_counter()
    m6_w_emp = float(np.mean(w_tensor ** 6))
    m4_wx_emp = float(np.mean((w_tensor * x_tensor) ** 4))
    q9999_w_emp = float(np.quantile(w_tensor, 0.9999))
    t_emp_ops = (time.perf_counter() - t0) * 1000

    print(f"Recovered MCF params for W: a={rv_w.abc[0]:.3f}, b={rv_w.abc[1]:.3f}, c={rv_w.abc[2]:.3f}")
    print(f"Extrapolated m_6(W):        MCF = {m6_w_mcf:.6e} | Empirical = {m6_w_emp:.6e}")
    print(f"Predicted m_4(W * X):       MCF = {m4_wx_mcf:.6e} | Empirical = {m4_wx_emp:.6e}")
    print(f"99.99% Quantile of W:       MCF = {q9999_w_mcf:.6f}     | Empirical = {q9999_w_emp:.6f}")
    print(f"O(1) Query Runtime:         MCF = {t_mcf_ops:.4f} ms     | Array Ops = {t_emp_ops:.2f} ms ({t_emp_ops / t_mcf_ops:.0f}x speedup)")
