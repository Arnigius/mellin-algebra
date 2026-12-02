import math
import time
import numpy as np
from scipy.special import gamma

class MellinRV:
    """
    Прямая реализация вашей матричной нотации Gamma[числитель / знаменатель].
    Каждый элемент — это пара (coeff_k, shift), означающая Gamma(coeff_k * k + shift).
    """
    def __init__(self, scale_terms, num_gammas, den_gammas):
        self.scale_terms = scale_terms  # [(base, power_k), ...] -> base ** (power_k * k)
        self.num_gammas = num_gammas    # [(coeff_k, shift), ...] в числителе
        self.den_gammas = den_gammas    # [(coeff_k, shift), ...] в знаменателе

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
        # При делении X / Y просто меняем знак при k (k -> -k), не переворачивая гамма-функции!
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



# --- ПРОВЕРКА ТОЧНОСТИ И СКОРОСТИ (АНАЛИТИКА vs МОНТЕ-КАРЛО) ---

if __name__ == "__main__":
    N_MC = 1_000_000  # 1 миллион случайных реализаций для проверки
    np.random.seed(42)

    print("=== ТЕСТ 1: Произведение двух распределений Накагами ===")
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

    print(f"Момент m_1: Аналитика = {m1_analyt:.6f} | Монте-Карло = {m1_mc:.6f}")
    print(f"Момент m_4: Аналитика = {m4_analyt:.6f} | Монте-Карло = {m4_mc:.6f}")
    print(f"Время расчета: Аналитика = {t_analyt:.4f} мс | Монте-Карло = {t_mc:.1f} мс (ускорение в {t_mc/t_analyt:.0f} раз)\n")

    print("=== ТЕСТ 2: Частное двух Хи-квадрат (n1=4, n2=10) ===")
    chi1 = ChiSquareRV(n=4)
    chi2 = ChiSquareRV(n=10)
    z_ratio = chi1 / chi2

    c1_mc = np.random.chisquare(4, N_MC)
    c2_mc = np.random.chisquare(10, N_MC)
    print(f"Момент m_2: Аналитика = {z_ratio.moment(2):.6f} | Монте-Карло = {np.mean((c1_mc / c2_mc)**2):.6f} (точное: 0.500000)\n")

    print("=== ТЕСТ 3: Сложный каскад (Накагами * Вейбулл / Хи-квадрат) ===")
    w1 = WeibullRV(k_shape=2.0, lam_scale=1.5)
    cascade = (x1 * w1) / chi2
    print(f"Момент m_1 сложного каскада: {cascade.moment(1):.6f}")
    print(f"Дробный момент m_0.5:        {cascade.moment(0.5):.6f}")
