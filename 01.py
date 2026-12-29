import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.special import gamma, gammaln

# 1. Генерация выборки из распределения Рэлея (N = 10 000)
np.random.seed(42)
sigma = 2.0
N = 10_000
samples = np.random.rayleigh(scale=sigma, size=N)

# 2. Вычисление трёх эмпирических моментов (m_0.5, m_1, m_2)
m05 = np.mean(samples**0.5)
m1 = np.mean(samples)
m2 = np.mean(samples**2)

# Логарифмы безразмерных отношений моментов (исключаем масштабный параметр b)
r1_emp = np.log(m1 / (m05**2))
r2_emp = np.log(m2 / (m1**2))


# 3. Система уравнений для alpha = a/c и c по моментам (0.5, 1, 2)
def equations(vars):
    log_alpha, log_c = vars
    alpha = np.exp(log_alpha)
    c = np.exp(log_c)

    # Для m_1 / m_0.5^2 (k = 0.5)
    r1_theo = (
        gammaln(alpha + 1.0 / c)
        + gammaln(alpha)
        - 2.0 * gammaln(alpha + 0.5 / c)
    )
    # Для m_2 / m_1^2 (k = 1.0)
    r2_theo = (
        gammaln(alpha + 2.0 / c)
        + gammaln(alpha)
        - 2.0 * gammaln(alpha + 1.0 / c)
    )

    return [r1_theo - r1_emp, r2_theo - r2_emp]


# Численное решение системы
sol = root(equations, x0=[0.0, np.log(1.5)], method="hybr")
alpha_est, c_est = np.exp(sol.x)

# 4. Восстановление исходных параметров (a, b, c)
a_est = alpha_est * c_est
b_est = (gamma(alpha_est + 1.0 / c_est) / (m1 * gamma(alpha_est))) ** c_est

# Теоретические параметры для распределения Рэлея
a_true = 2.0
b_true = 1.0 / (2.0 * sigma**2)
c_true = 2.0

print(f"Сходимость солвера: {sol.success}")
print(f"Теория:         a = {a_true:.4f}, b = {b_true:.4f}, c = {c_true:.4f}")
print(f"Восстановлено:  a = {a_est:.4f}, b = {b_est:.4f}, c = {c_est:.4f}")


# 5. Аналитические формулы ПРВ
def gen_gamma_pdf(x, a, b, c):
    coef = (c * (b ** (a / c))) / gamma(a / c)
    return coef * (x ** (a - 1)) * np.exp(-b * (x**c))


def rayleigh_pdf(x, sigma):
    return (x / (sigma**2)) * np.exp(-(x**2) / (2 * sigma**2))


# 6. Построение графиков
x_grid = np.linspace(1e-4, np.max(samples) * 1.05, 500)
pdf_true = rayleigh_pdf(x_grid, sigma)
pdf_est = gen_gamma_pdf(x_grid, a_est, b_est, c_est)

plt.figure(figsize=(10, 6))
plt.hist(
    samples,
    bins=60,
    density=True,
    alpha=0.25,
    color="gray",
    label="Гистограмма выборки (N=10 000)",
)
plt.plot(
    x_grid,
    pdf_true,
    "k-",
    linewidth=2.5,
    label=f"Оригинал: Рэлей ($\\sigma={sigma}$)",
)
plt.plot(
    x_grid,
    pdf_est,
    "g--",
    linewidth=2.5,
    label=f"Восстановленная ПРВ по ($m_{{0.5}}, m_1, m_2$): a={a_est:.3f}, b={b_est:.4f}, c={c_est:.3f}",
)

plt.title(
    "Сравнение оригинальной ПРВ Рэлея и восстановленной по дробным моментам ($m_{0.5}, m_1, m_2$)",
    fontsize=12,
)
plt.xlabel("x", fontsize=11)
plt.ylabel("Плотность вероятности W(x)", fontsize=11)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
