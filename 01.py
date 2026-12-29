import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.special import beta as beta_func
from scipy.special import gamma, gammaln

# 1. Задаём параметры двух распределений Накагами: Z = X_1 / X_2
# (важно: для существования m_2 нужно, чтобы m2 > 1.0)
m1_nak, sig1 = 2.5, 1.5
m2_nak, sig2 = 3.5, 1.0

# 2. Ваша точная аналитическая ПРВ из нижней левой ячейки таблицы
def nakagami_ratio_exact_pdf(x, m1, sig1, m2, sig2):
    # B(m1, m2) = Gamma(m1)*Gamma(m2) / Gamma(m1 + m2)
    B = beta_func(m1, m2)
    scale = (m1 * (sig2**2)) / (m2 * (sig1**2))
    num = 2.0 * (scale**m1) * (x ** (2 * m1 - 1))
    den = B * ((1.0 + scale * (x**2)) ** (m1 + m2))
    return num / den

# 3. Ваша точная формула моментов из нижней правой ячейки (без генерации выборок!)
def nakagami_ratio_exact_moment(k, m1, sig1, m2, sig2):
    scale = (m1 * (sig2**2)) / (m2 * (sig1**2))
    gamma_ratio = (gamma(m1 + k / 2.0) * gamma(m2 - k / 2.0)) / (
        gamma(m1) * gamma(m2)
    )
    return (scale ** (-k / 2.0)) * gamma_ratio

# Вычисляем три точных момента (0.5, 1, 2) чисто алгебраически
m_05 = nakagami_ratio_exact_moment(0.5, m1_nak, sig1, m2_nak, sig2)
m_10 = nakagami_ratio_exact_moment(1.0, m1_nak, sig1, m2_nak, sig2)
m_20 = nakagami_ratio_exact_moment(2.0, m1_nak, sig1, m2_nak, sig2)

# 4. Восстанавливаем (a, b, c) быстрым методом Меллина
r1_emp = np.log(m_10 / (m_05**2))
r2_emp = np.log(m_20 / (m_10**2))

def equations(vars):
    alpha, c = np.exp(vars)
    r1 = (
        gammaln(alpha + 1.0 / c)
        + gammaln(alpha)
        - 2.0 * gammaln(alpha + 0.5 / c)
    )
    r2 = (
        gammaln(alpha + 2.0 / c)
        + gammaln(alpha)
        - 2.0 * gammaln(alpha + 1.0 / c)
    )
    return [r1 - r1_emp, r2 - r2_emp]

sol = root(equations, x0=[0.0, 0.0], method="hybr")
alpha_est, c_est = np.exp(sol.x)
a_est = alpha_est * c_est
b_est = (gamma(alpha_est + 1.0 / c_est) / (m_10 * gamma(alpha_est))) ** c_est

def gen_gamma_pdf(x, a, b, c):
    coef = (c * (b ** (a / c))) / gamma(a / c)
    return coef * (x ** (a - 1)) * np.exp(-b * (x**c))

print(
    f"Восстановленные параметры: a = {a_est:.4f}, b = {b_est:.4f}, c = {c_est:.4f}"
)

# 5. Сравнение графиков (линейный и логарифмический масштабы)
x_grid = np.linspace(1e-3, 6.0, 600)
pdf_exact = nakagami_ratio_exact_pdf(x_grid, m1_nak, sig1, m2_nak, sig2)
pdf_approx = gen_gamma_pdf(x_grid, a_est, b_est, c_est)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Линейный масштаб (тело распределения)
ax1.plot(
    x_grid,
    pdf_exact,
    "k-",
    linewidth=2.5,
    label="Ваша точная аналитика (Накагами / Накагами)",
)
ax1.plot(
    x_grid,
    pdf_approx,
    "r--",
    linewidth=2.5,
    label=f"Аппроксимация Меллина (a={a_est:.2f}, b={b_est:.2f}, c={c_est:.2f})",
)
ax1.set_title("Сравнение ПРВ в линейном масштабе")
ax1.set_xlabel("x")
ax1.set_ylabel("Плотность вероятности W(x)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Логарифмический масштаб (хвост распределения)
ax2.plot(x_grid, pdf_exact, "k-", linewidth=2.5, label="Точная аналитика")
ax2.plot(
    x_grid,
    pdf_approx,
    "r--",
    linewidth=2.5,
    label="Аппроксимация (Обобщённая Гамма)",
)
ax2.set_yscale("log")
ax2.set_ylim(1e-5, 1.0)
ax2.set_title("Поведение в дальнем хвосте (лог. масштаб)")
ax2.set_xlabel("x")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
