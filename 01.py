import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.special import gamma, gammaincinv, gammaln

# 1. Имитация "неизвестного" сложного закона: произведение Рэлея и Вейбулла (Z = X * Y)
np.random.seed(123)


def generate_complex_rv(size):
    x_rayleigh = np.random.rayleigh(scale=1.5, size=size)
    y_weibull = np.random.weibull(a=1.2, size=size) * 2.0
    return x_rayleigh * y_weibull


# Эталонное распределение (5 млн точек для точного замера истинного 99.9% квантиля)
N_ref = 5_000_000
ref_samples = generate_complex_rv(N_ref)
q_level = 0.999
q_true = np.quantile(ref_samples, q_level)

# 2. Реальная рабочая выборка (всего N = 2 000 элементов)
N_small = 2_000
samples = generate_complex_rv(N_small)

# Прямая эмпирическая оценка квантиля по малой выборке
q_emp = np.quantile(samples, q_level)

# 3. Метод Меллина: сжатие в 3 момента (m_0.5, m_1, m_2) и восстановление (a, b, c)
m05 = np.mean(samples**0.5)
m1 = np.mean(samples)
m2 = np.mean(samples**2)

r1_emp = np.log(m1 / (m05**2))
r2_emp = np.log(m2 / (m1**2))


def equations(vars):
    log_alpha, log_c = vars
    alpha = np.exp(log_alpha)
    c = np.exp(log_c)
    r1_theo = (
        gammaln(alpha + 1.0 / c)
        + gammaln(alpha)
        - 2.0 * gammaln(alpha + 0.5 / c)
    )
    r2_theo = (
        gammaln(alpha + 2.0 / c)
        + gammaln(alpha)
        - 2.0 * gammaln(alpha + 1.0 / c)
    )
    return [r1_theo - r1_emp, r2_theo - r2_emp]


sol = root(equations, x0=[0.0, np.log(1.0)], method="hybr")
alpha_est, c_est = np.exp(sol.x)
a_est = alpha_est * c_est
b_est = (gamma(alpha_est + 1.0 / c_est) / (m1 * gamma(alpha_est))) ** c_est

# 4. Аналитический расчёт 99.9% квантиля в O(1) через обратную неполную гамма-функцию
# Решаем уравнение P(a/c, b * T^c) = 0.999  =>  T = (gammaincinv(a/c, 0.999) / b)^(1/c)
q_mellin = (gammaincinv(alpha_est, q_level) / b_est) ** (1.0 / c_est)

# Вывод результатов
err_emp = abs(q_emp - q_true) / q_true * 100
err_mellin = abs(q_mellin - q_true) / q_true * 100

print(
    f"Восстановленные параметры: a = {a_est:.3f}, b = {b_est:.3f}, c = {c_est:.3f}"
)
print("-" * 55)
print(f"Эталонный квантиль 99.9% (по 5 млн точек): {q_true:.4f}")
print(
    f"Эмпирический по выборке (N=2000):          {q_emp:.4f} (ошибка {err_emp:.2f}%)"
)
print(
    f"Аналитический по Меллину (O(1)):           {q_mellin:.4f} (ошибка {err_mellin:.2f}%)"
)

# 5. Визуализация: вся плотность и приближение дальнего хвоста
def gen_gamma_pdf(x, a, b, c):
    coef = (c * (b ** (a / c))) / gamma(a / c)
    return coef * (x ** (a - 1)) * np.exp(-b * (x**c))


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Левый график: общая форма распределения
x_grid = np.linspace(1e-3, 18, 500)
ax1.hist(
    ref_samples,
    bins=120,
    range=(0, 18),
    density=True,
    alpha=0.25,
    color="gray",
    label="Истинная ПРВ (5 млн точек)",
)
ax1.hist(
    samples,
    bins=40,
    range=(0, 18),
    density=True,
    histtype="step",
    color="blue",
    linewidth=1.5,
    label="Малая выборка (N=2000)",
)
ax1.plot(
    x_grid,
    gen_gamma_pdf(x_grid, a_est, b_est, c_est),
    "r-",
    linewidth=2.5,
    label=f"Модель Меллина (a={a_est:.2f}, b={b_est:.2f}, c={c_est:.2f})",
)
ax1.set_title("Восстановление неизвестной ПРВ ($Z = X_{Rayleigh} \\cdot Y_{Weibull}$)")
ax1.set_xlabel("Значение z")
ax1.set_ylabel("Плотность вероятности W(z)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Правый график: дальний хвост (область 99.9% квантиля)
x_tail = np.linspace(10, 26, 400)
ax2.hist(
    ref_samples,
    bins=80,
    range=(10, 26),
    density=True,
    alpha=0.25,
    color="gray",
    label="Истинный хвост (5 млн точек)",
)
ax2.plot(
    x_tail,
    gen_gamma_pdf(x_tail, a_est, b_est, c_est),
    "r-",
    linewidth=2.5,
    label="Экстраполяция хвоста по Меллину",
)
ax2.axvline(
    q_true, color="black", linestyle="-", linewidth=2, label=f"Истина 99.9%: {q_true:.2f}"
)
ax2.axvline(
    q_mellin,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Меллин 99.9%: {q_mellin:.2f}",
)
ax2.axvline(
    q_emp,
    color="blue",
    linestyle=":",
    linewidth=2,
    label=f"Выборка 99.9%: {q_emp:.2f}",
)
ax2.set_title("Точность предсказания редкого события (хвост > 99%)")
ax2.set_xlabel("Значение z")
ax2.set_yscale("log")  # Логарифмический масштаб для наглядности хвоста
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
