import numpy as np
from scipy.optimize import root
from scipy.special import gamma, gammaincinv, gammaln

np.random.seed(123)


def generate_complex_rv(size):
    return (
        np.random.rayleigh(scale=1.5, size=size)
        * np.random.weibull(a=1.2, size=size)
        * 2.0
    )


q_level = 0.999
q_true = np.quantile(generate_complex_rv(5_000_000), q_level)


def estimate_q_mellin(samples, mode="frac"):
    if mode == "frac":  # (m_0.5, m_1, m_2)
        m_a, m_b, m_c = (
            np.mean(samples**0.5),
            np.mean(samples),
            np.mean(samples**2),
        )
        k1, k2 = 0.5, 1.0
    else:  # (m_1, m_2, m_4)
        m_a, m_b, m_c = (
            np.mean(samples),
            np.mean(samples**2),
            np.mean(samples**4),
        )
        k1, k2 = 1.0, 2.0

    r1_emp = np.log(m_b / (m_a**2))
    r2_emp = np.log(m_c / (m_b**2))

    def eq(vars):
        alpha, c = np.exp(vars)
        r1 = (
            gammaln(alpha + 2 * k1 / c)
            + gammaln(alpha)
            - 2 * gammaln(alpha + k1 / c)
        )
        r2 = (
            gammaln(alpha + 2 * k2 / c)
            + gammaln(alpha)
            - 2 * gammaln(alpha + k2 / c)
        )
        return [r1 - r1_emp, r2 - r2_emp]

    sol = root(eq, x0=[0.0, 0.0], method="hybr")
    alpha, c = np.exp(sol.x)
    m1 = m_b if mode == "frac" else m_a
    b = (gamma(alpha + 1.0 / c) / (m1 * gamma(alpha))) ** c
    return (gammaincinv(alpha, q_level) / b) ** (1.0 / c)


for N_test in [2_000, 50_000]:
    err_emp, err_frac, err_int = [], [], []
    for _ in range(100):
        s = generate_complex_rv(N_test)
        err_emp.append(abs(np.quantile(s, q_level) - q_true) / q_true * 100)
        err_frac.append(
            abs(estimate_q_mellin(s, "frac") - q_true) / q_true * 100
        )
        err_int.append(abs(estimate_q_mellin(s, "int") - q_true) / q_true * 100)

    print(f"=== Размер выборки N = {N_test} (средняя ошибка за 100 запусков) ===")
    print(f"Прямой перцентиль:         {np.mean(err_emp):.2f}%")
    print(f"Меллин (m_0.5, m_1, m_2):  {np.mean(err_frac):.2f}%")
    print(f"Меллин (m_1, m_2, m_4):    {np.mean(err_int):.2f}%\n")
