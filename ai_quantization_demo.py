import time
import numpy as np
from scipy.special import gamma, gammainc, gammaincc
from scipy.optimize import root, minimize_scalar
from moments import GeneralizedGammaRV

def quantize_tensor_int4(tensor, clip_threshold):
    """Симуляция симметричного 4-битного квантования (INT4: уровни 0..7 для амплитуды)."""
    levels = 7.0
    step = clip_threshold / levels
    clipped = np.clip(tensor, 0, clip_threshold)
    quantized = np.round(clipped / step) * step
    return np.mean((tensor - quantized) ** 2)

def fit_equivalent_gengamma(m1, m2, m4):
    """
    Точное восстановление параметров (a, b, c) обобщенного гамма-распределения
    по трем аналитическим моментам (m_1, m_2, m_4) из аппарата Меллина.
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
    Строгий аналитический поиск порога отсечения alpha, минимизирующего точную MSE
    через неполные гамма-функции (без эмпирических коэффициентов и прогона данных).
    """
    m1 = mellin_rv.moment(1)
    m2 = mellin_rv.moment(2)
    m4 = mellin_rv.moment(4)

    a, b, c = fit_equivalent_gengamma(m1, m2, m4)
    p = a / c
    levels = (2 ** (bits - 1)) - 1

    def exact_analytical_mse(alpha):
        x = b * (alpha ** c)
        # 1. Шум округления внутри диапазона [0, alpha]
        mse_granular = (alpha ** 2) / (12.0 * (levels ** 2)) * gammainc(p, x)
        # 2. Ошибка отсечения выбросов на (alpha, inf) через неполные моменты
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
    print("=== БЕНЧМАРК: Строгое аналитическое квантование слоя нейросети (INT4) ===\n")

    # 1. Распределения амплитуд Весов (W) и Активаций (X)
    w_dist = GeneralizedGammaRV(a=1.2, b=2.0, c=2.0)
    x_dist = GeneralizedGammaRV(a=0.9, b=1.5, c=1.4)

    # 2. СТРОГАЯ АНАЛИТИКА (Неполное преобразование Меллина / Гамма-функции)
    t0 = time.perf_counter()
    prod_dist = w_dist * x_dist
    alpha_mellin, m2, m4 = analytical_optimal_threshold(prod_dist, bits=4)
    t_mellin = (time.perf_counter() - t0) * 1000

    # 3. ПЕРЕБОР НА ДАННЫХ (Grid Search на 200 000 сэмплах)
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

    print(f"Точные моменты произведения W * X: m_2 = {m2:.6f} | m_4 = {m4:.6f}\n")
    print(f"{'Метод калибровки':<34} | {'Порог alpha':<12} | {'Ошибка MSE':<12} | {'Время (мс)':<12}")
    print("-" * 78)
    print(f"{'Перебор на данных (Grid Search)':<34} | {alpha_grid:<12.4f} | {mse_grid:<12.6f} | {t_grid:<12.2f}")
    print(f"{'Строгая аналитика (Mellin + Gamma)':<34} | {alpha_mellin:<12.4f} | {mse_mellin:<12.6f} | {t_mellin:<12.4f}")
    print("-" * 78)
    print(f"ИТОГ: Ускорение в {t_grid / t_mellin:.0f} раз без эмпирических коэффициентов и датасета!")
