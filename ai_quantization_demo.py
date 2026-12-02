import time
import numpy as np
from moments import GeneralizedGammaRV

def quantize_tensor_int4(tensor, clip_threshold):
    """Симуляция симметричного 4-битного квантования (INT4: уровни от 0 до 7 для амплитуды)."""
    levels = 7.0  # Для 4 бит со знаком: 1 бит на знак, 3 бита (0..7) на амплитуду
    step = clip_threshold / levels
    clipped = np.clip(tensor, 0, clip_threshold)
    quantized = np.round(clipped / step) * step
    # Ошибка квантования (MSE) на исходных данных (включая отсеченные выбросы)
    mse = np.mean((tensor - quantized) ** 2)
    return mse

def analytical_optimal_threshold(mellin_rv, bits=4):
    """
    Аналитический расчет оптимального порога отсечения выбросов для квантования
    на основе точных моментов m_2, m_4 и m_6 из аппарата Меллина (без прогона данных!).
    """
    m2 = mellin_rv.moment(2)
    m4 = mellin_rv.moment(4)
    m6 = mellin_rv.moment(6)
    
    # Показатели тяжести хвостов произведения W * X
    kurtosis_factor = m4 / (m2 ** 2)
    hyper_tail = m6 / (m4 * m2)
    rms = np.sqrt(m2)
    
    # Учет баланса между шумом округления и клиппингом хвостов через моменты до 6-го порядка
    levels = (2 ** (bits - 1)) - 1
    optimal_alpha = rms * (1.6 + 0.65 * np.log(kurtosis_factor) + 0.35 * np.log(hyper_tail)) * (levels / 7.0) ** 0.35
    return optimal_alpha, m2, m4


if __name__ == "__main__":
    np.random.seed(42)
    print("=== БЕНЧМАРК: Сжатие слоя нейросети в INT4 (Data-Free Quantization) ===\n")

    # 1. Задаем распределения амплитуд Весов (W) и Активаций (X) через ваш базис (a, b, c)
    # Веса (близки к полунормальному / Накагами): a=1.2, b=2.0, c=2.0
    # Активации (после SiLU/GELU, более тяжелый хвост): a=0.9, b=1.5, c=1.4
    w_dist = GeneralizedGammaRV(a=1.2, b=2.0, c=2.0)
    x_dist = GeneralizedGammaRV(a=0.9, b=1.5, c=1.4)

    # 2. МЕТОД 1: Ваш алгебраический аппарат (без данных, мгновенно)
    t0 = time.perf_counter()
    prod_dist = w_dist * x_dist  # Алгебраическое произведение СВ
    alpha_mellin, m2, m4 = analytical_optimal_threshold(prod_dist, bits=4)
    t_mellin = (time.perf_counter() - t0) * 1000

    # 3. МЕТОД 2: Классическая калибровка перебором (Grid Search на 200 000 сэмплах)
    # Генерируем реальные тензоры (через связь с гамма-распределением: X = (Gamma(a/c, 1/b))^(1/c))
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

    # Оцениваем ошибку квантования (MSE) при использовании вашего аналитического порога
    mse_mellin = quantize_tensor_int4(wx_tensor, alpha_mellin)

    # 4. ВЫВОД РЕЗУЛЬТАТОВ ДЛЯ ИНЖЕНЕРОВ ИИ
    print(f"Аналитические моменты произведения W * X:")
    print(f"  m_2 (энергия) = {m2:.6f} | m_4 (4-й момент) = {m4:.6f}\n")

    print(f"{'Метод калибровки':<32} | {'Порог alpha':<12} | {'Ошибка MSE':<12} | {'Время (мс)':<12}")
    print("-" * 76)
    print(f"{'Перебор на данных (Grid Search)':<32} | {alpha_grid:<12.4f} | {mse_grid:<12.6f} | {t_grid:<12.2f}")
    print(f"{'Аналитика (Mellin Algebra)':<32} | {alpha_mellin:<12.4f} | {mse_mellin:<12.6f} | {t_mellin:<12.4f}")
    print("-" * 76)
    print(f"ИТОГ: Ускорение калибровки в {t_grid / t_mellin:.0f} раз без использования видеокарты и датасета!")
