import time
import numpy as np
from moments import GeneralizedGammaRV, NakagamiRV

def propagate_analytical(input_rv, num_layers=5):
    """
    Аналитическое распространение моментов через каскад из num_layers слоев
    вида Y_i = (Y_{i-1} * W_i) / N_i за один алгебраический проход.
    """
    current_rv = input_rv
    for _ in range(num_layers):
        # Веса слоя W_i (инициализация с единичной энергией E[W^2] = 1.0)
        w_layer = NakagamiRV(m=2.0, sigma=1.0 / np.sqrt(2.0))
        # Коэффициент нормализации N_i (аналог RMSNorm / BatchNorm со средним ~ 1.0)
        norm_layer = GeneralizedGammaRV(a=12.0, b=12.0, c=1.0)
        
        # Прямое алгебраическое умножение на веса и деление на нормализацию
        current_rv = (current_rv * w_layer) / norm_layer

    # Извлекаем моменты 1-го, 2-го и 4-го порядков на выходе всей сети
    m1 = current_rv.moment(1)
    m2 = current_rv.moment(2)
    m4 = current_rv.moment(4)
    
    variance = m2 - m1**2
    tail_kurtosis = m4 / (m2**2)  # Показатель тяжести хвостов (риск редких сбоев)
    return m1, variance, tail_kurtosis

def propagate_monte_carlo(num_passes, num_layers=5):
    """
    Классический метод оценки неопределенности (многократный прогон через сеть).
    """
    # Входной зашумленный сигнал X_0 ~ Nakagami(m=3.0, sigma=1/sqrt(2))
    x = np.sqrt(np.random.gamma(3.0, 1.0 / 3.0, num_passes))
    
    for _ in range(num_layers):
        w = np.sqrt(np.random.gamma(2.0, 1.0 / 2.0, num_passes))
        n = np.random.gamma(12.0, 1.0 / 12.0, num_passes)
        x = (x * w) / n
        
    m1 = np.mean(x)
    variance = np.var(x)
    tail_kurtosis = np.mean(x**4) / (np.mean(x**2)**2)
    return m1, variance, tail_kurtosis

if __name__ == "__main__":
    np.random.seed(42)
    LAYERS = 5
    print(f"=== БЕНЧМАРК: Оценка неопределенности в {LAYERS}-слойной нейросети ===\n")

    # 1. АНАЛИТИЧЕСКИЙ 1-ПРОХОДНЫЙ МЕТОД (Mellin Algebra)
    x0_dist = NakagamiRV(m=3.0, sigma=1.0 / np.sqrt(2.0))
    
    t0 = time.perf_counter()
    m1_an, var_an, kurt_an = propagate_analytical(x0_dist, num_layers=LAYERS)
    t_an = (time.perf_counter() - t0) * 1000

    # 2. РЕАЛЬНЫЙ РЕЖИМ EDGE AI (100 прогонов MC Dropout — экономия батареи)
    t0 = time.perf_counter()
    m1_mc100, var_mc100, kurt_mc100 = propagate_monte_carlo(num_passes=100, num_layers=LAYERS)
    t_mc100 = (time.perf_counter() - t0) * 1000

    # 3. ТОЧНЫЙ МОНТЕ-КАРЛО (200 000 прогонов — дорогой эталон)
    t0 = time.perf_counter()
    m1_mc200k, var_mc200k, kurt_mc200k = propagate_monte_carlo(num_passes=200_000, num_layers=LAYERS)
    t_mc200k = (time.perf_counter() - t0) * 1000

    # 4. СРАВНИТЕЛЬНАЯ ТАБЛИЦА
    print(f"{'Метод оценки неопределенности':<32} | {'Среднее':<9} | {'Дисперсия':<10} | {'Эксцесс (m4/m2^2)':<18} | {'Время (мс)':<10}")
    print("-" * 92)
    print(f"{'Аналитика (1 проход, Mellin)':<32} | {m1_an:<9.4f} | {var_an:<10.4f} | {kurt_an:<18.4f} | {t_an:<10.4f}")
    print(f"{'MC Dropout (100 прогонов)':<32} | {m1_mc100:<9.4f} | {var_mc100:<10.4f} | {kurt_mc100:<18.4f} | {t_mc100:<10.2f}")
    print(f"{'Монте-Карло (200 000 прогонов)':<32} | {m1_mc200k:<9.4f} | {var_mc200k:<10.4f} | {kurt_mc200k:<18.4f} | {t_mc200k:<10.2f}")
    print("-" * 92)
    print("ВЫВОД ДЛЯ EDGE AI / БЕСПИЛОТНИКОВ:")
    print(f"1. При 100 прогонах MC Dropout сильно занижает риск редких выбросов (эксцесс {kurt_mc100:.2f} вместо точных {kurt_an:.2f}).")
    print(f"2. Аналитика дает точный результат за 1 проход — в {t_mc200k / t_an:.0f} раз быстрее точного Монте-Карло!")
