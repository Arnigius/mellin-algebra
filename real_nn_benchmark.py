import time
import numpy as np
import torch
import torchvision.models as models
from moments import GeneralizedGammaRV
from ai_quantization_demo import fit_equivalent_gengamma, analytical_optimal_threshold, quantize_tensor_int4

def fit_tensor_to_mellin_rv(tensor_np):
    """
    Автоматически подбирает параметры (a, b, c) вашего базиса
    под реальный тензор амплитуд из нейросети по его моментам m1, m2, m4.
    """
    abs_vals = np.abs(tensor_np).ravel()
    # Отсекаем точные нули (после ReLU), чтобы работать с активной частью распределения
    active_vals = abs_vals[abs_vals > 1e-8]
    m1 = np.mean(active_vals)
    m2 = np.mean(active_vals ** 2)
    m4 = np.mean(active_vals ** 4)
    a, b, c = fit_equivalent_gengamma(m1, m2, m4)
    return GeneralizedGammaRV(a, b, c), (a, b, c), active_vals

if __name__ == "__main__":
    print("=== ЭКСПЕРИМЕНТ НА РЕАЛЬНОЙ НЕЙРОСЕТИ (PyTorch ResNet-18) ===\n")

    # 1. Загружаем реальную предобученную нейросеть ResNet-18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()

    # Извлекаем реальную матрицу весов одного из глубоких сверточных слоев (layer3)
    real_weights = model.layer3[0].conv1.weight.detach().numpy()

    # Прогоняем тестовый сигнал через сеть, чтобы получить реальные активации перед этим слоем
    activations = {}
    def hook_fn(module, inp, out):
        activations["layer3_in"] = inp[0].detach().numpy()

    model.layer3[0].conv1.register_forward_hook(hook_fn)
    with torch.no_grad():
        dummy_image = torch.randn(8, 3, 224, 224)
        _ = model(dummy_image)

    real_acts = activations["layer3_in"]

    # 2. Аппроксимируем реальные веса и активации вашей моделью (a, b, c)
    w_rv, w_abc, w_active = fit_tensor_to_mellin_rv(real_weights)
    x_rv, x_abc, x_active = fit_tensor_to_mellin_rv(real_acts)

    print(f"Подобранные параметры для реальных Весов (W):      a={w_abc[0]:.3f}, b={w_abc[1]:.3f}, c={w_abc[2]:.3f}")
    print(f"Подобранные параметры для реальных Активаций (X):  a={x_abc[0]:.3f}, b={x_abc[1]:.3f}, c={x_abc[2]:.3f}\n")

    # 3. Алгебраическое перемножение W * X в пространстве Меллина
    t0 = time.perf_counter()
    prod_rv = w_rv * x_rv
    alpha_mellin, m2_an, m4_an = analytical_optimal_threshold(prod_rv, bits=4)
    t_mellin = (time.perf_counter() - t0) * 1000

    # 4. Формируем реальный массив попарных произведений (W * X) из нейросети
    np.random.seed(42)
    sample_size = 200_000
    real_wx = np.random.choice(w_active, sample_size) * np.random.choice(x_active, sample_size)

    # Проверяем, насколько точно ваши аналитические моменты совпали с реальными данными сети
    print(f"Сравнение моментов реального произведения W * X:")
    print(f"  m_2: Аналитика (Mellin) = {m2_an:.6f} | Реальная сеть = {np.mean(real_wx**2):.6f}")
    print(f"  m_4: Аналитика (Mellin) = {m4_an:.6f} | Реальная сеть = {np.mean(real_wx**4):.6f}\n")

    # 5. Сравниваем качество сжатия INT4 на реальных весах и активациях
    t0 = time.perf_counter()
    grid = np.linspace(0.5 * np.std(real_wx), 6.0 * np.std(real_wx), 120)
    mses = [quantize_tensor_int4(real_wx, thr) for thr in grid]
    alpha_grid = grid[np.argmin(mses)]
    mse_grid = np.min(mses)
    t_grid = (time.perf_counter() - t0) * 1000

    mse_mellin = quantize_tensor_int4(real_wx, alpha_mellin)

    print(f"{'Метод калибровки на реальной ResNet-18':<38} | {'Порог alpha':<12} | {'Ошибка MSE':<12} | {'Время (мс)':<10}")
    print("-" * 82)
    print(f"{'Перебор на тензорах (Grid Search)':<38} | {alpha_grid:<12.5f} | {mse_grid:<12.7f} | {t_grid:<10.2f}")
    print(f"{'Аналитика (Mellin Moment Algebra)':<38} | {alpha_mellin:<12.5f} | {mse_mellin:<12.7f} | {t_mellin:<10.4f}")
    print("-" * 82)
    print(f"Ускорение на слое реальной нейросети: в {t_grid / t_mellin:.0f} раз!")
