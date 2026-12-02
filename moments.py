import math
from scipy.special import gamma, hyp0f1

class MellinRV:
    """
    Представление случайной величины в мультипликативном базисе (преобразование Меллина).
    Позволяет перемножать (*) и делить (/) независимые СВ и мгновенно получать моменты m_k.
    """
    def __init__(self, scale_base, scale_power, num_gamma_shifts, den_gamma_shifts, const_factor=1.0):
        # Структура соответствует вашей матричной нотации Gamma[...]
        self.scale_base = scale_base          # Основание степени при k
        self.scale_power = scale_power        # Множитель при k в показателе степени
        self.num_gamma_shifts = num_gamma_shifts  # Список кортежей (coeff_k, shift) в числителе Gamma
        self.den_gamma_shifts = den_gamma_shifts  # Список кортежей (coeff_k, shift) в знаменателе Gamma
        self.const_factor = const_factor      # Нормировочный коэффициент

    def moment(self, k):
        """Мгновенное вычисление момента порядка k (включая дробные) без интегрирования."""
        res = self.const_factor * (self.scale_base ** (self.scale_power * k))
        for coeff_k, shift in self.num_gamma_shifts:
            res *= gamma(coeff_k * k + shift)
        for coeff_k, shift in self.den_gamma_shifts:
            res /= gamma(coeff_k * k + shift)
        return res

    def __mul__(self, other):
        """Алгебраическое умножение двух независимых случайных величин."""
        return MellinRV(
            scale_base=self.scale_base * (other.scale_base ** (other.scale_power / self.scale_power)),
            scale_power=self.scale_power,
            num_gamma_shifts=self.num_gamma_shifts + other.num_gamma_shifts,
            den_gamma_shifts=self.den_gamma_shifts + other.den_gamma_shifts,
            const_factor=self.const_factor * other.const_factor
        )

    def __truediv__(self, other):
        """Алгебраическое деление (частное) двух независимых случайных величин."""
        # При делении X / Y момент порядка k равен E[X^k] * E[Y^(-k)]
        inv_num = [(-coeff_k, shift) for coeff_k, shift in other.num_gamma_shifts]
        inv_den = [(-coeff_k, shift) for coeff_k, shift in other.den_gamma_shifts]
        return MellinRV(
            scale_base=self.scale_base * (other.scale_base ** (-other.scale_power / self.scale_power)),
            scale_power=self.scale_power,
            num_gamma_shifts=self.num_gamma_shifts + inv_num,
            den_gamma_shifts=self.den_gamma_shifts + inv_den,
            const_factor=self.const_factor / other.const_factor
        )

# --- БАЗОВЫЕ ЗАКОНЫ РАСПРЕДЕЛЕНИЯ ИЗ ВАШЕЙ ТАБЛИЦЫ ---

def ChiSquareRV(n):
    """Хи-квадрат распределение с n степенями свободы."""
    return MellinRV(
        scale_base=2.0,
        scale_power=1.0,
        num_gamma_shifts=[(1.0, n / 2.0)],
        den_gamma_shifts=[],
        const_factor=1.0 / gamma(n / 2.0)
    )

def NakagamiRV(m, sigma):
    """Распределение Накагами(m, sigma)."""
    return MellinRV(
        scale_base=(math.sqrt(2) * sigma) / math.sqrt(m),
        scale_power=1.0,
        num_gamma_shifts=[(0.5, m)],
        den_gamma_shifts=[],
        const_factor=1.0 / gamma(m)
    )

# --- ПРИМЕР ИСПОЛЬЗОВАНИЯ (КАК В ВАШЕЙ ТАБЛИЦЕ) ---
if __name__ == "__main__":
    # 1. Произведение двух распределений Накагами
    x1 = NakagamiRV(m=1.5, sigma=1.0)
    x2 = NakagamiRV(m=2.5, sigma=1.2)
    z_prod = x1 * x2

    print("Момент 1-го порядка (среднее) для Накагами x Накагами:", z_prod.moment(k=1))
    print("Момент 4-го порядка (для эксцесса):", z_prod.moment(k=4))

    # 2. Частное двух хи-квадрат распределений (F-распределение с точностью до константы)
    chi1 = ChiSquareRV(n=4)
    chi2 = ChiSquareRV(n=10)
    z_ratio = chi1 / chi2
    print("Момент 2-го порядка для частного Хи-квадрат:", z_ratio.moment(k=2))
