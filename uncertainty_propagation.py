import time
import numpy as np
from moments import GeneralizedGammaRV, NakagamiRV


def propagate_analytical(input_rv, num_layers=5):
    """
    Exact analytical moment propagation through a multiplicative stochastic cascade
    Y_i = (Y_{i-1} * W_i) / N_i in a single algebraic pass using Mellin transforms.
    """
    current_rv = input_rv
    for _ in range(num_layers):
        # Stochastic layer weights W_i (unit second moment E[W^2] = 1.0)
        w_layer = NakagamiRV(m=2.0, sigma=1.0 / np.sqrt(2.0))
        # Stochastic normalization factor N_i (e.g., noisy RMSNorm / gain fluctuation)
        norm_layer = GeneralizedGammaRV(a=12.0, b=12.0, c=1.0)
        
        # Closed-form algebraic multiplication and division in Mellin space
        current_rv = (current_rv * w_layer) / norm_layer

    # Extract exact 1st, 2nd, and 4th order moments at the output
    m1 = current_rv.moment(1)
    m2 = current_rv.moment(2)
    m4 = current_rv.moment(4)
    
    variance = m2 - m1**2
    tail_kurtosis = m4 / (m2**2)  # Fourth-to-second moment ratio (tail heaviness)
    return m1, variance, tail_kurtosis


def propagate_monte_carlo(num_passes, num_layers=5):
    """
    Standard Monte Carlo forward sampling baseline.
    """
    # Noisy input signal X_0 ~ Nakagami(m=3.0, sigma=1/sqrt(2))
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
    print(f"=== BENCHMARK: Uncertainty Propagation in a {LAYERS}-Stage Multiplicative Cascade ===\n")

    # 1. ANALYTICAL 1-PASS METHOD (Mellin Algebra - Exact Ground Truth)
    x0_dist = NakagamiRV(m=3.0, sigma=1.0 / np.sqrt(2.0))
    
    t0 = time.perf_counter()
    m1_an, var_an, kurt_an = propagate_analytical(x0_dist, num_layers=LAYERS)
    t_an = (time.perf_counter() - t0) * 1000

    # 2. LOW-BUDGET EDGE AI SAMPLING (100 MC passes)
    t0 = time.perf_counter()
    m1_mc100, var_mc100, kurt_mc100 = propagate_monte_carlo(num_passes=100, num_layers=LAYERS)
    t_mc100 = (time.perf_counter() - t0) * 1000

    # 3. STANDARD MONTE CARLO (200,000 passes)
    t0 = time.perf_counter()
    m1_mc200k, var_mc200k, kurt_mc200k = propagate_monte_carlo(num_passes=200_000, num_layers=LAYERS)
    t_mc200k = (time.perf_counter() - t0) * 1000

    # 4. HEAVY-TAIL CONVERGENCE CHECK (5,000,000 passes)
    t0 = time.perf_counter()
    m1_mc5m, var_mc5m, kurt_mc5m = propagate_monte_carlo(num_passes=5_000_000, num_layers=LAYERS)
    t_mc5m = (time.perf_counter() - t0) * 1000

    # 5. COMPARISON TABLE
    header = f"{'Uncertainty Estimation Method':<34} | {'Mean':<9} | {'Variance':<10} | {'Kurtosis (m4/m2^2)':<18} | {'Runtime (ms)':<10}"
    print(header)
    print("-" * len(header))
    print(f"{'Analytical (1-Pass, Mellin Exact)':<34} | {m1_an:<9.4f} | {var_an:<10.4f} | {kurt_an:<18.4f} | {t_an:<10.4f}")
    print(f"{'Monte Carlo (100 passes)':<34} | {m1_mc100:<9.4f} | {var_mc100:<10.4f} | {kurt_mc100:<18.4f} | {t_mc100:<10.2f}")
    print(f"{'Monte Carlo (200,000 passes)':<34} | {m1_mc200k:<9.4f} | {var_mc200k:<10.4f} | {kurt_mc200k:<18.4f} | {t_mc200k:<10.2f}")
    print(f"{'Monte Carlo (5,000,000 passes)':<34} | {m1_mc5m:<9.4f} | {var_mc5m:<10.4f} | {kurt_mc5m:<18.4f} | {t_mc5m:<10.2f}")
    print("-" * len(header))
    print("TAKEAWAY FOR EDGE AI / RELIABILITY ENGINEERING:")
    print(f"1. Because repeated division induces heavy tails (Inverse-Gamma), even 200k MC passes severely underestimate tail risk (kurtosis {kurt_mc200k:.2f} vs exact {kurt_an:.2f}).")
    print(f"2. Analytical Mellin algebra yields the exact closed-form moments in 1 pass — {t_mc5m / t_an:.0f}x faster than 5M Monte Carlo samples with zero sampling variance!")
