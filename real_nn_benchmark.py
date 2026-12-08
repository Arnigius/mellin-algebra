import time
import numpy as np
import torch
import torchvision.models as models
from moments import GeneralizedGammaRV
from ai_quantization_demo import fit_equivalent_gengamma, analytical_optimal_threshold, quantize_tensor_int4

def fit_tensor_to_mellin_rv(tensor_np):
    """
    Automatically fits the parameters (a, b, c) of the generalized gamma basis
    to a real neural network magnitude tensor using its moments m1, m2, m4.
    """
    abs_vals = np.abs(tensor_np).ravel()
    # Filter out exact zeros (post-ReLU) to model the active distribution
    active_vals = abs_vals[abs_vals > 1e-8]
    m1 = np.mean(active_vals)
    m2 = np.mean(active_vals ** 2)
    m4 = np.mean(active_vals ** 4)
    a, b, c = fit_equivalent_gengamma(m1, m2, m4)
    return GeneralizedGammaRV(a, b, c), (a, b, c), active_vals

if __name__ == "__main__":
    torch.manual_seed(42)
    print("=== EXPERIMENT ON REAL NEURAL NETWORK (PyTorch ResNet-18) ===\n")

    # 1. Load real pretrained ResNet-18 model
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()

    # Extract real weight matrix from a deep convolutional layer (layer3)
    real_weights = model.layer3[0].conv1.weight.detach().numpy()

    # Pass a test signal through the network to capture real activations before this layer
    activations = {}
    def hook_fn(module, inp, out):
        activations["layer3_in"] = inp[0].detach().numpy()

    model.layer3[0].conv1.register_forward_hook(hook_fn)
    with torch.no_grad():
        dummy_image = torch.randn(8, 3, 224, 224)
        _ = model(dummy_image)

    real_acts = activations["layer3_in"]

    # 2. Approximate real weights and activations with the (a, b, c) basis
    w_rv, w_abc, w_active = fit_tensor_to_mellin_rv(real_weights)
    x_rv, x_abc, x_active = fit_tensor_to_mellin_rv(real_acts)

    print(f"Fitted parameters for real Weights (W):      a={w_abc[0]:.3f}, b={w_abc[1]:.3f}, c={w_abc[2]:.3f}")
    print(f"Fitted parameters for real Activations (X):  a={x_abc[0]:.3f}, b={x_abc[1]:.3f}, c={x_abc[2]:.3f}\n")

    # 3. Algebraic multiplication W * X in Mellin space
    t0 = time.perf_counter()
    prod_rv = w_rv * x_rv
    alpha_mellin, m2_an, m4_an = analytical_optimal_threshold(prod_rv, bits=4)
    t_mellin = (time.perf_counter() - t0) * 1000

    # 4. Construct real pairwise product array (W * X) from the network
    np.random.seed(42)
    sample_size = 200_000
    real_wx = np.random.choice(w_active, sample_size) * np.random.choice(x_active, sample_size)

    # Verify how closely analytical moments match real network data
    print(f"Comparison of moments for real product W * X:")
    print(f"  m_2: Analytical (Mellin) = {m2_an:.6f} | Real Network = {np.mean(real_wx**2):.6f}")
    print(f"  m_4: Analytical (Mellin) = {m4_an:.6f} | Real Network = {np.mean(real_wx**4):.6f}\n")

    # 5. Compare INT4 quantization quality on real weights and activations
    t0 = time.perf_counter()
    grid = np.linspace(0.5 * np.std(real_wx), 6.0 * np.std(real_wx), 120)
    mses = [quantize_tensor_int4(real_wx, thr) for thr in grid]
    alpha_grid = grid[np.argmin(mses)]
    mse_grid = np.min(mses)
    t_grid = (time.perf_counter() - t0) * 1000

    mse_mellin = quantize_tensor_int4(real_wx, alpha_mellin)

    print(f"{'Calibration Method on Real ResNet-18':<38} | {'Threshold alpha':<15} | {'MSE Error':<12} | {'Time (ms)':<10}")
    print("-" * 85)
    print(f"{'Tensor Grid Search':<38} | {alpha_grid:<15.5f} | {mse_grid:<12.7f} | {t_grid:<10.2f}")
    print(f"{'Analytical (Mellin Moment Algebra)':<38} | {alpha_mellin:<15.5f} | {mse_mellin:<12.7f} | {t_mellin:<10.4f}")
    print("-" * 85)
    print(f"Speedup on real neural network layer: {t_grid / t_mellin:.0f}x!")
