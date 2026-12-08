[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arnigius/mellin-algebra/blob/main/demo_benchmark.ipynb)

# Mellin Moment Algebra for AI & Signal Processing

[English](README.md) | [Русский](README_RU.md)

An algebraic framework based on the Mellin transform for exact analytical computation of arbitrary-order moments ($m_k$) and probability density functions ( $W(x)$ ) for products and ratios of independent random variables.

## Why It Matters for AI Optimization & Signal Processing
* **No Logarithmic Transformations:** Preserves the native multiplicative structure of data and operates directly on likelihood ratios.
* **Accurate Heavy-Tail Modeling:** The three-parameter Generalized Gamma basis $(a, b, c)$ captures sub-exponential distributions of real neural network weights ($c \approx 0.35$), which cannot be modeled by standard Gaussian ($c=2$) or Laplacian ($c=1$) approximations.
* **Energy Efficiency & Speed:** Replaces computationally expensive Monte Carlo simulations and GPU grid searches with closed-form analytical expressions via incomplete gamma functions.
* **Reliability in Deep Cascades:** Single-pass estimation of higher-order kurtosis ($m_4/m_2^2$) in extreme distribution tails, where numerical sampling systematically underestimates rare failure risks.

---

## Mathematical Foundation

The framework is built upon the three-parameter Generalized Gamma distribution, which unifies most classical distributions (Nakagami, Weibull, Rayleigh, Gamma, $\chi^2$, Exponential) via parameters $(a, b, c)$:

$$W(x) = \frac{c \cdot b^{a/c}}{\Gamma(a/c)} x^{a-1} \exp(-b x^c), \qquad m_k = b^{-k/c} \frac{\Gamma\left(\frac{a+k}{c}\right)}{\Gamma\left(\frac{a}{c}\right)}$$

Optimal quantization clipping thresholds $\alpha$ are derived analytically—without empirical tuning coefficients—using regularized incomplete gamma functions $P(s, x)$ and $Q(s, x)$ (incomplete Mellin moments).

---

### 1. Experimental Benchmarks

Extracting real weights and activations from layer `layer3.0.conv1` of a pretrained `ResNet-18` model and quantizing their product to `INT4` (`real_nn_benchmark.py`). The framework automatically identifies the heavy tail of real weights ($a = 3.536, b = 42.660, c = 0.352$) and activations ($a = 1.147, b = 3.510, c = 1.157$), computing a continuous analytical threshold that outperforms discrete grid search in both MSE and speed:

| Calibration Method on Real `ResNet-18` | Clipping Threshold $\alpha$ | Quantization MSE | Runtime (ms) |
| :--- | :---: | :---: | :---: |
| Tensor Grid Search | 0.06179 | 0.0000126 | 76.58 ms |
| **Exact Analytical (Mellin + Gamma)** | **0.06598** | **0.0000123 *(lower error)*** | **0.5045 ms *(152× faster)*** |

### 2. Data-Free Analytical Quantization on Synthetic Cascades (`INT4`)

Comparing exact analytical MSE minimization via incomplete gamma functions against grid search over 200,000 samples (`ai_quantization_demo.py`):

| Calibration Method | Clipping Threshold $\alpha$ | Quantization MSE | Runtime (ms) |
| :--- | :---: | :---: | :---: |
| Data Grid Search (200k samples) | 1.5469 | 0.005311 | 444.28 ms |
| **Exact Analytical (Mellin + Gamma)** | **1.4822** | **0.005343** | **0.6511 ms *(682× faster)*** |

### 3. Single-Pass Uncertainty Propagation in a 5-Layer Network

Propagating a noisy signal through 5 layers involving weight multiplication and normalization (`uncertainty_propagation.py`). Numerical sampling fails to capture extreme tail events, whereas the analytical approach recovers exact kurtosis ($m_4 / m_2^2$) in a single pass:

| Uncertainty Estimation Method | Mean ($m_1$) | Variance | Kurtosis ($m_4 / m_2^2$) | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Analytical (1-Pass, Mellin Algebra)** | **1.0878** | **2.6614** | **84.2745** | **0.2022 ms** |
| MC Dropout (100 passes, Edge AI mode) | 1.1780 | 2.4388 | 15.2265 *(5.5× underestimated)* | 0.59 ms |
| Monte Carlo (200,000 passes) | 1.0930 | 2.6877 | 51.0512 *(tail under-sampled)* | 382.02 ms *(1889× slower)* |

### 4. Exact High-Order Moments of Random Variable Products

Benchmarking closed-form analytical computation against Monte Carlo simulation (`moments.py`) for Nakagami, Weibull, and Chi-squared cascades:

| Benchmark Case | Analytical ($m_4$) | Monte Carlo ($m_4$) | Runtime (Analytical vs MC) |
| :--- | :---: | :---: | :---: |
| Product of two Nakagami distributions | 77.414400 | 77.752564 | **0.0780 ms vs 231.8 ms *(2972× faster)*** |

---

## Repository Structure & Quick Start

* `moments.py` — Core random variable algebra (overloaded `*` and `/` operators, generalized `(a, b, c)` basis, Monte Carlo speed benchmarks).
* `ai_quantization_demo.py` — Exact analytical `INT4` quantization via incomplete gamma functions.
* `uncertainty_propagation.py` — Single-pass uncertainty and heavy-tail risk estimation in multi-layer networks.
* `real_nn_benchmark.py` — Validation on real weights and activations of a pretrained `PyTorch ResNet-18` network.

```bash
pip install numpy scipy torch torchvision
python moments.py
python ai_quantization_demo.py
python uncertainty_propagation.py
python real_nn_benchmark.py
```
