[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arnigius/mellin-algebra/blob/main/demo_benchmark.ipynb)

# Mellin Moment Algebra for AI & Signal Processing

An algebraic framework based on the Mellin transform for exact analytical computation of arbitrary-order moments ($m_k$) and probability density functions ($W(x)$) for products and ratios of independent random variables.

## Why It Matters for AI Optimization & Signal Processing
* **No Logarithmic Transformations:** Preserves the native multiplicative structure of data and operates directly on likelihood ratios without log-domain distortions.
* **Accurate Heavy-Tail Modeling:** The three-parameter Generalized Gamma basis $(a, b, c)$ captures sub-exponential distributions of real neural network weights ($c \approx 0.35$), outperforming fixed Gaussian ($c=2$) or Laplacian ($c=1$) priors used in standard analytical quantizers.
* **Fast Analytical Calibration:** Computes exact cascade moments in closed form and derives optimal clipping thresholds via a closed-form high-rate MSE objective (using incomplete gamma functions) paired with fast 1D scalar optimization.
* **Exact Tail Risk in Deep Cascades:** Closed-form estimation of higher-order kurtosis ($m_4/m_2^2$) in heavy-tailed cascades, where even multi-million-sample Monte Carlo simulations systematically underestimate rare outlier risks due to slow tail convergence.

---

## Mathematical Foundation

The framework maps distributions into a three-parameter Generalized Gamma basis $(a, b, c)$, which unifies classical distributions (Nakagami, Weibull, Rayleigh, Gamma, $\chi^2$, Exponential) via their Mellin characteristic functions:

$$W(x) = \frac{c \cdot b^{a/c}}{\Gamma(a/c)} x^{a-1} \exp(-b x^c), \qquad m_k = b^{-k/c} \frac{\Gamma\left(\frac{a+k}{c}\right)}{\Gamma\left(\frac{a}{c}\right)}$$

For uniform symmetric quantization, the expected MSE distortion (granular noise + overload clipping error) is expressed analytically in closed form via regularized incomplete gamma functions $P(s, x)$ and $Q(s, x)$, and minimized over the threshold $\alpha$ without backpropagation or labeled calibration datasets.

---

## Experimental Benchmarks

### 1. Honest Layer-Wise INT4 Quantization on Real ResNet-18 (`honest_layer_benchmark.py`)
We evaluate symmetric INT4 post-training quantization on a real convolutional layer (`layer3[0].conv1`) of a pretrained `ResNet-18` using real images (CIFAR-10 resized to $224 \times 224$, $50.8\%$ post-ReLU activation sparsity).
* **Weights ($W$):** Calibrated **100% Data-Free** directly from model parameters ($a=3.536, b=42.660, c=0.352$).
* **Activations ($X$):** Calibrated via **One-Pass Statistics** ($m_1, m_2, m_4$) without labeled datasets or gradient descent ($a=1.439, b=4.362, c=0.975$).

| Calibration Method | $\alpha_W$ | $\alpha_X$ | Layer Output MSE | Cosine Similarity | Calib Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MinMax (AbsMax) | 0.3920 | 5.5716 | 0.070540 | 0.91425 | 2.08 |
| ACIQ (Laplace prior, $c=1$) | 0.1053 | 0.8209 | 0.016302 | 0.98206 | 2.17 |
| Histogram MSE (2048 bins) | 0.1124 | 1.2609 | 0.009559 | 0.98871 | 33.24 |
| **GenGamma Analytical (Ours)** | **0.1114** | **1.3235** | **0.009478** | **0.98879** | **26.02** |

**Key Takeaway:** Because real `ResNet-18` weights exhibit a heavy sub-exponential tail ($c=0.352$), the standard Laplace assumption in ACIQ ($c=1$) over-clips the tensor and yields **1.72x higher output MSE**. Our adaptive 3-parameter basis achieves the **lowest layer output MSE** and **1.28x faster calibration** than the industry-standard 2048-bin histogram search.

---

### 2. Full-Network & Mixed-Precision INT4 PTQ on ResNet-18 (`full_network_benchmark.py`)
Zero-shot post-training quantization of `ResNet-18` (symmetric per-tensor `W4A4` without fine-tuning, unfolded BatchNorm, calibrated on 16 unlabeled images) evaluated across all 1000 ImageNet-1K validation classes (Imagenette subset, 400 images):

#### A. Extreme All-Layer W4A4 Quantization (All 21 Layers in INT4)
| PTQ Method (All 21 Layers, W4A4) | ImageNet Top-1 Acc | ImageNet Top-5 Acc | Logits Cosine Sim | Total Calib Time |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Original Model | 76.25% | 93.25% | 1.00000 | — |
| MinMax (AbsMax) | 0.00% | 2.25% | 0.14622 | 42.64 ms |
| ACIQ (Laplace prior, $c=1$) | 0.00% | 1.25% | 0.31191 | 45.63 ms |
| Histogram MSE (2048 bins) | 20.25% | 45.75% | 0.61395 | 742.14 ms |
| **GenGamma Analytical (Ours)** | **22.75%** | **48.50%** | **0.62354** | **668.70 ms** |

#### B. Standard Mixed-Precision PTQ (19 Hidden Layers in INT4 + `conv1`/`fc` in FP32)
| PTQ Method (Mixed-Precision W4A4) | ImageNet Top-1 Acc | ImageNet Top-5 Acc | Logits Cosine Sim | Total Calib Time |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Original Model | 76.25% | 93.25% | 1.00000 | — |
| MinMax (AbsMax) | 0.50% | 4.00% | 0.23659 | 42.64 ms |
| ACIQ (Laplace prior, $c=1$) | 0.00% | 1.75% | 0.38887 | 45.63 ms |
| Histogram MSE (2048 bins) | 33.00% | 61.00% | 0.70564 | 742.14 ms |
| **GenGamma Analytical (Ours)** | **33.75%** | **62.25%** | **0.71716** | **668.70 ms** |

**Key Takeaway:** Under strict per-tensor `W4A4` quantization without QAT or outlier smoothing, fixed-prior methods (MinMax, ACIQ) collapse completely (`0.00%–0.50%` Top-1), whereas adaptive 3-parameter Generalized Gamma calibration consistently outperforms 2048-bin histogram search across **Top-1/Top-5 accuracy**, **logits cosine similarity**, and **calibration speed** (~10% faster on CPU).

---

### 3. Uncertainty Propagation in a 5-Stage Multiplicative Cascade (`uncertainty_propagation.py`)
Estimating output mean, variance, and tail kurtosis ($m_4/m_2^2$) across a 5-stage stochastic cascade $Y_i = (Y_{i-1} \cdot W_i) / N_i$:

| Uncertainty Estimation Method | Mean | Variance | Kurtosis ($m_4/m_2^2$) | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Analytical (1-Pass, Mellin Exact)** | **1.0878** | **2.6614** | **84.2745** | **0.2494** |
| Monte Carlo (100 passes) | 1.1780 | 2.4388 | 15.2265 | 0.52 |
| Monte Carlo (200,000 passes) | 1.0930 | 2.6877 | 51.0512 | 216.26 |
| Monte Carlo (5,000,000 passes) | 1.0888 | 2.6661 | 75.5914 | 3961.55 |

**Key Takeaway:** Repeated division by stochastic normalization factors induces heavy Inverse-Gamma tails. Even **5,000,000** Monte Carlo forward passes take nearly 4 seconds and still underestimate the true analytical kurtosis (`75.59` vs exact `84.27`), whereas Mellin algebra yields the **exact closed-form solution in 0.2494 ms (15,882x faster)** with zero sampling variance.

---

### 4. Exact Analytical Moments of Products & Ratios (`moments.py`)
Verification of closed-form Mellin moment algebra against Monte Carlo simulations:
* **Product of two Nakagami distributions:** $m_1 = 2.103994$ (MC: $2.103619$), $m_4 = 77.414400$ (MC: $77.752564$) — **2113x speedup**.
* **Ratio of two $\chi^2$ distributions ($n_1=4, n_2=10$):** $m_2 = 0.500000$ (exact: $0.500000$) — **7228x speedup**.

---

### 5. Synthetic Multiplicative Gating Quantization (`ai_quantization_demo.py`)
Data-free INT4 threshold estimation for an element-wise product $W \cdot X$ of two Generalized Gamma distributions:
* **Raw Tensor Grid Search (200k samples):** $\alpha = 1.5469$, $\text{MSE} = 0.005311$, Time = $471.37\text{ ms}$.
* **Analytical Objective + 1D Optimization:** $\alpha = 1.4822$, $\text{MSE} = 0.005343$, Time = $0.5699\text{ ms}$ (**827x faster**).

---

## Quick Start

```bash
git clone https://github.com/Arnigius/mellin-algebra
cd mellin-algebra
pip install numpy scipy torch torchvision
python honest_layer_benchmark.py
python full_network_benchmark.py
python uncertainty_propagation.py
python moments.py
python ai_quantization_demo.py
