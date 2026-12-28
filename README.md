[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arnigius/mellin-algebra/blob/main/demo_benchmark.ipynb)

# Mellin Moment Algebra for AI & Signal Processing

An algebraic framework based on the **Method of Multiplicative Characteristic Functions (MCF)** and the Mellin transform for exact analytical computation of arbitrary-order moments ($m_k$), tail probabilities, and probability density functions ($W(x)$) for products and ratios of independent random variables.

## Why It Matters for AI Optimization & Signal Processing
* **No Logarithmic Transformations:** Preserves the native multiplicative structure of data and operates directly on likelihood ratios without log-domain distortions or Gaussian approximations (Lyapunov's theorem).
* **Accurate Heavy-Tail Modeling:** The three-parameter Generalized Gamma basis $(a, b, c)$ captures sub-exponential distributions of real neural network weights ($c \approx 0.35$), outperforming fixed Gaussian ($c=2$) or Laplacian ($c=1$) priors used in standard analytical quantizers.
* **Arbitrary & Fractional Moment Selection:** Allows choosing low-order fractional moments ($m_{0.5}, m_1, m_2$) to suppress outlier variance on small per-channel weight slices, or higher-order moments ($m_1, m_2, m_4$) for large activation tensors.
* **`O(1)` Tensor Compression & Querying (`MellinRV.from_data`):** Compresses multi-million-element tensors into just 3 MCF parameters $(a, b, c)$, enabling $O(1)$ analytical extrapolation of higher-order moments, product-cascade predictions without matrix multiplication, and exact quantile estimation without $O(N \log N)$ array sorting.
* **Unified Analytical Calibration (INT4, FP4, FP8):** Expresses both uniform (`INT4`) and floating-point (`FP4 E2M1`, `FP8 E4M3`) quantization distortion in closed form via regularized incomplete gamma functions $P(s, x)$ and $Q(s, x)$, avoiding heavy histogram grid searches and empirical heuristics.

---

## Theoretical Foundation

### 1. Multiplicative Characteristic Functions (MCF)
For a continuous positive random variable with PDF $W(x)$, its Multiplicative Characteristic Function is defined via the Mellin transform:

$$
A(p) =  \int_0^\infty W(x)x^{p-1}dx
$$

For a broad class of distributions (Generalized Gamma, Nakagami, Weibull, Rayleigh, Gamma, $\chi^2$, Exponential), the MCF reduces to a unified three-parameter gamma form:

$$
A_k(p) = \frac{b_k^{-(p-1)/c_k}}{\Gamma(a_k/c_k)} \Gamma\left(\frac{a_k + p - 1}{c_k}\right) 
$$

Under multiplication or division of independent random variables, the composite MCF is obtained purely algebraically without convolution or logarithmic distortion, and any integer or fractional moment follows immediately at $p = k + 1$:

$$A_Z(p) = \prod_{k=1}^n A_k(p), \qquad m_k = \mathbb{E}[Z^k] =  A_Z(k + 1)
$$

### 2. Exact Inverse Mellin Transform vs. Moment Projection
Recovering the exact PDF $W(z)$ from a composite MCF requires evaluating the Mellin–Barnes contour integral:

$$
W(z) = \frac{1}{2\pi i} \int_{\gamma - i\infty}^{\gamma + i\infty} A_Z(p)\,z^{-p}dp
$$

* **Exact Closed-Form PDF (Slater's Theorem):** For finite cascades ($n$ stages), closing the contour yields an exact analytical sum of generalized hypergeometric functions $\mathstrut_0 F_{n-1}$ (with logarithmic limit transitions for equal poles).
* **Fast Moment Projection for High-Dimensional Neural Tensors:** When $n$ is large (e.g., matrix dimensions 2048–4096 in deep neural networks), evaluating $\mathstrut_0 F_{n-1}$ directly is computationally expensive. Instead, we extract three exact moments from $A_Z(p)$ (or directly from empirical tensor data) and project the distribution onto an equivalent single-term Generalized Gamma manifold ($n=1$, where $\mathstrut_0 F_0(-;-;-bx^c) = e^{-bx^c}$):

$$
W(x; a, b, c) = \frac{c \cdot b^{a/c}}{\Gamma(a/c)} x^{a-1} \exp(-b x^c)
$$

On this manifold, tail probabilities $P(|X| > T) = Q(a/c, bT^c)$, quantiles, and quantization MSE integrals collapse into fast regularized incomplete gamma functions:
* **Uniform Quantization (`INT4`):** Granular rounding noise inside $[0, \alpha]$ scales with $P(a/c, b\alpha^c)$, while overload clipping error on $(\alpha, \infty)$ is computed via incomplete moments $Q(a/c + k/c, b\alpha^c)$.
* **Floating-Point Quantization (`FP4 E2M1`, `FP8 E4M3`):** Subnormal rounding noise near zero scales with $P(a/c, b x_{\text{sub}}^c)$, mantissa quantization across normal octaves scales with the incomplete second moment $m_2 \cdot [P(a/c + 2/c, b\alpha^c) - P(a/c + 2/c, b x_{\text{sub}}^c)]$, and tail clipping uses the exact same incomplete-moment overload term.

---

## Experimental Benchmarks (Reproducible Suite)

All benchmarks are self-contained and executed on **CPU (single-process NumPy/SciPy + PyTorch)** to measure pure algorithmic overhead without GPU kernel launch noise. Benchmarks **1–3** evaluate pretrained neural network weights and real image activations, while benchmarks **4–7** isolate controlled synthetic edge cases and analytical cascade identities.

### 1. [Real Model: ResNet-18] Layer-Wise INT4 Quantization (`honest_layer_benchmark.py`)
* **Setup:** Symmetric `per-tensor` INT4 post-training quantization (`W4A4`) on `layer3[0].conv1` of a pretrained `ResNet-18` using real post-ReLU activations (~50.8% sparsity). Both `ACIQ` and `GenGamma` filter structural zeros ($|x| \le 10^{-8}$) for a fair comparison.
* **Findings:** Real neural network weights exhibit heavy sub-exponential tails ($c \approx 0.35$). Fixed-prior `ACIQ` (Laplace prior, $c=1$) underestimates the tail and over-clips weights, yielding higher layer output MSE (`0.0101` vs. `0.0095`). Our adaptive 3-parameter basis closely matches or outperforms a 2048-bin histogram search while running faster without building histograms.

### 2. [Real Model: ResNet-18] Full-Network Per-Channel & Mixed-Precision INT4 PTQ (`full_network_benchmark.py`)
* **Setup:** Zero-shot post-training quantization of `ResNet-18` evaluated on ImageNet-1K classes (Imagenette validation subset) using `per-channel` weight quantization and `per-tensor` activation quantization (calibrated on 16 unlabeled images). Evaluates both all-layer INT4 (21 layers) and mixed-precision INT4 (19 hidden layers in INT4 + `conv1`/`fc` in FP32). Includes explicit solver diagnostics reporting histogram fallback frequency (`0.60%` of slices).
* **Findings:** Fitting per-channel weight filters via low-variance fractional moments ($m_{0.5}, m_1, m_2$) outperforms non-zero `ACIQ` by **+11% to +19.5% Top-1 accuracy** and matches 2048-bin histogram MSE while calibrating **~6x faster on CPU**.

### 3. [Real Model: ResNet-18] Floating-Point FP4 (E2M1 / Blackwell) Layer Quantization (`fp4_layer_benchmark.py`)
* **Setup:** Quantization of `ResNet-18` (`layer3[0].conv1`, `per-tensor`) into **FP4 E2M1** (`max = 6.0`, 2 exponent bits, 1 mantissa bit), comparing our incomplete-moment floating-point MSE objective against `AbsMax`, `Percentile 99.0%`, and `2048-bin Histogram MSE`.
* **Findings:** Due to the narrow dynamic range of FP4 E2M1, naive `AbsMax` pushes normal weights into coarse subnormal levels, while `Percentile 99.0%` over-clips the heavy tail. Our analytical threshold reduces layer output MSE by **~3x vs. `AbsMax`** and **~2x vs. `Percentile 99.0%`**, running **~2.6x faster** than histogram search (with a minor MSE trade-off vs. exhaustive histogram bins).

### 4. [Synthetic Layer] Floating-Point FP8 (E4M3) Linear Layer with Emergent Outliers (`fp8_layer_benchmark.py`)
* **Setup:** Synthetic `Linear(2048 -> 2048)` layer quantized in **FP8 E4M3** (`max = 448.0`, `per-tensor`) with heavy-tailed weights ($c \approx 0.38$) and bimodal activations (Gaussian core $\sigma \approx 0.08$ + 0.05% sparse emergent outliers up to $\sim 120$).
* **Findings:** Illustrates both the robustness and the boundary of unimodal moment projection. Because FP8 E4M3 has a wide dynamic range, simple `AbsMax` is optimal here (`MSE = 0.0108`). Projecting a bimodal mixture onto a single unimodal Generalized Gamma slightly overestimates $\alpha_X$ (`131.4` vs `119.5`), achieving near-optimal accuracy (`MSE = 0.0112`, `Cosine Sim = 0.9994`) while completely avoiding the catastrophic clipping failure of `Percentile 99.95%` (`MSE = 2.644`).

### 5. [Synthetic Cascade] Uncertainty Propagation in Deep Multiplicative Cascades (`uncertainty_propagation.py`)
* **Setup:** Closed-form estimation of output mean, variance, and tail kurtosis ($m_4/m_2^2$) across a 5-stage stochastic cascade $Y_i = (Y_{i-1} \cdot W_i) / N_i$ involving repeated division by random normalization factors (modeling cascaded wireless channels / noisy gain stages).
* **Findings:** Repeated division induces heavy Inverse-Gamma tails. Even **5,000,000 Monte Carlo passes** take ~2.5 seconds and still systematically underestimate true tail kurtosis (`75.59` vs. exact `84.27`) due to slow tail convergence, whereas Mellin algebra yields the **exact closed-form solution in a single pass (~20,000x faster)** with zero sampling variance.

### 6. [Synthetic / Analytical] Exact Moments, Data-Driven MCF Fitting & `O(1)` Quantiles (`moments.py`)
* **Setup:** Symbolic-matrix computation of integer and fractional moments ($m_{0.5}, m_1, m_2, m_4$) for products and ratios of classical distributions (Nakagami, Weibull, $\chi^2$), plus empirical tensor compression via `MellinRV.from_data()` to extrapolate $m_6$, predict product-layer moments ($W \cdot X$), and compute `99.99%` quantiles in $O(1)$.
* **Findings:** Replaces numerical integration, Monte Carlo sampling, and $O(N \log N)$ array sorting with closed-form gamma-ratio arithmetic.

### 7. [Synthetic / Analytical] Multiplicative Gating Quantization (`ai_quantization_demo.py`)
* **Setup:** Compares analytical threshold optimization (both from known Mellin priors and from 1-pass empirical moments) against a 2048-bin histogram search and a 200,000-sample brute-force grid search for an element-wise product $W \cdot X$.
* **Findings:** Demonstrates that once scalar moments are collected in a single $O(N)$ pass, the analytical solver finds the optimal threshold in sub-millisecond $O(1)$ time without storing intermediate product arrays.

---

## Quick Start

```bash
git clone https://github.com/Arnigius/mellin-algebra
cd mellin-algebra
pip install numpy scipy torch torchvision

python honest_layer_benchmark.py
python full_network_benchmark.py
python fp4_layer_benchmark.py
python fp8_layer_benchmark.py
python uncertainty_propagation.py
python moments.py
python ai_quantization_demo.py
```

---

**License & Commercial Inquiries:** Copyright (c) 2026 Maxim Deyneko (Arnigius). Published for evaluation purposes only — see `LICENSE` for details. For commercial licensing or research collaboration, please contact via GitHub/e-mail.
