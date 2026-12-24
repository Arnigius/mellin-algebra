[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arnigius/mellin-algebra/blob/main/demo_benchmark.ipynb)

# Mellin Moment Algebra for AI & Signal Processing

An algebraic framework based on the Mellin transform for exact analytical computation of arbitrary-order moments ($m_k$) and probability density functions ($W(x)$) for products and ratios of independent random variables.

## Why It Matters for AI Optimization & Signal Processing
* **No Logarithmic Transformations:** Preserves the native multiplicative structure of data and operates directly on likelihood ratios without log-domain distortions.
* **Accurate Heavy-Tail Modeling:** The three-parameter Generalized Gamma basis $(a, b, c)$ captures sub-exponential distributions of real neural network weights ($c \approx 0.35$), outperforming fixed Gaussian ($c=2$) or Laplacian ($c=1$) priors used in standard analytical quantizers.
* **Arbitrary & Fractional Moment Selection:** Allows choosing low-order fractional moments ($m_{0.5}, m_1, m_2$) to suppress outlier variance on small per-channel weight slices, or higher-order moments ($m_1, m_2, m_4$) for large activation tensors.
* **Unified Analytical Calibration (INT4, FP4, FP8):** Expresses both uniform (`INT4`) and floating-point (`FP4 E2M1`, `FP8 E4M3`) quantization distortion in closed form via regularized incomplete gamma functions $P(s, x)$ and $Q(s, x)$, avoiding heavy histogram grid searches and empirical heuristics.
* **Exact Tail Risk in Deep Cascades:** Closed-form estimation of higher-order kurtosis ($m_4/m_2^2$) in heavy-tailed cascades, where even multi-million-sample Monte Carlo simulations systematically underestimate rare outlier risks due to slow tail convergence.

---

## Mathematical Foundation

The framework maps distributions into a three-parameter Generalized Gamma basis $(a, b, c)$, which unifies classical distributions (Nakagami, Weibull, Rayleigh, Gamma, $\chi^2$, Exponential) via their Mellin characteristic functions:

$$W(x) = \frac{c \cdot b^{a/c}}{\Gamma(a/c)} x^{a-1} \exp(-b x^c), \qquad m_k = b^{-k/c} \frac{\Gamma\left(\frac{a+k}{c}\right)}{\Gamma\left(\frac{a}{c}\right)}$$

* **Uniform Quantization (`INT4`):** Expected granular noise inside $[0, \alpha]$ scales with $P(p, b\alpha^c)$, while overload clipping error on $(\alpha, \infty)$ is computed via incomplete moments $Q(p + k/c, b\alpha^c)$.
* **Floating-Point Quantization (`FP4 E2M1`, `FP8 E4M3`):** Subnormal rounding noise near zero is modeled via $P(p, b x_{\text{sub}}^c)$, mantissa quantization across normal octaves scales with the incomplete second moment $m_2 \cdot [P(p + 2/c, b\alpha^c) - P(p + 2/c, b x_{\text{sub}}^c)]$, and tail clipping uses the exact same incomplete-moment overload term.

---

## Experimental Benchmarks (Reproducible Suite)

All benchmarks are self-contained and can be executed directly in the sequence below to inspect exact metrics on your hardware.

### 1. Layer-Wise INT4 Quantization on Real ResNet-18 (`honest_layer_benchmark.py`)
* **What it tests:** Symmetric INT4 post-training quantization (`W4A4`) on a real convolutional layer (`layer3[0].conv1`) of a pretrained `ResNet-18` using real post-ReLU activations (~50% sparsity). Weights are calibrated 100% data-free, and activations via one-pass statistics.
* **Key advantage:** Because real neural network weights exhibit heavy sub-exponential tails ($c \approx 0.35$), fixed-prior methods like ACIQ (Laplace prior, $c=1$) severely over-clip outliers, resulting in **~1.7x higher layer output MSE**. Our adaptive 3-parameter basis achieves the **lowest output MSE** and **highest cosine similarity**, beating even the 2048-bin histogram search while running noticeably faster.

### 2. Full-Network Per-Channel & Mixed-Precision INT4 PTQ (`full_network_benchmark.py`)
* **What it tests:** Zero-shot post-training quantization of `ResNet-18` across all 1000 ImageNet-1K classes (Imagenette validation subset) using realistic **per-channel weight quantization** and **per-tensor activation quantization** (calibrated on just 16 unlabeled images, without fine-tuning or QAT). Evaluates both extreme all-layer INT4 (all 21 layers) and standard mixed-precision INT4 (19 hidden layers in INT4 + `conv1`/`fc` in FP32).
* **Key advantage:** Fixed-prior baselines (`MinMax`, `ACIQ`) collapse under strict 4-bit quantization (dropping to single-digit Top-1 accuracy). By fitting per-channel weight filters with low-variance fractional Mellin moments ($m_{0.5}, m_1, m_2$) and activations with ($m_1, m_2, m_4$), our analytical calibrator matches or outperforms 2048-bin histogram MSE in extreme all-layer INT4 accuracy and logits cosine similarity while calibrating **~7–8x faster on CPU**.

### 3. Floating-Point FP4 (E2M1 / Blackwell) Layer Quantization (`fp4_layer_benchmark.py`)
* **What it tests:** Quantization of a real `ResNet-18` layer into the 4-bit floating-point **FP4 E2M1** format (`max = 6.0`, 2 exponent bits, 1 mantissa bit), comparing our incomplete-moment floating-point MSE objective against `AbsMax`, `Percentile 99.0%`, and `2048-bin Histogram MSE`.
* **Key advantage:** Due to the narrow dynamic range of FP4 E2M1, naive `AbsMax` compresses normal weights into coarse subnormal levels, while heuristic percentiles over-clip the heavy tail. Our analytical threshold reduces layer output MSE by **~3x compared to `AbsMax`** and **~2x compared to `Percentile`**, while running **~2.7x faster** than histogram search.

### 4. Floating-Point FP8 (E4M3) Transformer/LLM Layer with Outliers (`fp8_layer_benchmark.py`)
* **What it tests:** Quantization of a `Linear(2048 -> 2048)` Transformer/LLM layer into **FP8 E4M3** (`max = 448.0`) in the presence of heavy-tailed weights ($c \approx 0.38$) and rare emergent activation outliers (~0.05% spikes >1000x larger than core standard deviation).
* **Key advantage:** Demonstrates that the exact same Mellin incomplete-gamma formulation seamlessly handles logarithmic floating-point grids: unlike blind percentile clipping (which destroys layer accuracy by **>200x** when rare high-energy outliers are truncated), our analytical model automatically preserves high-energy outliers while calibrating **~2.2x faster** than a 2048-bin histogram.

### 5. Uncertainty Propagation in Deep Multiplicative Cascades (`uncertainty_propagation.py`)
* **What it tests:** Closed-form estimation of output mean, variance, and tail kurtosis ($m_4/m_2^2$) across a 5-stage stochastic cascade $Y_i = (Y_{i-1} \cdot W_i) / N_i$ involving repeated division by random normalization factors.
* **Key advantage:** Repeated division induces heavy Inverse-Gamma tails. Even **5,000,000 Monte Carlo passes** take several seconds and still systematically underestimate true tail kurtosis due to slow tail convergence, whereas Mellin algebra yields the **exact closed-form solution in a single pass (~15,000–40,000x faster)** with zero sampling variance.

### 6. Exact Analytical Moments of Products & Ratios (`moments.py`)
* **What it tests:** Symbolic-matrix computation of integer and fractional moments ($m_{0.5}, m_1, m_2, m_4$) for products and ratios of classical distributions (Nakagami, Weibull, $\chi^2$) against 1,000,000-sample Monte Carlo simulations.
* **Key advantage:** Replaces numerical integration and stochastic sampling with exact gamma-ratio arithmetic, delivering **thousands of times speedup** with exact analytical precision.

### 7. Synthetic Multiplicative Gating Quantization (`ai_quantization_demo.py`)
* **What it tests:** Data-free INT4 clipping threshold optimization for an element-wise product $W \cdot X$ of two Generalized Gamma distributions compared against a 200,000-sample brute-force grid search.
* **Key advantage:** Achieves virtually identical quantization MSE while running **hundreds of times faster** without generating or storing intermediate product tensors.

---

## Quick Start

```bash
git clone https://github.com
cd mellin-algebra
pip install numpy scipy torch torchvision

python honest_layer_benchmark.py
python full_network_benchmark.py
python fp4_layer_benchmark.py
python fp8_layer_benchmark.py
python uncertainty_propagation.py
python moments.py
python ai_quantization_demo.py
