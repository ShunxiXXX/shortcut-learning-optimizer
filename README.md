# Shortcut learning in a linear model: does the optimizer matter?

A small NumPy reproduction of the linear example in

> A. Puli, L. Zhang, Y. Wald, R. Ranganath.
> *Don't blame Dataset Shift! Shortcut Learning due to Gradients and Cross Entropy.* NeurIPS 2023.
> [arXiv:2308.12553](https://arxiv.org/abs/2308.12553)

The paper explains shortcut learning by the implicit bias of gradient-based training with
cross-entropy toward the **l2 max-margin** classifier, and proposes margin-control (MARG-CTRL)
losses that encourage uniform margins instead.

Here I re-run the linear example (Fig. 1 of the paper) and compare **plain gradient descent (GD)**
with **Adam**, since the paper does not state which optimizer was used for this figure.

## Setup

Data (eq. 1 of the paper), with `n = 1000`, `B = 10`:

```
y ~ uniform{-1, +1}
z = y with probability rho, otherwise -y        (rho = 0.9 for training, 0.1 for test)
delta ~ N(0, I_{d-2})
x = [B * z, y, delta]
```

The second coordinate is a perfect stable feature, so `w = [0, 1, 0, ..., 0]` gets 100% test accuracy.
The model is a linear classifier `f(x) = w^T x` (no bias), trained full-batch from `w = 0`.
The *shortcut group* is the samples with `z = y`; the *leftover group* is those with `z = -y`.

## Main findings

**1. At the paper's setting (d = 300), Adam reproduces Fig. 1 but GD does not.**
Test accuracy on the flipped distribution (`rho = 0.1`) after 50,000 epochs, seeds 1/2/3:

| Method | Test accuracy |
|---|---|
| Paper, Fig. 1 | < 40% |
| Adam (lr 1e-3) | 35.3% / 35.2% / 33.9% |
| GD (lr 0.05) | 93.2% / 97.1% / 93.3% |
| l2 max-margin (solved directly) | 100% / 100% / 100% |
| l_inf max-margin (solved directly) | 29.2% / 27.2% / 27.3% |

With GD, the test accuracy keeps rising slowly toward the l2 max-margin solution, which at d = 300
barely uses the shortcut. Adam stays close to the l_inf max-margin solution.

![GD vs Adam at d = 300](figures/A_gd_vs_adam_d300.png)

**2. Across dimensions, Adam tracks the l_inf max-margin classifier, and GD follows the l2 trend.**
(20,000 epochs, seed 1.)

| d | 100–200 | 300 | 500 | 800 | 1200 |
|---|---|---|---|---|---|
| GD | 100% | 90.9% | 65.8% | 36.3% | 28.9% |
| l2 max-margin | 100% | 100% | 91.7% | 53.2% | 38.3% |
| Adam | 100% | 33.7% | 32.4% | 35.1% | 40.8% |
| l_inf max-margin | 100% | 29.2% | 31.8% | 36.2% | 41.0% |

![Dimension sweep](figures/C_dimension_sweep.png)

**3. Turning off Adam's per-coordinate normalization brings back GD-like behaviour** (d = 300, seed 1,
50,000 epochs). A large `eps` in Adam's denominator makes the update close to (momentum) GD.

| Method | Test accuracy | min margin / ‖w‖₂ | min margin / ‖w‖∞ |
|---|---|---|---|
| Stable feature only | 100% | 1.00 | 1.00 |
| l2 max-margin | 100% | 1.01 | 1.02 |
| l_inf max-margin | 29.2% | 0.21 | 2.05 |
| GD | 93.2% | 0.79 | 0.84 |
| Adam, eps = 1e-8 (default) | 35.3% | 0.38 | 1.31 |
| Adam, eps = 0.01 | 63.3% | 0.69 | 0.91 |
| Adam, eps = 1 (lr 0.05) | 92.2% | 0.79 | 0.84 |
| sign-GD | 28.2% | 0.18 | 1.79 |

**4. All four MARG-CTRL losses fix the problem**, with either optimizer (d = 300, 20,000 epochs).
They reach 100% test accuracy, and the two groups end up with the same mean training margin:

| Loss (Adam) | Test accuracy | Mean margin, shortcut / leftover |
|---|---|---|
| default-ERM (log-loss) | 33.7% | 36.19 / 13.50 |
| SD (λ = 0.1) | 100% | 1.18 / 1.18 |
| marg-log (λ = 0.1) | 100% | 2.65 / 2.65 |
| σ-damp (T = 1) | 100% | 1.28 / 1.28 |
| σ-stitch (u = 1) | 100% | 1.00 / 1.00 |

![MARG-CTRL](figures/B_margctrl_d300.png)

## A possible explanation

GD on separable data converges in direction to the l2 max-margin classifier
(Soudry et al., 2018). Adam and sign-based methods have been shown to be biased toward the
**l_inf** max-margin classifier instead (Zhang et al., 2024). Under the l_inf norm, only the
largest weight counts, so using many noise coordinates at once is almost free. That makes
"use the shortcut and memorize the leftover group with noise" much cheaper than under the l2
norm, so the shortcut shows up already at a small d.

## Caveats

- This is a linear model only, and most runs use one seed.
- Adam does not fully reach the l_inf max-margin solution within 50,000 epochs
  (normalized margin 1.31 vs 2.05).
- With a fixed `eps`, Adam is expected to eventually behave like GD once the gradients become
  smaller than `eps` (Wang et al., 2021), so the "l_inf" behaviour describes the training horizon
  used here, not infinite training.
- In two-layer networks, Vasudeva et al. (2025) find that Adam is *less* prone to spurious
  features than GD, so the effect of the optimizer may depend on the model.

## Files

| File | What it does |
|---|---|
| `shortcut_toy.py` | Data generation, the losses (log-loss and the four MARG-CTRL losses), full-batch GD / Adam training, and the l2 / l_inf max-margin solvers |
| `run_all.py` | Experiments 1, 2 and 4 above; writes `figures/` and `results.json` |
| `check_linf.py` | Experiment 3 (normalized margins, sign-GD, Adam with larger eps); prints only |
| `fig1b.py` | Re-run of Fig. 1(b): accuracy and loss per group, with Adam |
| `results.json` | Numbers from the full run of `run_all.py` |

## How to run

Python 3 with NumPy, SciPy and Matplotlib:

```
pip install -r requirements.txt
python run_all.py --quick   # about 1 minute, 1 seed (overwrites figures/ and results.json)
python run_all.py           # about 5 minutes, the numbers above
python check_linf.py        # a few minutes
python fig1b.py
```

## References

- A. Puli, L. Zhang, Y. Wald, R. Ranganath. Don't blame Dataset Shift! Shortcut Learning due to Gradients and Cross Entropy. NeurIPS 2023.
- D. Soudry, E. Hoffer, M. S. Nacson, S. Gunasekar, N. Srebro. The Implicit Bias of Gradient Descent on Separable Data. JMLR 2018.
- B. Wang, Q. Meng, W. Chen, T.-Y. Liu. The Implicit Bias for Adaptive Optimization Algorithms on Homogeneous Neural Networks. ICML 2021.
- C. Zhang, D. Zou, Y. Cao. The Implicit Bias of Adam on Separable Data. NeurIPS 2024.
- B. Vasudeva et al. The Rich and the Simple: On the Implicit Bias of Adam and SGD. NeurIPS 2025.
