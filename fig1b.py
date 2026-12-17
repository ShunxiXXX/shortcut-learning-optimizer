"""Re-run of Fig. 1(b): accuracy and loss per group (shortcut / leftover), on train and test.

Linear model, default-ERM (log-loss), full-batch Adam with lr 1e-3, n=1000, d=300, B=10,
train rho=0.9, test rho=0.1. Saves figures/Fig1b_rerun_adam.png.

    python fig1b.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from shortcut_toy import _log1pexp, make_data

N, D, B, EPOCHS = 1000, 300, 10.0, 10000
LR, B1, B2, EPS = 1e-3, 0.9, 0.999, 1e-8
OUT = os.path.join("figures", "Fig1b_rerun_adam.png")

rng = np.random.default_rng(1)
X, y, g = make_data(N, D, B, 0.9, rng)
Xt, yt, gt = make_data(N, D, B, 0.1, rng)
print("train: shortcut", (g == 0).sum(), "leftover", (g == 1).sum())
print("test : shortcut", (gt == 0).sum(), "leftover", (gt == 1).sum())

w, m1, m2 = np.zeros(D), np.zeros(D), np.zeros(D)
hist = {k: [] for k in ["ep", "tr_acc_s", "tr_acc_l", "te_acc_s", "te_acc_l",
                        "tr_loss_s", "tr_loss_l", "te_loss_s", "te_loss_l", "te_acc"]}
for ep in range(1, EPOCHS + 1):
    m = y * (X @ w)
    grad = X.T @ (-y / (1 + np.exp(np.clip(m, -50, 50)))) / N  # gradient of the mean log-loss
    m1 = B1 * m1 + (1 - B1) * grad
    m2 = B2 * m2 + (1 - B2) * grad**2
    w -= LR * (m1 / (1 - B1**ep)) / (np.sqrt(m2 / (1 - B2**ep)) + EPS)

    if ep % 20 == 0 or ep < 20:
        margins = {"tr": (y * (X @ w), g), "te": (yt * (Xt @ w), gt)}
        hist["ep"].append(ep)
        for split, (mm, grp) in margins.items():
            for key, gid in [("s", 0), ("l", 1)]:
                hist[f"{split}_acc_{key}"].append((mm[grp == gid] > 0).mean())
                hist[f"{split}_loss_{key}"].append(_log1pexp(-mm[grp == gid]).mean())
        hist["te_acc"].append((margins["te"][0] > 0).mean())
        if ep in (100, 500, 1000, 3000, 10000):
            print(f"ep {ep:5d} | train acc S {hist['tr_acc_s'][-1]:.2f} L {hist['tr_acc_l'][-1]:.2f}"
                  f" | test acc S {hist['te_acc_s'][-1]:.2f} L {hist['te_acc_l'][-1]:.2f}"
                  f" all {hist['te_acc'][-1]:.2f} | B*w_z {B * w[0]:.2f} w_y {w[1]:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
colors = {"s": "#1f77b4", "l": "#d62728"}
for key, name in [("s", "shortcut group (z = y)"), ("l", "leftover group (z = -y)")]:
    for split, style in [("tr", "--"), ("te", "-")]:
        label = f"{'train' if split == 'tr' else 'test'}, {name}"
        ax[0].plot(hist["ep"], hist[f"{split}_acc_{key}"], style, color=colors[key], label=label)
        ax[1].plot(hist["ep"], hist[f"{split}_loss_{key}"], style, color=colors[key], label=label)
ax[0].set(title="Accuracy by group", xlabel="epoch", ylabel="accuracy", ylim=(0, 1.03))
ax[1].set(title="Loss by group (log scale)", xlabel="epoch", ylabel="log-loss", yscale="log")
for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.suptitle(f"Re-run of Fig. 1(b): linear model, Adam lr {LR:g}, n={N}, d={D}, B={B:g}, "
             "train rho=0.9, test rho=0.1")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig(OUT, dpi=130)
print("saved", OUT)
