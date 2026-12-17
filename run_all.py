"""Run all experiments and save figures to ./figures and numbers to results.json.

    python run_all.py            # full run (~10-20 min on a laptop CPU)
    python run_all.py --quick    # fewer epochs / seeds, for a first look (~2-4 min)
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from shortcut_toy import accuracy_by_group, make_data, max_margin_l2, max_margin_linf, train

N, B, RHO_TRAIN, RHO_TEST = 1000, 10.0, 0.9, 0.1
LR = {"gd": 0.05, "adam": 1e-3}
LR_MARGCTRL_GD = 0.005  # sigma-stitch is unstable with GD at lr=0.05


def data(d, seed):
    rng = np.random.default_rng(seed)
    tr = make_data(N, d, B, RHO_TRAIN, rng)
    te = make_data(N, d, B, RHO_TEST, rng)
    return tr, te


def exp_a(epochs, seeds, out):
    """Figure-1 setting (d=300): default-ERM trained with GD vs Adam, plus the max-margin references."""
    d = 300
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    res = {}
    for seed in seeds:
        (X, y, g), (Xt, yt, gt) = data(d, seed)
        for opt, color in [("gd", "C0"), ("adam", "C3")]:
            w, h = train(X, y, g, Xt, yt, gt, loss="erm", opt=opt, lr=LR[opt], epochs=epochs, B=B)
            lab = opt.upper() if seed == seeds[0] else None
            ax[0].plot(h["epoch"], h["test_acc"], color=color, label=lab, alpha=0.8)
            ax[1].plot(h["epoch"], h["shortcut_ratio"], color=color, label=lab, alpha=0.8)
            ax[2].plot(h["epoch"], h["train_loss"], color=color, label=lab, alpha=0.8)
            res[f"{opt}_seed{seed}"] = {k: h[k][-1] for k in h}
        w2, mm = max_margin_l2(X, y)
        res[f"l2_maxmargin_seed{seed}"] = {**accuracy_by_group(w2, Xt, yt, gt), "min_margin": mm,
                                           "shortcut_ratio": B * w2[0] / w2[1]}
        winf, gam = max_margin_linf(X, y)
        res[f"linf_maxmargin_seed{seed}"] = {**accuracy_by_group(winf, Xt, yt, gt), "gamma": gam,
                                             "shortcut_ratio": B * winf[0] / winf[1]}
    ax[0].axhline(np.mean([res[f"l2_maxmargin_seed{s}"]["all"] for s in seeds]), color="C0", ls="--",
                  label="l2 max-margin")
    ax[0].axhline(np.mean([res[f"linf_maxmargin_seed{s}"]["all"] for s in seeds]), color="C3", ls="--",
                  label="l_inf max-margin")
    ax[0].axhline(0.5, color="gray", lw=0.8)
    ax[0].set(title=f"Test accuracy on rho={RHO_TEST} (d={d})", xlabel="epoch", xscale="log")
    ax[1].set(title="Shortcut reliance  B*w_z / w_y", xlabel="epoch", xscale="log", yscale="log")
    ax[2].set(title="Train loss", xlabel="epoch", xscale="log", yscale="log")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "A_gd_vs_adam_d300.png"), dpi=150)
    return res


def exp_b(epochs, seed, out):
    """MARG-CTRL losses vs default-ERM at d=300."""
    d = 300
    (X, y, g), (Xt, yt, gt) = data(d, seed)
    res = {}
    for opt in ["adam", "gd"]:
        for loss in ["erm", "sd", "marglog", "damp", "stitch"]:
            lr = LR[opt] if (opt == "adam" or loss == "erm") else LR_MARGCTRL_GD
            _, h = train(X, y, g, Xt, yt, gt, loss=loss, opt=opt, lr=lr, epochs=epochs, B=B)
            res[f"{opt}_{loss}"] = {k: h[k][-1] for k in h}
    fig, ax = plt.subplots(figsize=(8, 4))
    names = ["erm", "sd", "marglog", "damp", "stitch"]
    x = np.arange(len(names))
    for i, opt in enumerate(["gd", "adam"]):
        ax.bar(x + 0.2 * (2 * i - 1), [res[f"{opt}_{n}"]["test_acc"] for n in names], 0.4, label=opt.upper())
    ax.set_xticks(x, ["default-ERM", "SD", "marg-log", "sigma-damp", "sigma-stitch"])
    ax.axhline(0.5, color="gray", lw=0.8)
    ax.set(ylabel="test accuracy", title=f"MARG-CTRL vs default-ERM (d={d}, {epochs} epochs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "B_margctrl_d300.png"), dpi=150)
    return res


def exp_c(epochs, seed, dims, out):
    """Where does shortcut reliance start? Sweep the dimension d."""
    res = {}
    for d in dims:
        (X, y, g), (Xt, yt, gt) = data(d, seed)
        row = {}
        for opt in ["gd", "adam"]:
            w, _ = train(X, y, g, Xt, yt, gt, loss="erm", opt=opt, lr=LR[opt], epochs=epochs, B=B, n_logs=2)
            row[opt] = accuracy_by_group(w, Xt, yt, gt)["all"]
        row["l2_maxmargin"] = accuracy_by_group(max_margin_l2(X, y)[0], Xt, yt, gt)["all"]
        row["linf_maxmargin"] = accuracy_by_group(max_margin_linf(X, y)[0], Xt, yt, gt)["all"]
        res[d] = row
        print(f"  d={d}: {row}")
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, style in [("gd", "C0-o"), ("l2_maxmargin", "C0--"), ("adam", "C3-o"), ("linf_maxmargin", "C3--")]:
        ax.plot(dims, [res[d][key] for d in dims], style, label=key)
    ax.axhline(0.5, color="gray", lw=0.8)
    ax.set(xlabel="dimension d", ylabel="test accuracy on rho=0.1", xscale="log",
           title=f"Shortcut reliance vs dimension (n={N}, B={B:g}, {epochs} epochs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "C_dimension_sweep.png"), dpi=150)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = "figures"
    os.makedirs(out, exist_ok=True)
    epochs_a, seeds = (10000, [1]) if args.quick else (50000, [1, 2, 3])
    epochs_bc = 5000 if args.quick else 20000
    dims = [150, 300, 500, 800] if args.quick else [100, 150, 200, 300, 500, 800, 1200]

    results = {}
    print("Experiment A: GD vs Adam at d=300 ...")
    results["A"] = exp_a(epochs_a, seeds, out)
    print("Experiment B: MARG-CTRL losses ...")
    results["B"] = exp_b(epochs_bc, 1, out)
    print("Experiment C: dimension sweep ...")
    results["C"] = exp_c(epochs_bc, 1, dims, out)

    with open("results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print("\n== Summary (final test accuracy on the flipped distribution) ==")
    for k, v in results["A"].items():
        acc = v.get("test_acc", v.get("all"))
        print(f"  A {k:24s} test_acc={acc:.3f}  shortcut_ratio={v['shortcut_ratio']:.2f}")
    for k, v in results["B"].items():
        print(f"  B {k:24s} test_acc={v['test_acc']:.3f}")
    print("Figures saved in ./figures")
