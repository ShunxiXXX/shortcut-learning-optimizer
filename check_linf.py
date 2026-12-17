"""Does Adam behave like the l_inf max-margin classifier, and GD like the l2 one?

For d in {100, 300, 800} this prints, for each solution:
  - test accuracy on the flipped distribution (rho = 0.1),
  - the normalized minimum training margin under the l2 norm and under the l_inf norm,
  - the weights rescaled so that max|w| = 1 (shortcut w_z, stable w_y, mean |noise weight|).
At d = 300 it also runs sign-GD and Adam with larger eps. A large eps turns off Adam's
per-coordinate normalization, which should make Adam behave like GD again.
Prints only; takes a few minutes.

    python check_linf.py
"""
import numpy as np

from shortcut_toy import loss_and_grad_f, make_data, max_margin_l2, max_margin_linf, train

N, B, EPOCHS = 1000, 10.0, 50000


def report(name, w, X, y, Xt, yt):
    min_margin = (y * (X @ w)).min()
    l2, linf = np.linalg.norm(w), np.abs(w).max()
    acc = ((Xt @ w) * yt > 0).mean()
    print(f"  {name:16s} test acc {acc:.3f} | min margin / l2 {min_margin / l2:6.3f}"
          f"  / l_inf {min_margin / linf:6.3f} | rescaled: w_z {w[0] / linf:5.2f}  w_y {w[1] / linf:5.2f}"
          f"  mean|noise| {np.abs(w[2:]).mean() / linf:.2f}", flush=True)


def grad_erm(w, X, y):
    return X.T @ loss_and_grad_f("erm", X @ w, y, 0.0)[1] / len(y)


def adam(X, y, eps, lr, epochs):
    w, m1, m2 = (np.zeros(X.shape[1]) for _ in range(3))
    for t in range(1, epochs + 1):
        g = grad_erm(w, X, y)
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.999 * m2 + 0.001 * g**2
        w -= lr * (m1 / (1 - 0.9**t)) / (np.sqrt(m2 / (1 - 0.999**t)) + eps)
    return w


def sign_gd(X, y, lr, epochs):
    w = np.zeros(X.shape[1])
    for t in range(1, epochs + 1):
        w -= lr / np.sqrt(t) * np.sign(grad_erm(w, X, y))
    return w


if __name__ == "__main__":
    for d in (100, 300, 800):
        rng = np.random.default_rng(1)
        X, y, g = make_data(N, d, B, 0.9, rng)
        Xt, yt, gt = make_data(N, d, B, 0.1, rng)
        print(f"d = {d}")
        stable_only = np.zeros(d)
        stable_only[1] = 1.0
        report("stable only", stable_only, X, y, Xt, yt)
        report("l2 max-margin", max_margin_l2(X, y)[0], X, y, Xt, yt)
        report("linf max-margin", max_margin_linf(X, y)[0], X, y, Xt, yt)
        report("GD", train(X, y, g, Xt, yt, gt, opt="gd", lr=0.05, epochs=EPOCHS, n_logs=2)[0], X, y, Xt, yt)
        report("Adam", train(X, y, g, Xt, yt, gt, opt="adam", lr=1e-3, epochs=EPOCHS, n_logs=2)[0], X, y, Xt, yt)
        if d == 300:
            report("sign-GD", sign_gd(X, y, 1e-2, EPOCHS), X, y, Xt, yt)
            for eps, lr in [(1e-2, 1e-3), (1.0, 0.05)]:
                report(f"Adam eps={eps:g}", adam(X, y, eps, lr, EPOCHS), X, y, Xt, yt)
