"""Linear shortcut-learning toy from
"Don't blame Dataset Shift! Shortcut Learning due to Gradients and Cross Entropy".
Data (eq. 1 of the paper):
    y ~ Rademacher,  z = y w.p. rho else -y,  delta ~ N(0, I_{d-2}),  x = [B*z, y, delta]
Train on rho = 0.9, test on rho = 0.1 (the shortcut correlation flips).
Model: f(x) = w^T x (no bias), full-batch training.
"""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize, linprog

DEFAULT_PARAM = {"erm": 0.0, "sd": 0.1, "marglog": 0.1, "damp": 1.0, "stitch": 1.0}


def make_data(n, d, B, rho, rng):
    y = rng.choice([-1.0, 1.0], size=n)
    agree = rng.random(n) < rho
    z = np.where(agree, y, -y)
    X = np.empty((n, d))
    X[:, 0] = B * z          # shortcut feature (large scale B)
    X[:, 1] = y              # stable feature (perfectly predictive)
    X[:, 2:] = rng.standard_normal((n, d - 2))  # noise dimensions
    group = np.where(agree, 0, 1)  # 0 = shortcut group (z == y), 1 = leftover group (z != y)
    return X, y, group


def _log1pexp(t):
    return np.logaddexp(0.0, t)


def loss_and_grad_f(name, f, y, p):
    """Per-sample loss and d loss / d f for default-ERM and the MARG-CTRL losses (Sec. 3 of the paper)."""
    m = y * f  # margin
    if name == "erm":       # log-loss
        return _log1pexp(-m), -y * expit(-m)
    if name == "sd":        # spectral decoupling: log-loss + lambda * f^2
        return _log1pexp(-m) + p * f**2, -y * expit(-m) + 2 * p * f
    if name == "marglog":   # log-loss + lambda * log(1 + f^2)
        return _log1pexp(-m) + p * np.log1p(f**2), -y * expit(-m) + 2 * p * f / (1 + f**2)
    if name == "damp":      # sigma-damp: l_log(m * (1 - sigmoid(m / T)))
        T = p
        s = expit(m / T)
        g = m * (1 - s)
        dg = (1 - s) - (m / T) * s * (1 - s)
        return _log1pexp(-g), -y * expit(-g) * dg
    if name == "stitch":    # sigma-stitch: l_log(m if m <= u else 2u - m)
        u = p
        g = np.where(m <= u, m, 2 * u - m)
        dg = np.where(m <= u, 1.0, -1.0)
        return _log1pexp(-g), -y * expit(-g) * dg
    raise ValueError(f"unknown loss {name}")


def accuracy_by_group(w, X, y, group):
    correct = (X @ w) * y > 0
    return {
        "all": correct.mean(),
        "shortcut": correct[group == 0].mean(),
        "leftover": correct[group == 1].mean(),
    }


def train(X, y, group, Xte, yte, gte, loss="erm", opt="gd", lr=0.05, epochs=20000,
          param=None, B=10.0, n_logs=200):
    """Full-batch training of a linear model. opt in {"gd", "adam"}."""
    p = DEFAULT_PARAM[loss] if param is None else param
    n, d = X.shape
    w = np.zeros(d)
    m1, m2 = np.zeros(d), np.zeros(d)
    b1, b2, eps = 0.9, 0.999, 1e-8
    log_at = set(np.unique(np.geomspace(1, epochs, n_logs).astype(int)))
    hist = {k: [] for k in ["epoch", "train_loss", "test_acc", "test_acc_shortcut", "test_acc_leftover",
                            "shortcut_ratio", "margin_shortcut", "margin_leftover"]}
    for ep in range(1, epochs + 1):
        f = X @ w
        l, dl_df = loss_and_grad_f(loss, f, y, p)
        grad = X.T @ dl_df / n
        if opt == "gd":
            w -= lr * grad
        elif opt == "adam":
            m1 = b1 * m1 + (1 - b1) * grad
            m2 = b2 * m2 + (1 - b2) * grad**2
            w -= lr * (m1 / (1 - b1**ep)) / (np.sqrt(m2 / (1 - b2**ep)) + eps)
        else:
            raise ValueError(opt)
        if ep in log_at:
            acc = accuracy_by_group(w, Xte, yte, gte)
            margin = y * (X @ w)
            hist["epoch"].append(ep)
            hist["train_loss"].append(l.mean())
            hist["test_acc"].append(acc["all"])
            hist["test_acc_shortcut"].append(acc["shortcut"])
            hist["test_acc_leftover"].append(acc["leftover"])
            # how much the prediction relies on the shortcut vs the stable feature
            hist["shortcut_ratio"].append(B * w[0] / w[1] if w[1] != 0 else np.nan)
            hist["margin_shortcut"].append(margin[group == 0].mean())
            hist["margin_leftover"].append(margin[group == 1].mean())
    return w, hist


def max_margin_l2(X, y):
    """Hard-margin SVM without bias: min ||w||_2 s.t. y_i w^T x_i >= 1. Solved through the dual
    min_a 0.5 a^T K a - 1^T a, a >= 0, with K = (yX)(yX)^T. GD on log-loss converges to this direction."""
    Z = y[:, None] * X
    K = Z @ Z.T
    n = len(y)
    res = minimize(lambda a: (0.5 * a @ K @ a - a.sum(), K @ a - 1.0), np.zeros(n), jac=True,
                   method="L-BFGS-B", bounds=[(0, None)] * n,
                   options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-10})
    w = Z.T @ res.x
    return w, (Z @ w).min()  # min margin should be ~1 if the solver converged


def max_margin_linf(X, y):
    """max gamma s.t. y_i w^T x_i >= gamma, ||w||_inf <= 1 (an LP). Sign-GD / Adam-like methods are
    known to be biased towards this l_inf geometry; the LP solution need not be unique."""
    Z = y[:, None] * X
    n, d = Z.shape
    c = np.zeros(d + 1)
    c[-1] = -1.0  # maximize gamma
    A_ub = np.hstack([-Z, np.ones((n, 1))])  # gamma - y_i w^T x_i <= 0
    bounds = [(-1, 1)] * d + [(0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), bounds=bounds, method="highs")
    return res.x[:d], res.x[-1]
