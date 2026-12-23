"""Classical surrogates for shallow angle-encoded VQC layers.

For a product angle encoding U(x) = ⊗_j RX(s·x_j) followed by a shallow
variational block, each readout <Z_i(x)> is a low-degree trigonometric
polynomial in the encoded angles (each input appears in exactly one
single-qubit rotation, so the function is multilinear in
{1, cos(s·x_j), sin(s·x_j)}; entanglement only populates cross terms within
the readout lightcone). A ridge regression on those trig features is
therefore an exact-in-principle classical surrogate — the practical question
is only how many interaction orders are needed.

fit_trig_surrogate returns the fitted surrogate plus R^2 per output, so the
claim "the quantum layer computes something classically available" can be
quantified.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import torch
from sklearn.linear_model import Ridge


def trig_features(x: np.ndarray, scale: float, max_order: int = 2) -> np.ndarray:
    """x: (N, n) raw inputs. Returns multilinear trig feature matrix.

    Basis per coordinate: {1, cos(s x_j), sin(s x_j)}. Features are products
    over subsets of coordinates of size <= max_order, picking cos or sin for
    each chosen coordinate.
    """
    N, n = x.shape
    c = np.cos(scale * x)
    s = np.sin(scale * x)
    feats = [np.ones((N, 1))]
    # order 1
    feats.append(c)
    feats.append(s)
    # higher orders
    for order in range(2, max_order + 1):
        for subset in combinations(range(n), order):
            # all cos/sin assignments over the subset
            blocks = [(c[:, [j]], s[:, [j]]) for j in subset]
            prods = [np.ones((N, 1))]
            for cb, sb in blocks:
                prods = [p * cb for p in prods] + [p * sb for p in prods]
            feats.extend(prods)
    return np.concatenate(feats, axis=1)


class TrigSurrogate:
    def __init__(self, scale: float, max_order: int = 2, alpha: float = 1e-6):
        self.scale = scale
        self.max_order = max_order
        self.alpha = alpha
        self.model = None

    def fit(self, x: np.ndarray, y: np.ndarray):
        X = trig_features(x, self.scale, self.max_order)
        self.model = Ridge(alpha=self.alpha, fit_intercept=False)
        self.model.fit(X, y)
        pred = self.model.predict(X)
        ss_res = ((y - pred) ** 2).sum(0)
        ss_tot = ((y - y.mean(0)) ** 2).sum(0) + 1e-12
        self.train_r2 = 1 - ss_res / ss_tot
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(trig_features(x, self.scale, self.max_order))

    def r2(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        pred = self.predict(x)
        ss_res = ((y - pred) ** 2).sum(0)
        ss_tot = ((y - y.mean(0)) ** 2).sum(0) + 1e-12
        return 1 - ss_res / ss_tot

    @property
    def n_features(self):
        return self.model.coef_.shape[1] if self.model is not None else None


def fit_surrogate_to_layer(vqc_layer, x_train: np.ndarray, x_test: np.ndarray,
                           max_order: int = 2) -> dict:
    """Fit a TrigSurrogate to a trained VQCLayer; report fidelity."""
    with torch.no_grad():
        y_train = vqc_layer(torch.tensor(x_train, dtype=torch.float32)).numpy()
        y_test = vqc_layer(torch.tensor(x_test, dtype=torch.float32)).numpy()
    sur = TrigSurrogate(scale=vqc_layer.encoding_scale, max_order=max_order)
    sur.fit(x_train, y_train)
    return {
        "surrogate": sur,
        "r2_train": sur.train_r2,
        "r2_test": sur.r2(x_test, y_test),
        "max_abs_err_test": np.abs(sur.predict(x_test) - y_test).max(),
        "n_params": int(np.prod(sur.model.coef_.shape)),
    }
