"""Re-evaluation of QML-Liver (Donaire et al., EAAI 2026) on ILPD.

Arms (identical trunk 10->256->128->2 with dropout 0.3; identical loss,
optimizer, schedule, early stopping; only the 2-d head differs):

  hybrid       Dense(2) -> VQC(2 qubits, AngleEmbedding RX, 4 BasicEntangler
               layers, <Z> readout; exact statevector) -> Dense(1) sigmoid
               [the paper's model, 8 quantum params]
  direct       Dense(2) -> Dense(1) sigmoid  (quantum layer deleted)
  tanh-head    Dense(2) -> Linear(2,2)+tanh -> Dense(1)   (6 params vs 8)
  cos-head     Dense(2) -> cos(Wx+b), 2->2 -> Dense(1)    (6 params, RFF-like)

Protocols:
  A  verbatim official split (leaky, balanced, 19 hard rows removed),
     threshold 0.45  — does 84% / AUC 0.91 reproduce, and does any
     classical head differ?
  B  same split with the leakage fixed (intended split), same curation.
  C  clean: drop duplicate rows, repeated stratified 5-fold CV on all
     data, threshold 0.5, pooled out-of-fold predictions.
     + plain classical baselines (logistic regression, HistGB).

Note on the paper's loss: Keras BinaryFocalCrossentropy ignores `alpha`
unless apply_class_balancing=True (default False), so the official model
effectively used unweighted focal loss (gamma=1) plus class_weight sample
weighting. We replicate that actual behaviour.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ilpd_data import load_clean, official_split, xy
from qlayer import VQCLayer
from stats_utils import paired_bootstrap_delta, delong_test, auc_ci_delong

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)
torch.set_num_threads(4)


# ------------------------------------------------------------------ model

class CosHead(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.lin = nn.Linear(2, 2)
        with torch.no_grad():
            self.lin.weight.copy_(torch.randn(2, 2, generator=g))
            self.lin.bias.copy_(2 * math.pi * torch.rand(2, generator=g))

    def forward(self, x):
        return torch.cos(self.lin(x))


class TanhHead(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.lin = nn.Linear(2, 2)

    def forward(self, x):
        return torch.tanh(self.lin(x))


def build_model(head: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    trunk = [nn.Linear(10, 256), nn.ReLU(), nn.Dropout(0.3),
             nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
             nn.Linear(128, 2)]
    if head == "hybrid":
        mid = [VQCLayer(2, 4, encoding_gate="rx", encoding_scale=1.0,
                        ansatz="basic", seed=seed)]
    elif head == "direct":
        mid = []
    elif head == "tanh":
        mid = [TanhHead(seed)]
    elif head == "cos":
        mid = [CosHead(seed)]
    else:
        raise ValueError(head)
    layers = trunk + mid + [nn.Linear(2, 1)]
    model = nn.Sequential(*layers)
    # Keras glorot_uniform for the dense layers, zero bias
    for m in model:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return model


def focal_loss(logits, y, gamma=1.0, sample_w=None):
    """Binary focal CE matching Keras with apply_class_balancing=False."""
    p = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
    pt = torch.where(y > 0.5, p, 1 - p)
    loss = -((1 - pt) ** gamma) * torch.log(pt)
    if sample_w is not None:
        loss = loss * sample_w
    return loss.mean()


def train_model(model, X_tr, y_tr, X_val, y_val, class_w, epochs=100,
                batch=32, patience=10, lr=1e-3, seed=0):
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)
    sw = torch.tensor([class_w[int(c)] for c in y_tr], dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    best_val, best_state, wait = np.inf, None, 0
    n = len(Xt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            out = model(Xt[idx]).squeeze(-1)
            loss = focal_loss(out, yt[idx], sample_w=sw[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = focal_loss(model(Xv).squeeze(-1), yv).item()
        if vloss < best_val - 1e-6:
            best_val, wait = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_prob(model, X):
    p = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32)).squeeze(-1))
    return p.numpy()


def metrics(y, prob, thr):
    pred = (prob > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "acc": (tp + tn) / len(y),
        "f1": f1_score(y, pred),
        "sens": tp / (tp + fn),
        "spec": tn / (tn + fp),
        "auc": roc_auc_score(y, prob),
    }


def smoothed_class_weights(y, alpha=0.7):
    w = compute_class_weight("balanced", classes=np.unique(y), y=y)
    return {i: 1 + alpha * (wi - 1) for i, wi in enumerate(w)}


# -------------------------------------------------------------- protocols

HEADS = ["hybrid", "direct", "tanh", "cos"]


def run_split_protocol(train_df, test_df, label, thr, seeds=(0, 1, 2, 3, 4)):
    """Train every arm on a fixed train/test split, several seeds."""
    X_tr_all, y_tr_all = xy(train_df)
    X_te, y_te = xy(test_df)
    # Keras validation_split=0.25 takes the LAST 25% without shuffling
    n_val = int(round(0.25 * len(X_tr_all)))
    X_tr, X_val = X_tr_all[:-n_val], X_tr_all[-n_val:]
    y_tr, y_val = y_tr_all[:-n_val], y_tr_all[-n_val:]
    scaler = StandardScaler().fit(X_tr_all)          # official: fit on full train
    X_tr_s, X_val_s, X_te_s = (scaler.transform(a) for a in (X_tr, X_val, X_te))
    class_w = smoothed_class_weights(y_tr_all)
    out = {"label": label, "threshold": thr, "n_test": len(y_te), "arms": {}}
    probs_by_arm = {}
    for head in HEADS:
        per_seed, probs = [], []
        for s in seeds:
            model = build_model(head, seed=s)
            model = train_model(model, X_tr_s, y_tr, X_val_s, y_val, class_w,
                                seed=s)
            prob = predict_prob(model, X_te_s)
            per_seed.append(metrics(y_te, prob, thr))
            probs.append(prob)
            if head == "hybrid":
                torch.save(model.state_dict(),
                           RESULTS / f"ilpd_hybrid_{label}_seed{s}.pt")
        agg = {k: (float(np.mean([m[k] for m in per_seed])),
                   float(np.std([m[k] for m in per_seed])))
               for k in per_seed[0]}
        out["arms"][head] = {"per_seed": per_seed, "mean_sd": agg}
        probs_by_arm[head] = np.mean(probs, axis=0)  # seed-averaged probs
        print(f"  [{label}] {head:7s} " +
              " ".join(f"{k}={v[0]:.3f}±{v[1]:.3f}" for k, v in agg.items()))
    # paired comparisons of seed-averaged models, hybrid vs each classical
    comp = {}
    for head in HEADS[1:]:
        d = delong_test(y_te, probs_by_arm["hybrid"], probs_by_arm[head])
        ca = (probs_by_arm["hybrid"] > thr).astype(int) == y_te
        cb = (probs_by_arm[head] > thr).astype(int) == y_te
        bb = paired_bootstrap_delta(ca, cb)
        comp[head] = {"delong": {k: float(v) for k, v in d.items()},
                      "acc_boot": {k: float(v) for k, v in bb.items()}}
    out["hybrid_vs"] = comp
    out["probs"] = {h: p.tolist() for h, p in probs_by_arm.items()}
    out["y_test"] = y_te.tolist()
    return out


def run_cv_protocol(n_repeats=5, thr=0.5, seed0=100):
    """Clean protocol: dedup, repeated stratified 5-fold, pooled OOF."""
    df = load_clean().drop_duplicates().reset_index(drop=True)
    X, y = xy(df)
    out = {"label": "clean_cv", "threshold": thr, "n": len(y), "arms": {}}
    oof_by_arm = {h: [] for h in HEADS}
    test_ids = []
    fold_metrics = {h: [] for h in HEADS}
    sk_models = {
        "logreg": lambda: LogisticRegression(max_iter=5000, class_weight="balanced"),
        "histgb": lambda: HistGradientBoostingClassifier(max_depth=3, random_state=0),
    }
    oof_sk = {m: [] for m in sk_models}
    fold_sk = {m: [] for m in sk_models}
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed0 + rep)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            scaler = StandardScaler().fit(X[tr])
            X_tr_s, X_te_s = scaler.transform(X[tr]), scaler.transform(X[te])
            # inner val split for early stopping (last 25% of the fold's train)
            n_val = int(round(0.25 * len(tr)))
            class_w = smoothed_class_weights(y[tr])
            if rep == 0 and fold == 0:
                print(f"  CV fold sizes: train={len(tr)} test={len(te)}")
            test_ids.append(te)
            for head in HEADS:
                model = build_model(head, seed=seed0 + rep * 5 + fold)
                model = train_model(model, X_tr_s[:-n_val], y[tr][:-n_val],
                                    X_tr_s[-n_val:], y[tr][-n_val:], class_w,
                                    seed=seed0 + rep * 5 + fold)
                prob = predict_prob(model, X_te_s)
                oof_by_arm[head].append(prob)
                fold_metrics[head].append(metrics(y[te], prob, thr))
            for name, mk in sk_models.items():
                clf = mk().fit(X_tr_s, y[tr])
                prob = clf.predict_proba(X_te_s)[:, 1]
                oof_sk[name].append(prob)
                fold_sk[name].append(metrics(y[te], prob, thr))
        print(f"  CV repeat {rep + 1}/{n_repeats} done", flush=True)
    # Resample unique deduplicated rows within outcome strata. All repeats
    # and all models share a row weight. Inference is conditional on fits.
    ids = np.concatenate(test_ids)
    n = len(y)
    order = ids.reshape(n_repeats, n).argsort(axis=1)
    assert np.array_equal(np.take_along_axis(ids.reshape(n_repeats,n), order, 1),
                          np.tile(np.arange(n), (n_repeats,1)))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(20261225)
    def weights(k):
        return rng.multinomial(k, np.ones(k)/k, 10000)/k
    w, v = weights(len(pos)), weights(len(neg))
    out["bootstrap"] = dict(seed=20261225, draws=10000, repeats=n_repeats,
                            unit="deduplicated record", stratified=True,
                            interval="percentile, conditional on fitted predictions")
    def interval(point, draws):
        lo, hi = np.quantile(draws, [.025,.975])
        return dict(delta=float(point), ci_lo=float(lo), ci_hi=float(hi))
    comp = {}
    for name, parts in {**oof_by_arm, **oof_sk}.items():
        folds = {**fold_metrics, **fold_sk}[name]
        agg = {k: [float(np.mean([m[k] for m in folds])),
                   float(np.std([m[k] for m in folds]))] for k in folds[0]}
        pool = np.concatenate(parts)
        a = np.take_along_axis(pool.reshape(n_repeats,n), order, axis=1)
        # Mean concordance over every repeat pair yields the pooled AUC.
        diff = a[:,pos,None,None] - a[None,None,:,neg]
        concordance = ((diff > 0) + .5*(diff == 0)).mean(axis=(0,2))
        acc = ((a > thr) == y).mean(axis=0)
        auc_draws = ((w @ concordance)*v).sum(axis=1)
        acc_draws = (len(pos)*(w @ acc[pos]) + len(neg)*(v @ acc[neg]))/n
        pooled = metrics(y[ids], pool, thr)
        assert np.isclose(pooled["auc"], concordance.mean())
        assert np.isclose(pooled["acc"], acc.mean())
        bounds = interval(pooled["auc"], auc_draws)
        bounds["auc"] = bounds.pop("delta")
        out["arms"][name] = dict(fold_mean_sd=agg, pooled_auc=bounds, pooled=pooled)
        if name == "hybrid":
            ref, ra, rc = pooled, auc_draws, acc_draws
        else:
            comp[name] = dict(auc_boot=interval(ref["auc"]-pooled["auc"], ra-auc_draws),
                              acc_boot=interval(ref["acc"]-pooled["acc"], rc-acc_draws))
    out["hybrid_vs"] = comp
    return out


def main():
    results = {}
    df = load_clean()

    print("=== Protocol A: verbatim official split (leaky), thr=0.45 ===")
    tr, te = official_split(df)
    results["A_official"] = run_split_protocol(tr, te, "A_official", thr=0.45)

    print("=== Protocol B: leak-fixed split, same curation, thr=0.45 ===")
    tr, te = official_split(df, fix_leak=True)
    results["B_fixed"] = run_split_protocol(tr, te, "B_fixed", thr=0.45)

    print("=== Protocol C: clean repeated 5-fold CV, thr=0.5 ===")
    results["C_clean_cv"] = run_cv_protocol()

    with open(RESULTS / "ilpd_results.json", "w") as f:
        json.dump(results, f, indent=1)
    print("saved", RESULTS / "ilpd_results.json")


if __name__ == "__main__":
    main()
