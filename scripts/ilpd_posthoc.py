"""Post-hoc analyses of the trained ILPD hybrid models.

1. Classical surrogate: fit trig-feature ridge regressions to the trained
   2-qubit layer's <Z> outputs.
     order 1 = separable / mean-field (no cross terms; what a product state
               could represent)
     order 2 = full multilinear trig basis (the exact function class of
               this circuit: 9 features per output)
   Report R^2 and the end-to-end test-metric change when the quantum layer
   is replaced by the surrogate.

2. Finite-shot analysis: replace analytic <Z> with S-shot estimates at
   inference; accuracy/AUC vs S. Plus the binomial test-set noise floor
   and the shot budget required to certify the claimed quantum advantage.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ilpd_data import load_clean, official_split, xy
from ilpd_experiment import build_model, predict_prob, metrics
from qlayer import sampled_z_expectations
from surrogate import TrigSurrogate
from stats_utils import shots_per_expectation_for_delta

RESULTS = Path(__file__).resolve().parent.parent / "results"
SEEDS = [0, 1, 2, 3, 4]
THR = 0.45


def get_data(label="A_official"):
    df = load_clean()
    tr_df, te_df = official_split(df, fix_leak=(label == "B_fixed"))
    X_tr, y_tr = xy(tr_df)
    X_te, y_te = xy(te_df)
    scaler = StandardScaler().fit(X_tr)
    return scaler.transform(X_tr), y_tr, scaler.transform(X_te), y_te


def split_model(model):
    """model is nn.Sequential: trunk(7 modules) + vqc + final linear."""
    mods = list(model.children())
    trunk = torch.nn.Sequential(*mods[:7]).eval()
    vqc = mods[7]
    final = mods[8]
    return trunk, vqc, final


@torch.no_grad()
def forward_with_z(trunk, final, z):
    return torch.sigmoid(final(z).squeeze(-1)).numpy()


def main():
    X_tr, y_tr, X_te, y_te = get_data("A_official")
    out = {"surrogate": [], "shots": {}, "budget": {}}

    rng = torch.Generator().manual_seed(123)
    shots_list = [8, 32, 128, 512, 2048, 8192]
    acc_by_shots = {s: [] for s in shots_list}
    auc_by_shots = {s: [] for s in shots_list}

    for seed in SEEDS:
        model = build_model("hybrid", seed=seed)
        sd = torch.load(RESULTS / f"ilpd_hybrid_A_official_seed{seed}.pt",
                        weights_only=True)
        model.load_state_dict(sd)
        model.eval()
        trunk, vqc, final = split_model(model)

        with torch.no_grad():
            z_tr_in = trunk(torch.tensor(X_tr, dtype=torch.float32))
            z_te_in = trunk(torch.tensor(X_te, dtype=torch.float32))
            q_tr = vqc(z_tr_in).numpy()
            q_te = vqc(z_te_in).numpy()
            prob_analytic = forward_with_z(trunk, final, vqc(z_te_in))
        m_analytic = metrics(y_te, prob_analytic, THR)

        # ---- surrogates
        row = {"seed": seed, "analytic": m_analytic}
        for order, name in [(1, "meanfield_order1"), (2, "trig_order2")]:
            sur = TrigSurrogate(scale=1.0, max_order=order)
            sur.fit(z_tr_in.numpy(), q_tr)
            pred_te = sur.predict(z_te_in.numpy())
            r2 = sur.r2(z_te_in.numpy(), q_te)
            prob_sur = forward_with_z(
                trunk, final, torch.tensor(pred_te, dtype=torch.float32))
            m_sur = metrics(y_te, prob_sur, THR)
            row[name] = {
                "r2_test": [float(v) for v in r2],
                "max_abs_err": float(np.abs(pred_te - q_te).max()),
                "metrics": m_sur,
                "acc_delta_vs_analytic": float(m_sur["acc"] - m_analytic["acc"]),
                "n_surrogate_features": sur.n_features,
            }
        out["surrogate"].append(row)
        print(f"seed{seed}: analytic acc={m_analytic['acc']:.4f} | "
              f"order1 R2={np.min(row['meanfield_order1']['r2_test']):.4f} "
              f"acc={row['meanfield_order1']['metrics']['acc']:.4f} | "
              f"order2 R2={np.min(row['trig_order2']['r2_test']):.6f} "
              f"maxerr={row['trig_order2']['max_abs_err']:.2e} "
              f"acc={row['trig_order2']['metrics']['acc']:.4f}")

        # ---- finite shots (inference-time readout noise)
        with torch.no_grad():
            state = vqc.forward_state(z_te_in)
        for s in shots_list:
            for rep in range(10):
                z_noisy = sampled_z_expectations(state, 2, s, generator=rng)
                prob = forward_with_z(trunk, final, z_noisy)
                acc_by_shots[s].append(float(((prob > THR).astype(int) == y_te).mean()))
                auc_by_shots[s].append(float(roc_auc_score(y_te, prob)))

    for s in shots_list:
        out["shots"][s] = {
            "acc_mean": float(np.mean(acc_by_shots[s])),
            "acc_sd": float(np.std(acc_by_shots[s])),
            "auc_mean": float(np.mean(auc_by_shots[s])),
            "auc_sd": float(np.std(auc_by_shots[s])),
        }
        print(f"shots={s:5d}: acc={out['shots'][s]['acc_mean']:.4f}"
              f"±{out['shots'][s]['acc_sd']:.4f} "
              f"auc={out['shots'][s]['auc_mean']:.4f}±{out['shots'][s]['auc_sd']:.4f}")

    # ---- shot/test budget to certify deltas, n_test = 146
    for delta in (0.01, 0.03, 0.05):
        b = shots_per_expectation_for_delta(delta, n_test=len(y_te),
                                            n_expectations=2)
        out["budget"][f"delta_{delta}"] = {
            "se_accuracy_testset": float(b["se_accuracy_testset"]),
            "delta_in_se_units": float(b["delta_in_se_units"]),
            "n_test_for_80pct_power": int(b["n_test_for_delta_80pct_power"]),
            "shots_per_expectation": b["shots_per_expectation"].tolist(),
            "eps_grid": b["eps_grid"].tolist(),
        }
        print(f"delta={delta:.2f}: test-set SE={b['se_accuracy_testset']:.4f} "
              f"(delta = {b['delta_in_se_units']:.2f} SE), "
              f"n_test for 80% power = {b['n_test_for_delta_80pct_power']}")

    with open(RESULTS / "ilpd_posthoc.json", "w") as f:
        json.dump(out, f, indent=1)
    print("saved", RESULTS / "ilpd_posthoc.json")


if __name__ == "__main__":
    main()
