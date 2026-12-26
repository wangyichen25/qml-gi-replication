"""Post-hoc analyses of trained FQDN (WCE) models: classical surrogate of
the two 4-qubit layers, and finite-shot analysis.

Usage: python wce_posthoc.py <features_npz> [--layers 1] [--seeds 5]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wce_experiment import load_features, make_splits, DualModel
import wce_experiment
from qlayer import sampled_z_expectations
from surrogate import TrigSurrogate
from stats_utils import shots_per_expectation_for_delta

RESULTS = Path(__file__).resolve().parent.parent / "results"


@torch.no_grad()
def branch_inputs(model, X1, X2):
    return model.b1.pre_mid(X1), model.b2.pre_mid(X2)


@torch.no_grad()
def head_logits(model, q1, q2):
    return model.fc(torch.cat([q1, q2], dim=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--kind", default="fqdn",
                    help="fqdn or fqdn_bounded (model files to load)")
    ap.add_argument("--enc-scale", type=float, default=2 * np.pi)
    ap.add_argument("--deduplicated", action="store_true")
    args = ap.parse_args()
    global RESULTS
    if args.deduplicated: RESULTS = RESULTS / "deduplicated"
    wce_experiment.N_VQC_LAYERS = args.layers
    wce_experiment.ENC_SCALE = args.enc_scale

    F1, F2, labels, splits, class_names = load_features(args.npz)
    tr, va, te = make_splits(labels, splits)
    X1 = torch.tensor(F1, dtype=torch.float32)
    X2 = torch.tensor(F2, dtype=torch.float32)
    y_te = labels[te]

    out = {"surrogate": [], "shots": {}, "budget": {}}
    shots_list = [8, 32, 128, 512, 2048, 8192]
    acc_by_shots = {s: [] for s in shots_list}
    rng = torch.Generator().manual_seed(321)

    for seed in range(args.seeds):
        model = DualModel(args.kind.replace("fqdn", "vqc"),
                          F1.shape[1], F2.shape[1], seed)
        sd = torch.load(RESULTS / f"wce_{args.kind}_L{args.layers}_seed{seed}.pt",
                        weights_only=True)
        model.load_state_dict(sd)
        model.eval()

        z1_tr, z2_tr = branch_inputs(model, X1[tr], X2[tr])
        z1_te, z2_te = branch_inputs(model, X1[te], X2[te])
        with torch.no_grad():
            q1_tr, q2_tr = model.b1.mid(z1_tr), model.b2.mid(z2_tr)
            q1_te, q2_te = model.b1.mid(z1_te), model.b2.mid(z2_te)
            acc_analytic = float(
                (head_logits(model, q1_te, q2_te).argmax(-1).numpy() == y_te).mean())

        row = {"seed": seed, "acc_analytic": acc_analytic}
        for order in (2, 3, 4):
            preds, r2s, errs = [], [], []
            for (ztr, qtr, zte, qte) in [(z1_tr, q1_tr, z1_te, q1_te),
                                         (z2_tr, q2_tr, z2_te, q2_te)]:
                s = TrigSurrogate(scale=args.enc_scale, max_order=order)
                s.fit(ztr.numpy(), qtr.numpy())
                preds.append(torch.tensor(s.predict(zte.numpy()),
                                          dtype=torch.float32))
                r2s.append(float(s.r2(zte.numpy(), qte.numpy()).min()))
                errs.append(float(np.abs(s.predict(zte.numpy()) - qte.numpy()).max()))
            acc_sur = float(
                (head_logits(model, preds[0], preds[1]).argmax(-1).numpy() == y_te).mean())
            row[f"order{order}"] = {
                "min_r2": min(r2s), "max_abs_err": max(errs),
                "acc": acc_sur, "acc_delta": acc_sur - acc_analytic,
            }
            print(f"seed{seed} order{order}: min_r2={min(r2s):.6f} "
                  f"maxerr={max(errs):.2e} acc={acc_sur:.4f} "
                  f"(delta {acc_sur - acc_analytic:+.4f})")
        out["surrogate"].append(row)

        with torch.no_grad():
            st1 = model.b1.mid.forward_state(z1_te)
            st2 = model.b2.mid.forward_state(z2_te)
        for s in shots_list:
            for rep in range(5):
                q1n = sampled_z_expectations(st1, 4, s, generator=rng)
                q2n = sampled_z_expectations(st2, 4, s, generator=rng)
                acc = float((head_logits(model, q1n, q2n).argmax(-1).numpy()
                             == y_te).mean())
                acc_by_shots[s].append(acc)

    for s in shots_list:
        out["shots"][s] = {"acc_mean": float(np.mean(acc_by_shots[s])),
                           "acc_sd": float(np.std(acc_by_shots[s]))}
        print(f"shots={s:5d}: acc={out['shots'][s]['acc_mean']:.4f}"
              f"±{out['shots'][s]['acc_sd']:.4f}")

    for delta in (0.0075, 0.01, 0.02):
        b = shots_per_expectation_for_delta(delta, n_test=len(y_te),
                                            n_expectations=8)
        out["budget"][f"delta_{delta}"] = {
            "se_accuracy_testset": float(b["se_accuracy_testset"]),
            "delta_in_se_units": float(b["delta_in_se_units"]),
            "n_test_for_80pct_power": int(b["n_test_for_delta_80pct_power"]),
        }
        print(f"delta={delta}: test SE={b['se_accuracy_testset']:.4f} "
              f"({b['delta_in_se_units']:.2f} SE), n_test for 80% power = "
              f"{b['n_test_for_delta_80pct_power']}")

    out_path = RESULTS / f"wce_posthoc_{args.kind}_L{args.layers}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
