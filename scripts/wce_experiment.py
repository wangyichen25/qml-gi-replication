"""Re-evaluation of FQDN (Marzoug et al., BioMedInformatics 2025) on the
WCE Curated Colon Disease Dataset.

All arms share identical frozen MobileNetV2 + EfficientNetB0 features
(cached by wce_extract_features.py) and identical training protocol
(AdamW 1e-4, batch 32, <=100 epochs, early stopping patience 30 on val
loss, cross-entropy). Only the 4-d head differs:

  fqdn        Linear(1280->4) per backbone -> 4-qubit VQC per backbone
              (RX(2*pi*x) encoding, RX RY RZ rotations + CNOT ring,
              exact statevector) -> concat(8) -> Linear(8->4)
  identity    same but VQC deleted (concat of the two 4-d projections)
  tanh        VQC replaced by Linear(4,4)+tanh   (20 params vs 12)
  cos         VQC replaced by fixed random cos(Wx+b) (RFF-like, 0 trainable)
  fusion2560  the paper's classical baseline: concat raw 2560-d features
              -> Linear(2560->1024) ReLU -> Linear(1024->4)  (~2.6M params;
              the paper's exact head is not stated, 2.77M trainable)

Reconstruction choices:
  * number of VQC layers L: not stated -> default 1, sensitivity run with 2
  * FCN after fusion: not stated -> Linear(8->4)
  * split assignment: not stated -> stratified 800/500/200 per class, seed 0
    (or the dataset's own split folders if present). Use run_endoscopy.sh
    for the corrected analysis, which removes duplicate images before fitting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qlayer import VQCLayer
from stats_utils import paired_bootstrap_delta, mcnemar_test

RESULTS = Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)
torch.set_num_threads(4)


# ------------------------------------------------------------------ data

def load_features(npz_path):
    z = np.load(npz_path, allow_pickle=False)
    f1, f2 = z["mobilenetv2"], z["efficientnetb0"]
    labels, splits = z["labels"], z["splits"]
    class_names = [str(c) for c in z["class_names"]]
    return f1, f2, labels, splits, class_names


def make_splits(labels, splits, seed=0):
    """Return train/val/test index arrays.

    If the cached features carry real split folders, use them; otherwise
    stratified 800/500/200 per class (the paper's counts), seed fixed.
    """
    names = set(np.unique(splits).tolist())
    if {"train", "test"} <= names:
        val_name = "val" if "val" in names else ("valid" if "valid" in names else None)
        tr = np.where(splits == "train")[0]
        te = np.where(splits == "test")[0]
        if val_name:
            va = np.where(splits == val_name)[0]
        else:  # carve paper-sized val (500/class) out of train
            rng = np.random.default_rng(seed)
            va = []
            for c in np.unique(labels):
                idx = tr[labels[tr] == c]
                va.append(rng.choice(idx, size=min(500, len(idx) // 4), replace=False))
            va = np.concatenate(va)
            tr = np.setdiff1d(tr, va)
        return tr, va, te
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        tr.append(idx[:800]); va.append(idx[800:1300]); te.append(idx[1300:1500])
    return (np.concatenate(tr), np.concatenate(va), np.concatenate(te))


# ------------------------------------------------------------------ model

class BranchHead(nn.Module):
    """Linear(1280->4) followed by an optional 4-d nonlinearity."""

    def __init__(self, in_dim, kind, seed):
        super().__init__()
        self.proj = nn.Linear(in_dim, 4)
        nn.init.xavier_uniform_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.kind = kind
        self.bound = kind.endswith("_bounded")
        kind = kind.removesuffix("_bounded")
        if kind == "vqc":
            self.mid = VQCLayer(4, n_layers=N_VQC_LAYERS, encoding_gate="rx",
                                encoding_scale=ENC_SCALE, entangle="ring",
                                ansatz="rxryrz", seed=seed)
        elif kind == "tanh":
            lin = nn.Linear(4, 4)
            nn.init.xavier_uniform_(lin.weight); nn.init.zeros_(lin.bias)
            self.mid = nn.Sequential(lin, nn.Tanh())
        elif kind == "cos":
            g = torch.Generator().manual_seed(seed)
            lin = nn.Linear(4, 4)
            with torch.no_grad():
                lin.weight.copy_(torch.randn(4, 4, generator=g))
                lin.bias.copy_(2 * np.pi * torch.rand(4, generator=g))
            for p in lin.parameters():
                p.requires_grad_(False)
            self.mid = CosWrap(lin)
        elif kind == "identity":
            self.mid = nn.Identity()
        else:
            raise ValueError(kind)

    def pre_mid(self, x):
        h = self.proj(x)
        if self.bound:
            # the paper states RX(2*pi*x') on x' = Wx+b with no bounding;
            # different real values can encode the same angle. This variant
            # adds tanh before encoding as a sensitivity analysis.
            h = torch.tanh(h)
        return h

    def forward(self, x):
        return self.mid(self.pre_mid(x))


class CosWrap(nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.lin = lin

    def forward(self, x):
        return torch.cos(self.lin(x))


class DualModel(nn.Module):
    def __init__(self, kind, d1, d2, seed):
        super().__init__()
        self.b1 = BranchHead(d1, kind, seed)
        self.b2 = BranchHead(d2, kind, seed + 10_000)
        self.fc = nn.Linear(8, 4)
        nn.init.xavier_uniform_(self.fc.weight); nn.init.zeros_(self.fc.bias)

    def forward(self, x1, x2):
        return self.fc(torch.cat([self.b1(x1), self.b2(x2)], dim=-1))


class Fusion2560(nn.Module):
    def __init__(self, d1, d2, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(d1 + d2, 1024), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(1024, 4))
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x1, x2):
        return self.net(torch.cat([x1, x2], dim=-1))


N_VQC_LAYERS = 1  # paper does not state depth; overridden by --layers
ENC_SCALE = 2 * np.pi  # paper Eq.14; overridden by --enc-scale


# --------------------------------------------------------------- training

def train_eval(kind, F1, F2, labels, tr, va, te, seed, epochs=100, batch=32,
               patience=30, lr=1e-4):
    torch.manual_seed(seed)
    d1, d2 = F1.shape[1], F2.shape[1]
    model = Fusion2560(d1, d2, seed) if kind == "fusion2560" \
        else DualModel(kind, d1, d2, seed)
    X1 = torch.tensor(F1, dtype=torch.float32)
    X2 = torch.tensor(F2, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    best_val, best_state, wait = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=g)
        for i in range(0, len(tr), batch):
            idx = tr[perm[i:i + batch].numpy()]
            opt.zero_grad()
            out = model(X1[idx], X2[idx])
            loss = lossf(out, y[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = lossf(model(X1[va], X2[va]), y[va]).item()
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
    with torch.no_grad():
        logits = model(X1[te], X2[te])
        pred = logits.argmax(-1).numpy()
        val_logits = model(X1[va], X2[va])
        val_pred = val_logits.argmax(-1).numpy()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {
        "test_acc": float((pred == labels[te]).mean()),
        "val_acc": float((val_pred == labels[va]).mean()),
        "test_f1_macro": float(f1_score(labels[te], pred, average="macro")),
        "stopped_epoch": ep + 1,
        "n_trainable": n_trainable,
        "pred": pred.tolist(),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--arms", default="fqdn,identity,tanh,cos,fusion2560")
    ap.add_argument("--enc-scale", type=float, default=2 * np.pi)
    args = ap.parse_args()
    global N_VQC_LAYERS, ENC_SCALE
    N_VQC_LAYERS = args.layers
    ENC_SCALE = args.enc_scale

    F1, F2, labels, splits, class_names = load_features(args.npz)
    tr, va, te = make_splits(labels, splits)
    print(f"classes={class_names} train={len(tr)} val={len(va)} test={len(te)}")

    arms = args.arms.split(",")
    results = {"class_names": class_names, "n_vqc_layers": N_VQC_LAYERS,
               "splits": {"train": len(tr), "val": len(va), "test": len(te)},
               "y_test": labels[te].tolist(), "arms": {}}
    preds_by_arm = {}
    for kind in arms:
        per_seed = []
        preds = []
        for s in range(args.seeds):
            inner = kind.replace("fqdn", "vqc")
            model, m = train_eval(inner, F1, F2, labels, tr, va, te, seed=s)
            per_seed.append(m)
            preds.append(np.array(m["pred"]))
            if kind.startswith("fqdn"):
                torch.save(model.state_dict(),
                           RESULTS / f"wce_{kind}_L{N_VQC_LAYERS}_seed{s}.pt")
            print(f"  {kind:10s} seed{s}: test={m['test_acc']:.4f} "
                  f"val={m['val_acc']:.4f} ep={m['stopped_epoch']} "
                  f"params={m['n_trainable']}")
        accs = [m["test_acc"] for m in per_seed]
        results["arms"][kind] = {
            "per_seed": [{k: v for k, v in m.items() if k != "pred"}
                         for m in per_seed],
            "test_acc_mean": float(np.mean(accs)),
            "test_acc_sd": float(np.std(accs)),
        }
        # majority-vote-free: keep per-seed preds for paired tests
        preds_by_arm[kind] = preds
        print(f"  {kind:10s} MEAN test_acc {np.mean(accs)*100:.2f} ± {np.std(accs)*100:.2f}")

    # paired comparisons arms[0] vs each other arm: per-seed paired deltas
    y_te = labels[te]
    ref = arms[0]
    comp = {}
    for other in arms[1:]:
        boots, mcn = [], []
        for s in range(args.seeds):
            ca = preds_by_arm[ref][s] == y_te
            cb = preds_by_arm[other][s] == y_te
            boots.append(paired_bootstrap_delta(ca, cb, seed=s))
            mcn.append(mcnemar_test(ca, cb))
        comp[other] = {
            "delta_mean": float(np.mean([b["delta"] for b in boots])),
            "per_seed_boot": [{k: float(v) for k, v in b.items()} for b in boots],
            "per_seed_mcnemar": mcn,
        }
        print(f"  {ref} - {other}: mean delta "
              f"{comp[other]['delta_mean']*100:+.2f} pp; per-seed 95% CIs "
              + ", ".join(f"[{b['ci_lo']*100:+.2f},{b['ci_hi']*100:+.2f}]"
                          for b in boots))
    results["fqdn_vs"] = comp
    results["preds"] = {k: [p.tolist() for p in v] for k, v in preds_by_arm.items()}

    tag = args.tag or f"L{N_VQC_LAYERS}"
    out = RESULTS / f"wce_results_{tag}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
