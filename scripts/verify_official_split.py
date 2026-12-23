"""Bit-exact check of our rebuilt ILPD split against the authors' release.

Compares the scaled test matrix produced by our replication of the
QML-Liver notebook's split (ilpd_data.official_split) against the
`preprocessed_dataset.npz` shipped in the official repository
(github.com/LauraMDonaire/QML-Liver). A max absolute difference of 0
confirms the split, preprocessing, and scaling were replicated exactly.

Usage:
    python scripts/verify_official_split.py \
        [path/to/qml_liver_official/data/preprocessed_dataset.npz]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ilpd_data import load_clean, official_split, xy

DEFAULT = (Path(__file__).resolve().parent.parent / "data" /
           "qml_liver_official" / "data" / "preprocessed_dataset.npz")


def main() -> int:
    npz_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    if not npz_path.exists():
        print(f"official npz not found at {npz_path}; "
              "clone the official repository first (see data/README.md)")
        return 2
    official = np.load(npz_path, allow_pickle=True)
    X_test_off, y_test_off = official["X_test"], official["y_test"]

    df = load_clean()
    train, test = official_split(df)
    X_tr, _ = xy(train)
    X_te, y_te = xy(test)
    scaler = StandardScaler().fit(X_tr)  # official: fit on full train
    X_te_scaled = scaler.transform(X_te)

    dx = np.abs(X_te_scaled - X_test_off).max()
    dy = np.abs(np.asarray(y_te, dtype=np.int64) - y_test_off).max()
    print(f"test matrix shape: ours {X_te_scaled.shape}, "
          f"official {X_test_off.shape}")
    print(f"max |X_test diff| = {dx}")
    print(f"max |y_test diff| = {dy}")
    ok = X_te_scaled.shape == X_test_off.shape and dx == 0.0 and dy == 0
    print("BIT-EXACT MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
