"""ILPD loading + exact replication of the QML-Liver (Donaire 2026) split.

The official notebook (github.com/LauraMDonaire/QML-Liver,
model-notebook/model_with_2_qubits.ipynb, cell 2) builds its test set by

  1. sampling a class-balanced test frame (83 sick + 83 healthy,
     random_state=42),
  2. dropping 19 hard-coded row positions ("consistently misclassified"),
  3. train = df_cleaned.drop(test.index)  # <-- BUG: test.index is a
     RangeIndex 0..146 after reset_index(drop=True), NOT the original
     indices of the sampled rows. This drops the first 147 rows of the
     ORIGINAL dataframe, so most sampled test rows stay in training.

quantify_leakage() measures the resulting train/test overlap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "data" / "ilpd" / "Indian Liver Patient Dataset (ILPD).csv"
COLS = ["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB",
        "A/G", "Sickness"]
DROP_IDX = [3, 31, 35, 89, 104, 106, 114, 115, 116, 124, 130, 132, 135, 139,
            143, 150, 151, 157, 161]


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(CSV, header=None, names=COLS)
    df = df.copy()
    # Official code: Male=0, Female=1 (paper text says the opposite; the
    # code is what produced the published numbers).
    df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
    df["Sickness"] = df["Sickness"].replace(2, 0)
    df["A/G"] = df["A/G"].fillna(df["A/G"].mean())
    return df


def official_split(df: pd.DataFrame | None = None, fix_leak: bool = False,
                   keep_dropped: bool = False):
    """Replicate the notebook's split verbatim (including its bugs).

    fix_leak=True     drops the actually-sampled rows from train (what the
                      code presumably intended) instead of rows 0..146.
    keep_dropped=True skips the removal of the 19 'hard' test rows.
    Returns (train_df, test_df).
    """
    if df is None:
        df = load_clean()
    pos = df[df["Sickness"] == 1]
    neg = df[df["Sickness"] == 0]
    n_test = min(len(pos), len(neg)) // 2
    test_pos = pos.sample(n=n_test, random_state=42)
    test_neg = neg.sample(n=n_test, random_state=42)
    test = pd.concat([test_pos, test_neg])
    sampled_original_idx = test.index.to_numpy()
    test = test.reset_index(drop=True)
    if not keep_dropped:
        kept_mask = ~test.index.isin(DROP_IDX)
        sampled_original_idx = sampled_original_idx[kept_mask]
        test = test.drop(DROP_IDX, errors="ignore").reset_index(drop=True)
    if fix_leak:
        train = df.drop(index=sampled_original_idx).reset_index(drop=True)
    else:
        train = df.drop(test.index).reset_index(drop=True)  # notebook verbatim
    test = test.drop_duplicates().reset_index(drop=True)
    train = train.drop_duplicates().reset_index(drop=True)
    return train, test


def quantify_leakage(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Count test rows whose full feature+label vector occurs in train."""
    key_cols = COLS
    train_keys = set(map(tuple, train[key_cols].round(6).to_numpy()))
    test_keys = list(map(tuple, test[key_cols].round(6).to_numpy()))
    leaked = sum(k in train_keys for k in test_keys)
    return {"n_test": len(test_keys), "n_leaked": leaked,
            "frac_leaked": leaked / len(test_keys)}


def xy(frame: pd.DataFrame):
    X = frame.drop(columns=["Sickness"]).to_numpy(dtype=np.float64)
    y = frame["Sickness"].to_numpy(dtype=np.int64)
    return X, y


if __name__ == "__main__":
    df = load_clean()
    print(f"dataset: {len(df)} rows, {df['Sickness'].sum()} sick, "
          f"{(1 - df['Sickness']).sum():.0f} healthy")
    train, test = official_split(df)
    print(f"official split (verbatim): train={len(train)} "
          f"({train['Sickness'].sum()} sick), test={len(test)} "
          f"({test['Sickness'].sum()} sick / {(1-test['Sickness']).sum():.0f} healthy)")
    print("leakage:", quantify_leakage(train, test))
    train_fx, test_fx = official_split(df, fix_leak=True)
    print(f"fixed split: train={len(train_fx)}, test={len(test_fx)}")
    print("leakage after fix:", quantify_leakage(train_fx, test_fx))
    tr_kd, te_kd = official_split(df, fix_leak=True, keep_dropped=True)
    print(f"fixed + keep 19 dropped: train={len(tr_kd)}, test={len(te_kd)}")
