# Replication analysis of quantum machine learning claims in gastroenterology

Code and result tables for:

> Wang Y, Maheshwari PK. *Quantum Machine Learning in Gastroenterology: A
> Critical Appraisal and Replication Analysis of Published Claims of
> Quantum Advantage.* (Submitted.)

We re-evaluate the two published GI quantum-ML claims whose data are
public, with matched classical comparators, paired statistics, exact
classical surrogates of the trained quantum layers, and finite
measurement-shot analysis. Public data only; no patient-level
institutional data are used or included.

## Target studies

1. **ILPD / QML-Liver** — Donaire LM, et al. *Eng Appl Artif Intell*.
   2026;164:113240. doi:10.1016/j.engappai.2025.113240.
   Claim: 84% accuracy / AUC 0.91 with a 2-qubit quantum layer on the UCI
   Indian Liver Patient Dataset (n=583).
2. **WCE / FQDN** — Marzoug N, et al. *BioMedInformatics*. 2025;5(3):51.
   doi:10.3390/biomedinformatics5030051.
   Claim: 95.42% (quantum) vs 94.67% (classical fusion) on an 800-image
   test set of the curated colon dataset (6,000 images, 4 classes).

## Headline findings

- **ILPD:** the official split has a one-line indexing bug that leaves
  100 of 146 test records verbatim in the training set (verified
  bit-exactly against the authors' released arrays). Fixing the line
  collapses accuracy from ~0.77–0.84 to ~0.56. On clean repeated CV the
  quantum layer significantly *lowers* AUC, and logistic regression beats
  the hybrid. The trained 2-qubit layer is exactly a 5-term-per-output
  trigonometric map (R² = 1.000000; swapping it in changes nothing).
- **WCE:** the architecture as stated (RX(2π·x′) on unbounded
  projections) does not train (stays at chance). The identical network
  with the quantum layers deleted reproduces the published quantum number
  (95.4%), and the paper's own classical baseline, trained with equal
  care, exceeds it (96.7%). The trained 4-qubit layers are exactly
  81-term trigonometric linear models.
- Claimed deltas (≤1 point) are below the statistical resolution of the
  test sets used (certification needs ~7,000–13,000 test cases).

Full numbers: [`results/summary_tables.md`](results/summary_tables.md).

## Layout

```
scripts/
  qlayer.py                exact torch statevector simulation of both
                           papers' circuit families; validated against
                           PennyLane default.qubit (<5e-7)
  surrogate.py             trigonometric-polynomial classical surrogates
                           of shallow angle-encoded circuits
  stats_utils.py           paired bootstrap, McNemar, DeLong, shot budgets
  ilpd_data.py             ILPD load + bit-exact replication of the
                           official split (incl. its leakage bug) +
                           leakage counter
  ilpd_experiment.py       protocols A (verbatim split) / B (leak-fixed) /
                           C (clean repeated CV); matched arms + baselines
  ilpd_posthoc.py          surrogate fits + finite-shot analysis
  wce_extract_features.py  frozen MobileNetV2+EfficientNetB0 features
  wce_experiment.py        FQDN variants vs matched heads on cached features
  wce_posthoc.py           surrogate fits + finite-shot analysis
  make_tables.py           regenerate results/summary_tables.md
results/                   JSON result tables, summary_tables.md, and
                           trained model weights (.pt) for all seeds
data/                      not distributed — see data/README.md
```

## Reproduce

Requires Python ≥3.10. `pip install -r requirements.txt`.

```bash
# 1. Fetch data (see data/README.md for details)
# 2. Validate the quantum simulator against PennyLane
python scripts/qlayer.py
# 3. ILPD: replicate the official split and count leakage
python scripts/ilpd_data.py
#    ... and confirm the rebuilt split matches the authors' released
#    arrays bit-exactly (prints BIT-EXACT MATCH)
python scripts/verify_official_split.py
# 4. ILPD: all protocols and arms (~15 min CPU)
python scripts/ilpd_experiment.py
python scripts/ilpd_posthoc.py
# 5. WCE: cache frozen-backbone features, then run all arms
python scripts/wce_extract_features.py <kaggle_dataset_root> data/wce/features.npz
python scripts/wce_experiment.py data/wce/features.npz
python scripts/wce_posthoc.py
# 6. Rebuild the summary tables
python scripts/make_tables.py
```

All quantum circuits are simulated exactly (noise-free statevector),
matching the evaluation regime of the original papers; finite-shot
results are produced by the posthoc scripts.

## License

Code: MIT (see LICENSE). The datasets and the original studies' released
artifacts belong to their respective owners and are not redistributed
here.
