# Result tables — GI QML re-evaluation

## ILPD / QML-Liver (Donaire 2026) — paper claim: 84% acc, AUC 0.91

### Arms by protocol (mean ± SD over 5 seeds / 25 CV folds)

| protocol | arm | acc | AUC | F1 | sens | spec |
|---|---|---|---|---|---|---|
| A verbatim split (leaky, thr .45) | hybrid | 77.12 ± 2.47 | 89.01 ± 1.05 | 81.34 ± 1.53 | 90.75 ± 2.03 | 60.61 ± 6.84 |
| A verbatim split (leaky, thr .45) | direct | 73.42 ± 2.54 | 89.39 ± 0.85 | 79.39 ± 1.54 | 93.25 ± 2.03 | 49.39 ± 6.54 |
| A verbatim split (leaky, thr .45) | tanh | 79.18 ± 3.40 | 90.36 ± 0.85 | 82.48 ± 2.21 | 89.00 ± 1.46 | 67.27 ± 8.28 |
| A verbatim split (leaky, thr .45) | cos | 74.93 ± 2.15 | 87.06 ± 1.14 | 79.51 ± 1.62 | 88.75 ± 3.16 | 58.18 ± 5.55 |
| B leak-fixed (thr .45) | hybrid | 55.89 ± 1.66 | 75.89 ± 4.92 | 70.89 ± 0.54 | 98.00 ± 2.32 | 4.85 ± 6.01 |
| B leak-fixed (thr .45) | direct | 56.44 ± 1.60 | 78.98 ± 1.11 | 70.67 ± 0.71 | 95.75 ± 1.70 | 8.79 ± 4.73 |
| B leak-fixed (thr .45) | tanh | 56.44 ± 1.87 | 79.10 ± 1.46 | 70.23 ± 0.80 | 93.75 ± 3.16 | 11.21 ± 6.95 |
| B leak-fixed (thr .45) | cos | 60.00 ± 5.95 | 71.87 ± 10.35 | 70.65 ± 3.42 | 87.50 ± 6.22 | 26.67 ± 15.79 |
| C clean 5x5-fold CV (thr .5) | hybrid | 65.82 ± 3.75 | 70.55 ± 3.58 | 74.54 ± 3.93 | 71.03 ± 8.22 | 52.86 ± 14.76 |
| C clean 5x5-fold CV (thr .5) | direct | 66.28 ± 2.58 | 72.61 ± 3.15 | 74.28 ± 2.49 | 68.58 ± 4.29 | 60.62 ± 6.64 |
| C clean 5x5-fold CV (thr .5) | tanh | 66.70 ± 3.18 | 72.55 ± 3.14 | 74.65 ± 3.45 | 69.54 ± 7.94 | 59.57 ± 14.48 |
| C clean 5x5-fold CV (thr .5) | cos | 66.11 ± 4.24 | 71.71 ± 4.02 | 74.31 ± 4.71 | 69.90 ± 9.51 | 56.67 ± 14.64 |
| C clean 5x5-fold CV (thr .5) | logreg | 64.00 ± 3.64 | 75.47 ± 3.33 | 68.75 ± 3.99 | 55.91 ± 5.10 | 84.02 ± 6.82 |
| C clean 5x5-fold CV (thr .5) | histgb | 68.63 ± 2.86 | 71.80 ± 3.83 | 79.06 ± 2.22 | 83.30 ± 3.93 | 32.31 ± 6.44 |

### Hybrid minus comparator, paired tests

| protocol | comparator | ΔAUC (DeLong 95% CI) | p | Δacc (boot 95% CI) | p |
|---|---|---|---|---|---|
| A verbatim split (leaky, thr .45) | direct | +0.003 [-0.028,+0.034] | 0.847 | +8.2 [+2.1,+14.4] | 0.0122 |
| A verbatim split (leaky, thr .45) | tanh | -0.014 [-0.040,+0.012] | 0.303 | +0.7 [-4.1,+5.5] | 0.913 |
| A verbatim split (leaky, thr .45) | cos | +0.017 [-0.015,+0.049] | 0.299 | +4.1 [-1.4,+9.6] | 0.17 |
| B leak-fixed (thr .45) | direct | -0.002 [-0.023,+0.019] | 0.874 | -1.4 [-5.5,+2.1] | 0.59 |
| B leak-fixed (thr .45) | tanh | -0.002 [-0.020,+0.015] | 0.788 | -0.7 [-4.8,+3.4] | 0.867 |
| B leak-fixed (thr .45) | cos | +0.030 [+0.005,+0.054] | 0.0177 | -0.7 [-4.8,+3.4] | 0.863 |
| C clean 5x5-fold CV (thr .5) | direct | -0.026 [-0.035,-0.016] | 6.83e-08 | -0.5 [-1.7,+0.7] | 0.474 |
| C clean 5x5-fold CV (thr .5) | tanh | -0.018 [-0.028,-0.008] | 0.000245 | -0.9 [-2.1,+0.3] | 0.153 |
| C clean 5x5-fold CV (thr .5) | cos | -0.011 [-0.023,+0.000] | 0.0528 | -0.3 [-1.6,+1.2] | 0.706 |
| C clean 5x5-fold CV (thr .5) | logreg | -0.054 [-0.068,-0.040] | 1.6e-13 | +1.8 [-0.0,+3.6] | 0.0566 |
| C clean 5x5-fold CV (thr .5) | histgb | -0.018 [-0.036,+0.000] | 0.0528 | -2.8 [-4.7,-0.9] | 0.0052 |

### Surrogate fits to the trained 2-qubit layer (per seed)

| seed | order-1 (mean-field, 5 feats) min R² | max err | order-2 (9 feats) min R² | Δacc after swap |
|---|---|---|---|---|
| 0 | 1.000000 | 5.6e-07 | 1.000000 | +0.0000 |
| 1 | 1.000000 | 3.1e-07 | 1.000000 | +0.0000 |
| 2 | 1.000000 | 4.5e-07 | 1.000000 | +0.0000 |
| 3 | 1.000000 | 3.5e-07 | 1.000000 | +0.0000 |
| 4 | 1.000000 | 4.4e-07 | 1.000000 | +0.0000 |

### Finite shots (inference-time, verbatim-split models, n=146)

| shots/expectation | acc | AUC |
|---|---|---|
| 8 | 75.12 ± 3.20 | 0.860 ± 0.018 |
| 32 | 76.92 ± 3.04 | 0.881 ± 0.017 |
| 128 | 77.29 ± 2.19 | 0.888 ± 0.011 |
| 512 | 77.08 ± 2.50 | 0.890 ± 0.011 |
| 2048 | 77.33 ± 2.17 | 0.890 ± 0.011 |
| 8192 | 77.19 ± 2.26 | 0.890 ± 0.010 |

### Test-set resolution (binomial, p≈0.95 regime)

| claimed Δacc | Δ in test-set SE units (n=146) | n_test for 80% power |
|---|---|---|
| 1 pp | 0.55 | 7,457 |
| 3 pp | 1.66 | 829 |
| 5 pp | 2.77 | 299 |

## WCE / FQDN (Marzoug 2025) — paper claim: 95.42% (quantum) vs 94.67% (classical)

### Arms (test n=800, 5 seeds unless noted)

| arm | trainable params | test acc |
|---|---|---|
| FQDN as stated (RX(2πx'), unbounded) | 10,308 | 31.78 ± 2.43 |
| FQDN + tanh bound (unstated fix) | 10,308 | 64.78 ± 15.29 |
| FQDN + tanh + π scale (most favorable) | 10,308 | 94.38 ± 1.51 |
| FQDN + tanh + π scale, L=2 (3 seeds) | 10,332 | 93.42 ± 1.13 |
| identity head (no quantum) | 10,284 | 95.40 ± 0.24 |
| tanh head | 10,324 | 95.20 ± 0.48 |
| random-cos head (RFF) | 10,284 | 95.95 ± 0.38 |
| classical fusion 2560-d (their baseline) | 2,626,564 | 96.65 ± 0.46 |

### Best quantum variant (tanh+π) minus identity head, paired per seed

| seed | Δacc | bootstrap 95% CI | boot p | McNemar p |
|---|---|---|---|---|
| 0 | -1.75 pp | [-3.50,+0.00] | 0.054 | 0.059 |
| 1 | +1.00 pp | [-0.38,+2.38] | 0.183 | 0.215 |
| 2 | +0.62 pp | [-1.00,+2.25] | 0.503 | 0.542 |
| 3 | -1.50 pp | [-3.12,+0.12] | 0.076 | 0.096 |
| 4 | -3.12 pp | [-4.87,-1.50] | 0.000 | 0.000 |

### Surrogate fits to the trained 4-qubit layers (order-4 trig, 81 feats/output)

| seed | min R² | max err | Δacc after swapping both layers |
|---|---|---|---|
| 0 | 1.000000 | 5.2e-07 | +0.0000 |
| 1 | 1.000000 | 4.7e-07 | +0.0000 |
| 2 | 1.000000 | 8.4e-05 | +0.0000 |
| 3 | 1.000000 | 9.9e-05 | +0.0000 |
| 4 | 1.000000 | 4.5e-07 | +0.0000 |

### Finite shots (inference-time, tanh-bounded models, n=800)

| shots/expectation | acc |
|---|---|
| 8 | 59.47 ± 14.47 |
| 32 | 62.95 ± 15.08 |
| 128 | 64.08 ± 15.26 |
| 512 | 64.69 ± 15.18 |
| 2048 | 64.73 ± 15.09 |
| 8192 | 64.80 ± 15.17 |

### Test-set resolution (n=800, p≈0.95 regime)

| claimed Δacc | Δ in test-set SE units | n_test for 80% power |
|---|---|---|
| 0.75 pp | 0.97 | 13,256 |
| 1.00 pp | 1.30 | 7,457 |
| 2.00 pp | 2.60 | 1,865 |

