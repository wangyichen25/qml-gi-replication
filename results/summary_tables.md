# Result tables — GI QML re-evaluation

## ILPD / QML-Liver (Donaire 2026) — paper claim: 84% acc, AUC 0.91

### Arms by protocol (mean ± SD over 5 seeds / 25 CV folds)

| protocol | arm | acc | AUC | F1 | sens | spec |
|---|---|---|---|---|---|---|
| A verbatim split (leaky, thr .45) | hybrid | 77.123 ± 2.473 | 0.890 ± 0.010 | 81.336 ± 1.532 | 90.750 ± 2.031 | 60.606 ± 6.843 |
| A verbatim split (leaky, thr .45) | direct | 73.425 ± 2.541 | 0.894 ± 0.008 | 79.389 ± 1.538 | 93.250 ± 2.031 | 49.394 ± 6.542 |
| A verbatim split (leaky, thr .45) | tanh | 79.178 ± 3.400 | 0.904 ± 0.009 | 82.478 ± 2.209 | 89.000 ± 1.458 | 67.273 ± 8.277 |
| A verbatim split (leaky, thr .45) | cos | 74.932 ± 2.149 | 0.871 ± 0.011 | 79.512 ± 1.622 | 88.750 ± 3.162 | 58.182 ± 5.555 |
| B leak-fixed (thr .45) | hybrid | 55.890 ± 1.655 | 0.759 ± 0.049 | 70.892 ± 0.544 | 98.000 ± 2.318 | 4.848 ± 6.015 |
| B leak-fixed (thr .45) | direct | 56.438 ± 1.598 | 0.790 ± 0.011 | 70.670 ± 0.707 | 95.750 ± 1.696 | 8.788 ± 4.733 |
| B leak-fixed (thr .45) | tanh | 56.438 ± 1.868 | 0.791 ± 0.015 | 70.226 ± 0.799 | 93.750 ± 3.162 | 11.212 ± 6.950 |
| B leak-fixed (thr .45) | cos | 60.000 ± 5.949 | 0.719 ± 0.103 | 70.650 ± 3.423 | 87.500 ± 6.225 | 26.667 ± 15.793 |
| C clean 5x5-fold CV (thr .5) | hybrid | 65.825 ± 3.750 | 0.705 ± 0.036 | 74.541 ± 3.927 | 71.026 ± 8.224 | 52.864 ± 14.763 |
| C clean 5x5-fold CV (thr .5) | direct | 66.281 ± 2.579 | 0.726 ± 0.032 | 74.279 ± 2.487 | 68.575 ± 4.291 | 60.617 ± 6.642 |
| C clean 5x5-fold CV (thr .5) | tanh | 66.702 ± 3.182 | 0.725 ± 0.031 | 74.654 ± 3.453 | 69.544 ± 7.942 | 59.568 ± 14.475 |
| C clean 5x5-fold CV (thr .5) | cos | 66.105 ± 4.239 | 0.717 ± 0.040 | 74.305 ± 4.712 | 69.896 ± 9.513 | 56.667 ± 14.642 |
| C clean 5x5-fold CV (thr .5) | logreg | 64.000 ± 3.642 | 0.755 ± 0.033 | 68.750 ± 3.988 | 55.908 ± 5.102 | 84.019 ± 6.818 |
| C clean 5x5-fold CV (thr .5) | histgb | 68.632 ± 2.864 | 0.718 ± 0.038 | 79.058 ± 2.220 | 83.300 ± 3.928 | 32.311 ± 6.437 |

### Hybrid minus comparator, paired tests

| protocol | comparator | ΔAUC (95% CI) | p | Δacc (boot 95% CI) | p |
|---|---|---|---|---|---|
| A verbatim split (leaky, thr .45) | direct | +0.003 [-0.028,+0.034] | 0.847 | +8.2 [+2.1,+14.4] | 0.0122 |
| A verbatim split (leaky, thr .45) | tanh | -0.014 [-0.040,+0.012] | 0.303 | +0.7 [-4.1,+5.5] | 0.913 |
| A verbatim split (leaky, thr .45) | cos | +0.017 [-0.015,+0.049] | 0.299 | +4.1 [-1.4,+9.6] | 0.17 |
| B leak-fixed (thr .45) | direct | -0.002 [-0.023,+0.019] | 0.874 | -1.4 [-5.5,+2.1] | 0.59 |
| B leak-fixed (thr .45) | tanh | -0.002 [-0.020,+0.015] | 0.788 | -0.7 [-4.8,+3.4] | 0.867 |
| B leak-fixed (thr .45) | cos | +0.030 [+0.005,+0.054] | 0.0177 | -0.7 [-4.8,+3.4] | 0.863 |
| C clean 5x5-fold CV (thr .5) | direct | -0.0255 [-0.0368,-0.0144] | — | -0.5 [-1.8,+0.9] | — |
| C clean 5x5-fold CV (thr .5) | tanh | -0.0180 [-0.0284,-0.0077] | — | -0.9 [-2.1,+0.4] | — |
| C clean 5x5-fold CV (thr .5) | cos | -0.0114 [-0.0233,+0.0003] | — | -0.3 [-1.7,+1.2] | — |
| C clean 5x5-fold CV (thr .5) | logreg | -0.0539 [-0.0795,-0.0275] | — | +1.8 [-0.9,+4.7] | — |
| C clean 5x5-fold CV (thr .5) | histgb | -0.0178 [-0.0517,+0.0156] | — | -2.8 [-5.8,+0.1] | — |

Protocol C uses 10,000 paired stratified record bootstrap draws, keeping five repeats together. Intervals condition on fitted predictions. No protocol C P values.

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
| 8 | 75.123 ± 3.196 | 0.860 ± 0.018 |
| 32 | 76.918 ± 3.042 | 0.881 ± 0.017 |
| 128 | 77.288 ± 2.193 | 0.888 ± 0.011 |
| 512 | 77.082 ± 2.501 | 0.890 ± 0.011 |
| 2048 | 77.329 ± 2.167 | 0.890 ± 0.011 |
| 8192 | 77.192 ± 2.260 | 0.890 ± 0.010 |

### Test-set resolution (binomial, p≈0.95 regime)

| claimed Δacc | Δ in test-set SE units (n=146) | n_test for 80% power |
|---|---|---|
| 1 pp | 0.55 | 7,457 |
| 3 pp | 1.66 | 829 |
| 5 pp | 2.77 | 299 |

## Endoscopic images (Marzoug 2025), after deduplication

Training 2,900, validation 1,573, test 800. Values are percentages across five runs. The matched comparison uses the single-layer rescaled model.

| Model | Trainable parameters | Accuracy, mean ± SD |
|---|---|---|
| original | 10,308 | 28.875 ± 2.202 |
| bounded | 10,308 | 54.900 ± 12.730 |
| scaled | 10,308 | 92.700 ± 1.373 |
| depth2 | 10,332 | 94.000 ± 1.209 |
| matched | 10,284 | 95.325 ± 0.281 |
| unbounded | 10,284 | 95.300 ± 0.350 |
| tanh | 10,324 | 94.850 ± 0.609 |
| fixed | 10,284 | 95.475 ± 0.509 |
| standard | 2,626,564 | 95.975 ± 0.398 |

### Single-layer rescaled circuit (tanh+π) minus matched bounded projection without circuit

| seed | Δacc | bootstrap 95% CI | boot p | McNemar p |
|---|---|---|---|---|
| 0 | -4.375 pp | [-6.250,-2.500] | <0.001 | 5.12563e-06 |
| 1 | -4.000 pp | [-5.625,-2.500] | <0.001 | 1.83154e-06 |
| 2 | -0.250 pp | [-1.750,+1.375] | 0.8382 | 0.877614 |
| 3 | -3.000 pp | [-5.000,-1.125] | 0.0016 | 0.00315606 |
| 4 | -1.500 pp | [-3.250,+0.125] | 0.0854 | 0.103805 |

Mean paired difference (scaled minus matched), percentage points: -2.625 (95% CI -3.625 to -1.625).

### Surrogate fits to the trained 4-qubit layers (order-4 trig, 81 feats/output)

| seed | min R² | max err | Δacc after swapping both layers |
|---|---|---|---|
| 0 | 1.000000 | 5.1e-04 | +0.0000 |
| 1 | 1.000000 | 3.4e-04 | +0.0000 |
| 2 | 1.000000 | 1.2e-04 | +0.0000 |
| 3 | 1.000000 | 2.9e-04 | +0.0000 |
| 4 | 1.000000 | 9.9e-06 | +0.0000 |

### Finite shots (inference-time, tanh-bounded models, n=800)

| shots/expectation | acc |
|---|---|
| 8 | 91.105 ± 1.122 |
| 32 | 92.470 ± 1.469 |
| 128 | 92.745 ± 1.405 |
| 512 | 92.735 ± 1.441 |
| 2048 | 92.785 ± 1.375 |
| 8192 | 92.800 ± 1.433 |

### Test-set resolution (n=800, p≈0.95 regime)

| claimed Δacc | Δ in test-set SE units | n_test for 80% power |
|---|---|---|
| 0.75 pp | 0.97 | 13,256 |
| 1.00 pp | 1.30 | 7,457 |
| 2.00 pp | 2.60 | 1,865 |

