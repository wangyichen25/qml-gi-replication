# Quantum Machine Learning Did Not Improve Clinical Prediction in Gastroenterology

Priya Kumari Maheshwari, Pengze Li, and Yichen Wang

This repository contains the two public-data reanalyses for the manuscript. It includes model code, results and selected model weights. The institutional pancreatic cancer study is outside the scope of this repository.

[Results and paired intervals](results/summary_tables.md) · [Data sources](data/README.md)

## Liver disease

We reconstructed the test set in [Donaire et al.](https://doi.org/10.1016/j.engappai.2025.113240). Of 146 test records, 100 appeared in training. Protocol A reproduces the published split. Protocol B corrects the indexing error while retaining the test set. Protocol C removes duplicate records and uses five repeats of stratified five-fold cross-validation on 570 records.

In protocol C the pooled out-of-fold AUCs were 0.698 for the quantum model, 0.724 without the circuit and 0.752 for logistic regression. Paired 95% intervals use 10,000 bootstrap draws stratified by outcome. We resampled each record with all five predictions together (seed 20261225). Intervals condition on the fitted models and fold assignments. These results supersede the earlier analysis treating predictions from repeated cross-validation as independent. Protocol C has no hypothesis tests. Protocols A and B retain paired DeLong comparisons on fixed records.

## Endoscopic image classification

We reconstructed the model described by [Marzoug et al.](https://doi.org/10.3390/biomedinformatics5030051) using the public dataset partitions. Of 800 test files, 31 matched training files and 413 matched validation files byte for byte, with 8 in both groups. These counts describe the distributed dataset. The paper does not identify its individual image assignments.

We grouped records sharing identical file contents, decoded RGB pixels with matching dimensions, or both frozen feature vectors. Within each group we kept one image, prioritizing test, validation and then training in sorted file order. The 5,273 retained images comprise 2,900 training, 1,573 validation and the same 800 test images. Shared patients and visually similar images could remain. The test images had already been examined during the initial reconstruction.

[Corrected outputs](results/deduplicated/) use five fits per model, seeds 0 through 4. The one-layer rescaled circuit averaged 92.7% accuracy, compared with 95.3% for the same bounded projections without a circuit and 96.0% for the retrained conventional classifier. A second layer yielded 94.0% accuracy. The mean paired difference for the single-layer rescaled model versus the matched network was −2.625 percentage points (95% CI −3.625 to −1.625). The comparison uses a percentile interval from 10,000 draws of images with all five runs kept together (seed 20261226). The estimates are conditional on training and assume independent images.

| Result identifier | Model |
|---|---|
| original | Single-layer circuit with angles 2πx |
| bounded | Single-layer circuit with angles 2π tanh(x) |
| scaled | Single-layer circuit with angles π tanh(x) |
| depth2 | Two-layer sensitivity analysis with angles π tanh(x) |
| matched | Bounded projections without the circuit |
| unbounded | Unbounded projections without the circuit |
| tanh | Trainable hyperbolic tangent layer |
| fixed | Fixed random cosine features |
| standard | Conventional fusion classifier |

The original split outputs in the root of `results/` are retained to document the initial analysis. The matched comparison on that split uses `identity_bounded` in `wce_results_L1boundedPi.json`. The `identity` arm in `wce_results_L1.json` uses unbounded projections. Use `results/deduplicated/` for all corrected image analyses.

## Reproduction

Use Python 3.10 or later and install the packages in `requirements.txt`. Follow [the data instructions](data/README.md) before running the following commands from the repository root. Keep the downloaded images available at the paths used during feature extraction. Model initialization, image decoding and floating-point arithmetic can vary across software versions.

```bash
python scripts/qlayer.py
python scripts/ilpd_data.py
python scripts/verify_official_split.py
python scripts/ilpd_experiment.py
python scripts/ilpd_posthoc.py
python scripts/wce_extract_features.py <dataset_root> data/wce/features.npz
bash scripts/run_endoscopy.sh
```

The last command groups duplicates, retrains the classifiers on fixed pretrained features, evaluates paired differences, checks trigonometric approximations and finite measurements on the scaled model, and rebuilds the tables. The five saved scaled-model checkpoints allow independent checks of the endoscopy calculations. To regenerate the summary from the posted outputs alone, run `python scripts/make_tables.py`.

Code is available under the MIT license. The source images, clinical datasets and third-party models remain subject to their own terms.
