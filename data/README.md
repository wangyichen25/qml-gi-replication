# Data (not redistributed)

The analyses use three public sources. Fetch them into this directory:

## 1. ILPD (Indian Liver Patient Dataset)

UCI Machine Learning Repository, dataset 225 ("ILPD (Indian Liver
Patient Dataset)"). Place the CSV at:

```
data/ilpd/Indian Liver Patient Dataset (ILPD).csv
```

e.g.

```bash
mkdir -p data/ilpd && cd data/ilpd
curl -LO https://archive.ics.uci.edu/static/public/225/ilpd+indian+liver+patient+dataset.zip
unzip ilpd+indian+liver+patient+dataset.zip
```

## 2. Official QML-Liver repository (reference only; not executed)

Used by `scripts/verify_official_split.py` to check our rebuilt split
bit-exactly against the authors' released `preprocessed_dataset.npz`:

```bash
git clone --depth 1 https://github.com/LauraMDonaire/QML-Liver data/qml_liver_official
```

## 3. Curated endoscopic image dataset (6,000 images, 4 classes)

Kaggle dataset `francismon/curated-colon-dataset-for-deep-learning`
(assembled from Kvasir and ETIS-Larib; ships with the fixed
3,200/2,000/800 train/validation/test split used in our initial analysis. The paper did not disclose individual file assignments):

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('francismon/curated-colon-dataset-for-deep-learning'))"
```

Create the output folder with `mkdir -p data/wce`. Then cache the frozen-backbone features:

```bash
python scripts/wce_extract_features.py <printed_dataset_root> data/wce/features.npz
```
