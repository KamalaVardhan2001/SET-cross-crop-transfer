# Rethinking ImageNet for Data-Scarce Crops: Near-Domain Pretraining Outperforms ImageNet in Low-Data Java Plum Leaf Disease Classification, with Far-Domain Pretraining as a Competitive Alternative

Code for the paper of the same title (FTNCT09, submitted to Procedia Computer Science).

We test whether a model first trained on mango leaves (a data-rich crop) is a better starting point than ImageNet
for two less-studied fruit trees with similar-looking leaves: **Java Plum** and **lychee**. Four backbones
(EfficientNet-B0, ResNet50, MobileNetV3-Large, ViT-B/16) are fine-tuned from ImageNet or mango initialisation with
10% to 100% of the target training data and three seeds. The study also includes frozen linear probes, grouped
five-fold cross-validation, a CNN-ViT hybrid (MaxViT-T) and an apple-leaf source as a dissimilar-looking control
(443 training runs in total). All splits are grouped by copy clusters found with the SSCD copy detector, so copies
of the same leaf never appear in both training and test data.

This repository contains **code only**. It contains no images, no dataset files and no trained weights.

## Files

| File | What it does |
|---|---|
| `set_v2_audit.py` | Step 1. Finds the datasets, removes exact duplicates, groups copies of the same leaf (SSCD), and saves the grouped splits. No training. |
| `set_v2_train.py` | Step 2. All training runs, statistics (Wilcoxon, Holm, McNemar, calibration), tables, figures and Grad-CAM. Skips runs that are already finished, so it can be restarted. |
| `notebooks/` | The same two scripts as Kaggle notebooks. |
| `download_java_plum.py` | Optional helper that downloads the Java Plum "Compressed Data" folder from Mendeley Data. |
| `results/all_443_runs_macro_f1.csv` | Test macro-F1 and epochs of every training run reported in the paper. |

The two `.py` files are the same program; they differ only in the default `SET_STAGE` (`audit` or `train`).

## Datasets (download them yourself)

| Role | Dataset | Source | Licence |
|---|---|---|---|
| Source | MangoLeafBD (8 classes, 4,000 images) | [Mendeley Data hxsnvwty3r](https://data.mendeley.com/datasets/hxsnvwty3r/1), paper: [Data in Brief 47 (2023) 108941](https://doi.org/10.1016/j.dib.2023.108941) | see dataset page (CC BY 4.0) |
| Target 1 | Java Plum leaf disease dataset, version 3 (6 classes) | [Mendeley Data 43d75vptz4](https://doi.org/10.17632/43d75vptz4.3) | CC BY 4.0 |
| Target 2 | LitchiLeaf4001, version 1, "Processed Image.zip" (6 classes) | [Mendeley Data c3n2tc6jf4](https://data.mendeley.com/datasets/c3n2tc6jf4) | CC BY 4.0 |
| Control source | Plant Pathology 2021 (FGVC8), apple leaves | [Kaggle competition](https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8) | competition rules |

**Apple images:** the Plant Pathology 2021 images may be used for non-commercial research only and must not be
redistributed. Accept the rules on the Kaggle competition page and download them yourself. Never upload them to
this repository.

If Java Plum or lychee is not found locally, the scripts download it from Mendeley Data (Internet needed).

## How to run

### On Kaggle (what we used: one T4 GPU)
1. Create a notebook from `notebooks/set_v2_audit.ipynb`. Add the inputs: MangoLeafBD, the Java Plum data,
   LitchiLeaf4001, and the competition data `plant-pathology-2021-fgvc8`. Settings: GPU on, Internet on.
   Run all, check the audit summary, then save a version with its output.
2. Create a notebook from `notebooks/set_v2_train.ipynb`. Add the audit notebook's output as input. GPU on,
   Internet on (for ImageNet and DINOv2 weights). Save & Run All (Commit).
3. Each commit stops starting new runs after 10 hours. To continue, add this notebook's own latest output as an
   extra input and commit again. Finished runs are skipped. All 443 runs took about 14 GPU hours on a T4.
   Results are written to `/kaggle/working/SET_v2` (tables, LaTeX tables, figures).

### On a local GPU
```bash
pip install -r requirements.txt          # install a CUDA build of torch first
# Put the datasets in ./data (one folder per dataset; apple = the unzipped competition folder)
SET_DATA=./data SET_OUT=./SET_v2_out SET_STAGE=all python set_v2_train.py
```
Useful settings (environment variables): `SET_STAGE` (`audit`, `train` or `all`), `SET_BUDGET_H` (hours before
no new run is started), `SET_MODELS` (comma-separated backbones), and `MANGO_ROOT`, `JAVA_PATH`, `LYCHEE_ROOT`,
`APPLE_CSV` to point at datasets directly. The code adapts the micro-batch size to GPU memory (tested on 6 GB),
keeping an effective batch size of 32.

## Citation

If you use this code, please cite the paper (details will be added after publication):

```
Maram Kamala Vardhan Reddy and Ananda Kumar S, "Rethinking ImageNet for Data-Scarce Crops: Near-Domain Pretraining Outperforms ImageNet in Low-Data Java Plum Leaf Disease Classification, with Far-Domain Pretraining as a Competitive Alternative," FTNCT09, Procedia Computer Science, 2027 (to appear).
```

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences and terms (see above).
