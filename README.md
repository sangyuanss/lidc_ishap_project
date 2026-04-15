
# Strict LIDC ISHAP reproduction project

This project is the **strictest practical code path** for the paper:

> He W, Li B, Liao R, et al. *An ISHAP-based interpretation-model-guided classification method for malignant pulmonary nodule*. Knowledge-Based Systems, 2022.

It follows the paper's declared pipeline as closely as the paper allows:

1. original **LIDC-IDRI CT DICOM** as image source
2. **standardized DICOM representation of annotations** as annotation source
3. per-annotation extraction of the **8 radiologist semantic features** from DICOM-SR
4. radiomics extraction from **Original + Wavelet + LoG (sigma 0.5 to 3.0, step 0.5)** using PyRadiomics
5. thin-slice filtering: discard CT series with **slice thickness >= 3 mm**, inconsistent spacing, or missing slices
6. paper-style labeling from **malignancy**: `< 3 -> benign`, `> 3 -> malignant`, `= 3 -> remove`
7. initial comparison of **5 feature selectors x 8 classifiers**
8. main path: **MRMR + XGBoost + SHAP**
9. ISHAP-style loop: **adaptive feature elimination + halving random search on the XGBoost hyperparameters listed in the paper**

## What is exact and what is still unavoidably approximate

This project is exact on the **data route**, **feature route**, **candidate feature selectors**, **candidate classifiers**, **evaluation metrics**, and the **ISHAP control logic** described in the paper.

Two things are not fully disclosed by the paper and therefore remain implementation choices here:

- the paper does not publish its exact random seeds or patient/nodule split manifest
- the paper lists the XGBoost hyperparameters it tuned, but does **not** publish the exact search ranges

So this repository is a strict paper-faithful implementation, not a claim of bit-for-bit reproduction of the authors' private code.

## Expected directory layout

```text
<CT_ROOT>/
  LIDC-IDRI-0001/
    <StudyUID>/
      <SeriesUID>/
        *.dcm
  LIDC-IDRI-0002/
  ...

<STANDARDIZED_ROOT>/
  ... many subfolders ...
  *.dcm   # SEG and SR files from the standardized DICOM annotation collection
```

## Install

```bash
pip install -r requirements.txt
```

## Step 1: extract strict paper-faithful features

```bash
python -m src.extract_features_standardized_dicom   --ct_root /path/to/LIDC-IDRI   --standardized_root /path/to/DICOM-LIDC-IDRI-Nodules   --params configs/radiomics_strict.yaml   --output_csv outputs/lidc_features_strict.csv
```

## Step 2: create the paper-style balanced split

This makes a balanced split at the **nodule group** level and keeps patient separation between train and test.

```bash
python -m src.make_paper_split   --features_csv outputs/lidc_features_strict.csv   --train_out outputs/train_features_paper.csv   --test_out outputs/test_features_paper.csv   --manifest_out outputs/paper_split_manifest.csv
```

## Step 3: run the 40 baseline combinations

```bash
python -m src.train_baselines   --train_csv outputs/train_features_paper.csv   --output_csv outputs/baseline_results.csv
```

## Step 4: run the main MRMR + XGBoost + SHAP path

```bash
python -m src.train_xgb_shap   --train_csv outputs/train_features_paper.csv   --test_csv outputs/test_features_paper.csv   --output_dir outputs/xgb_shap
```

## Step 5: run the ISHAP adaptive RFE loop

```bash
python -m src.ishap_rfe   --train_csv outputs/train_features_paper.csv   --test_csv outputs/test_features_paper.csv   --output_dir outputs/ishap   --initial_k 500   --alpha 0.1
```

## Main output files

- `outputs/lidc_features_strict.csv`: per-annotation strict feature table
- `outputs/paper_split_manifest.csv`: train/test split manifest
- `outputs/baseline_results.csv`: 5 x 8 baseline comparison
- `outputs/xgb_shap/metrics.json`: main MRMR + XGBoost test metrics
- `outputs/xgb_shap/shap_summary_top20.png`: SHAP global explanation
- `outputs/ishap/history.json`: adaptive feature elimination history
- `outputs/ishap/best_features.csv`: final ISHAP-selected feature subset

## Notes on the standardized DICOM collection

This code assumes the standardized annotation objects follow the published `lidc2dicom` conventions used to create the TCIA analysis collection:

- a **SEG** object stores the mask for a single annotation
- an **SR** object stores volume, diameter, surface area, and the qualitative evaluations
- the annotation identity is encoded in series descriptions such as:
  - `Segmentation of Nodule X - Annotation Y`
  - `Nodule X - Annotation Y measurements`

That is the convention used in the public QIICR conversion scripts.
