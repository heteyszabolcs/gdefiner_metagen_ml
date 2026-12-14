# G-Definer: Sex differences in the gut microbiome and immune-related toxicity — results from the G-Definer trial

## Overview
This repository contains an end-to-end workflow for training and evaluating **Random Forest** classifiers using MetaPhlAn species relative abundances (microbiome profiles) joined with clinical metadata. Two scripts are provided:

- **`rf_sex_patient.py`** — predicts **sex** from species abundances (all patients, single model).
- **`rf_tox_patient.py`** — predicts **immune-related toxicity (irAE)** from species abundances, separately for **Men** (blue) and **Women** (red).

## Input
Both scripts read `input/METAPHLAN_SPECIES_OUTPUT-w_clinical_compl_w_nor.tsv` (long format: one row per sample-species pair, with `sex`, `toxicity`, and `patient_code` columns).

## Pipeline steps (common to both scripts)
1. **Wide-format conversion** (`long_to_wide`): pivot to one row per sample with species relative abundances as columns. Features appearing in fewer than 20 samples are dropped; missing values are filled with 0.
2. **Patient-level nested repeated CV** (splits on `patient_code`, so a patient's multiple samples never cross train/test boundaries):
   - **Outer loop:** 5-fold `StratifiedGroupKFold`, 20 repeats — unbiased performance estimation.
   - **Inner loop:** 3-fold `StratifiedGroupKFold` + `GridSearchCV` for hyperparameter tuning (`n_estimators`, `max_depth`, `min_samples_split`, `class_weight`), scored by AUROC.
   - No feature scaling (not needed for Random Forest).
3. **Metrics** (computed on pooled out-of-fold predictions):
   - Pooled AUROC with 95% **bootstrap CI** (1000 patient-level resamples).
   - Decision threshold from the **Youden index**, then sensitivity, specificity, precision, F1, balanced accuracy, and MCC at that threshold — each with a patient-level bootstrap 95% CI.
4. **Permutation test:** 1000 permutations of patient-level labels, each re-run through the same nested CV (reduced grid for speed). P-value = fraction of permuted AUROCs ≥ observed AUROC.
5. **Plots:** ROC curves (pooled + per-repeat with ±1 SD band), per-repeat AUROC bar chart, permutation-test histogram, threshold-metric bar plot with CIs, and confusion matrices.

## `rf_sex_patient.py`
- Target: `sex` (positive class = "M", code 1 in the categorical encoding).
- Additional analyses: AUPRC vs. prevalence baseline with precision-recall curve; per-fold and per-repeat AUROC tables.
- Results are cached in `output/random_forest/patient_based/` (summary + per-fold CSVs, PNG plots, `nested_cv_cache_*.joblib` so reruns skip the CV).

## `rf_tox_patient.py`
- Target: `toxicity`; two independent models trained on male-only and female-only data (the `sex` column is excluded from features).
- After CV, a **final model per sex** is retrained on all data using the most common best CV parameters and saved with its feature names, class mapping, Youden threshold, and metrics: `final_rf_toxicity_model_{men,women}.joblib`.
- Men vs. Women comparison (Men in blue, Women in red): ROC, permutation, and confusion-matrix plots per sex, plus a combined grouped error-bar plot of threshold-based metrics (non-overlapping bootstrap CIs marked with `*`).
- Outputs go to `output/random_forest/patient_based_tox/` (per- and combined-sex metrics CSVs, PNG plots, `results_{men,women}.pkl`). `regenerate_plots_from_saved_results()` can re-draw all plots from the pickled results without rerunning CV.

## Clinical information
![Clinical metadata heatmap](metadata_hm.png)
