"""
XGBoost Sex Prediction with Nested Repeated Cross-Validation

This script implements:
1. Patient-level grouping (split by patient, not by sample)
2. Repeated stratified CV (stabilizes performance estimate)
3. Nested CV (hyperparameter tuning inside outer loop)
4. Confidence intervals via bootstrap (patient-level resampling)
5. Permutation test to assess statistical significance
"""


def long_to_wide(df_long, id_col, feature_col, value_col, sex_col="sex", min_samples_per_feature=20):
    """
    Convert a long-format dataframe to wide format.

    Parameters
    ----------
    df_long : pd.DataFrame
        Long-format dataframe with columns for id, feature, value, and sex
    id_col : str
        Column name for the sample/patient identifier
    feature_col : str
        Column name for the features (e.g., species)
    value_col : str
        Column name for the values (e.g., relative abundance)
    sex_col : str, optional
        Column name for sex labels, by default "sex"
    min_samples_per_feature : int, optional
        Minimum number of samples a feature must appear in to be included,
        by default 20

    Returns
    -------
    df_wide : pd.DataFrame
        Wide-format dataframe with samples as rows and features as columns
    feature_cols : list
        List of feature column names
    """
    df = df_long[[id_col, feature_col, value_col, sex_col]].copy()
    feature_counts = (
        df[[id_col, feature_col]]
        .drop_duplicates()
        .groupby(feature_col)[id_col]
        .nunique()
    )
    kept_features = feature_counts[feature_counts >= min_samples_per_feature].index
    df = df[df[feature_col].isin(kept_features)]

    df_pivot = df.pivot_table(
        index=[id_col, sex_col],
        columns=feature_col,
        values=value_col,
        aggfunc="mean",
    )
    df_pivot = df_pivot.reset_index()
    df_wide = df_pivot.copy()
    feature_cols = [c for c in df_wide.columns if c not in [id_col, sex_col]]
    return df_wide, feature_cols


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GroupShuffleSplit,
    StratifiedGroupKFold,
    cross_val_score,
    cross_val_predict,
    GridSearchCV,
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import warnings

warnings.filterwarnings("ignore")

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)
from sklearn.utils import resample
import joblib


def run_nested_repeated_cv_sex_model(
    df,
    feature_cols,
    target_col="sex",
    n_splits=5,
    n_repeats=1,
    random_state=42,
    output_dir="output/xgb/patient_based",
):
    """
    Train and evaluate a Random Forest model to predict sex using nested repeated CV.

    This implements:
    1. Patient-level grouping (split by patient, not by sample)
    2. Repeated stratified CV (stabilizes performance estimate)
    3. Nested CV (hyperparameter tuning inside outer loop)
    4. Confidence intervals via bootstrap (patient-level resampling)
    5. Permutation test to assess statistical significance

    Parameters
    ----------
    df : pd.DataFrame
        Wide-format dataframe with features and patient_code column
    feature_cols : list
        List of feature column names
    target_col : str, optional
        Target column name, by default "sex"
    n_splits : int, optional
        Number of splits in the outer CV, by default 5
    n_repeats : int, optional
        Number of repeats for the CV, by default 1
    random_state : int, optional
        Random state for reproducibility, by default 42

    output_dir : str, optional
        Directory to save output files, by default "output/xgb/patient_based"

    Returns
    -------
    results : dict
        Dictionary containing:
        - pooled_auroc: AUROC from pooled predictions
        - cv_aurocs: List of AUROCs from each CV repeat
        - bootstrap_ci_lower: Lower bound of 95% bootstrap CI
        - bootstrap_ci_upper: Upper bound of 95% bootstrap CI
        - p_value_permutation: P-value from permutation test
        - best_params_all_folds: List of best hyperparameters for each fold
        - positive_class: Name of the positive class (code 1)
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. Prepare X, y ---
    X = df[feature_cols].copy()
    y_cat = df[target_col].astype("category")
    y = y_cat.cat.codes.values
    class_mapping = dict(enumerate(y_cat.cat.categories))
    patient_codes = df["patient_code"].values
    
    # Identify positive class (code 1)
    positive_class = class_mapping[1]
    
    print(f"Total patients: {len(set(patient_codes))}")
    print(f"Total samples: {len(df)}")
    print(f"Sex distribution: {df[target_col].value_counts().to_dict()}")
    print(f"Positive class (AUROC): {positive_class} (cat.codes == 1)")

    # --- 2. Define nested CV structure ---
    # Outer CV for performance estimation (repeated)
    # Inner CV for hyperparameter tuning

    cv_aurocs = []
    y_true_all = []
    y_proba_all = []
    patient_ids_all = []
    best_params_all_folds = []
    
    # Store per-repeat predictions for ROC uncertainty bands
    repeat_y_true = []  # List of arrays, one per repeat
    repeat_y_proba = []  # List of arrays, one per repeat
    repeat_patient_ids = []  # List of arrays, one per repeat

    # Pipeline for XGBoost with StandardScaler
    base_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("xgb", XGBClassifier(random_state=random_state, n_jobs=1, use_label_encoder=False, eval_metric="logloss")),
        ]
    )

    # Parameter grid for hyperparameter tuning
    param_grid = {
        "xgb__n_estimators": [100, 200, 300],
        "xgb__max_depth": [3, 6, 10],
        "xgb__learning_rate": [0.01, 0.1, 0.2],
        "xgb__subsample": [0.8, 1.0],
        "xgb__colsample_bytree": [0.8, 1.0],
        "xgb__gamma": [0, 0.1, 0.2],
        "xgb__scale_pos_weight": [1, 2, 4],
    }

    print(f"\nRunning nested repeated CV with {n_splits}-fold, {n_repeats} repeats...")
    print(f"No feature selection (hyperparameter tuning only)")
    
    # Check if cached results exist
    # Include parameters in cache filename to avoid stale results
    param_hash = f"n{n_splits}_r{n_repeats}_rs{random_state}"
    cache_file = f"{output_dir}/nested_cv_cache_{param_hash}.joblib"
    if os.path.exists(cache_file):
        print(f"\nLoading cached results from {cache_file}...")
        cached_results = joblib.load(cache_file)
        return cached_results

    repeat_num = 0
    for repeat_idx in range(n_repeats):
        # Use different random state for each repeat
        np.random.seed(random_state + repeat_idx)
        outer_cv_seed = np.random.randint(0, 10000)

        outer_cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=outer_cv_seed
        )
        
        # Store predictions for this repeat
        y_true_repeat = []
        y_proba_repeat = []
        patient_ids_repeat = []

        for fold_idx, (train_idx, test_idx) in enumerate(
            outer_cv.split(X, y, groups=patient_codes)
        ):
            repeat_num += 1
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            patient_test = patient_codes[test_idx]

            # Inner loop: GridSearchCV for hyperparameter tuning
            # Use patient-level grouping to prevent data leakage
            inner_cv = StratifiedGroupKFold(
                n_splits=3, shuffle=True, random_state=random_state
            )
            inner_splits = list(inner_cv.split(X_train, y_train, groups=patient_codes[train_idx]))

            grid_search = GridSearchCV(
                base_pipeline,
                param_grid,
                cv=inner_splits,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True,
            )

            grid_search.fit(X_train, y_train)
            
            # Store best params for this fold
            best_params_all_folds.append(grid_search.best_params_)

            # Get predictions on test fold
            y_proba = grid_search.predict_proba(X_test)[:, 1]

            # Store results
            y_true_all.extend(y_test)
            y_proba_all.extend(y_proba)
            patient_ids_all.extend(patient_test)
            
            # Store per-repeat predictions
            y_true_repeat.extend(y_test)
            y_proba_repeat.extend(y_proba)
            patient_ids_repeat.extend(patient_test)

            # AUROC for this fold
            fold_auroc = roc_auc_score(y_test, y_proba)
            cv_aurocs.append(fold_auroc)

            # Print AUROC for all folds in the first repeat
            if repeat_idx == 0:
                print(f"  Repeat 1, Fold {fold_idx + 1}: AUROC = {fold_auroc:.4f}")
            
            # Print summary after each repeat
            if fold_idx == n_splits - 1:
                repeat_mean = np.mean(cv_aurocs[repeat_idx * n_splits:(repeat_idx + 1) * n_splits])
                print(f"  Repeat {repeat_idx + 1} mean AUROC: {repeat_mean:.4f}")
                
                # Store per-repeat predictions
                repeat_y_true.append(np.array(y_true_repeat))
                repeat_y_proba.append(np.array(y_proba_repeat))
                repeat_patient_ids.append(np.array(patient_ids_repeat))
            
            if repeat_idx == 0 and fold_idx == 0:
                print(f"  Best parameters: {grid_search.best_params_}")

    # Convert to numpy arrays
    y_true_all = np.array(y_true_all)
    y_proba_all = np.array(y_proba_all)
    patient_ids_all = np.array(patient_ids_all)

    # Store per-repeat AUROCs for spread analysis
    repeat_aurocs = []
    for r in range(n_repeats):
        start_idx = r * n_splits
        end_idx = start_idx + n_splits
        repeat_aurocs.append(np.mean(cv_aurocs[start_idx:end_idx]))

    # --- 3. Calculate pooled AUROC with confidence intervals ---
    pooled_auroc = roc_auc_score(y_true_all, y_proba_all)

    # Bootstrap confidence intervals (patient-level resampling)
    n_bootstrap = 1000
    
    # Create patient-level mapping: for each patient, get indices of all its samples
    unique_patients = np.unique(patient_ids_all)
    idx_by_pat = {p: np.where(patient_ids_all == p)[0] for p in unique_patients}
    
    # Bootstrap at patient level with multiplicity
    print(f"\nComputing bootstrap confidence intervals ({n_bootstrap} repetitions)...")
    bootstrap_aurocs = []
    for b in range(n_bootstrap):
        # Resample patients with replacement (keeping multiplicity)
        boot_patients = np.random.choice(unique_patients, size=len(unique_patients), replace=True)
        
        # Get indices for all resampled patients (preserving multiplicity)
        idx = np.concatenate([idx_by_pat[p] for p in boot_patients])
        boot_y = y_true_all[idx]
        boot_proba = y_proba_all[idx]
        
        # Calculate AUROC for this bootstrap sample
        if len(np.unique(boot_y)) == 2:  # Both classes present
            boot_auroc = roc_auc_score(boot_y, boot_proba)
            bootstrap_aurocs.append(boot_auroc)
    
    # Calculate 95% CI
    bootstrap_aurocs = np.array(bootstrap_aurocs)
    auroc_ci_lower = np.percentile(bootstrap_aurocs, 2.5)
    auroc_ci_upper = np.percentile(bootstrap_aurocs, 97.5)

    # Calculate spread of AUC across CV repeats
    repeat_aurocs = np.array(repeat_aurocs)
    
    # Print summary of fold AUROCs from first repeat
    print("\nFold AUROCs (first repeat):")
    for fold_idx in range(n_splits):
        fold_auroc = cv_aurocs[fold_idx]
        print(f"  Fold {fold_idx + 1}: {fold_auroc:.4f}")
    print(f"  Mean: {np.mean(cv_aurocs[:n_splits]):.4f}, Std: {np.std(cv_aurocs[:n_splits]):.4f}")

    # --- 3a. Calculate threshold-based metrics with Youden index optimal threshold ---
    # Youden index: J = sensitivity + specificity - 1
    print("\nCalculating optimal threshold using Youden index...")
    
    # Calculate ROC curve to find optimal threshold
    fpr_roc, tpr_roc, thresholds_roc = roc_curve(y_true_all, y_proba_all)
    
    # Calculate sensitivity and specificity at each threshold
    specificity_roc = 1 - fpr_roc
    youden_index = tpr_roc + specificity_roc - 1
    
    # Optimal threshold (Youden)
    optimal_idx = np.argmax(youden_index)
    optimal_threshold_youden = thresholds_roc[optimal_idx]
    
    # Also use 0.5 as fixed threshold
    optimal_threshold_05 = 0.5
    
    print(f"Optimal threshold (Youden): {optimal_threshold_youden:.4f}")
    print(f"Optimal threshold (0.5): {optimal_threshold_05:.4f}")
    
    # Print summary across all repeats
    print(f"\nSummary across all {n_repeats} repeats:")
    print(f"  Mean AUROC: {np.mean(repeat_aurocs):.4f}")
    print(f"  Std AUROC: {np.std(repeat_aurocs):.4f}")
    print(f"  Min AUROC: {np.min(repeat_aurocs):.4f}")
    print(f"  Max AUROC: {np.max(repeat_aurocs):.4f}")
    
    # --- 3b. Calculate threshold-based metrics with bootstrap CIs ---
    print("\nComputing bootstrap confidence intervals for threshold-based metrics...")
    
    def calculate_metrics_at_threshold(y_true, y_proba, threshold):
        """Calculate confusion matrix based metrics at a given threshold."""
        y_pred = (y_proba >= threshold).astype(int)
        
        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Calculate metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        balanced_accuracy = (sensitivity + specificity) / 2
        
        # MCC
        mcc_num = tp * tn - fp * fn
        mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = mcc_num / mcc_den if mcc_den > 0 else 0
        
        return {
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "npv": npv,
            "f1": f1,
            "balanced_accuracy": balanced_accuracy,
            "mcc": mcc,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "y_pred": y_pred
        }
    
    # Calculate metrics at both thresholds
    metrics_youden = calculate_metrics_at_threshold(y_true_all, y_proba_all, optimal_threshold_youden)
    metrics_05 = calculate_metrics_at_threshold(y_true_all, y_proba_all, optimal_threshold_05)
    
    print(f"Metrics at Youden threshold:")
    print(f"  Sensitivity: {metrics_youden['sensitivity']:.3f}, Specificity: {metrics_youden['specificity']:.3f}")
    print(f"  Precision: {metrics_youden['precision']:.3f}, F1: {metrics_youden['f1']:.3f}")
    print(f"  Balanced Accuracy: {metrics_youden['balanced_accuracy']:.3f}, MCC: {metrics_youden['mcc']:.3f}")
    
    # Bootstrap CIs for metrics
    n_bootstrap_metrics = 1000
    bootstrap_metrics_youden = {k: [] for k in
        ["sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc"]}
    
    # Create a Generator for reproducible bootstrapping
    rng_boot = np.random.default_rng(random_state + 2000)
    
    for b in range(n_bootstrap_metrics):
        boot_patients = rng_boot.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = np.concatenate([idx_by_pat[p] for p in boot_patients])
        boot_y_true, boot_y_proba = y_true_all[idx], y_proba_all[idx]
        if len(np.unique(boot_y_true)) == 2:
            m = calculate_metrics_at_threshold(boot_y_true, boot_y_proba, optimal_threshold_youden)
            for k in bootstrap_metrics_youden:
                bootstrap_metrics_youden[k].append(m[k])
    
    bootstrap_metrics_youden = {k: np.array(v) for k, v in bootstrap_metrics_youden.items()}
    
    print("\nBootstrap 95% CIs for Youden threshold metrics:")
    for metric, values in bootstrap_metrics_youden.items():
        lo, hi = np.percentile(values, [2.5, 97.5])
        print(f"  {metric}: {metrics_youden[metric]:.2f} [{lo:.2f}, {hi:.2f}]")
    
    # Barplot of threshold-based metrics with bootstrap CIs
    metrics_for_plot = {
        'Sensitivity': metrics_youden['sensitivity'],
        'Specificity': metrics_youden['specificity'],
        'Precision': metrics_youden['precision'],
        'F1': metrics_youden['f1'],
        'Balanced Accuracy': metrics_youden['balanced_accuracy'],
        'MCC': metrics_youden['mcc']
    }
    
    # Point estimate with 95% CI as dot + error bars
    vals = np.array(list(metrics_for_plot.values()))
    metric_names = ["sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc"]
    lo = np.array([np.percentile(bootstrap_metrics_youden[k], 2.5) if len(bootstrap_metrics_youden[k]) > 0 else 0 for k in metric_names])
    hi = np.array([np.percentile(bootstrap_metrics_youden[k], 97.5) if len(bootstrap_metrics_youden[k]) > 0 else 1 for k in metric_names])
    
    plt.figure(figsize=(10, 6))
    # Plot error bars (horizontal)
    plt.errorbar(
        vals, range(6),
        xerr=[vals - lo, hi - vals],
        fmt='o',
        capsize=4,
        color="lightblue",
        ecolor="black",
        elinewidth=1.5,
        markersize=8,
        markeredgecolor="black"
    )
    plt.xlim(0, 1)
    plt.xlabel("Score", fontsize=12)
    plt.title("Threshold-based Metrics (Youden Optimal Threshold)\nPoint Estimate with 95% CI", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(range(6), metrics_for_plot.keys())
    plt.tight_layout()
    plt.savefig(f"{output_dir}/threshold_metrics_barplot.png", dpi=300, bbox_inches="tight")
    plt.show()
    
    # Calculate AUPRC for precision-recall curve
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    precision_prc, recall_prc, _ = precision_recall_curve(y_true_all, y_proba_all)
    auprc = average_precision_score(y_true_all, y_proba_all)
    
    # Prevalence baseline
    prevalence = np.mean(y_true_all)
    
    print(f"\nAUPRC: {auprc:.4f}")
    print(f"Prevalence (baseline): {prevalence:.4f}")
    print(f"Ratio AUPRC/Prevalence: {auprc/prevalence:.4f}")
    
    # Define a helper function to run nested CV and return pooled AUROC
    def run_nested_cv_for_permutation(y_perm, patient_codes_perm, n_splits_perm=5, n_repeats_perm=1, random_state_perm=42):
        """
        Run nested CV with permuted labels. Returns pooled AUROC.
        Uses smaller grid and fewer repeats for efficiency.
        """
        # Smaller parameter grid for permutation test (faster)
        param_grid_perm = {
            "xgb__n_estimators": [100, 200],
            "xgb__max_depth": [3, 6],
            "xgb__learning_rate": [0.01, 0.1],
            "xgb__subsample": [0.8],
            "xgb__colsample_bytree": [0.8],
        }
        
        cv_aurocs_perm = []
        y_true_perm_all = []
        y_proba_perm_all = []
        patient_ids_perm_all = []
        perm_best_params_all_folds = []
        
        np.random.seed(random_state_perm)
        outer_cv_seed = np.random.randint(0, 10000)
        outer_cv = StratifiedGroupKFold(
            n_splits=n_splits_perm, shuffle=True, random_state=outer_cv_seed
        )
        
        for fold_idx, (train_idx, test_idx) in enumerate(
            outer_cv.split(X, y_perm, groups=patient_codes_perm)
        ):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y_perm[train_idx], y_perm[test_idx]
            patient_test = patient_codes_perm[test_idx]
            
            inner_cv = StratifiedGroupKFold(
                n_splits=3, shuffle=True, random_state=random_state_perm
            )
            inner_splits_perm = list(inner_cv.split(X_train, y_train, groups=patient_codes_perm[train_idx]))
            
            grid_search_perm = GridSearchCV(
                base_pipeline,
                param_grid_perm,
                cv=inner_splits_perm,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True,
            )
            
            grid_search_perm.fit(X_train, y_train)
            perm_best_params_all_folds.append(grid_search_perm.best_params_)
            y_proba = grid_search_perm.predict_proba(X_test)[:, 1]
            
            y_true_perm_all.extend(y_test)
            y_proba_perm_all.extend(y_proba)
            patient_ids_perm_all.extend(patient_test)
            
            fold_auroc = roc_auc_score(y_test, y_proba)
            cv_aurocs_perm.append(fold_auroc)
        
        # Return pooled AUROC
        y_true_perm_all = np.array(y_true_perm_all)
        y_proba_perm_all = np.array(y_proba_perm_all)
        return roc_auc_score(y_true_perm_all, y_proba_perm_all)
    
    # Compute observed AUROC using the same small grid as permutation test
    obs_perm_auc = run_nested_cv_for_permutation(y, patient_codes, random_state_perm=42)
    
    # Create patient-level label mapping
    pat_sex = pd.Series(y, index=patient_codes).groupby(level=0).first()
    
    # Run permutation test
    n_permutations = 1000
    perm_aurocs = []
    
    print(f"Running {n_permutations} permutations...")
    # Use a Generator with fixed seed for reproducibility
    rng = np.random.default_rng(random_state + 1000)
    for i in range(n_permutations):
        # Shuffle patient-level labels
        shuffled_patients = pd.Series(
            rng.permutation(pat_sex.values),
            index=pat_sex.index
        )
        # Map back to sample level
        y_perm = shuffled_patients.loc[patient_codes].values
        
        # Run nested CV with permuted labels (1 repeat for speed)
        perm_auroc = run_nested_cv_for_permutation(
            y_perm, patient_codes,
            n_splits_perm=5, n_repeats_perm=1, random_state_perm=42 + i
        )
        perm_aurocs.append(perm_auroc)
        
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n_permutations} permutations completed")
    
    perm_aurocs = np.array(perm_aurocs)
    p_value = (np.sum(perm_aurocs >= obs_perm_auc) + 1) / (len(perm_aurocs) + 1)
    
    print(f"Permutation test completed. Observed AUROC (small grid) = {obs_perm_auc:.4f}, p-value = {p_value:.4f}")

    # --- 5. Summary statistics ---
    cv_aurocs = np.array(cv_aurocs)
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Pooled AUROC (full grid): {pooled_auroc:.4f}")
    print(f"  - This uses the full 54-parameter grid for tuning")
    print(f"Mean CV AUROC: {np.mean(cv_aurocs):.4f}")
    print(f"Std CV AUROC: {np.std(cv_aurocs):.4f}")
    print(f"95% Bootstrap CI: [{auroc_ci_lower:.4f}, {auroc_ci_upper:.4f}]")
    print(f"Permutation test p-value: {p_value:.4f}")
    print(f"  - P-value computed using observed AUROC from reduced 4-parameter grid")
    print(f"Spread across repeats (mean): {np.mean(repeat_aurocs):.4f}")
    print(f"Spread across repeats (std): {np.std(repeat_aurocs):.4f}")
    print("\n--- Threshold-based metrics (Youden optimal threshold) ---")
    print(f"Sensitivity: {metrics_youden['sensitivity']:.3f}")
    print(f"Specificity: {metrics_youden['specificity']:.3f}")
    print(f"Precision: {metrics_youden['precision']:.3f}")
    print(f"F1: {metrics_youden['f1']:.3f}")
    print(f"Balanced Accuracy: {metrics_youden['balanced_accuracy']:.3f}")
    print(f"MCC: {metrics_youden['mcc']:.3f}")
    from collections import Counter
    print(f"Best parameters (across all folds): {Counter(str(p) for p in best_params_all_folds)}")
    print("=" * 60)

    # --- 6. Plot results ---
    # ROC curve with uncertainty
    fpr, tpr, _ = roc_curve(y_true_all, y_proba_all)

    # Store all repeat ROC curves for uncertainty bands
    repeat_fpr_list = []
    repeat_tpr_list = []
    repeat_auroc_list = []

    # Recompute per-repeat ROC curves for plotting uncertainty
    print("\nComputing per-repeat ROC curves for uncertainty bands...")
    for r in range(n_repeats):
        start_idx = r * n_splits
        end_idx = start_idx + n_splits
        repeat_auroc_list.append(np.mean(cv_aurocs[start_idx:end_idx]))

    # Create common FPR grid for interpolation
    common_fpr = np.linspace(0, 1, 100)
    
    # Use stored repeat predictions for uncertainty bands
    n_plot_repeats = min(20, n_repeats)  # Use up to 20 repeats for plotting
    plot_tpr_list = []
    
    for r in range(n_plot_repeats):
        # Get predictions for this repeat
        y_true_repeat = repeat_y_true[r]
        y_proba_repeat = repeat_y_proba[r]
        
        # Compute ROC for this repeat
        fpr_repeat, tpr_repeat, _ = roc_curve(y_true_repeat, y_proba_repeat)
        
        # Interpolate to common FPR grid
        tpr_interp = np.interp(common_fpr, fpr_repeat, tpr_repeat)
        tpr_interp[0] = 0.0  # Ensure starts at origin
        plot_tpr_list.append(tpr_interp)
    
    # Calculate mean TPR across repeats
    plot_tpr_array = np.array(plot_tpr_list)
    mean_tpr = np.mean(plot_tpr_array, axis=0)
    
    # Calculate std band (only reflects split variability, not patient-level uncertainty)
    tpr_std = np.std(plot_tpr_array, axis=0)
    tpr_upper = np.minimum(mean_tpr + tpr_std, 1.0)
    tpr_lower = np.maximum(mean_tpr - tpr_std, 0.0)

    # Calculate ROC curve for pooled predictions
    pooled_fpr, pooled_tpr, _ = roc_curve(y_true_all, y_proba_all)
    
    # Calculate bootstrap-based confidence band for pooled ROC
    n_bootstrap_roc = 100
    bootstrap_tpr_list = []
    for b in range(n_bootstrap_roc):
        # Resample patients with replacement
        boot_patients = np.random.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = np.concatenate([idx_by_pat[p] for p in boot_patients])
        boot_y = y_true_all[idx]
        boot_proba = y_proba_all[idx]
        
        if len(np.unique(boot_y)) == 2:
            fpr_boot, tpr_boot, _ = roc_curve(boot_y, boot_proba)
            tpr_interp_boot = np.interp(common_fpr, fpr_boot, tpr_boot)
            tpr_interp_boot[0] = 0.0
            bootstrap_tpr_list.append(tpr_interp_boot)
    
    if len(bootstrap_tpr_list) > 0:
        bootstrap_tpr_array = np.array(bootstrap_tpr_list)
        # Calculate bootstrap CI at each FPR point
        tpr_bootstrap_lower = np.percentile(bootstrap_tpr_array, 2.5, axis=0)
        tpr_bootstrap_upper = np.percentile(bootstrap_tpr_array, 97.5, axis=0)
        # Ensure monotonicity
        tpr_bootstrap_lower = np.maximum.accumulate(tpr_bootstrap_lower)
        tpr_bootstrap_upper = np.minimum.accumulate(tpr_bootstrap_upper[::-1])[::-1]

    plt.figure(figsize=(7, 6))

    # Plot individual repeat curves faintly in background (light blue)
    for tpr_interp in plot_tpr_list:
        plt.plot(common_fpr, tpr_interp, color="lightblue", alpha=0.3, linewidth=1)

    # Plot mean ROC with uncertainty band
    plt.plot(common_fpr, mean_tpr, color="darkblue", linewidth=2, label="Mean ROC")
    plt.fill_between(
        common_fpr, tpr_lower, tpr_upper, color="darkblue", alpha=0.2, label="±1 SD"
    )

    # Plot pooled ROC
    plt.plot(pooled_fpr, pooled_tpr, color="red", linewidth=2, linestyle="--", label=f"Pooled ROC (AUROC = {pooled_auroc:.3f})")

    # Random classifier
    plt.plot([0, 1], [0, 1], "k--", linewidth=2, label="Random")

    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC curve - Sex Prediction (Nested Repeated CV)", fontsize=14)

    # Add legend with AUROC and CI
    legend_text = f"Pooled AUROC: {pooled_auroc:.2f}\n95% CI: [{auroc_ci_lower:.2f}, {auroc_ci_upper:.2f}]"
    plt.legend(
        loc="lower right",
        fontsize=10,
        fancybox=True,
        shadow=True,
        title=legend_text,
    )
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/roc_xgb_sex_nested_cv.png", dpi=300, bbox_inches="tight")
    plt.show()

    # AUROC distribution across folds
    plt.figure(figsize=(8, 5))
    n_folds_per_repeat = n_splits
    repeat_means = []
    for r in range(n_repeats):
        start_idx = r * n_folds_per_repeat
        end_idx = start_idx + n_folds_per_repeat
        repeat_means.append(np.mean(cv_aurocs[start_idx:end_idx]))

    plt.subplot(1, 2, 1)
    plt.bar(range(1, n_repeats + 1), repeat_means, color="steelblue", alpha=0.7, label="Repeat Mean")
    plt.axhline(pooled_auroc, color="red", linestyle="--", linewidth=2, label=f"Pooled AUROC ({pooled_auroc:.3f})")
    plt.xlabel("CV Repeat", fontsize=12)
    plt.ylabel("Mean AUROC", fontsize=12)
    plt.title(f"AUROC per Repeat (Mean = {np.mean(repeat_means):.3f}, Std = {np.std(repeat_means):.3f})", fontsize=14)
    plt.ylim([0, 1])
    plt.legend(fontsize=10)
    plt.grid(True, axis="y")

    # Permutation test plot
    plt.subplot(1, 2, 2)
    plt.hist(perm_aurocs, bins=30, color="lightblue", alpha=0.7, edgecolor="black")
    plt.axvline(obs_perm_auc, color="red", linestyle="--", linewidth=2, label=f"Observed AUROC ({obs_perm_auc:.2f})\np-value = {p_value:.2f}")
    plt.xlabel("AUROC (Permuted Labels)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Permutation Test - Sex Prediction", fontsize=14)
    plt.legend(fontsize=10)
    plt.xlim([0, 1])
    plt.grid(True, axis="y")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/nested_cv_results.png", dpi=300, bbox_inches="tight")
    plt.show()

    # --- 6b. Confusion matrix and Precision-Recall curve ---
    # Confusion matrix at Youden threshold
    cm_youden = confusion_matrix(y_true_all, metrics_youden['y_pred'])
    
    plt.figure(figsize=(12, 5))
    
    # Confusion matrix
    plt.subplot(1, 2, 1)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_youden, 
                                   display_labels=list(class_mapping.values()))
    disp.plot(cmap="Blues", values_format="d", colorbar=False, ax=plt.gca())
    plt.title(f"Confusion Matrix (threshold = {optimal_threshold_youden:.3f})\nYouden optimal threshold", fontsize=14)
    
    # Precision-Recall curve
    plt.subplot(1, 2, 2)
    plt.plot(recall_prc, precision_prc, color="darkgreen", linewidth=2, 
             label=f"PR curve (AUPRC = {auprc:.3f})")
    plt.axhline(prevalence, color="red", linestyle="--", linewidth=2, 
                label=f"Prevalence baseline ({prevalence:.3f})")
    plt.xlabel("Recall", fontsize=12)
    plt.ylabel("Precision", fontsize=12)
    plt.title("Precision-Recall Curve", fontsize=14)
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrix_pr_curve.png", dpi=300, bbox_inches="tight")
    plt.show()

    # --- 7. Save results ---
    # Calculate bootstrap CIs for key metrics
    bootstrap_ci_metrics = {}
    for metric, values in bootstrap_metrics_youden.items():
        if len(values) > 0:
            ci_lower = np.percentile(values, 2.5)
            ci_upper = np.percentile(values, 97.5)
            bootstrap_ci_metrics[f"{metric}_ci_lower"] = ci_lower
            bootstrap_ci_metrics[f"{metric}_ci_upper"] = ci_upper
    
    results = {
        "pooled_auroc": pooled_auroc,
        "cv_aurocs_mean": np.mean(cv_aurocs),
        "cv_aurocs_std": np.std(cv_aurocs),
        "bootstrap_ci_lower": auroc_ci_lower,
        "bootstrap_ci_upper": auroc_ci_upper,
        "n_bootstrap": n_bootstrap,
        "p_value_permutation": p_value,
        "perm_aurocs_mean": np.mean(perm_aurocs),
        "perm_aurocs_std": np.std(perm_aurocs),
        "best_params_all_folds": best_params_all_folds,
        "positive_class": positive_class,
        "optimal_threshold_youden": optimal_threshold_youden,
        "optimal_threshold_05": optimal_threshold_05,
        "metrics_youden_sensitivity": metrics_youden['sensitivity'],
        "metrics_youden_specificity": metrics_youden['specificity'],
        "metrics_youden_precision": metrics_youden['precision'],
        "metrics_youden_f1": metrics_youden['f1'],
        "metrics_youden_balanced_accuracy": metrics_youden['balanced_accuracy'],
        "metrics_youden_mcc": metrics_youden['mcc'],
        "auprc": auprc,
        "prevalence": prevalence,
        "cm_tn": cm_youden[0, 0],
        "cm_fp": cm_youden[0, 1],
        "cm_fn": cm_youden[1, 0],
        "cm_tp": cm_youden[1, 1],
        "n_splits": n_splits,
        "n_repeats": n_repeats,
    }
    results.update(bootstrap_ci_metrics)

    # Save to CSV
    results_df = pd.DataFrame([results])
    results_df.to_csv(f"{output_dir}/nested_cv_results_summary.csv", index=False)

    # Save AUROCs per fold
    folds_df = pd.DataFrame({
        "fold": range(1, len(cv_aurocs) + 1),
        "auroc": cv_aurocs,
        "repeat": [r + 1 for r in range(n_repeats) for _ in range(n_splits)]
    })
    folds_df.to_csv(f"{output_dir}/nested_cv_aurocs_per_fold.csv", index=False)

    # Store per-repeat statistics
    repeat_stats_df = pd.DataFrame({
        "repeat": range(1, n_repeats + 1),
        "mean_auroc": repeat_aurocs,
        "std_auroc": [np.std(cv_aurocs[r * n_splits:(r + 1) * n_splits]) for r in range(n_repeats)]
    })
    repeat_stats_df.to_csv(f"{output_dir}/nested_cv_repeats_stats.csv", index=False)

    print(f"\nResults saved to {output_dir}/")
    
    # Save cached results for future runs
    joblib.dump(results, cache_file)
    print(f"Cached results saved to {cache_file}")

    return results

if __name__ == "__main__":
    # Load data
    input_file = "input/METAPHLAN_SPECIES_OUTPUT-w_clinical.tsv"
    df = pd.read_csv(input_file, sep="\t")

    print("Data loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Patients: {df['patient_code'].nunique()}")
    print(f"Samples: {len(df)}")

    # Convert to wide format
    print("\nConverting to wide format...")
    input_mod, feature_cols = long_to_wide(
        df_long=df,
        id_col="sample",
        feature_col="species",
        value_col="relative_abundance",
        sex_col="sex",
    )
    input_mod = input_mod.fillna(0.0)

    # Add patient_code
    sample_to_patient = (
        df[["sample", "patient_code"]].drop_duplicates().set_index("sample")["patient_code"]
    )
    input_mod["patient_code"] = input_mod["sample"].map(sample_to_patient)

    print(f"Wide format shape: {input_mod.shape}")
    print(f"Number of features: {len(feature_cols)}")

    # Run the improved nested repeated CV model
    print("\n" + "=" * 60)
    print("RUNNING NESTED REPEATED CROSS-VALIDATION")
    print("=" * 60)

    results = run_nested_repeated_cv_sex_model(
        df=input_mod,
        feature_cols=feature_cols,
        target_col="sex",
        n_splits=5,
        n_repeats=20,
        random_state=42,
        output_dir="output/xgb/patient_based",
    )

    print("\nDone!")
