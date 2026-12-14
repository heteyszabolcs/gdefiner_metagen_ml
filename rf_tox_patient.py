"""
Random Forest irAE Prediction with Nested Repeated Cross-Validation

This script implements:
1. Patient-level grouping (split by patient, not by sample)
2. Repeated stratified CV (stabilizes performance estimate)
3. Nested CV (hyperparameter tuning inside outer loop)
4. Confidence intervals via bootstrap (patient-level resampling)
5. Permutation test to assess statistical significance

Separate models for Men and Women
"""

# Default output directory
DEFAULT_OUTPUT_DIR = "output/random_forest/patient_based_tox"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.model_selection import (
    StratifiedGroupKFold,
    GridSearchCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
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
import warnings
import os
import ast
from collections import Counter

warnings.filterwarnings("ignore")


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
    # Keep toxicity column for later use
    df = df_long[[id_col, feature_col, value_col, sex_col, "toxicity"]].copy()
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
    
    # Add toxicity column back - take first value per sample (same for all species in sample)
    toxicity_values = df[[id_col, "toxicity"]].drop_duplicates().set_index(id_col)["toxicity"]
    df_pivot["toxicity"] = df_pivot[id_col].map(toxicity_values)
    
    df_wide = df_pivot.copy()
    feature_cols = [c for c in df_wide.columns if c not in [id_col, sex_col, "toxicity"]]
    return df_wide, feature_cols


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


def run_nested_repeated_cv_toxicity_model(
    df,
    feature_cols,
    target_col="toxicity",
    sex_label="Men",
    n_splits=5,
    n_repeats=20,
    random_state=42,
    output_dir=DEFAULT_OUTPUT_DIR,
    plot_individual_curves=True,
):
    """
    Train and evaluate a Random Forest model to predict toxicity using nested repeated CV.

    Parameters
    ----------
    df : pd.DataFrame
        Wide-format dataframe with features and patient_code column
    feature_cols : list
        List of feature column names
    target_col : str, optional
        Target column name, by default "toxicity"
    sex_label : str, optional
        Label for the sex group (Men/Women), by default "Men"
    n_splits : int, optional
        Number of splits in the outer CV, by default 5
    n_repeats : int, optional
        Number of repeats for the CV, by default 20
    random_state : int, optional
        Random state for reproducibility, by default 42
    output_dir : str, optional
        Directory to save output files, by default "output/random_forest/patient_based_tox"

    Returns
    -------
    results : dict
        Dictionary containing performance metrics
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- 1. Prepare X, y ---
    X = df[feature_cols].copy()
    y_cat = df[target_col].astype("category")
    y = y_cat.cat.codes.values
    class_mapping = dict(enumerate(y_cat.cat.categories))
    patient_codes = df["patient_code"].values
    
    # Identify positive class (code 1)
    positive_class = class_mapping[1]
    
    print(f"Total patients ({sex_label}): {len(set(patient_codes))}")
    print(f"Total samples ({sex_label}): {len(df)}")
    print(f"irAE distribution ({sex_label}): {df[target_col].value_counts().to_dict()}")
    print(f"Positive class (AUROC): {positive_class} (cat.codes == 1)")

    # --- 2. Define nested CV structure ---
    cv_aurocs = []
    y_true_all = []
    y_proba_all = []
    patient_ids_all = []
    best_params_all_folds = []
    
    repeat_y_true = []
    repeat_y_proba = []
    repeat_patient_ids = []
    
    # Store per-repeat ROC curves for uncertainty bands
    repeat_y_true_list = []  # List of arrays, one per repeat
    repeat_y_proba_list = []  # List of arrays, one per repeat

    # Pipeline for Random Forest (no scaling needed for RF)
    base_pipeline = Pipeline(
        steps=[
            ("rf", RandomForestClassifier(random_state=random_state, n_jobs=1)),
        ]
    )

    # Parameter grid for hyperparameter tuning
    param_grid = {
        "rf__n_estimators": [100, 200, 300],
        "rf__max_depth": [None, 10, 20],
        "rf__min_samples_split": [2, 5, 10],
        "rf__class_weight": ["balanced", None],
    }

    print(f"\nRunning nested repeated CV with {n_splits}-fold, {n_repeats} repeats...")
    
    repeat_num = 0
    for repeat_idx in range(n_repeats):
        np.random.seed(random_state + repeat_idx)
        outer_cv_seed = np.random.randint(0, 10000)

        outer_cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=outer_cv_seed
        )
        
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

            if repeat_idx == 0:
                print(f"  Repeat 1, Fold {fold_idx + 1}: AUROC = {fold_auroc:.4f}")
            
            if fold_idx == n_splits - 1:
                repeat_mean = np.mean(cv_aurocs[repeat_idx * n_splits:(repeat_idx + 1) * n_splits])
                print(f"  Repeat {repeat_idx + 1} mean AUROC: {repeat_mean:.4f}")
                
                repeat_y_true.append(np.array(y_true_repeat))
                repeat_y_proba.append(np.array(y_proba_repeat))
                repeat_patient_ids.append(np.array(patient_ids_repeat))
                
                # Store per-repeat predictions for ROC uncertainty bands
                repeat_y_true_list.append(np.array(y_true_repeat))
                repeat_y_proba_list.append(np.array(y_proba_repeat))
            
            if repeat_idx == 0 and fold_idx == 0:
                print(f"  Best parameters: {grid_search.best_params_}")

    # Convert to numpy arrays
    y_true_all = np.array(y_true_all)
    y_proba_all = np.array(y_proba_all)
    patient_ids_all = np.array(patient_ids_all)

    # Calculate pooled AUROC
    pooled_auroc = roc_auc_score(y_true_all, y_proba_all)

    # Bootstrap confidence intervals (patient-level resampling)
    n_bootstrap = 1000
    
    unique_patients = np.unique(patient_ids_all)
    idx_by_pat = {p: np.where(patient_ids_all == p)[0] for p in unique_patients}
    
    print(f"\nComputing bootstrap confidence intervals ({n_bootstrap} repetitions)...")
    bootstrap_aurocs = []
    for b in range(n_bootstrap):
        boot_patients = np.random.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = np.concatenate([idx_by_pat[p] for p in boot_patients])
        boot_y = y_true_all[idx]
        boot_proba = y_proba_all[idx]
        
        if len(np.unique(boot_y)) == 2:
            boot_auroc = roc_auc_score(boot_y, boot_proba)
            bootstrap_aurocs.append(boot_auroc)
    
    bootstrap_aurocs = np.array(bootstrap_aurocs)
    auroc_ci_lower = np.percentile(bootstrap_aurocs, 2.5)
    auroc_ci_upper = np.percentile(bootstrap_aurocs, 97.5)
    
    # Calculate optimal threshold using Youden index (before bootstrap for threshold metrics)
    fpr_roc, tpr_roc, thresholds_roc = roc_curve(y_true_all, y_proba_all)
    specificity_roc = 1 - fpr_roc
    youden_index = tpr_roc + specificity_roc - 1
    
    optimal_idx = np.argmax(youden_index)
    optimal_threshold_youden = thresholds_roc[optimal_idx]
    
    print(f"Optimal threshold (Youden): {optimal_threshold_youden:.4f}")
    
    # Calculate metrics at optimal threshold
    metrics_youden = calculate_metrics_at_threshold(y_true_all, y_proba_all, optimal_threshold_youden)
    
    print(f"Metrics at Youden threshold ({sex_label}):")
    print(f"  Sensitivity: {metrics_youden['sensitivity']:.3f}, Specificity: {metrics_youden['specificity']:.3f}")
    print(f"  Precision: {metrics_youden['precision']:.3f}, F1: {metrics_youden['f1']:.3f}")
    print(f"  Balanced Accuracy: {metrics_youden['balanced_accuracy']:.3f}")
    
    # Bootstrap metrics for threshold-based metrics
    n_bootstrap_metrics = 1000
    bootstrap_metrics_youden = {k: [] for k in 
        ["sensitivity", "specificity", "precision", "f1", "balanced_accuracy", "mcc"]}
    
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
    
    # Calculate bootstrap CIs for threshold-based metrics
    bootstrap_ci_metrics = {}
    for metric, values in bootstrap_metrics_youden.items():
        if len(values) > 0:
            ci_lower = np.percentile(values, 2.5)
            ci_upper = np.percentile(values, 97.5)
            bootstrap_ci_metrics[f"{metric}_ci_lower"] = ci_lower
            bootstrap_ci_metrics[f"{metric}_ci_upper"] = ci_upper
    
    # --- Permutation test (similar to rf_sex_patient.py) ---
    # Define a helper function to run nested CV and return pooled AUROC
    def run_nested_cv_for_permutation(y_perm, patient_codes_perm, n_splits_perm=5, n_repeats_perm=1, random_state_perm=42):
        """
        Run nested CV with permuted labels. Returns pooled AUROC.
        Uses smaller grid and fewer repeats for efficiency.
        """
        # Smaller parameter grid for permutation test (faster)
        param_grid_perm = {
            "rf__n_estimators": [100, 200],
            "rf__max_depth": [None, 10],
            "rf__min_samples_split": [2, 5],
            "rf__class_weight": ["balanced"],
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
    pat_tox = pd.Series(y, index=patient_codes).groupby(level=0).first()
    
    # Run permutation test
    n_permutations = 1000
    perm_aurocs = []
    
    print(f"\nRunning {n_permutations} permutations...")
    # Use a Generator with fixed seed for reproducibility
    rng = np.random.default_rng(random_state + 1000)
    for i in range(n_permutations):
        # Shuffle patient-level labels
        shuffled_patients = pd.Series(
            rng.permutation(pat_tox.values),
            index=pat_tox.index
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
    
    # Store permutation test results for plotting
    permutation_results = {
        'perm_aurocs': perm_aurocs,
        'obs_perm_auc': obs_perm_auc,
        'p_value': p_value
    }
    
    # Store p_value at module level for later use
    module_p_value = p_value
    
    # Calculate ROC curve for pooled predictions (needed for plotting)
    fpr_pooled, tpr_pooled, _ = roc_curve(y_true_all, y_proba_all)
    
    # --- 4. Plot ROC curves with individual repeat curves (similar to rf_sex_patient.py) ---
    if plot_individual_curves and n_repeats > 1:
        print(f"\nComputing per-repeat ROC curves for {sex_label}...")
        
        # Create common FPR grid for interpolation
        common_fpr = np.linspace(0, 1, 100)
        
        # Use stored repeat predictions for uncertainty bands
        n_plot_repeats = min(20, n_repeats)  # Use up to 20 repeats for plotting
        plot_tpr_list = []
        
        for r in range(n_plot_repeats):
            # Get predictions for this repeat
            y_true_repeat = repeat_y_true_list[r]
            y_proba_repeat = repeat_y_proba_list[r]
            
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
        
        # Determine colors based on sex_label
        if sex_label == "Men":
            pooled_color = "#2171b5"
            pooled_alpha = 1.0
            mean_color = "#6baed6"
            mean_alpha = 1.0
            individual_color = "#bdd7e7"
            individual_alpha = 0.8
        else:  # Women
            pooled_color = "#cb181d"
            pooled_alpha = 1.0
            mean_color = "#fb6a4a"
            mean_alpha = 1.0
            individual_color = "#fcae91"
            individual_alpha = 0.8
        
        plt.figure(figsize=(7, 6))
        
        # Plot pooled ROC
        plt.plot(fpr_pooled, tpr_pooled, color=pooled_color, linewidth=2, alpha=pooled_alpha,
                 label=f"Pooled ROC (AUROC = {pooled_auroc:.3f})")
        
        # Plot mean ROC with uncertainty band
        plt.plot(common_fpr, mean_tpr, color=mean_color, linewidth=2, alpha=mean_alpha, label="Mean ROC")
        plt.fill_between(
            common_fpr, tpr_lower, tpr_upper, color=mean_color, alpha=0.2, label="±1 SD"
        )
        
        # Plot individual repeat curves faintly in background
        for tpr_interp in plot_tpr_list:
            plt.plot(common_fpr, tpr_interp, color=individual_color, alpha=individual_alpha, linewidth=1)
        
        # Random classifier
        plt.plot([0, 1], [0, 1], "k--", linewidth=2, label="Random")
        
        plt.xlabel("False Positive Rate", fontsize=12)
        plt.ylabel("True Positive Rate", fontsize=12)
        plt.title(f"ROC curve - {sex_label} irAE Prediction (Nested Repeated CV)", fontsize=14)
        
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
        
        # Save ROC plot with individual curves
        roc_file_with_curves = f"{output_dir}/roc_rf_toxicity_{sex_label.lower()}_with_curves.png"
        plt.savefig(roc_file_with_curves, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"ROC plot with individual curves saved to {roc_file_with_curves}")
    
    # --- 4b. Permutation test plot
    if 'module_p_value' in dir():
        obs_perm_auc = permutation_results['obs_perm_auc']
        p_value = permutation_results['p_value']
        perm_aurocs = permutation_results['perm_aurocs']
        
        print(f"\nPlotting permutation test results for {sex_label}...")
        
        # Determine colors based on sex_label
        if sex_label == "Men":
            hist_color = "#9ecae1"
            obs_color = "#2171b5"
        else:  # Women
            hist_color = "#fc9272"
            obs_color = "#cb181d"
        
        plt.figure(figsize=(8, 5))
        plt.hist(perm_aurocs, bins=30, color=hist_color, alpha=0.7, edgecolor="black")
        plt.axvline(obs_perm_auc, color=obs_color, linestyle="--", linewidth=2, 
                    label=f"Observed AUROC ({obs_perm_auc:.2f})\np-value = {p_value:.2f}")
        plt.xlabel("AUROC (Permuted Labels)", fontsize=12)
        plt.ylabel("Frequency", fontsize=12)
        plt.title(f"Permutation Test - {sex_label} irAE Prediction", fontsize=14)
        plt.legend(fontsize=10)
        plt.xlim([0, 1])
        plt.grid(True, axis="y")
        plt.tight_layout()
        
        perm_file = f"{output_dir}/permutation_test_rf_toxicity_{sex_label.lower()}.png"
        plt.savefig(perm_file, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"Permutation test plot saved to {perm_file}")
    else:
        print(f"\nPermutation test was not computed for {sex_label}.")
    
    
    # --- 5. irAE Confusion Matrix at Youden threshold
    cm_youden = confusion_matrix(y_true_all, metrics_youden['y_pred'])
    
    # Determine colormap based on sex_label
    if sex_label == "Men":
        cmap = "Blues"
    else:  # Women
        cmap = "Reds"
    
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_youden, 
                                   display_labels=["No irAE", "irAE"])
    disp.plot(cmap=cmap, values_format="d", colorbar=False)
    plt.title(f"irAE Confusion Matrix ({sex_label})\nThreshold = {optimal_threshold_youden:.3f} (Youden)", fontsize=14)
    plt.tight_layout()
    
    # Save confusion matrix plot
    cm_file = f"{output_dir}/confusion_matrix_rf_toxicity_{sex_label.lower()}.png"
    plt.savefig(cm_file, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Confusion matrix plot saved to {cm_file}")
    
    # --- 6. Train final model on all data and save
    print(f"\nTraining final model on all {sex_label} data and saving...")
    
    # Train final model on all data using best parameters from CV
    X_final = df[feature_cols].copy()
    y_final = y
    
    # Get the most common best parameters from CV
    best_params_str = [str(p) for p in best_params_all_folds]
    most_common_params = Counter(best_params_str).most_common(1)[0][0]
    # Convert string back to dict
    final_best_params = ast.literal_eval(most_common_params)
    
    # Train final model with best parameters
    final_rf = RandomForestClassifier(
        random_state=random_state,
        n_jobs=1,
        n_estimators=final_best_params.get('rf__n_estimators', 200),
        max_depth=final_best_params.get('rf__max_depth', None),
        min_samples_split=final_best_params.get('rf__min_samples_split', 2),
        class_weight=final_best_params.get('rf__class_weight', 'balanced'),
    )
    final_rf.fit(X_final, y_final)
    
    # Save the final model
    model_file = f"{output_dir}/final_rf_toxicity_model_{sex_label.lower()}.joblib"
    joblib.dump({
        'model': final_rf,
        'feature_names': feature_cols,
        'class_mapping': class_mapping,
        'optimal_threshold_youden': optimal_threshold_youden,
        'metrics': metrics_youden,
        'auroc': pooled_auroc,
        'auroc_ci_lower': auroc_ci_lower,
        'auroc_ci_upper': auroc_ci_upper,
    }, model_file)
    print(f"Final model saved to {model_file}")
    
    # Save metrics to CSV
    metrics_list = [{
        "sex": sex_label,
        "auroc": pooled_auroc,
        "balanced_accuracy": metrics_youden['balanced_accuracy'],
        "sensitivity": metrics_youden['sensitivity'],
        "precision": metrics_youden['precision'],
        "f1": metrics_youden['f1'],
        "mcc": metrics_youden['mcc'],
        "specificity": metrics_youden['specificity'],
        "auroc_ci_lower": auroc_ci_lower,
        "auroc_ci_upper": auroc_ci_upper,
        "permutation_p_value": module_p_value if 'module_p_value' in dir() else None,
        "sensitivity_ci_lower": bootstrap_ci_metrics.get("sensitivity_ci_lower", 0),
        "sensitivity_ci_upper": bootstrap_ci_metrics.get("sensitivity_ci_upper", 1),
        "precision_ci_lower": bootstrap_ci_metrics.get("precision_ci_lower", 0),
        "precision_ci_upper": bootstrap_ci_metrics.get("precision_ci_upper", 1),
        "balanced_accuracy_ci_lower": bootstrap_ci_metrics.get("balanced_accuracy_ci_lower", 0),
        "balanced_accuracy_ci_upper": bootstrap_ci_metrics.get("balanced_accuracy_ci_upper", 1),
        "f1_ci_lower": bootstrap_ci_metrics.get("f1_ci_lower", 0),
        "f1_ci_upper": bootstrap_ci_metrics.get("f1_ci_upper", 1),
        "mcc_ci_lower": bootstrap_ci_metrics.get("mcc_ci_lower", 0),
        "mcc_ci_upper": bootstrap_ci_metrics.get("mcc_ci_upper", 1),
        "specificity_ci_lower": bootstrap_ci_metrics.get("specificity_ci_lower", 0),
        "specificity_ci_upper": bootstrap_ci_metrics.get("specificity_ci_upper", 1),
        "cm_tn": cm_youden[0, 0],
        "cm_fp": cm_youden[0, 1],
        "cm_fn": cm_youden[1, 0],
        "cm_tp": cm_youden[1, 1],
    }]
    
    metrics_df = pd.DataFrame(metrics_list)
    metrics_file = f"{output_dir}/metrics_cv_rf_toxicity_{sex_label}.csv"
    metrics_df.to_csv(metrics_file, index=False)
    
    # Save intermediate results for plot regeneration
    results_to_save = {
        'pooled_auroc': pooled_auroc,
        'auroc_ci_lower': auroc_ci_lower,
        'auroc_ci_upper': auroc_ci_upper,
        'y_true_all': y_true_all,
        'y_proba_all': y_proba_all,
        'optimal_threshold_youden': optimal_threshold_youden,
        'metrics_youden': metrics_youden,
        'repeat_y_true_list': repeat_y_true_list,
        'repeat_y_proba_list': repeat_y_proba_list,
        'bootstrap_ci_metrics': bootstrap_ci_metrics,
    }
    
    # Add permutation results if available
    if 'module_p_value' in dir():
        results_to_save['perm_aurocs'] = perm_aurocs
        results_to_save['obs_perm_auc'] = obs_perm_auc
        results_to_save['p_value'] = module_p_value
    
    results_file = f"{output_dir}/results_{sex_label.lower()}.pkl"
    with open(results_file, 'wb') as f:
        pickle.dump(results_to_save, f)
    print(f"Intermediate results saved to {results_file}")
    
    # Print summary
    print("\n" + "=" * 60)
    print(f"RESULTS SUMMARY - {sex_label}")
    print("=" * 60)
    print(f"Pooled AUROC: {pooled_auroc:.4f}")
    print(f"95% Bootstrap CI: [{auroc_ci_lower:.4f}, {auroc_ci_upper:.4f}]")
    print(f"Permutation test p-value: {module_p_value:.4f}")
    print(f"  - P-value computed using observed AUROC from reduced 4-parameter grid")
    print(f"MCC: {metrics_youden['mcc']:.3f}")
    print(f"Balanced Accuracy: {metrics_youden['balanced_accuracy']:.3f}")
    print(f"F1: {metrics_youden['f1']:.3f}")
    print(f"Precision: {metrics_youden['precision']:.3f}")
    print(f"Specificity: {metrics_youden['specificity']:.3f}")
    print(f"Sensitivity: {metrics_youden['sensitivity']:.3f}")
    print("=" * 60)
    
    return metrics_list


if __name__ == "__main__":
    # Load data
    input_file = "input/METAPHLAN_SPECIES_OUTPUT-w_clinical_compl_w_nor.tsv"
    df = pd.read_csv(input_file, sep="\t")

    print("Data loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Patients: {df['patient_code'].nunique()}")
    print(f"Samples: {len(df)}")
    print(f"Sex distribution: {df['sex'].value_counts().to_dict()}")
    print(f"irAE distribution: {df['toxicity'].value_counts().to_dict()}")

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

    # Filter for males only
    print("\n" + "=" * 60)
    print("FILTERING FOR MALES (M)")
    print("=" * 60)
    df_male = input_mod[input_mod["sex"] == "M"].copy()
    
    # Drop sex column from feature matrix for toxicity prediction
    if "sex" in df_male.columns:
        df_male = df_male.drop(columns=["sex"])
    # Drop patient_code from features but keep for grouping
    if "patient_code" in df_male.columns:
        patient_codes_male = df_male["patient_code"].copy()
        df_male = df_male.drop(columns=["patient_code"])
    # Add patient_code back as a column for grouping
    df_male["patient_code"] = patient_codes_male.values
    
    print(f"Men patients: {df_male['patient_code'].nunique()}")
    print(f"Men samples: {len(df_male)}")

    # Run the model for males
    print("\n" + "=" * 60)
    print("RUNNING NESTED REPEATED CROSS-VALIDATION FOR MALES")
    print("=" * 60)

    male_metrics = run_nested_repeated_cv_toxicity_model(
        df=df_male,
        feature_cols=feature_cols,
        target_col="toxicity",
        sex_label="Men",
        n_splits=5,
        n_repeats=20,
        random_state=42,
        output_dir=DEFAULT_OUTPUT_DIR,
    )

    # Filter for females
    print("\n" + "=" * 60)
    print("FILTERING FOR FEMALES (F)")
    print("=" * 60)
    df_female = input_mod[input_mod["sex"] == "F"].copy()
    
    # Drop sex column from feature matrix for toxicity prediction
    if "sex" in df_female.columns:
        df_female = df_female.drop(columns=["sex"])
    # Drop patient_code from features but keep for grouping
    if "patient_code" in df_female.columns:
        patient_codes_female = df_female["patient_code"].copy()
        df_female = df_female.drop(columns=["patient_code"])
    # Add patient_code back as a column for grouping
    df_female["patient_code"] = patient_codes_female.values
    
    print(f"Women patients: {df_female['patient_code'].nunique()}")
    print(f"Women samples: {len(df_female)}")

    # Run the model for females
    print("\n" + "=" * 60)
    print("RUNNING NESTED REPEATED CROSS-VALIDATION FOR FEMALES")
    print("=" * 60)

    female_metrics = run_nested_repeated_cv_toxicity_model(
        df=df_female,
        feature_cols=feature_cols,
        target_col="toxicity",
        sex_label="Women",
        n_splits=5,
        n_repeats=20,
        random_state=42,
        output_dir=DEFAULT_OUTPUT_DIR,
    )

    # Combine metrics from both groups
    all_metrics = male_metrics + female_metrics
    metrics_df = pd.DataFrame(all_metrics)
    
    # Save combined metrics
    combined_metrics_file = f"{DEFAULT_OUTPUT_DIR}/metrics_cv_rf_toxicity_male_female.csv"
    metrics_df.to_csv(combined_metrics_file, index=False)
    print(f"\nCombined metrics saved to {combined_metrics_file}")
    
    # Generate grouped boxplot showing performance metrics
    # Similar to rf_sex_patient.py threshold_metrics_barplot.png
    print("\nGenerating grouped boxplot for performance metrics...")
    
    # Define metrics to plot for each sex (top to bottom: MCC, Balanced Accuracy, F1, Precision, Specificity, Sensitivity)
    metric_names = ["MCC", "Balanced Accuracy", "F1", "Precision", "Specificity", "Sensitivity"]
    
    # Extract point estimates for each sex
    male_metrics_df = metrics_df[metrics_df['sex'] == 'Men'].iloc[0]
    female_metrics_df = metrics_df[metrics_df['sex'] == 'Women'].iloc[0]
    
    # Prepare data for plotting - need to combine both sexes for grouped error bar plot
    # Men values and CIs (order: MCC, Balanced Accuracy, F1, Precision, Specificity, Sensitivity)
    male_vals = np.array([
        male_metrics_df['mcc'],
        male_metrics_df['balanced_accuracy'],
        male_metrics_df['f1'],
        male_metrics_df['precision'],
        male_metrics_df['specificity'],
        male_metrics_df['sensitivity']
    ])
    male_lo = np.array([
        male_metrics_df['mcc_ci_lower'],
        male_metrics_df['balanced_accuracy_ci_lower'],
        male_metrics_df['f1_ci_lower'],
        male_metrics_df['precision_ci_lower'],
        male_metrics_df['specificity_ci_lower'],
        male_metrics_df['sensitivity_ci_lower']
    ])
    male_hi = np.array([
        male_metrics_df['mcc_ci_upper'],
        male_metrics_df['balanced_accuracy_ci_upper'],
        male_metrics_df['f1_ci_upper'],
        male_metrics_df['precision_ci_upper'],
        male_metrics_df['specificity_ci_upper'],
        male_metrics_df['sensitivity_ci_upper']
    ])
    
    # Women values and CIs (order: MCC, Balanced Accuracy, F1, Precision, Specificity, Sensitivity)
    female_vals = np.array([
        female_metrics_df['mcc'],
        female_metrics_df['balanced_accuracy'],
        female_metrics_df['f1'],
        female_metrics_df['precision'],
        female_metrics_df['specificity'],
        female_metrics_df['sensitivity']
    ])
    female_lo = np.array([
        female_metrics_df['mcc_ci_lower'],
        female_metrics_df['balanced_accuracy_ci_lower'],
        female_metrics_df['f1_ci_lower'],
        female_metrics_df['precision_ci_lower'],
        female_metrics_df['specificity_ci_lower'],
        female_metrics_df['sensitivity_ci_lower']
    ])
    female_hi = np.array([
        female_metrics_df['mcc_ci_upper'],
        female_metrics_df['balanced_accuracy_ci_upper'],
        female_metrics_df['f1_ci_upper'],
        female_metrics_df['precision_ci_upper'],
        female_metrics_df['specificity_ci_upper'],
        female_metrics_df['sensitivity_ci_upper']
    ])
    
    # Positions for grouped bars (two per metric) - reverse order for top-to-bottom display
    x = np.arange(len(metric_names))
    width = 0.35
    
    # Create the plot - grouped error bars
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Statistical significance test between male and female point estimates
    # Using two-sample z-test approximation (since we're comparing point estimates)
    # Alternative: use bootstrap CI overlap
    def is_significant(m1, m2, ci1_lower, ci1_upper, ci2_lower, ci2_upper):
        """Check if two point estimates are significantly different using bootstrap CI overlap."""
        # If CIs don't overlap, they're significantly different
        if ci1_upper < ci2_lower or ci2_upper < ci1_lower:
            return True
        return False
    
    # Calculate significance for each metric
    significance = []
    for i in range(len(metric_names)):
        m_sig = is_significant(
            male_vals[i], female_vals[i],
            male_lo[i], male_hi[i],
            female_lo[i], female_hi[i]
        )
        significance.append(m_sig)
    
    # Plot male points with error bars (light blue) at x position
    ax.errorbar(
        male_vals, x,
        xerr=[male_vals - male_lo, male_hi - male_vals],
        fmt='o',
        capsize=4,
        color='#ADD8E6',
        ecolor='black',
        elinewidth=1.5,
        markersize=8,
        markeredgecolor='black',
        label='Men'
    )
    
    # Plot female points with error bars (light red) - shifted slightly for grouping
    ax.errorbar(
        female_vals, x + width/2,
        xerr=[female_vals - female_lo, female_hi - female_vals],
        fmt='o',
        capsize=4,
        color='#FFB6C1',
        ecolor='black',
        elinewidth=1.5,
        markersize=8,
        markeredgecolor='black',
        label='Women'
    )
    
    ax.set_xlim(0, 1)
    ax.set_xlabel('Score', fontsize=12)
    ax.set_title('Threshold-based Metrics (Youden Optimal Threshold)\nPoint Estimates with 95% CI', fontsize=14)
    
    # Reverse y-axis to show metrics from top to bottom (MCC at top, Sensitivity at bottom)
    ax.set_ylim(-0.5, len(metric_names) - 0.5 + width/2)
    ax.set_yticks(x + width/4)  # Center between male and female positions
    ax.set_yticklabels(metric_names, fontsize=10)
    ax.invert_yaxis()  # Reverse y-axis so MCC appears at top
    
    # Add significance asterisks for metrics where males and females are significantly different
    for i in range(len(metric_names)):
        if significance[i]:
            # Calculate average x position for the two groups
            avg_x = (male_vals[i] + female_vals[i]) / 2
            # Add asterisk slightly above the points (at y position of male group)
            ax.plot(avg_x, x[i], '*', color='black', markersize=6)
    
    ax.legend(fontsize=10)
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    plot_file = f"{DEFAULT_OUTPUT_DIR}/threshold_metrics_barplot_toxicity.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Plot saved to {plot_file}")
    
    print("\nDone!")


def regenerate_plots_from_saved_results(output_dir=DEFAULT_OUTPUT_DIR, show_plots=True):
    """
    Regenerate all plots from saved results without rerunning CV.
    
    Parameters
    ----------
    output_dir : str, optional
        Directory containing saved results, by default DEFAULT_OUTPUT_DIR
    show_plots : bool, optional
        Whether to display plots, by default True
    
    Returns
    -------
    None
    """
    import os
    
    # Load saved results for Men
    men_results_file = f"{output_dir}/results_men.pkl"
    women_results_file = f"{output_dir}/results_women.pkl"
    
    if os.path.exists(men_results_file):
        with open(men_results_file, 'rb') as f:
            men_results = pickle.load(f)
        print(f"Loaded Men results from {men_results_file}")
        _plot_single_sex_from_results(men_results, "Men", output_dir, show_plots)
    else:
        print(f"No saved results found for Men at {men_results_file}")
    
    if os.path.exists(women_results_file):
        with open(women_results_file, 'rb') as f:
            women_results = pickle.load(f)
        print(f"Loaded Women results from {women_results_file}")
        _plot_single_sex_from_results(women_results, "Women", output_dir, show_plots)
    else:
        print(f"No saved results found for Women at {women_results_file}")
    
    # Also regenerate the combined metrics barplot if both files exist
    if os.path.exists(men_results_file) and os.path.exists(women_results_file):
        print("\nRegenerating combined metrics barplot...")
        _plot_combined_metrics(men_results, women_results, output_dir, show_plots)


def _plot_single_sex_from_results(results_dict, sex_label, output_dir, show_plots):
    """
    Plot ROC curves, confusion matrix, and permutation test from saved results.
    
    Parameters
    ----------
    results_dict : dict
        Dictionary containing saved CV results
    sex_label : str
        "Men" or "Women"
    output_dir : str
        Output directory for plots
    show_plots : bool
        Whether to display plots
    """
    # Get saved data
    pooled_auroc = results_dict['pooled_auroc']
    auroc_ci_lower = results_dict['auroc_ci_lower']
    auroc_ci_upper = results_dict['auroc_ci_upper']
    y_true_all = results_dict['y_true_all']
    y_proba_all = results_dict['y_proba_all']
    optimal_threshold_youden = results_dict['optimal_threshold_youden']
    metrics_youden = results_dict['metrics_youden']
    repeat_y_true_list = results_dict['repeat_y_true_list']
    repeat_y_proba_list = results_dict['repeat_y_proba_list']
    
    # Determine colors based on sex_label
    if sex_label == "Men":
        pooled_color = "#2171b5"
        mean_color = "#6baed6"
        individual_color = "#bdd7e7"
        individual_alpha = 0.8
        cmap = "Blues"
    else:  # Women
        pooled_color = "#cb181d"
        mean_color = "#fb6a4a"
        individual_color = "#fcae91"
        individual_alpha = 0.8
        cmap = "Reds"
    
    # --- ROC curve with individual repeat curves ---
    print(f"Generating ROC plot for {sex_label}...")
    
    fpr_pooled, tpr_pooled, _ = roc_curve(y_true_all, y_proba_all)
    
    # Create common FPR grid for interpolation
    common_fpr = np.linspace(0, 1, 100)
    
    # Use stored repeat predictions for uncertainty bands
    n_plot_repeats = min(20, len(repeat_y_true_list))
    plot_tpr_list = []
    
    for r in range(n_plot_repeats):
        y_true_repeat = repeat_y_true_list[r]
        y_proba_repeat = repeat_y_proba_list[r]
        
        fpr_repeat, tpr_repeat, _ = roc_curve(y_true_repeat, y_proba_repeat)
        tpr_interp = np.interp(common_fpr, fpr_repeat, tpr_repeat)
        tpr_interp[0] = 0.0
        plot_tpr_list.append(tpr_interp)
    
    # Calculate mean TPR across repeats
    plot_tpr_array = np.array(plot_tpr_list)
    mean_tpr = np.mean(plot_tpr_array, axis=0)
    tpr_std = np.std(plot_tpr_array, axis=0)
    tpr_upper = np.minimum(mean_tpr + tpr_std, 1.0)
    tpr_lower = np.maximum(mean_tpr - tpr_std, 0.0)
    
    plt.figure(figsize=(7, 6))
    
    plt.plot(fpr_pooled, tpr_pooled, color=pooled_color, linewidth=2, alpha=1.0,
             label=f"Pooled ROC (AUROC = {pooled_auroc:.3f})")
    
    plt.plot(common_fpr, mean_tpr, color=mean_color, linewidth=2, alpha=1.0, label="Mean ROC")
    plt.fill_between(common_fpr, tpr_lower, tpr_upper, color=mean_color, alpha=0.2, label="±1 SD")
    
    for tpr_interp in plot_tpr_list:
        plt.plot(common_fpr, tpr_interp, color=individual_color, alpha=individual_alpha, linewidth=1)
    
    plt.plot([0, 1], [0, 1], "k--", linewidth=2, label="Random")
    
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title(f"ROC curve - {sex_label} irAE Prediction (Nested Repeated CV)", fontsize=14)
    
    legend_text = f"Pooled AUROC: {pooled_auroc:.2f}\n95% CI: [{auroc_ci_lower:.2f}, {auroc_ci_upper:.2f}]"
    plt.legend(loc="lower right", fontsize=10, fancybox=True, shadow=True, title=legend_text)
    plt.grid(True)
    plt.tight_layout()
    
    roc_file = f"{output_dir}/roc_rf_toxicity_{sex_label.lower()}_with_curves.png"
    plt.savefig(roc_file, dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close()
    print(f"ROC plot saved to {roc_file}")
    
    # --- Permutation test plot ---
    if 'perm_aurocs' in results_dict:
        print(f"Generating permutation test plot for {sex_label}...")
        
        perm_aurocs = results_dict['perm_aurocs']
        obs_perm_auc = results_dict['obs_perm_auc']
        p_value = results_dict['p_value']
        
        plt.figure(figsize=(8, 5))
        plt.hist(perm_aurocs, bins=30, color=pooled_color, alpha=0.7, edgecolor="black")
        plt.axvline(obs_perm_auc, color="black", linestyle="--", linewidth=2, 
                    label=f"Observed AUROC ({obs_perm_auc:.2f})\np-value = {p_value:.2f}")
        plt.xlabel("AUROC (Permuted Labels)", fontsize=12)
        plt.ylabel("Frequency", fontsize=12)
        plt.title(f"Permutation Test - {sex_label} irAE Prediction", fontsize=14)
        plt.legend(fontsize=10)
        plt.xlim([0, 1])
        plt.grid(True, axis="y")
        plt.tight_layout()
        
        perm_file = f"{output_dir}/permutation_test_rf_toxicity_{sex_label.lower()}.png"
        plt.savefig(perm_file, dpi=300, bbox_inches="tight")
        if show_plots:
            plt.show()
        else:
            plt.close()
        print(f"Permutation test plot saved to {perm_file}")
    
    # --- irAE Confusion Matrix ---
    print(f"Generating confusion matrix for {sex_label}...")
    
    cm_youden = confusion_matrix(y_true_all, metrics_youden['y_pred'])
    
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_youden, 
                                   display_labels=["No irAE", "irAE"])
    disp.plot(cmap=cmap, values_format="d", colorbar=False)
    plt.title(f"irAE Confusion Matrix ({sex_label})\nThreshold = {optimal_threshold_youden:.3f} (Youden)", fontsize=14)
    plt.tight_layout()
    
    cm_file = f"{output_dir}/confusion_matrix_rf_toxicity_{sex_label.lower()}.png"
    plt.savefig(cm_file, dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close()
    print(f"Confusion matrix plot saved to {cm_file}")


def _plot_combined_metrics(men_results, women_results, output_dir, show_plots):
    """
    Generate the combined metrics barplot comparing Men and Women.
    """
    metric_names = ["MCC", "Balanced Accuracy", "F1", "Precision", "Specificity", "Sensitivity"]
    
    # Extract point estimates
    men_vals = np.array([
        men_results['metrics_youden']['mcc'],
        men_results['metrics_youden']['balanced_accuracy'],
        men_results['metrics_youden']['f1'],
        men_results['metrics_youden']['precision'],
        men_results['metrics_youden']['specificity'],
        men_results['metrics_youden']['sensitivity']
    ])
    men_lo = np.array([
        men_results['bootstrap_ci_metrics'].get('mcc_ci_lower', 0),
        men_results['bootstrap_ci_metrics'].get('balanced_accuracy_ci_lower', 0),
        men_results['bootstrap_ci_metrics'].get('f1_ci_lower', 0),
        men_results['bootstrap_ci_metrics'].get('precision_ci_lower', 0),
        men_results['bootstrap_ci_metrics'].get('specificity_ci_lower', 0),
        men_results['bootstrap_ci_metrics'].get('sensitivity_ci_lower', 0)
    ])
    men_hi = np.array([
        men_results['bootstrap_ci_metrics'].get('mcc_ci_upper', 1),
        men_results['bootstrap_ci_metrics'].get('balanced_accuracy_ci_upper', 1),
        men_results['bootstrap_ci_metrics'].get('f1_ci_upper', 1),
        men_results['bootstrap_ci_metrics'].get('precision_ci_upper', 1),
        men_results['bootstrap_ci_metrics'].get('specificity_ci_upper', 1),
        men_results['bootstrap_ci_metrics'].get('sensitivity_ci_upper', 1)
    ])
    
    women_vals = np.array([
        women_results['metrics_youden']['mcc'],
        women_results['metrics_youden']['balanced_accuracy'],
        women_results['metrics_youden']['f1'],
        women_results['metrics_youden']['precision'],
        women_results['metrics_youden']['specificity'],
        women_results['metrics_youden']['sensitivity']
    ])
    women_lo = np.array([
        women_results['bootstrap_ci_metrics'].get('mcc_ci_lower', 0),
        women_results['bootstrap_ci_metrics'].get('balanced_accuracy_ci_lower', 0),
        women_results['bootstrap_ci_metrics'].get('f1_ci_lower', 0),
        women_results['bootstrap_ci_metrics'].get('precision_ci_lower', 0),
        women_results['bootstrap_ci_metrics'].get('specificity_ci_lower', 0),
        women_results['bootstrap_ci_metrics'].get('sensitivity_ci_lower', 0)
    ])
    women_hi = np.array([
        women_results['bootstrap_ci_metrics'].get('mcc_ci_upper', 1),
        women_results['bootstrap_ci_metrics'].get('balanced_accuracy_ci_upper', 1),
        women_results['bootstrap_ci_metrics'].get('f1_ci_upper', 1),
        women_results['bootstrap_ci_metrics'].get('precision_ci_upper', 1),
        women_results['bootstrap_ci_metrics'].get('specificity_ci_upper', 1),
        women_results['bootstrap_ci_metrics'].get('sensitivity_ci_upper', 1)
    ])
    
    x = np.arange(len(metric_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    def is_significant(m1, m2, ci1_lower, ci1_upper, ci2_lower, ci2_upper):
        if ci1_upper < ci2_lower or ci2_upper < ci1_lower:
            return True
        return False
    
    significance = []
    for i in range(len(metric_names)):
        m_sig = is_significant(
            men_vals[i], women_vals[i],
            men_lo[i], men_hi[i],
            women_lo[i], women_hi[i]
        )
        significance.append(m_sig)
    
    # Men (light blue)
    ax.errorbar(men_vals, x, xerr=[men_vals - men_lo, men_hi - men_vals],
                fmt='o', capsize=4, color='#9ecae1', ecolor='black', elinewidth=1.5,
                markersize=8, markeredgecolor='black', label='Men')
    
    # Women (light red) - shifted slightly
    ax.errorbar(women_vals, x + width/2, xerr=[women_vals - women_lo, women_hi - women_vals],
                fmt='o', capsize=4, color='#fc9272', ecolor='black', elinewidth=1.5,
                markersize=8, markeredgecolor='black', label='Women')
    
    ax.set_xlim(0, 1)
    ax.set_xlabel('Score', fontsize=12)
    ax.set_title('Threshold-based Metrics (Youden Optimal Threshold)\nPoint Estimates with 95% CI', fontsize=14)
    
    ax.set_ylim(-0.5, len(metric_names) - 0.5 + width/2)
    ax.set_yticks(x + width/4)
    ax.set_yticklabels(metric_names, fontsize=10)
    ax.invert_yaxis()
    
    # Add significance asterisks
    for i in range(len(metric_names)):
        if significance[i]:
            avg_x = (men_vals[i] + women_vals[i]) / 2
            ax.plot(avg_x, x[i], '*', color='black', markersize=6)
    
    ax.legend(fontsize=10)
    ax.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()
    
    plot_file = f"{output_dir}/threshold_metrics_barplot_toxicity.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    if show_plots:
        plt.show()
    else:
        plt.close()
    print(f"Combined metrics plot saved to {plot_file}")
