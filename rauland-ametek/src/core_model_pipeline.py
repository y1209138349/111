# FILE: model_pipeline.py
"""
Shared LOBO pipeline and utilities.
"""
import glob
import os
import pickle
from typing import List, Dict, Any, Optional

import pandas as pd

from src.config_utils import load_config


def load_or_build_batches(processed_dir: str, alarm_prefix: Optional[str], events_file: str):
    """Return list of df_model_*.pkl feature files. If not present and alarm_prefix provided,
    call preprocess_batch_first_phys from src.model_utils to build them.
    """
    feature_files = sorted(glob.glob(os.path.join(processed_dir, "df_model_*.pkl")))
    if feature_files:
        print("[CORE] Found existing feature batches.")
        return feature_files

    if not alarm_prefix:
        print("[CORE] No feature batches and no alarm_prefix provided.")
        return []

    from src.model_utils import preprocess_batch_first_phys

    alarm_files = sorted(glob.glob(os.path.join(processed_dir, f"{alarm_prefix}*.parquet")))
    if not alarm_files:
        print(f"[CORE] No alarm files found with prefix {alarm_prefix} in {processed_dir}")
        return []

    for batch_path in alarm_files:
        batch_basename = os.path.basename(batch_path).replace('.parquet', '')
        out_path = os.path.join(processed_dir, f"df_model_{batch_basename}.pkl")
        print(f"[CORE] Building feature batch: {out_path}")
        preprocess_batch_first_phys(batch_path, out_path, events_file)

    feature_files = sorted(glob.glob(os.path.join(processed_dir, "df_model_*.pkl")))
    return feature_files


def get_common_predictors_across_files(feature_files: List[str], id_cols: List[str],
                                       exclude_cols: List[str], target_col: str,
                                       min_nonmissing_frac: float = 0.6):
    """Find predictors that appear valid across all feature files.

    This function intentionally mirrors the original behavior so the results
    match the previous pipelines.
    """
    from typing import Set
    import re

    def get_valid_predictors(df: pd.DataFrame):
        # flatten exclude_cols in case user supplied list-of-lists
        if exclude_cols:
            flat_exclude = []
            for item in exclude_cols:
                if isinstance(item, list):
                    flat_exclude.extend(item)
                else:
                    flat_exclude.append(item)
        else:
            flat_exclude = []
        
        exclude_set = set(id_cols + flat_exclude)

        if target_col is not None:
            exclude_set.add(target_col)

        candidate_cols = [c for c in df.columns if c not in exclude_set]
        alarm_pattern = re.compile(r"[A-Z],[A-Z]{2},[A-Z]{2}")
        candidate_cols = [c for c in candidate_cols if not alarm_pattern.search(c)]

        valid = [
            c for c in candidate_cols
            if df[c].nunique(dropna=True) > 1 and df[c].notna().mean() >= min_nonmissing_frac
        ]
        return set(valid)

    common: Optional[Set[str]] = None
    for f in feature_files:
        df = pd.read_pickle(f)
        valid = get_valid_predictors(df)
        if common is None:
            common = valid
        else:
            common = common.intersection(valid)

    if not common:
        raise ValueError("No common predictors found across all batches")

    print(f"[CORE] Using {len(common)} common predictors across all {len(feature_files)} batches.")
    return sorted(common)


def load_batches(feature_files: List[str], predictors: List[str], target: str):
    """Load pickled feature files and select predictors+target; drop NA rows."""
    batches = [pd.read_pickle(p)[predictors + [target]].dropna() for p in feature_files]
    return batches


from collections import Counter
import pandas as pd

def leave_one_batch_out(batches, predictors, target, trainer):
    batch_metrics = []
    feature_importances = []
    sig_counts = Counter()  # <-- track significant predictors

    for i in range(len(batches)):
        print(f"[CORE] Holding out batch {i+1}/{len(batches)}")
        df_train = pd.concat([b for j, b in enumerate(batches) if j != i], ignore_index=True)
        df_test = batches[i]

        X_train = df_train[predictors]
        y_train = df_train[target].astype(int)
        X_test = df_test[predictors]
        y_test = df_test[target].astype(int)

        trainer.fit(X_train, y_train)
        prob = trainer.predict_proba(X_test)
        y_pred = (prob >= getattr(trainer, 'threshold', 0.5)).astype(int)

        m = trainer.compute_metrics(y_test, y_pred, prob)
        m.update({"Batch": i + 1})
        batch_metrics.append(m)

        fi = trainer.get_feature_importance(predictors)
        if fi is not None:
            fi_series = pd.Series(fi, name=f"batch_{i+1}")
            feature_importances.append(fi_series)

            # Count predictors with non-zero (or otherwise “significant”) importance
            sig_preds = [k for k, v in fi.items() if v != 0]
            sig_counts.update(sig_preds)

        print(f"[CORE] Batch {i+1} metrics: {m}")

    metrics_df = pd.DataFrame(batch_metrics).set_index('Batch')
    fi_df = pd.concat(feature_importances, axis=1) if feature_importances else None
    fi_mean = fi_df.mean(axis=1).sort_values(ascending=False) if fi_df is not None else None

    # Convert Counter to Series for easier handling
    sig_counts_series = pd.Series(sig_counts).sort_values(ascending=False)

    return {
        "batch_metrics": metrics_df,
        "feature_importance_per_batch": fi_df,
        "feature_importance_mean": fi_mean,
        "predictor_significance_counts": sig_counts_series
    }



def save_results(results: Dict[str, Any], out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"[CORE] Saved results to {out_path}")



# FILE: README.md
"""
Unified LOBO modeling pipeline

Files created:
- core_pipeline.py     : shared LOBO engine and utilities
- models.py           : XGBTrainer and Drop1LogitTrainer (includes drop-one logic)
- run_xgb.py          : small runner for XGBoost (uses config/config_xgb.yaml)
- run_logit.py        : small runner for logistic drop-one selection (uses config/config.yaml)

Notes:
- Both runners use src.config_utils.load_config to read YAML configs. Keep your existing configs.
- The pipeline prefers using preprocess_batch_first_phys from src.model_utils if feature files are missing.
- groupwise_drop1_selection and drop1_logit_selection were ported into models.py to preserve the original predictor-selection behavior.

Usage examples:
    python run_xgb.py
    python run_logit.py

Adjust config files as before; the runners will read paths/modeling sections.
"""
