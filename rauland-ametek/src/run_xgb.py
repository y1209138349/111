# FILE: run_xgb.py
import os
from pathlib import Path

"""
Small runner that uses core_pipeline and XGBTrainer.
"""
from src.config_utils import load_config
from src.core_model_pipeline import load_or_build_batches, get_common_predictors_across_files, load_batches, leave_one_batch_out, save_results
from src.models import XGBTrainer
import pandas as pd
import numpy as np 
def run_modeling(config_path: str = "config/config_xgb.yaml"):
    cfg = load_config(config_path)
    paths_cfg = cfg.get("paths", {})
    batching_cfg = cfg.get("batching", {})
    modeling_cfg = cfg.get("modeling", {})
    xgb_cfg = modeling_cfg.get("xgb", {})
    data_cfg = modeling_cfg.get("data", {})

    processed_dir = paths_cfg.get("processed_dir", "data/processed")
    events_file = paths_cfg.get("events_file")
    results_file = xgb_cfg.get("results_file", os.path.join(processed_dir, "xgb_lobo_results.pkl"))
    alarm_prefix = batching_cfg.get("alarm_prefix")

    xgb_params = xgb_cfg.get("model", {}).get("xgb_params", {})
    threshold = xgb_cfg.get("train", {}).get("threshold", 0.5)

    feature_files = load_or_build_batches(processed_dir, alarm_prefix, events_file)
    if not feature_files:
        print("[XGB RUNNER] No feature files available. Exiting.")
        return

    common_predictors = get_common_predictors_across_files(
        feature_files,
        id_cols=data_cfg.get("id_cols", ["aMRN", "aCSN"]),
        exclude_cols=data_cfg.get("exclude_cols", []),
        target_col=modeling_cfg.get("target"),
        min_nonmissing_frac=data_cfg.get("min_nonmissing_frac", 0.6),
    )

    batches = load_batches(feature_files, common_predictors, modeling_cfg.get("target"))

    trainer = XGBTrainer(xgb_params, threshold=threshold)
    results = leave_one_batch_out(batches, common_predictors, modeling_cfg.get("target"), trainer)
    save_results(results, results_file)
    print("\n=== Predictor Summary Across Batches ===")
    if results["feature_importance_mean"] is not None:
        fi_df = results["feature_importance_per_batch"]
        fi_mean = results["feature_importance_mean"]
        fi_sd = fi_df.std(axis=1)
        if hasattr(trainer.model, "pvalues"):
            pvals = trainer.model.pvalues
        else:
            pvals = pd.Series({k: np.nan for k in fi_df.keys()})
    
        # combine mean, SD, p-values if available
        summary_df = pd.DataFrame({
            "Mean_Coeff": fi_mean,
            "SD_Coeff": fi_sd,
            "pvals": pvals
        })
        # approximate direction
        summary_df["Direction"] = summary_df["Mean_Coeff"].apply(lambda x: "Positive" if x > 0 else "Negative")
        print(summary_df.sort_values("Mean_Coeff", ascending=False))

    print("\n=== Predictor Significance Frequency ===")
    print(results["predictor_significance_counts"])

    print("\n=== Batch-level Performance ===")
    print(results["batch_metrics"].agg(['mean', 'std']))

if __name__ == "__main__":
    run_modeling()
