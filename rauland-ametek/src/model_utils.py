"""
Utilities for batch preprocessing and drop-one logistic regression modeling.
"""

import glob
import os
import re
from pathlib import Path
import warnings
import pickle

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

from src.config_utils import load_config

def compute_los(row):
    """Compute length of stay in hours for a patient admission."""
    if pd.notna(row['first_phys_alarm_ts']):
        return (row['first_phys_alarm_ts'] - row['start_ts']).total_seconds() / 3600  # LOS in hours
    else:
        return (row['end_ts'] - row['start_ts']).total_seconds() / 3600  # LOS in hours

def is_mostly_numeric(group, thresh=0.8):
    """Check if a group of values is mostly numeric."""
    return pd.to_numeric(group['value'], errors='coerce').notna().mean() > thresh

def agg_events(df, label):
    """Aggregate events by patient-admission and code."""
    if df.empty:
        return pd.DataFrame(columns=['aMRN', 'aCSN'])

    agg = df.groupby(['aMRN', 'aCSN', 'code'])['value_numeric'].agg(
        ['median', 'std', 'min', 'max']
    ).reset_index()

    pivot = agg.pivot_table(index=['aMRN', 'aCSN'], columns='code',
                            values=['median', 'std', 'min', 'max'])
    pivot.columns = [f"{label}_{stat}_{code}" for stat, code in pivot.columns]
    return pivot.reset_index()

def drop_highly_correlated(df, threshold=0.90):
    """Drop columns with correlation higher than threshold."""
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    if to_drop:
        print(f"Dropping {len(to_drop)} columns due to high correlation > {threshold}")
    return df.drop(columns=to_drop)

def get_valid_predictors(df_model, id_cols=None, exclude_cols=None,
    target_col=None, min_nonmissing_frac=0.6):
    """
    Automatically select valid predictors by excluding IDs, specific columns,
    alarm-like columns, and filtering predictors that are sufficiently non-constant
    and non-missing.
    """
    if id_cols is None:
        id_cols = ['aMRN', 'aCSN']
    if exclude_cols is None:
        exclude_cols = []


    exclude_set = set(id_cols + exclude_cols)
    if target_col is not None:
        exclude_set.add(target_col)

    candidate_cols = [col for col in df_model.columns if col not in exclude_set]

    alarm_pattern = re.compile(r"[A-Z],[A-Z]{2},[A-Z]{2}")
    candidate_cols = [col for col in candidate_cols if not alarm_pattern.search(col)]

    valid_predictors = [
        col for col in candidate_cols
        if df_model[col].nunique(dropna=True) > 1
        and df_model[col].notna().mean() >= min_nonmissing_frac
    ]

    print(f"Out of {len(candidate_cols)} candidate predictors, "
          f"{len(valid_predictors)} valid predictors retained.")
    return valid_predictors

def get_common_predictors_across_files(feature_files, id_cols, 
                                       exclude_cols, target_col, min_nonmissing_frac=0.6):
    common_predictors = None

    for file in feature_files:
        df = pd.read_pickle(file)
        valid_predictors = get_valid_predictors(df, id_cols, exclude_cols, 
                                                target_col, min_nonmissing_frac)
        valid_predictors_set = set(valid_predictors)
        if common_predictors is None:
            common_predictors = valid_predictors_set
        else:
            common_predictors = common_predictors.intersection(valid_predictors_set)

    if not common_predictors:
        raise ValueError("No common predictors found across all batches")

    print(f"Using {len(common_predictors)} common predictors across all batches.")
    return sorted(common_predictors)
def drop1_logit_selection(X, y, criterion="AIC"):
    """
    Perform drop-one feature selection for logistic regression using AIC or BIC.
    Iteratively drops the least contributing feature if it improves model fit.
    """
    import warnings
    warnings.filterwarnings("ignore")

    Xc = sm.add_constant(X)
    current_model = sm.Logit(y, Xc).fit(disp=False)
    best_score = current_model.aic if criterion == "AIC" else current_model.bic

    improved = True
    while improved and len(Xc.columns) > 2:  # keep at least constant + 1 var
        scores = {}
        for col in X.columns:
            try:
                model = sm.Logit(y, Xc.drop(columns=[col])).fit(disp=False)
                score = model.aic if criterion == "AIC" else model.bic
                scores[col] = score
            except Exception:
                continue

        if not scores:
            break

        drop_candidate, new_score = min(scores.items(), key=lambda x: x[1])
        if new_score < best_score:
            print(f"✅ Dropping {drop_candidate} improved {criterion}: {best_score:.2f} → {new_score:.2f}")
            Xc = Xc.drop(columns=[drop_candidate])
            best_score = new_score
        else:
            improved = False

    final_model = sm.Logit(y, Xc).fit(disp=False)
    return final_model, Xc
    
def leave_one_batch_out_drop1(feature_files, common_predictors, target, criterion="AIC"):
    warnings.filterwarnings("ignore")
    # Load batches
    batches = [pd.read_pickle(path)[common_predictors + [target]].dropna() 
               for path in feature_files]

    batch_metrics = []
    coef_records = []
    pval_records = []
    sig_summary = []
    model_pvalues = []

    # LOBO CV
    for i in range(len(batches)):
        print(f"\n=== Holding out batch {i+1}/{len(batches)} ===")

        df_train = pd.concat([b for j, b in enumerate(batches) if j != i], ignore_index=True)
        df_test = batches[i]

        xTrain, yTrain = df_train[common_predictors], df_train[target]
        xTest, yTest = df_test[common_predictors], df_test[target]

        # Drop constant/highly correlated columns
        variable_cols = [c for c in xTrain.columns if xTrain[c].nunique() > 1]
        xTrain = xTrain[variable_cols]
        xTrain = drop_highly_correlated(xTrain)
        xTest = xTest[xTrain.columns.intersection(xTest.columns)]

        # Scale features
        scaler = StandardScaler()
        xTrainScaled = pd.DataFrame(scaler.fit_transform(xTrain), columns=xTrain.columns, index=xTrain.index)
        xTestScaled = pd.DataFrame(scaler.transform(xTest), columns=xTrain.columns, index=xTest.index)

        # ----------------------------
        # Run drop-one selection on training set
        # ----------------------------
        try:
            final_model, xTrain_drop1 = groupwise_drop1_selection(xTrainScaled, yTrain, criterion=criterion)
            xTestDrop1 = xTestScaled[xTrain_drop1.columns.drop("const")]
            xTestDrop1 = sm.add_constant(xTestDrop1, has_constant='add')

            # Predictions & metrics
            yPredProb = final_model.predict(xTestDrop1)
            yPred = (yPredProb >= 0.5).astype(int)
            auc = roc_auc_score(yTest, yPredProb)
            acc = accuracy_score(yTest, yPred)
            f1 = f1_score(yTest, yPred, average="weighted")
            model_pval = final_model.llr_pvalue

            batch_metrics.append({
                "Batch": i+1,
                "AUC": auc,
                "Accuracy": acc,
                "Weighted_F1": f1,
                "Model_pvalue": model_pval
            })
            model_pvalues.append(model_pval)

            # Predictor stats
            coef_records.append(final_model.params.to_dict())
            pval_records.append(final_model.pvalues.to_dict())

            # Significant predictors
            sig_preds = final_model.pvalues[final_model.pvalues < 0.05].index.tolist()
            sig_summary.append([p for p in sig_preds if p != "const"])

            print(f"Batch {i+1} — AUC: {auc:.3f}, Acc: {acc:.3f}, F1: {f1:.3f}, Model p: {model_pval:.3e}")
            print(" Significant predictors:", sig_summary[-1])

        except Exception as e:
            print(f"Batch {i+1} skipped due to error: {e}")

    # Aggregate predictor statistics
    coef_df = pd.DataFrame(coef_records).drop(columns=["const"], errors="ignore")
    pval_df = pd.DataFrame(pval_records).drop(columns=["const"], errors="ignore")

    coef_mean = coef_df.mean()
    coef_std = coef_df.std()
    pval_mean = pval_df.mean()
    coef_sign = np.sign(coef_mean)

    predictor_summary = pd.DataFrame({
        "Mean_Coeff": coef_mean,
        "SD_Coeff": coef_std,
        "Mean_PValue": pval_mean,
        "Direction": np.where(coef_sign > 0, "Positive", "Negative")
    }).sort_values("Mean_Coeff", ascending=False)

    sig_flat = [p for batch in sig_summary for p in batch]
    sig_counts = pd.Series(sig_flat).value_counts()

    batch_metrics_df = pd.DataFrame(batch_metrics)

    print("\n=== Predictor Summary Across Batches ===")
    print(predictor_summary)
    predictor_summary.to_csv("predictor_summary.csv", index=True)

    print("\n=== Predictor Significance Frequency ===")
    print(sig_counts)

    print("\n=== Batch-level Performance ===")
    print(batch_metrics_df.describe().loc[["mean","std"]])

    return {
        "batch_metrics": batch_metrics_df,
        "predictor_summary": predictor_summary,
        "predictor_significance_counts": sig_counts,
        "coef_df": coef_df,
        "pval_df": pval_df,
        "model_pvalues": model_pvalues
    }

def groupwise_drop1_selection(X, y, criterion="AIC"):
    """
    Step 1: Group related features (e.g. heartRate_min, heartRate_max, etc.)
    Step 2: Within each group, keep the most predictive representative
    Step 3: Run drop-one selection on the reduced set
    """
    import re, warnings
    warnings.filterwarnings("ignore")

    # --- 1️⃣ Group features by shared root name ---
    def base_name(col):
    # Remove min/max/mean/median/std after preall_
        return re.sub(r"^(preall)_(min|max|mean|median|std)_", r"\1_", col)
    groups = {}
    for col in X.columns:
        base = base_name(col)
        groups.setdefault(base, []).append(col)
    print(groups)
    # --- 2️⃣ Pick best representative from each group ---
    kept = []
    for base, cols in groups.items():
        if len(cols) == 1:
            kept.append(cols[0])
            continue

        best_col, best_score = None, float("inf")
        for col in cols:
            print(col)
            try:
                model = sm.Logit(y, sm.add_constant(X[[col]])).fit(disp=False)
                score = model.aic if criterion == "AIC" else model.bic
                if score < best_score:
                    best_col, best_score = col, score
            except Exception as e:
                print(e)
                continue
        if best_col:
            kept.append(best_col)
            print(f"✅ Keeping {best_col} as representative of {base}")

    # --- 3️⃣ Drop-one selection on reduced set ---
    X_reduced = X[kept]
    return drop1_logit_selection(X_reduced, y, criterion=criterion)


def preprocess_batch_first_phys(batch_path, out_path, events_path): 
    """
    Preprocess a batch of alarms and events to create a modeling-ready dataframe.
    Computes first physiological alarms, LOS, aggregates events, creates alarm flags
    and diagnosis dummies, then saves the result to out_path.
    """
    print(f"\nStarting preprocessing batch: {batch_path}") 
    # --------------------------- # Load data # --------------------------- 
    print("Loading events data...")
    events = pd.read_parquet(events_path)
    print("Loading alarm data...")
    alarms = pd.read_parquet(batch_path)
    # --------------------------- # Identify first physiological alarm # --------------------------- 
    events['start_ts'] = pd.to_datetime(events['start_ts'])
    events.loc[events['event_type'] == "admission", 'end_ts'] = pd.to_datetime(events.loc[events['event_type'] == "admission", 'end_ts'])
    admissions = events[events["event_type"] == "admission"]
    print(f"Loaded events ({len(events)} rows), alarms ({len(alarms)} rows), admissions ({len(admissions)} rows)")
    phys_alarms = alarms[(alarms['abnormalFlags'].str.endswith(',SP')) & ~alarms["alarmName"].astype(str).str.contains("unityDevice", na=False)]    
    first_phys_alarm = phys_alarms.groupby(['aMRN','aCSN'])['earliest_time'].min().reset_index()
    first_phys_alarm.rename(columns={'earliest_time':'first_phys_alarm_ts'}, inplace=True)
    print(f"Found first physiological alarms for {len(first_phys_alarm)} patient-admissions")
    # --------------------------- # Compute LOS for each admission # ---------------------------
    # Merge first_phys_alarm onto admissions to get timestamp info
    admissions = admissions.merge( first_phys_alarm, on=['aMRN','aCSN'], how='left' )
    admissions['LOS_hours'] = admissions.apply(compute_los, axis=1)
    # Keep only relevant columns
    los_df = admissions[['aMRN','aCSN','LOS_hours']]
    # Merge first physiological alarm onto events # ---------------------------
    first_phys_alarm['first_phys_alarm_ts'] = pd.to_datetime(first_phys_alarm['first_phys_alarm_ts'])
    events = events.merge(first_phys_alarm, on=['aMRN','aCSN'], how='left')
    # Add flag for had physiological alarm
    events['had_phys_alarm'] = events['first_phys_alarm_ts'].notna().astype(int)
    # --------------------------- # Select top and numeric-like codes # --------------------------- 
    events['value_numeric'] = pd.to_numeric(events['value'], errors='coerce')
    topcodes = events['code'].value_counts().head(50).index.tolist()
    numericlikecodes = [code for code, group in events.groupby('code') if is_mostly_numeric(group)]
    features_to_keep = list(set(topcodes + numericlikecodes))
    print(f"Selected {len(features_to_keep)} features for modeling")
    # --------------------------- # Define event windows (handling NO-ALARM patients correctly) # --------------------------
    events_preall = events[ (events['start_ts'] < events['first_phys_alarm_ts']) | (events['first_phys_alarm_ts'].isna()) ]
    # --------------------------- # Filter to only actively modeled features # ---------------------------
    events_preall_filt = events_preall[events_preall['code'].isin(features_to_keep)].dropna(subset=['value_numeric'])
    print(f"Pre-all events: {len(events_preall_filt)} rows")
    # --------------------------- # Aggregation function # ---------------------------
    events_preall_pivot = agg_events(events_preall_filt, "preall")
    # --------------------------- # Alarms: pivot to wide # ---------------------------
    alarms['alarm_combo'] = alarms['alarmName'] + alarms['abnormalFlags']
    alarmpivot = alarms.groupby(['aMRN','aCSN','alarm_combo']).size().unstack(fill_value=0).reset_index()
    alarmcols = [col for col in alarmpivot.columns if col not in ['aMRN','aCSN']]
    alarmpivot[alarmcols] = (alarmpivot[alarmcols] > 0).astype(int)
    # Physiological alarm indicator (redundant with had_phys_alarm but OK)
    phys_alarm_cols = [col for col in alarmcols if col.endswith(',SP')]
    alarmpivot['any_phys_alarm'] = (alarmpivot[phys_alarm_cols].sum(axis=1) > 0).astype(int)
    # --------------------------- # Diagnosis dummies # ---------------------------
    topdiagnoses = admissions['value'].value_counts().head(20).index
    diagnosis_dummies = pd.get_dummies(admissions[admissions['value'].isin(topdiagnoses)], columns=['value'], prefix='dx')
    diagnosis_dummies = diagnosis_dummies[['aMRN','aCSN'] + [col for col in diagnosis_dummies.columns if
        col.startswith('dx_')]]
    # --------------------------- # Merge everything # ---------------------------
    df_model = ( events_preall_pivot .merge(alarmpivot, on=['aMRN','aCSN'], how='outer')
        .merge(events[['aMRN','aCSN','had_phys_alarm']].drop_duplicates(), on=['aMRN','aCSN'], how='left')
        .merge(diagnosis_dummies, on=['aMRN','aCSN'], how='left') .merge(los_df,on=['aMRN','aCSN'],how='left') )
    print(f"Final model DataFrame shape: {df_model.shape}")
    # --------------------------- # Save output # --------------------------- 
    print(f"Saving batch features to {out_path}...")
    df_model.to_pickle(out_path)
    print(f"Batch saved successfully: {out_path}")



def run_modeling(config_path="config/config.yaml"):
    """Main workflow for preprocessing and leave-one-batch-out modeling."""
    cfg = load_config(config_path)
    
    paths_cfg = cfg.get("paths", {})
    batching_cfg = cfg.get("batching", {})
    modeling_cfg = cfg.get("modeling", {})
    
    # --- Paths ---
    processed_dir = paths_cfg.get("processed_dir", "data/processed")
    events_file = paths_cfg.get("events_file")
    results_file = modeling_cfg.get("results_file") or os.path.join(processed_dir, "lobo_results.pkl")
    alarm_prefix = batching_cfg.get("alarm_prefix")
    # --- Check if modeling already done --- 
    results_exist = Path(results_file).exists() 
    batch_feature_files = sorted(glob.glob(os.path.join(processed_dir, "df_model_*.pkl"))) 
    all_batches_exist = alarm_prefix and batch_feature_files 
    if results_exist and all_batches_exist:
        print(f"All outputs already exist. Skipping modeling. ({results_file})") 
        return
    # --- Batching ---
    if not all_batches_exist:
        if alarm_prefix:
            print(f"Searching for alarm files with prefix {alarm_prefix} in {processed_dir}...")
            alarm_files = sorted(glob.glob(os.path.join(processed_dir, f"{alarm_prefix}*.parquet")))
            
            if not alarm_files:
                print(f"No alarm files found with prefix {alarm_prefix} in {processed_dir}")
            else:
                for batch_path in alarm_files:
                    batch_basename = os.path.basename(batch_path).replace(".parquet", "")
                    out_path = os.path.join(processed_dir, f"df_model_{batch_basename}.pkl")
                    preprocess_batch_first_phys(batch_path, out_path, events_file)
                print("\nAll batches processed successfully.")
    else: 
        print(f"Featured batch files already exists, moving straight to modeling")

    # --- Modeling ---
    target = modeling_cfg.get("target")

    if target:
        if results_file and Path(results_file).exists():
            with open(results_file, "rb") as f:
                saved_results = pickle.load(f)
            sig_counts = saved_results.get("predictor_significance_counts", {})
            common_predictors = [p for p, c in sig_counts.items() if c > 5]
        else:
            if not batch_feature_files:
                print("No feature files found for modeling. Please preprocess first.")
                return

            print("Checking for common valid predictors across all batches...")
            id_cols = ['aMRN', 'aCSN']
            exclude_cols = modeling_cfg.get('exclude_cols',["any_phys_alarm"])
            common_predictors = get_common_predictors_across_files(
                batch_feature_files, id_cols, exclude_cols, target
            )

            print("Running cross-validation using common predictors...")
            print("\n--- BUILDING PREDICTOR SETS ---")

        results_dict = leave_one_batch_out_drop1(
            batch_feature_files,
            common_predictors,
            target
        )

        with open(results_file, "wb") as f:
            pickle.dump(results_dict, f)
        print(f"Results saved to {results_file}")

if __name__ == "__main__":
    run_modeling()

