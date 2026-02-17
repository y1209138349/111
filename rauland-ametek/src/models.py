# FILE: models.py
"""
Trainers for XGBoost and Drop-one logistic selection.
Includes drop1 logic (groupwise selection) preserved from original code.
"""
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import warnings
import os
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, average_precision_score

warnings.filterwarnings('ignore')


# ------------------------- XGBoost Trainer -------------------------
class XGBTrainer:
    def __init__(self, xgb_params: Dict[str, Any], threshold: float = 0.5):
        from xgboost import XGBClassifier
        self.model = XGBClassifier(**xgb_params)
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.model.fit(X, y)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self, predictors: List[str]):
        try:
            return dict(zip(predictors, self.model.feature_importances_))
        except Exception:
            return None

    def compute_metrics(self, y_true, y_pred, y_prob):
        return {
            "AUC_ROC": float(roc_auc_score(y_true, y_prob)),
            "AUC_PR": float(average_precision_score(y_true, y_prob)),
            "Accuracy": float(accuracy_score(y_true, y_pred)),
            "Weighted_F1": float(f1_score(y_true, y_pred, average='weighted')),
        }


# ------------------------- Drop-one Logistic Trainer -------------------------
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler


def drop_highly_correlated(df: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    if to_drop:
        print(f"[MODELS] Dropping {len(to_drop)} correlated columns")
    return df.drop(columns=to_drop, errors='ignore')


def drop1_logit_selection(X: pd.DataFrame, y: pd.Series, criterion: str = "AIC"):
    warnings.filterwarnings('ignore')
    Xc = sm.add_constant(X)
    current_model = sm.Logit(y, Xc).fit(disp=False)
    best_score = current_model.aic if criterion == "AIC" else current_model.bic

    improved = True
    while improved and len(Xc.columns) > 2:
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
            print(f"[MODELS] Dropping {drop_candidate} improved {criterion}: {best_score:.2f} -> {new_score:.2f}")
            Xc = Xc.drop(columns=[drop_candidate])
            best_score = new_score
        else:
            improved = False

    final_model = sm.Logit(y, Xc).fit(disp=False)
    return final_model, Xc


def groupwise_drop1_selection(X: pd.DataFrame, y: pd.Series, criterion: str = "AIC"):
    """Group related features and pick a representative per group before running drop-one.

    Behavior tries to match the original — grouping by a base name and choosing the
    column with best AIC/BIC when modeled alone.
    """
    import re
    warnings.filterwarnings('ignore')

    def base_name(col: str) -> str:
        # keep base token; remove known suffix patterns e.g., preall_min_...
        return re.sub(r"^(preall)_(min|max|mean|median|std)_", r"\1_", col)

    groups = {}
    for col in X.columns:
        base = base_name(col)
        groups.setdefault(base, []).append(col)

    kept = []
    for base, cols in groups.items():
        if len(cols) == 1:
            kept.append(cols[0])
            continue

        best_col, best_score = None, float('inf')
        for col in cols:
            try:
                model = sm.Logit(y, sm.add_constant(X[[col]])).fit(disp=False)
                score = model.aic if criterion == "AIC" else model.bic
                if score < best_score:
                    best_col, best_score = col, score
            except Exception:
                continue
        if best_col:
            kept.append(best_col)
            print(f"[MODELS] Keeping {best_col} as representative for group {base}")

    X_reduced = X[kept]
    return drop1_logit_selection(X_reduced, y, criterion=criterion)

class Drop1LogitTrainer:
    def __init__(self, threshold: float = 0.5, criterion: str = "AIC",
                 save_cols_csv="data/new_scaled_columns.csv"):
        self.threshold = threshold
        self.criterion = criterion
        self.model = None
        self.selected_cols = None      # final feature names (no const)
        self.save_cols_csv = save_cols_csv
        self.batch_num = 0
        self.scaler = None             # scaler for selected_cols only

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.batch_num += 1

        # 1) Drop constant and highly correlated cols (on raw X)
        variable_cols = [c for c in X.columns if X[c].nunique() > 1]
        X = X[variable_cols]
        X = drop_highly_correlated(X)

        # 2) (optional) log the pre‑selection columns
        if self.save_cols_csv:
            os.makedirs(os.path.dirname(self.save_cols_csv), exist_ok=True)
            df_cols = pd.DataFrame({"columns": X.columns})
            df_cols["batch"] = self.batch_num
            if os.path.exists(self.save_cols_csv):
                df_cols.to_csv(self.save_cols_csv, mode="a", header=False, index=False)
            else:
                df_cols.to_csv(self.save_cols_csv, index=False)

        # 3) TEMPORARY scaler for feature selection
        tmp_scaler = StandardScaler()
        X_scaled_tmp = pd.DataFrame(
            tmp_scaler.fit_transform(X),
            columns=X.columns,
            index=X.index,
        )

        # 4) Drop‑1 selection on scaled tmp data
        final_model, Xc_tmp = groupwise_drop1_selection(
            X_scaled_tmp, y, criterion=self.criterion
        )

        # 5) Identify final selected columns (no constant)
        cols = [c for c in Xc_tmp.columns if c != "const"]
        self.selected_cols = cols

        # 6) Fit REAL scaler only on selected columns in ORIGINAL X
        self.scaler = StandardScaler()
        X_sel = X[cols]
        X_sel_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_sel),
            columns=cols,
            index=X.index,
        )

        # 7) Refit final model on consistently scaled, selected columns
        Xc_final = sm.add_constant(X_sel_scaled, has_constant="add")
        self.model = sm.Logit(y, Xc_final).fit(disp=False)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None or self.selected_cols is None:
            raise ValueError("Model not fitted yet.")

        cols = self.selected_cols

        # Ensure all selected columns exist; fill missing with 0
        for c in cols:
            if c not in X.columns:
                X[c] = 0

        # Subset in the exact trained order
        Xsub = X[cols]

        # Scale with the selected‑cols scaler
        Xsub_scaled = pd.DataFrame(
            self.scaler.transform(Xsub),
            columns=cols,
            index=Xsub.index,
        )

        # Add constant and predict
        Xsub_scaled_c = sm.add_constant(Xsub_scaled, has_constant="add")
        return self.model.predict(Xsub_scaled_c)

    def get_feature_importance(self, predictors: list):
        try:
            return self.model.params.to_dict()
        except Exception:
            return None

    def compute_metrics(self, y_true, y_pred, y_prob):
        return {
            "AUC": float(roc_auc_score(y_true, y_prob)),
            "Accuracy": float(accuracy_score(y_true, y_pred)),
            "Weighted_F1": float(f1_score(y_true, y_pred, average='weighted')),
            "Model_pvalue": float(getattr(self.model, 'llr_pvalue', np.nan)),
        }
