"""
Dataset preprocessing, feature engineering, and feature selection pipelines.
All stateful transforms implement scikit-learn fit/transform semantics so they
run strictly after train/test splitting to prevent data leakage.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

ID_NAME_HINTS = {
    "id",
    "ids",
    "index",
    "record_id",
    "user_id",
    "customer_id",
    "student_id",
    "employee_id",
    "product_id",
    "transaction_id",
    "order_id",
    "booking_id",
    "patient_id",
}


def _clean_numeric_series(series: pd.Series) -> Tuple[pd.Series, float]:
    """Attempts numeric coercion (stripping currency/commas/percent); returns (series, numeric_ratio)."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float), 0.0
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.notna().sum()
        return pd.to_numeric(series, errors="coerce"), 1.0 if non_null > 0 else 0.0

    non_null_mask = series.notna() & (series.astype(str).str.strip() != "")
    total_non_null = int(non_null_mask.sum())
    if total_non_null == 0:
        return pd.Series(np.nan, index=series.index, dtype=float), 0.0

    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"^(?:rs\.?|inr|usd|eur|gbp)\s*", "", regex=True, flags=re.IGNORECASE)
        .str.replace(r"[₹$€£¥,\s]", "", regex=True)
        .str.replace(r"%$", "", regex=True)
    )
    coerced = pd.to_numeric(cleaned, errors="coerce")
    valid_ratio = float(coerced[non_null_mask].notna().sum()) / float(total_non_null)
    return coerced, valid_ratio


def _detect_datetime_series(series: pd.Series) -> Tuple[pd.Series, float]:
    """Detects datetime columns without misclassifying pure numbers."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, 1.0
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return pd.Series(pd.NaT, index=series.index), 0.0

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return pd.Series(pd.NaT, index=series.index), 0.0

    date_like = non_null.str.contains(r"[-/:T]", regex=True)
    if float(date_like.mean()) < 0.6:
        return pd.Series(pd.NaT, index=series.index), 0.0

    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    valid_ratio = float(parsed.loc[non_null.index].notna().mean())
    return parsed, valid_ratio


def is_identifier_column(col_name: str, series: pd.Series) -> bool:
    """Identifies ID-like columns that should not drive predictive splits."""
    low = str(col_name).strip().lower()
    if low in ID_NAME_HINTS or low.endswith("_id") or low.endswith("_code"):
        return True
    if pd.api.types.is_integer_dtype(series) and len(series) >= 10:
        if series.nunique(dropna=True) == len(series) and ("id" in low or "no" in low):
            return True
    return False


def analyze_ml_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Profiles dataset columns, missingness, and recommends ML tasks and target columns.
    """
    if df is None or df.empty:
        return {
            "rows": 0,
            "columns": 0,
            "numeric_columns": [],
            "categorical_columns": [],
            "date_columns": [],
            "id_columns": [],
            "missing_by_column": {},
            "total_missing": 0,
            "recommended_targets": {"regression": [], "classification": []},
            "recommended_tasks": [],
        }

    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    date_cols: List[str] = []
    id_cols: List[str] = []
    missing_by_col: Dict[str, Dict[str, Any]] = {}

    n_rows = len(df)
    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        unique_count = int(s.nunique(dropna=True))
        missing_by_col[str(col)] = {
            "missing_count": null_count,
            "missing_pct": round((null_count / max(n_rows, 1)) * 100.0, 2),
            "unique_count": unique_count,
        }

        if is_identifier_column(str(col), s):
            id_cols.append(str(col))
            continue

        _, dt_ratio = _detect_datetime_series(s)
        if dt_ratio >= 0.75:
            date_cols.append(str(col))
            continue

        _, num_ratio = _clean_numeric_series(s)
        if num_ratio >= 0.75:
            numeric_cols.append(str(col))
        else:
            categorical_cols.append(str(col))

    reg_targets = [
        c for c in numeric_cols
        if df[c].nunique(dropna=True) > 5
    ] or list(numeric_cols)

    clf_targets = [
        c for c in categorical_cols
        if 2 <= df[c].nunique(dropna=True) <= 15
    ] + [
        c for c in numeric_cols
        if 2 <= df[c].nunique(dropna=True) <= 6
    ]

    recommended_tasks: List[str] = []
    if reg_targets and len(numeric_cols) + len(categorical_cols) >= 2:
        recommended_tasks.append("regression")
    if clf_targets and len(numeric_cols) + len(categorical_cols) >= 2:
        recommended_tasks.append("classification")
    if len(numeric_cols) >= 2 and n_rows >= 6:
        recommended_tasks.append("clustering")
    if len(df.columns) >= 2 and n_rows >= 4:
        recommended_tasks.append("recommendation")
    if date_cols and numeric_cols and n_rows >= 6:
        recommended_tasks.append("forecasting")
    if numeric_cols and n_rows >= 6:
        recommended_tasks.append("anomaly_detection")

    return {
        "rows": n_rows,
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "date_columns": date_cols,
        "id_columns": id_cols,
        "missing_by_column": missing_by_col,
        "total_missing": int(df.isna().sum().sum()),
        "recommended_targets": {
            "regression": reg_targets,
            "classification": clf_targets,
        },
        "recommended_tasks": recommended_tasks,
    }


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """
    Leak-free feature engineering transformer applied inside scikit-learn Pipelines:
    - Coerces numeric-like strings (currency, %, commas)
    - Expands datetime columns into year, month, dayofweek, and numeric epoch days
    - Emits missingness indicator flags for columns containing nulls during fit
    - Creates interaction/ratio features for top numeric feature pairs
    """

    def __init__(
        self,
        enable_feature_engineering: bool = True,
        max_interactions: int = 3,
    ):
        self.enable_feature_engineering = enable_feature_engineering
        self.max_interactions = max_interactions

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureEngineeringTransformer":
        df = pd.DataFrame(X).copy()
        self.input_columns_: List[str] = [str(c) for c in df.columns]
        self.numeric_cols_: List[str] = []
        self.date_cols_: List[str] = []
        self.categorical_cols_: List[str] = []
        self.missing_indicator_cols_: List[str] = []
        self.interaction_pairs_: List[Tuple[str, str]] = []
        self.engineered_features_: List[str] = []

        for col in self.input_columns_:
            s = df[col]
            if s.isna().any():
                self.missing_indicator_cols_.append(col)

            _, dt_ratio = _detect_datetime_series(s)
            if dt_ratio >= 0.75:
                self.date_cols_.append(col)
                continue

            _, num_ratio = _clean_numeric_series(s)
            if num_ratio >= 0.75:
                self.numeric_cols_.append(col)
            else:
                self.categorical_cols_.append(col)

        if self.enable_feature_engineering:
            for col in self.date_cols_:
                self.engineered_features_.extend(
                    [f"{col}__year", f"{col}__month", f"{col}__dayofweek", f"{col}__epoch_days"]
                )
            for col in self.missing_indicator_cols_:
                self.engineered_features_.append(f"{col}__is_missing")

            if len(self.numeric_cols_) >= 2:
                pairs: List[Tuple[str, str]] = []
                for i in range(len(self.numeric_cols_)):
                    for j in range(i + 1, len(self.numeric_cols_)):
                        pairs.append((self.numeric_cols_[i], self.numeric_cols_[j]))
                        if len(pairs) >= self.max_interactions:
                            break
                    if len(pairs) >= self.max_interactions:
                        break
                self.interaction_pairs_ = pairs
                for c1, c2 in pairs:
                    self.engineered_features_.extend([f"{c1}__x__{c2}", f"{c1}__ratio__{c2}"])

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()
        out = pd.DataFrame(index=df.index)

        for col in self.numeric_cols_:
            if col in df.columns:
                coerced, _ = _clean_numeric_series(df[col])
                out[col] = coerced
            else:
                out[col] = np.nan

        for col in self.categorical_cols_:
            if col in df.columns:
                out[col] = df[col].where(df[col].notna(), np.nan).astype(object)
            else:
                out[col] = np.nan

        if self.enable_feature_engineering:
            for col in self.date_cols_:
                if col in df.columns:
                    parsed, _ = _detect_datetime_series(df[col])
                else:
                    parsed = pd.Series(pd.NaT, index=df.index)
                out[f"{col}__year"] = parsed.dt.year.astype(float)
                out[f"{col}__month"] = parsed.dt.month.astype(float)
                out[f"{col}__dayofweek"] = parsed.dt.dayofweek.astype(float)
                out[f"{col}__epoch_days"] = (
                    (parsed - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400.0
                ).astype(float)

            for col in self.missing_indicator_cols_:
                if col in df.columns:
                    out[f"{col}__is_missing"] = df[col].isna().astype(float)
                else:
                    out[f"{col}__is_missing"] = 1.0

            for c1, c2 in self.interaction_pairs_:
                v1 = out[c1].fillna(0.0).astype(float)
                v2 = out[c2].fillna(0.0).astype(float)
                out[f"{c1}__x__{c2}"] = v1 * v2
                denom = np.where(np.abs(v2) > 1e-6, v2, 1.0)
                out[f"{c1}__ratio__{c2}"] = np.where(np.abs(v2) > 1e-6, v1 / denom, 0.0)
        else:
            # Convert date columns to epoch days even when extra engineered features are off
            for col in self.date_cols_:
                if col in df.columns:
                    parsed, _ = _detect_datetime_series(df[col])
                    out[f"{col}__epoch_days"] = (
                        (parsed - pd.Timestamp("1970-01-01")).dt.total_seconds() / 86400.0
                    ).astype(float)

        self.output_numeric_cols_ = [
            c for c in out.columns if c not in self.categorical_cols_
        ]
        self.output_categorical_cols_ = [
            c for c in self.categorical_cols_ if c in out.columns
        ]
        return out


def build_column_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    scaling: str = "standard",
) -> ColumnTransformer:
    """Builds a ColumnTransformer for numeric imputation+scaling and categorical one-hot encoding."""
    scaler = RobustScaler() if scaling == "robust" else StandardScaler()
    transformers = []

    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        max_categories=20,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_transformed_feature_names(
    preprocessor: ColumnTransformer,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> List[str]:
    """Extracts human-readable feature names after ColumnTransformer fit."""
    names: List[str] = []
    if numeric_cols and "num" in preprocessor.named_transformers_:
        names.extend(numeric_cols)
    if categorical_cols and "cat" in preprocessor.named_transformers_:
        cat_pipe = preprocessor.named_transformers_["cat"]
        encoder = cat_pipe.named_steps.get("encoder")
        if encoder is not None and hasattr(encoder, "get_feature_names_out"):
            names.extend(list(encoder.get_feature_names_out(categorical_cols)))
    return names


def select_features_summary(
    X_train_transformed: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    task_type: str,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Runs VarianceThreshold + SelectKBest on already-split training matrix
    and returns selected mask and ranked feature scores.
    """
    if X_train_transformed.shape[1] == 0:
        return {"selected_features": [], "feature_scores": [], "dropped_zero_variance": []}

    vt = VarianceThreshold(threshold=0.0)
    X_vt = vt.fit_transform(X_train_transformed)
    support_vt = vt.get_support()
    kept_names = [n for n, keep in zip(feature_names, support_vt) if keep]
    dropped_vt = [n for n, keep in zip(feature_names, support_vt) if not keep]

    if X_vt.shape[1] == 0:
        return {
            "selected_features": [],
            "feature_scores": [],
            "dropped_zero_variance": dropped_vt,
        }

    k = min(top_k or X_vt.shape[1], X_vt.shape[1])
    score_func = f_classif if task_type == "classification" else f_regression
    selector = SelectKBest(score_func=score_func, k=k)
    selector.fit(X_vt, y_train)

    scores = np.nan_to_num(selector.scores_, nan=0.0, posinf=0.0, neginf=0.0)
    ranked = sorted(
        [
            {
                "feature": name,
                "score": round(float(score), 4),
                "selected": bool(sel),
            }
            for name, score, sel in zip(kept_names, scores, selector.get_support())
        ],
        key=lambda item: item["score"],
        reverse=True,
    )

    return {
        "selected_features": [item["feature"] for item in ranked if item["selected"]],
        "feature_scores": ranked[:20],
        "dropped_zero_variance": dropped_vt,
    }


class AutoTabularPreprocessor(BaseEstimator, TransformerMixin):
    """
    Leak-free end-to-end tabular preprocessor combining:
    1. FeatureEngineeringTransformer
    2. ColumnTransformer (median/most_frequent imputation, scaling, one-hot encoding)
    3. VarianceThreshold
    4. Optional SelectKBest supervised feature selection
    """

    def __init__(
        self,
        enable_feature_engineering: bool = True,
        enable_feature_selection: bool = False,
        top_k_features: Optional[int] = None,
        task_type: str = "regression",
        scaling: str = "standard",
    ):
        self.enable_feature_engineering = enable_feature_engineering
        self.enable_feature_selection = enable_feature_selection
        self.top_k_features = top_k_features
        self.task_type = task_type
        self.scaling = scaling

    def fit(self, X: pd.DataFrame, y: Any = None) -> "AutoTabularPreprocessor":
        self.fe_ = FeatureEngineeringTransformer(
            enable_feature_engineering=self.enable_feature_engineering
        )
        X_fe = self.fe_.fit_transform(X, y)
        self.col_transformer_ = build_column_preprocessor(
            self.fe_.output_numeric_cols_,
            self.fe_.output_categorical_cols_,
            scaling=self.scaling,
        )
        X_mat = self.col_transformer_.fit_transform(X_fe)
        raw_names = get_transformed_feature_names(
            self.col_transformer_,
            self.fe_.output_numeric_cols_,
            self.fe_.output_categorical_cols_,
        )

        if X_mat.shape[1] == 0:
            self.vt_ = None
            self.selector_ = None
            self.feature_names_out_ = []
            return self

        self.vt_ = VarianceThreshold(threshold=0.0)
        X_vt = self.vt_.fit_transform(X_mat)
        kept = [n for n, k in zip(raw_names, self.vt_.get_support()) if k]

        self.selector_ = None
        if (
            self.enable_feature_selection
            and y is not None
            and X_vt.shape[1] > 1
        ):
            k_val = min(self.top_k_features or max(1, int(X_vt.shape[1] * 0.8)), X_vt.shape[1])
            score_fn = f_classif if self.task_type == "classification" else f_regression
            self.selector_ = SelectKBest(score_func=score_fn, k=k_val)
            self.selector_.fit(X_vt, y)
            kept = [n for n, s in zip(kept, self.selector_.get_support()) if s]

        self.feature_names_out_ = kept
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_fe = self.fe_.transform(X)
        X_mat = self.col_transformer_.transform(X_fe)
        if self.vt_ is not None:
            X_mat = self.vt_.transform(X_mat)
        if self.selector_ is not None:
            X_mat = self.selector_.transform(X_mat)
        return X_mat

    def get_feature_names_out(self, input_features: Any = None) -> List[str]:
        return list(self.feature_names_out_)

