"""
Algorithm-Specific Preprocessing Pipelines using ColumnTransformer and Scikit-learn Pipelines.
Ensures zero data leakage, strict feature alignment, and identical training/inference behavior.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from src.features import AcademicFeatureEngineer, get_engineered_feature_names
from src.schema import (
    CHECKPOINT_SEM2,
    get_binary_features,
    get_nominal_features,
    get_numeric_and_ordinal_features,
)


def build_column_transformer(
    model_family: str,
    checkpoint: str = CHECKPOINT_SEM2,
    enable_engineering: bool = True,
    include_sensitive: bool = True,
    scaler_type: str = "standard",
) -> Tuple[ColumnTransformer, List[str]]:
    """
    Create an algorithm-appropriate ColumnTransformer.

    model_family:
      - 'linear': Standard/Robust scaling + OneHotEncoding (for LR, SVM, KNN)
      - 'tree': Median imputation + OneHotEncoding without scaling (for RF, DT, ET, GBC)
      - 'hist_gb': Median imputation + OrdinalEncoding for native categorical splits
    """
    num_base = get_numeric_and_ordinal_features(checkpoint, include_sensitive=include_sensitive)
    eng_cols = get_engineered_feature_names(checkpoint, enable_engineering=enable_engineering)
    if enable_engineering and not include_sensitive:
        eng_cols = [f for f in eng_cols if f != "non_traditional_age_flag"]
    numeric_cols = num_base + eng_cols
    nominal_cols = get_nominal_features(checkpoint, include_sensitive=include_sensitive)
    binary_cols = get_binary_features(checkpoint, include_sensitive=include_sensitive)

    if model_family == "linear":
        scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ])
        nom_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)),
        ])
        bin_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ])
    elif model_family == "tree":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        nom_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)),
        ])
        bin_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ])
    elif model_family == "hist_gb":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        nom_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)),
        ])
        bin_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ])
    else:
        raise ValueError(f"Unsupported model_family '{model_family}'.")

    transformers = []
    if numeric_cols:
        transformers.append(("num", num_pipe, numeric_cols))
    if nominal_cols:
        transformers.append(("nom", nom_pipe, nominal_cols))
    if binary_cols:
        transformers.append(("bin", bin_pipe, binary_cols))

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    cat_indices = list(range(len(numeric_cols), len(numeric_cols) + len(nominal_cols)))
    return ct, cat_indices


def build_model_pipeline(
    estimator,
    model_family: str,
    checkpoint: str = CHECKPOINT_SEM2,
    enable_engineering: bool = True,
    include_sensitive: bool = True,
    scaler_type: str = "standard",
) -> Pipeline:
    """Wrap feature engineer, column transformer, and estimator in a single atomic Pipeline."""
    fe = AcademicFeatureEngineer(
        checkpoint=checkpoint,
        enable_engineering=enable_engineering,
        include_sensitive=include_sensitive,
    )
    ct, _ = build_column_transformer(
        model_family=model_family,
        checkpoint=checkpoint,
        enable_engineering=enable_engineering,
        include_sensitive=include_sensitive,
        scaler_type=scaler_type,
    )
    return Pipeline([
        ("feature_engineer", fe),
        ("preprocessor", ct),
        ("classifier", estimator),
    ])
