from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import BinaryIO

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression


MODEL_PATH = Path("lung_cancer_diagnostic_model.joblib")
MULTI_MODEL_PATH = Path("lung_cancer_multimodel.joblib")
PREFERRED_MULTI_MODEL_PATHS = (
    Path("lung_cancer_multimodel_combined_80_20_platt_calibrated.joblib"),
    Path("lung_cancer_multimodel_full_matrix_stable50_calibrated_dev.joblib"),
    MULTI_MODEL_PATH,
)
DEFAULT_RESULT_PATH = Path("final_diagnostic_results.csv")
CALIBRATION_CONFIG_PATH = Path("calibration_config.json")
ENSEMBLE_MODEL_NAMES = ("RandomForest", "SVM")
ENSEMBLE_CANCER_THRESHOLD = 58.0
DEFAULT_STACKING_CANCER_THRESHOLD = 47.0
HIGH_RISK_THRESHOLD = 70.0
FOLLOW_UP_THRESHOLD = 40.0
GENE_ID_PREFIXES = ("ENSG", "ENST", "ENSP")
ANNOTATION_COLUMN_KEYWORDS = (
    "gene_chr",
    "gene_chrom",
    "gene_start",
    "gene_end",
    "gene_length",
    "gene_name",
    "gene_symbol",
    "gene_type",
    "gene_biotype",
    "chromosome",
    "chr",
    "start",
    "end",
    "length",
    "strand",
    "description",
)
DEFAULT_HOUSEKEEPING_GENE_SYMBOLS = frozenset(
    {
        "ACTB",
        "B2M",
        "EEF1A1",
        "GAPDH",
        "GUSB",
        "HMBS",
        "HPRT1",
        "PGK1",
        "POLR2A",
        "PPIA",
        "RPL13A",
        "RPL19",
        "RPL32",
        "RPLP0",
        "RPS18",
        "RPS27A",
        "SDHA",
        "TBP",
        "TFRC",
        "TUBA1B",
        "TUBB",
        "UBC",
        "YWHAZ",
    }
)
DEFAULT_HOUSEKEEPING_GENE_IDS = frozenset(
    {
        "ENSG00000072274",
        "ENSG00000073578",
        "ENSG00000075624",
        "ENSG00000089157",
        "ENSG00000102144",
        "ENSG00000108298",
        "ENSG00000111640",
        "ENSG00000112592",
        "ENSG00000123416",
        "ENSG00000142541",
        "ENSG00000143947",
        "ENSG00000144713",
        "ENSG00000150991",
        "ENSG00000156508",
        "ENSG00000164924",
        "ENSG00000165704",
        "ENSG00000166710",
        "ENSG00000169919",
        "ENSG00000181222",
        "ENSG00000196230",
        "ENSG00000196262",
        "ENSG00000231500",
        "ENSG00000256269",
    }
)


def gene_id_without_version(gene_id: object) -> str:
    return str(gene_id).strip().split(".", maxsplit=1)[0]


def is_housekeeping_gene(gene: object) -> bool:
    gene_text = str(gene).strip()
    return (
        gene_text.upper() in DEFAULT_HOUSEKEEPING_GENE_SYMBOLS
        or gene_id_without_version(gene_text) in DEFAULT_HOUSEKEEPING_GENE_IDS
    )


class SampleRankTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, output_range: tuple[float, float] = (0.0, 1.0)):
        self.output_range = output_range
        self.feature_names_in_ = []

    def fit(self, X, y=None):
        self.feature_names_in_ = [str(column) for column in X.columns]
        return self

    def transform(self, X):
        numeric = X.apply(pd.to_numeric, errors="coerce").fillna(0)
        ranks = numeric.rank(axis=1, method="average", pct=True)
        low, high = self.output_range
        scaled = low + ranks * (high - low)
        return pd.DataFrame(scaled, index=X.index, columns=X.columns)


class BatchGeneZScoreTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, clip_value: float = 5.0):
        self.clip_value = clip_value
        self.feature_names_in_ = []

    def fit(self, X, y=None):
        self.feature_names_in_ = [str(column) for column in X.columns]
        return self

    def transform(self, X):
        numeric = X.apply(pd.to_numeric, errors="coerce").fillna(0)
        means = numeric.mean(axis=0)
        stds = numeric.std(axis=0).replace(0, 1.0)
        scaled = (numeric - means) / stds
        if self.clip_value is not None:
            scaled = scaled.clip(lower=-self.clip_value, upper=self.clip_value)
        return pd.DataFrame(scaled, index=X.index, columns=X.columns)


class ConvolutionalFeatureClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        kernel_sizes: tuple[int, ...] = (3, 5, 7),
        n_filters_per_kernel: int = 16,
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
    ):
        self.kernel_sizes = kernel_sizes
        self.n_filters_per_kernel = n_filters_per_kernel
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        x_array = self._as_numeric_array(X)
        self.feature_names_in_ = [str(column) for column in getattr(X, "columns", range(x_array.shape[1]))]
        self.mean_ = x_array.mean(axis=0)
        self.scale_ = x_array.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0

        rng = np.random.default_rng(self.random_state)
        self.filters_ = {}
        self.biases_ = {}
        for kernel_size in self.kernel_sizes:
            if kernel_size > x_array.shape[1]:
                continue
            filters = rng.normal(0, 1 / np.sqrt(kernel_size), size=(self.n_filters_per_kernel, kernel_size))
            self.filters_[int(kernel_size)] = filters
            self.biases_[int(kernel_size)] = rng.normal(0, 0.05, size=self.n_filters_per_kernel)

        feature_matrix = self._extract_features(x_array)
        self.classifier_ = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.classifier_.fit(feature_matrix, y)
        self.classes_ = self.classifier_.classes_
        return self

    def predict(self, X):
        return self.classifier_.predict(self._extract_features(self._as_numeric_array(X)))

    def predict_proba(self, X):
        return self.classifier_.predict_proba(self._extract_features(self._as_numeric_array(X)))

    def _as_numeric_array(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            numeric = X.apply(pd.to_numeric, errors="coerce").fillna(0)
            return numeric.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def _scale(self, x_array: np.ndarray) -> np.ndarray:
        return (x_array - self.mean_) / self.scale_

    def _extract_features(self, x_array: np.ndarray) -> np.ndarray:
        scaled = self._scale(x_array)
        feature_parts = [scaled.mean(axis=1, keepdims=True), scaled.std(axis=1, keepdims=True)]
        for kernel_size, filters in self.filters_.items():
            windows = sliding_window_view(scaled, window_shape=kernel_size, axis=1)
            activations = np.tensordot(windows, filters.T, axes=([2], [0])) + self.biases_[kernel_size]
            activations = np.maximum(activations, 0)
            feature_parts.append(activations.max(axis=1))
            feature_parts.append(activations.mean(axis=1))
        return np.concatenate(feature_parts, axis=1)


class AttentionFeatureClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        n_heads: int = 4,
        projection_dim: int = 8,
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
    ):
        self.n_heads = n_heads
        self.projection_dim = projection_dim
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        x_array = self._as_numeric_array(X)
        self.feature_names_in_ = [str(column) for column in getattr(X, "columns", range(x_array.shape[1]))]
        self.mean_ = x_array.mean(axis=0)
        self.scale_ = x_array.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0

        rng = np.random.default_rng(self.random_state)
        feature_count = x_array.shape[1]
        self.value_scale_ = rng.normal(0, 1, size=(self.projection_dim,))
        positions = np.arange(feature_count, dtype=np.float32)[:, None]
        frequencies = np.exp(
            np.arange(self.projection_dim, dtype=np.float32)
            * (-np.log(10000.0) / max(self.projection_dim - 1, 1))
        )
        self.position_embedding_ = np.sin(positions * frequencies)
        self.query_weights_ = rng.normal(
            0,
            1 / np.sqrt(self.projection_dim),
            size=(self.n_heads, self.projection_dim, self.projection_dim),
        )
        self.key_weights_ = rng.normal(
            0,
            1 / np.sqrt(self.projection_dim),
            size=(self.n_heads, self.projection_dim, self.projection_dim),
        )
        self.value_weights_ = rng.normal(
            0,
            1 / np.sqrt(self.projection_dim),
            size=(self.n_heads, self.projection_dim, self.projection_dim),
        )

        feature_matrix = self._extract_features(x_array)
        self.classifier_ = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.classifier_.fit(feature_matrix, y)
        self.classes_ = self.classifier_.classes_
        return self

    def predict(self, X):
        return self.classifier_.predict(self._extract_features(self._as_numeric_array(X)))

    def predict_proba(self, X):
        return self.classifier_.predict_proba(self._extract_features(self._as_numeric_array(X)))

    def _as_numeric_array(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            numeric = X.apply(pd.to_numeric, errors="coerce").fillna(0)
            return numeric.to_numpy(dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def _scale(self, x_array: np.ndarray) -> np.ndarray:
        return (x_array - self.mean_) / self.scale_

    def _extract_features(self, x_array: np.ndarray) -> np.ndarray:
        scaled = self._scale(x_array)
        tokens = scaled[:, :, None] * self.value_scale_[None, None, :] + self.position_embedding_[None, :, :]
        feature_parts = [scaled.mean(axis=1, keepdims=True), scaled.std(axis=1, keepdims=True)]
        for head_index in range(self.n_heads):
            query = tokens @ self.query_weights_[head_index]
            key = tokens @ self.key_weights_[head_index]
            value = tokens @ self.value_weights_[head_index]
            scores = (query @ np.swapaxes(key, 1, 2)) / np.sqrt(self.projection_dim)
            scores -= scores.max(axis=-1, keepdims=True)
            attention = np.exp(scores)
            attention /= attention.sum(axis=-1, keepdims=True)
            context = attention @ value
            feature_parts.append(context.mean(axis=1))
            feature_parts.append(context.max(axis=1))
            feature_parts.append(attention.mean(axis=1))
        return np.concatenate(feature_parts, axis=1)


class PlattProbabilityCalibrator(BaseEstimator):
    def __init__(self):
        self.model_ = LogisticRegression(max_iter=1000, random_state=42)

    def fit(self, probabilities, y):
        probability_array = np.asarray(probabilities, dtype=float).reshape(-1, 1)
        self.model_.fit(probability_array, y)
        return self

    def predict(self, probabilities):
        probability_array = np.asarray(probabilities, dtype=float).reshape(-1, 1)
        return self.model_.predict_proba(probability_array)[:, 1]


class FastBioPipelineTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        n_markers: int = 25,
        score_method: str = "effect_size",
        exclude_housekeeping: bool = True,
        min_mean_expression: float = 1.0,
        max_tiny_fraction: float = 0.3,
        min_cohort_direction_fraction: float = 0.6,
    ):
        self.n_markers = n_markers
        self.score_method = score_method
        self.exclude_housekeeping = exclude_housekeeping
        self.min_mean_expression = min_mean_expression
        self.max_tiny_fraction = max_tiny_fraction
        self.min_cohort_direction_fraction = min_cohort_direction_fraction
        self.selected_features_ = []

    def fit(self, X, y, sample_groups=None):
        x_matrix = X.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        cancer_mask = (y == 1).values
        normal_mask = (y == 0).values

        mean_cancer = x_matrix[cancer_mask].mean(axis=0)
        mean_normal = x_matrix[normal_mask].mean(axis=0)

        differences = mean_cancer - mean_normal
        if self.score_method == "difference":
            scores = differences
        elif self.score_method == "effect_size":
            std_cancer = x_matrix[cancer_mask].std(axis=0)
            std_normal = x_matrix[normal_mask].std(axis=0)
            pooled_std = np.sqrt((np.square(std_cancer) + np.square(std_normal)) / 2)
            scores = differences / (pooled_std + 1e-6)
        else:
            raise ValueError(f"Unknown score_method: {self.score_method}")

        gene_names = X.columns
        candidate_mask = np.ones(len(gene_names), dtype=bool)
        if self.exclude_housekeeping:
            candidate_mask &= ~np.array([is_housekeeping_gene(gene) for gene in gene_names])
        if self.min_mean_expression is not None:
            candidate_mask &= x_matrix.mean(axis=0) >= self.min_mean_expression
        if self.max_tiny_fraction is not None:
            candidate_mask &= (x_matrix < 0.1).mean(axis=0) <= self.max_tiny_fraction
        if sample_groups is not None and self.min_cohort_direction_fraction is not None:
            candidate_mask &= self._cohort_direction_mask(x_matrix, y, scores, sample_groups)

        candidate_indices = np.flatnonzero(candidate_mask & np.isfinite(scores))
        if len(candidate_indices) < self.n_markers * 2:
            raise ValueError("Not enough eligible genes to select markers.")

        sorted_indices = candidate_indices[np.argsort(scores[candidate_indices])]

        down_genes = gene_names[sorted_indices[: self.n_markers]].tolist()
        up_genes = gene_names[sorted_indices[-self.n_markers :]].tolist()

        self.selected_features_ = down_genes + [gene for gene in reversed(up_genes) if gene not in down_genes]
        return self

    def transform(self, X):
        return X[self.selected_features_]

    def _cohort_direction_mask(self, x_matrix, y, scores, sample_groups):
        y_values = pd.Series(y).reset_index(drop=True)
        groups = pd.Series(sample_groups).reset_index(drop=True).astype(str)
        valid_group_count = 0
        same_direction_count = np.zeros(x_matrix.shape[1], dtype=np.int32)
        overall_direction = np.sign(scores)

        for group_name in groups.dropna().unique():
            group_mask = groups.eq(group_name).to_numpy()
            group_y = y_values[group_mask]
            if group_y.nunique() < 2:
                continue

            group_matrix = x_matrix[group_mask]
            group_cancer = group_y.eq(1).to_numpy()
            group_normal = group_y.eq(0).to_numpy()
            group_difference = group_matrix[group_cancer].mean(axis=0) - group_matrix[group_normal].mean(axis=0)
            same_direction_count += np.sign(group_difference) == overall_direction
            valid_group_count += 1

        if valid_group_count == 0:
            return np.ones(x_matrix.shape[1], dtype=bool)

        return (same_direction_count / valid_group_count) >= self.min_cohort_direction_fraction


def load_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    sys.modules["__main__"].FastBioPipelineTransformer = FastBioPipelineTransformer
    sys.modules["__main__"].SampleRankTransformer = SampleRankTransformer
    sys.modules["__main__"].BatchGeneZScoreTransformer = BatchGeneZScoreTransformer
    sys.modules["__main__"].ConvolutionalFeatureClassifier = ConvolutionalFeatureClassifier
    sys.modules["__main__"].AttentionFeatureClassifier = AttentionFeatureClassifier
    sys.modules["__main__"].PlattProbabilityCalibrator = PlattProbabilityCalibrator
    return joblib.load(model_path)


def load_prediction_bundle():
    for model_path in PREFERRED_MULTI_MODEL_PATHS:
        if not model_path.exists():
            continue
        sys.modules["__main__"].FastBioPipelineTransformer = FastBioPipelineTransformer
        sys.modules["__main__"].SampleRankTransformer = SampleRankTransformer
        sys.modules["__main__"].BatchGeneZScoreTransformer = BatchGeneZScoreTransformer
        sys.modules["__main__"].ConvolutionalFeatureClassifier = ConvolutionalFeatureClassifier
        sys.modules["__main__"].AttentionFeatureClassifier = AttentionFeatureClassifier
        sys.modules["__main__"].PlattProbabilityCalibrator = PlattProbabilityCalibrator
        return joblib.load(model_path)
    return load_model()


def is_multi_model_bundle(model) -> bool:
    return isinstance(model, dict) and model.get("kind") == "multi_model" and "models" in model


def get_model_map(model) -> dict[str, object]:
    if is_multi_model_bundle(model):
        return model["models"]
    return {"RandomForest": model}


def get_meta_model(model):
    if is_multi_model_bundle(model):
        return model.get("meta_model")
    return None


def get_meta_features(model) -> list[str]:
    if is_multi_model_bundle(model):
        return model.get("meta_features", [])
    return []


def get_probability_calibrator(model):
    if is_multi_model_bundle(model):
        return model.get("probability_calibrator")
    return None


def get_calibrated_probability_threshold(model) -> float:
    if is_multi_model_bundle(model):
        return float(model.get("calibrated_probability_threshold", 50.0))
    return 50.0


def get_selected_features(model) -> list[str]:
    selected: list[str] = []
    for estimator in get_model_map(model).values():
        genes = estimator.named_steps["bio_selector"].selected_features_
        selected.extend(genes)
    return list(dict.fromkeys(selected))


def _rewind(uploaded_file: str | Path | BinaryIO) -> None:
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)


def _looks_like_gene_ids(values: pd.Series) -> bool:
    if values.empty:
        return False
    text_values = values.dropna().astype(str)
    if text_values.empty:
        return False
    gene_like = text_values.str.startswith(GENE_ID_PREFIXES)
    return bool(gene_like.mean() >= 0.5)


def normalize_patient_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]

    if "Patient_ID" in df.columns:
        return df

    gene_id_column = None
    for column in df.columns[:10]:
        if _looks_like_gene_ids(df[column]):
            gene_id_column = column
            break

    if gene_id_column is not None and len(df.columns) > 1:
        df[gene_id_column] = df[gene_id_column].astype(str).str.strip()
        expression_by_gene = df.set_index(gene_id_column)
        expression_by_gene = expression_by_gene[~expression_by_gene.index.duplicated(keep="first")]
        annotation_columns = [
            column
            for column in expression_by_gene.columns
            if any(keyword == str(column).strip().lower() for keyword in ANNOTATION_COLUMN_KEYWORDS)
        ]
        expression_by_gene = expression_by_gene.drop(columns=annotation_columns, errors="ignore")
        numeric_expression = expression_by_gene.apply(pd.to_numeric, errors="coerce")
        numeric_columns = numeric_expression.columns[numeric_expression.notna().mean(axis=0) >= 0.8]
        expression_by_gene = numeric_expression[numeric_columns].fillna(0)
        expression_by_patient = expression_by_gene.T
        expression_by_patient.insert(0, "Patient_ID", expression_by_patient.index.astype(str))
        return expression_by_patient.reset_index(drop=True)

    return df


def apply_log2_transform(df: pd.DataFrame) -> pd.DataFrame:
    transformed = df.copy()
    feature_columns = [column for column in transformed.columns if column != "Patient_ID"]
    numeric_features = transformed[feature_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
    transformed[feature_columns] = np.log2(numeric_features.clip(lower=0) + 1)
    return transformed


def _gene_id_without_version(gene_id: object) -> str:
    return str(gene_id).strip().split(".", maxsplit=1)[0]


def align_feature_columns(features: pd.DataFrame, selected: list[str]) -> pd.DataFrame:
    if all(gene in features.columns for gene in selected):
        return features

    base_to_selected = {_gene_id_without_version(gene): gene for gene in selected}
    rename_map = {}
    used_targets = set()

    for column in features.columns:
        column_text = str(column).strip()
        if column_text in selected:
            rename_map[column] = column_text
            used_targets.add(column_text)
            continue

        target = base_to_selected.get(_gene_id_without_version(column_text))
        if target is not None and target not in used_targets:
            rename_map[column] = target
            used_targets.add(target)

    return features.rename(columns=rename_map)


def infer_log2_needed(features: pd.DataFrame) -> tuple[bool, dict[str, float | str]]:
    numeric = features.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return False, {
            "expression_scale": "unknown",
            "expression_max": float("nan"),
            "expression_p95": float("nan"),
            "expression_median": float("nan"),
        }

    maximum = float(np.max(values))
    percentile_95 = float(np.percentile(values, 95))
    median = float(np.median(values))
    minimum = float(np.min(values))
    looks_raw_or_linear = minimum >= 0 and (maximum > 50 or percentile_95 > 30 or median > 20)
    scale = "raw_or_linear_expression" if looks_raw_or_linear else "log_like_expression"
    return looks_raw_or_linear, {
        "expression_scale": scale,
        "expression_max": round(maximum, 4),
        "expression_p95": round(percentile_95, 4),
        "expression_median": round(median, 4),
    }


def read_patient_csv(
    uploaded_file: str | Path | BinaryIO,
    log2_transform: bool = False,
) -> pd.DataFrame:
    name = str(getattr(uploaded_file, "name", uploaded_file)).lower()

    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        try:
            _rewind(uploaded_file)
            df = pd.read_csv(uploaded_file, sep=None, engine="python")
        except Exception:
            _rewind(uploaded_file)
            df = pd.read_csv(uploaded_file, sep=r"\s+", engine="python")

    df = normalize_patient_table(df)
    if log2_transform:
        df = apply_log2_transform(df)
    return df


def prepare_features(
    df: pd.DataFrame,
    model,
    preprocessing_mode: str = "none",
    return_report: bool = False,
) -> tuple[pd.Series, pd.DataFrame] | tuple[pd.Series, pd.DataFrame, dict[str, object]]:
    if "Patient_ID" in df.columns:
        patient_ids = df["Patient_ID"].astype(str)
        features = df.drop(columns=["Patient_ID"])
    else:
        patient_ids = pd.Series(
            [f"Unknown_Patient_{i + 1}" for i in range(len(df))],
            name="Patient_ID",
        )
        features = df.copy()

    selected = get_selected_features(model)
    features = align_feature_columns(features, selected)
    matched_count = sum(gene in features.columns for gene in selected)
    missing = [gene for gene in selected if gene not in features.columns]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "" if len(missing) <= 5 else f" 외 {len(missing) - 5}개"
        available_preview = ", ".join(map(str, features.columns[:8]))
        matched_count = len(selected) - len(missing)
        raise ValueError(
            "모델이 필요로 하는 유전자 컬럼이 없습니다: "
            f"{preview}{suffix}. 외부 데이터가 gene symbol 또는 다른 annotation이면 "
            "Ensembl gene ID로 변환해야 합니다. "
            f"현재 매칭된 marker는 {matched_count}/{len(selected)}개이고, "
            f"읽힌 컬럼 예시는 {available_preview} 입니다."
        )

    features = features.apply(pd.to_numeric, errors="coerce").fillna(0)
    features = features[selected]
    log2_needed, scale_report = infer_log2_needed(features)
    applied_preprocessing = "none"
    if preprocessing_mode == "auto":
        if log2_needed:
            features = np.log2(features.clip(lower=0) + 1)
            applied_preprocessing = "auto_log2"
        else:
            applied_preprocessing = "auto_none"
    elif preprocessing_mode == "log2":
        features = np.log2(features.clip(lower=0) + 1)
        applied_preprocessing = "forced_log2"
    elif preprocessing_mode != "none":
        raise ValueError("preprocessing_mode은 none, auto, log2 중 하나여야 합니다.")

    report = {
        "preprocessing_mode": preprocessing_mode,
        "applied_preprocessing": applied_preprocessing,
        "matched_marker_count": int(matched_count),
        "missing_marker_count": int(len(missing)),
        "required_marker_count": int(len(selected)),
        **scale_report,
    }
    if return_report:
        return patient_ids, features, report
    return patient_ids, features


def classify_risk(cancer_probability: float) -> str:
    if cancer_probability >= HIGH_RISK_THRESHOLD:
        return "고위험 (정밀검사 요망)"
    if cancer_probability >= FOLLOW_UP_THRESHOLD:
        return "추적관찰 필요"
    return "정상 범위"


def classify_ensemble_risk(cancer_probability: float) -> str:
    if cancer_probability >= HIGH_RISK_THRESHOLD:
        return "고위험 (정밀검사 요망)"
    if cancer_probability >= ENSEMBLE_CANCER_THRESHOLD:
        return "추적관찰 필요"
    return "정상 범위"


def get_stacking_threshold() -> float:
    if not CALIBRATION_CONFIG_PATH.exists():
        return DEFAULT_STACKING_CANCER_THRESHOLD
    try:
        config = json.loads(CALIBRATION_CONFIG_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return DEFAULT_STACKING_CANCER_THRESHOLD
    return float(config.get("stacking_cancer_threshold", DEFAULT_STACKING_CANCER_THRESHOLD))


def classify_stacking_risk(cancer_probability: float) -> str:
    if cancer_probability >= HIGH_RISK_THRESHOLD:
        return "고위험 (정밀검사 요망)"
    if cancer_probability >= get_stacking_threshold():
        return "추적관찰 필요"
    return "정상 범위"


def get_final_probability_column(result: pd.DataFrame) -> str:
    if "Calibrated Stacking 폐선암 확률 (%)" in result:
        return "Calibrated Stacking 폐선암 확률 (%)"
    if "Stacking 앙상블 폐선암 확률 (%)" in result:
        return "Stacking 앙상블 폐선암 확률 (%)"
    if "RF-SVM 앙상블 폐선암 확률 (%)" in result:
        return "RF-SVM 앙상블 폐선암 확률 (%)"
    if "폐선암 평균 확률 (%)" in result:
        return "폐선암 평균 확률 (%)"
    return "폐선암 확률 (%)"


def predict_cancer_probabilities(model, features: pd.DataFrame) -> pd.DataFrame:
    probability_columns = {}
    for name, estimator in get_model_map(model).items():
        probabilities = estimator.predict_proba(features)
        probability_columns[f"{name} 폐선암 확률 (%)"] = np.round(probabilities[:, 1] * 100, 1)

    result = pd.DataFrame(probability_columns)

    if len(probability_columns) == 1:
        only_column = next(iter(probability_columns))
        result["폐선암 확률 (%)"] = result[only_column]
        result["정상 조직 확률 (%)"] = np.round(100 - result["폐선암 확률 (%)"], 1)
        return result

    model_probability_cols = list(probability_columns)
    result["폐선암 평균 확률 (%)"] = np.round(result[model_probability_cols].mean(axis=1), 1)
    result["정상 조직 평균 확률 (%)"] = np.round(100 - result["폐선암 평균 확률 (%)"], 1)

    meta_model = get_meta_model(model)
    meta_features = get_meta_features(model)
    meta_probability_cols = [f"{name} 폐선암 확률 (%)" for name in meta_features]
    if meta_model is not None and all(column in result for column in meta_probability_cols):
        meta_input = result[meta_probability_cols].copy()
        meta_input.columns = meta_features
        meta_probabilities = meta_model.predict_proba(meta_input / 100.0)[:, 1]
        result["Stacking 앙상블 폐선암 확률 (%)"] = np.round(meta_probabilities * 100, 1)
        result["Stacking 앙상블 정상 확률 (%)"] = np.round(
            100 - result["Stacking 앙상블 폐선암 확률 (%)"],
            1,
        )
        calibrator = get_probability_calibrator(model)
        if calibrator is not None:
            calibrated_probabilities = calibrator.predict(meta_probabilities)
            result["Calibrated Stacking 폐선암 확률 (%)"] = np.round(
                calibrated_probabilities * 100,
                1,
            )
            result["Calibrated Stacking 정상 확률 (%)"] = np.round(
                100 - result["Calibrated Stacking 폐선암 확률 (%)"],
                1,
            )

    ensemble_probability_cols = [
        f"{name} 폐선암 확률 (%)"
        for name in ENSEMBLE_MODEL_NAMES
        if f"{name} 폐선암 확률 (%)" in result
    ]
    if len(ensemble_probability_cols) == len(ENSEMBLE_MODEL_NAMES):
        result["RF-SVM 앙상블 폐선암 확률 (%)"] = np.round(
            result[ensemble_probability_cols].mean(axis=1),
            1,
        )
        result["RF-SVM 앙상블 정상 확률 (%)"] = np.round(
            100 - result["RF-SVM 앙상블 폐선암 확률 (%)"],
            1,
        )

    result["모델 간 차이폭 (%)"] = np.round(
        result[model_probability_cols].max(axis=1) - result[model_probability_cols].min(axis=1),
        1,
    )
    model_risks = result[model_probability_cols].map(classify_risk)
    result["진단 일치 여부"] = np.where(
        model_risks.nunique(axis=1) == 1,
        "일치",
        "불일치",
    )
    return result


def run_batch_diagnosis(
    uploaded_file: str | Path | BinaryIO,
    output_path: Path | None = DEFAULT_RESULT_PATH,
    log2_transform: bool = False,
    preprocessing_mode: str = "none",
) -> pd.DataFrame:
    model = load_prediction_bundle()
    df = read_patient_csv(uploaded_file, log2_transform=False)
    effective_preprocessing_mode = "log2" if log2_transform else preprocessing_mode
    patient_ids, features, preprocessing_report = prepare_features(
        df,
        model,
        preprocessing_mode=effective_preprocessing_mode,
        return_report=True,
    )

    probability_df = predict_cancer_probabilities(model, features)
    rows = []
    for idx, probability_row in probability_df.iterrows():
        if "Calibrated Stacking 폐선암 확률 (%)" in probability_row:
            cancer_probability = probability_row["Calibrated Stacking 폐선암 확률 (%)"]
            final_status = classify_probability_with_threshold(
                cancer_probability,
                get_calibrated_probability_threshold(model),
            )
        elif "Stacking 앙상블 폐선암 확률 (%)" in probability_row:
            cancer_probability = probability_row["Stacking 앙상블 폐선암 확률 (%)"]
            final_status = classify_stacking_risk(cancer_probability)
        elif "RF-SVM 앙상블 폐선암 확률 (%)" in probability_row:
            cancer_probability = probability_row["RF-SVM 앙상블 폐선암 확률 (%)"]
            final_status = classify_ensemble_risk(cancer_probability)
        elif "폐선암 평균 확률 (%)" in probability_row:
            cancer_probability = probability_row["폐선암 평균 확률 (%)"]
            final_status = classify_risk(cancer_probability)
        else:
            cancer_probability = probability_row["폐선암 확률 (%)"]
            final_status = classify_risk(cancer_probability)
        row = {
            "환자 고유 ID": patient_ids.iloc[idx],
            **probability_row.to_dict(),
            "입력 전처리": preprocessing_report["applied_preprocessing"],
            "입력 스케일 추정": preprocessing_report["expression_scale"],
            "marker 매칭 수": preprocessing_report["matched_marker_count"],
            "marker 누락 수": preprocessing_report["missing_marker_count"],
            "입력값 p95": preprocessing_report["expression_p95"],
            "AI 최종 판정": final_status,
        }
        rows.append(row)

    sort_column = get_final_probability_column(probability_df)
    result = pd.DataFrame(rows).sort_values(
        by=sort_column,
        ascending=False,
        ignore_index=True,
    )

    if output_path is not None:
        result.to_csv(output_path, index=False, encoding="utf-8-sig")

    return result


def classify_probability_with_threshold(cancer_probability: float, threshold: float) -> str:
    if cancer_probability < threshold:
        return "정상 범위"
    if cancer_probability >= HIGH_RISK_THRESHOLD:
        return "고위험 (정밀검사 요망)"
    return "추적관찰 필요"


def summarize_results(result: pd.DataFrame) -> dict[str, float | int]:
    high_risk = result["AI 최종 판정"].str.contains("고위험").sum()
    follow_up = result["AI 최종 판정"].str.contains("추적관찰").sum()
    normal = result["AI 최종 판정"].str.contains("정상").sum()

    probability_column = get_final_probability_column(result)

    return {
        "total": int(len(result)),
        "high_risk": int(high_risk),
        "follow_up": int(follow_up),
        "normal": int(normal),
        "average_cancer_probability": float(result[probability_column].mean()),
    }
