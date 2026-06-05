from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import BinaryIO

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


MODEL_PATH = Path("lung_cancer_diagnostic_model.joblib")
MULTI_MODEL_PATH = Path("lung_cancer_multimodel.joblib")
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


class FastBioPipelineTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, n_markers: int = 15):
        self.n_markers = n_markers
        self.selected_features_ = []

    def fit(self, X, y):
        x_matrix = X.values
        cancer_mask = (y == 1).values
        normal_mask = (y == 0).values

        mean_cancer = x_matrix[cancer_mask].mean(axis=0)
        mean_normal = x_matrix[normal_mask].mean(axis=0)

        fold_changes = mean_cancer - mean_normal
        gene_names = X.columns
        sorted_indices = np.argsort(fold_changes)

        down_genes = gene_names[sorted_indices[: self.n_markers]].tolist()
        up_genes = gene_names[sorted_indices[-self.n_markers :]].tolist()

        self.selected_features_ = list(set(up_genes + down_genes))
        return self

    def transform(self, X):
        return X[self.selected_features_]


def load_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    sys.modules["__main__"].FastBioPipelineTransformer = FastBioPipelineTransformer
    return joblib.load(model_path)


def load_prediction_bundle():
    if MULTI_MODEL_PATH.exists():
        sys.modules["__main__"].FastBioPipelineTransformer = FastBioPipelineTransformer
        return joblib.load(MULTI_MODEL_PATH)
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


def prepare_features(df: pd.DataFrame, model) -> tuple[pd.Series, pd.DataFrame]:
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
) -> pd.DataFrame:
    model = load_prediction_bundle()
    df = read_patient_csv(uploaded_file, log2_transform=log2_transform)
    patient_ids, features = prepare_features(df, model)

    probability_df = predict_cancer_probabilities(model, features)
    rows = []
    for idx, probability_row in probability_df.iterrows():
        if "Stacking 앙상블 폐선암 확률 (%)" in probability_row:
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
