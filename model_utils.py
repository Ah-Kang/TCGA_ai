from __future__ import annotations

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


def get_selected_features(model) -> list[str]:
    selected: list[str] = []
    for estimator in get_model_map(model).values():
        genes = estimator.named_steps["bio_selector"].selected_features_
        selected.extend(genes)
    return list(dict.fromkeys(selected))


def read_patient_csv(uploaded_file: str | Path | BinaryIO) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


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
    missing = [gene for gene in selected if gene not in features.columns]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "" if len(missing) <= 5 else f" 외 {len(missing) - 5}개"
        raise ValueError(f"모델이 필요로 하는 유전자 컬럼이 없습니다: {preview}{suffix}")

    features = features.apply(pd.to_numeric, errors="coerce").fillna(0)
    return patient_ids, features


def classify_risk(cancer_probability: float) -> str:
    if cancer_probability >= 70.0:
        return "고위험 (정밀검사 요망)"
    if cancer_probability >= 40.0:
        return "추적관찰 필요"
    return "정상 범위"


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
) -> pd.DataFrame:
    model = load_prediction_bundle()
    df = read_patient_csv(uploaded_file)
    patient_ids, features = prepare_features(df, model)

    probability_df = predict_cancer_probabilities(model, features)
    rows = []
    for idx, probability_row in probability_df.iterrows():
        if "폐선암 평균 확률 (%)" in probability_row:
            cancer_probability = probability_row["폐선암 평균 확률 (%)"]
        else:
            cancer_probability = probability_row["폐선암 확률 (%)"]
        row = {
            "환자 고유 ID": patient_ids.iloc[idx],
            **probability_row.to_dict(),
            "AI 최종 판정": classify_risk(cancer_probability),
        }
        rows.append(row)

    sort_column = "폐선암 평균 확률 (%)" if "폐선암 평균 확률 (%)" in probability_df else "폐선암 확률 (%)"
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

    probability_column = "폐선암 평균 확률 (%)" if "폐선암 평균 확률 (%)" in result else "폐선암 확률 (%)"

    return {
        "total": int(len(result)),
        "high_risk": int(high_risk),
        "follow_up": int(follow_up),
        "normal": int(normal),
        "average_cancer_probability": float(result[probability_column].mean()),
    }
