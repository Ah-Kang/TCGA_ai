from __future__ import annotations

from pathlib import Path
import sys
from typing import BinaryIO

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


MODEL_PATH = Path("lung_cancer_diagnostic_model.joblib")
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

    selected = model.named_steps["bio_selector"].selected_features_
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


def run_batch_diagnosis(
    uploaded_file: str | Path | BinaryIO,
    output_path: Path | None = DEFAULT_RESULT_PATH,
) -> pd.DataFrame:
    model = load_model()
    df = read_patient_csv(uploaded_file)
    patient_ids, features = prepare_features(df, model)

    probabilities = model.predict_proba(features)
    rows = []
    for idx, prob in enumerate(probabilities):
        normal_prob = prob[0] * 100
        cancer_prob = prob[1] * 100
        rows.append(
            {
                "환자 고유 ID": patient_ids.iloc[idx],
                "폐선암 확률 (%)": round(cancer_prob, 1),
                "정상 조직 확률 (%)": round(normal_prob, 1),
                "AI 최종 판정": classify_risk(cancer_prob),
            }
        )

    result = pd.DataFrame(rows).sort_values(
        by="폐선암 확률 (%)",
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

    return {
        "total": int(len(result)),
        "high_risk": int(high_risk),
        "follow_up": int(follow_up),
        "normal": int(normal),
        "average_cancer_probability": float(result["폐선암 확률 (%)"].mean()),
    }
