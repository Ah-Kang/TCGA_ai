from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from model_utils import FastBioPipelineTransformer, MULTI_MODEL_PATH


TCGA_COUNTS_PATH = Path("tcga_luad_counts.csv")
GTEX_COUNTS_PATH = Path("gtex_lung_counts.csv")
CV_REPORT_PATH = Path("multimodel_cv_report.csv")


def load_training_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    tcga_counts = pd.read_csv(TCGA_COUNTS_PATH, index_col=0).T
    gtex_counts = pd.read_csv(GTEX_COUNTS_PATH, index_col=0).T

    tcga_counts["Label"] = 1
    gtex_counts["Label"] = 0

    total_df = pd.concat([tcga_counts, gtex_counts], axis=0).fillna(0)
    x_raw = total_df.drop("Label", axis=1)
    x_log = np.log2(x_raw.astype(np.float32) + 1)
    y = total_df["Label"].astype(int)

    groups = [idx[:12] if str(idx).startswith("TCGA") else str(idx) for idx in x_log.index]
    return x_log, y, groups


def build_models() -> dict[str, Pipeline]:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        raise RuntimeError(
            "XGBoost를 사용하려면 `python3 -m pip install -r requirements.txt`로 "
            "xgboost 패키지를 설치하고, Mac에서는 `brew install libomp`로 "
            "OpenMP 런타임을 설치해 주세요."
        ) from exc

    return {
        "RandomForest": Pipeline(
            [
                ("bio_selector", FastBioPipelineTransformer(n_markers=15)),
                ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("bio_selector", FastBioPipelineTransformer(n_markers=15)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            [
                ("bio_selector", FastBioPipelineTransformer(n_markers=15)),
                (
                    "classifier",
                    make_pipeline(
                        StandardScaler(),
                        SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=42),
                    ),
                ),
            ]
        ),
        "DNN": Pipeline(
            [
                ("bio_selector", FastBioPipelineTransformer(n_markers=15)),
                (
                    "classifier",
                    make_pipeline(
                        StandardScaler(),
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            activation="relu",
                            alpha=0.001,
                            batch_size=32,
                            learning_rate_init=0.001,
                            max_iter=500,
                            early_stopping=True,
                            random_state=42,
                        ),
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(
    x_log: pd.DataFrame,
    y: pd.Series,
    groups: list[str],
) -> pd.DataFrame:
    rows = []
    splitter = StratifiedGroupKFold(n_splits=5)

    for fold, (train_idx, test_idx) in enumerate(splitter.split(x_log, y, groups=groups), 1):
        x_train, x_test = x_log.iloc[train_idx], x_log.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        for model_name, model in build_models().items():
            model.fit(x_train, y_train)
            predicted = model.predict(x_test)
            cancer_probability = model.predict_proba(x_test)[:, 1]

            rows.append(
                {
                    "fold": fold,
                    "model": model_name,
                    "accuracy": accuracy_score(y_test, predicted),
                    "roc_auc": roc_auc_score(y_test, cancer_probability),
                    "selected_genes": ", ".join(model.named_steps["bio_selector"].selected_features_),
                }
            )

    return pd.DataFrame(rows)


def train_final_bundle(x_log: pd.DataFrame, y: pd.Series) -> dict[str, object]:
    models = build_models()
    for model in models.values():
        model.fit(x_log, y)

    return {
        "kind": "multi_model",
        "models": models,
        "label_map": {0: "normal", 1: "lung_adenocarcinoma"},
        "notes": "RandomForest, XGBoost, SVM, DNN-style MLP trained with the same marker selection logic.",
    }


def main() -> None:
    build_models()

    print("1. 원본 RNA-seq count 데이터를 로드합니다.")
    x_log, y, groups = load_training_data()

    print("2. 5-fold 교차 검증으로 모델별 성능을 확인합니다.")
    cv_report = cross_validate_models(x_log, y, groups)
    cv_report.to_csv(CV_REPORT_PATH, index=False, encoding="utf-8-sig")
    print(cv_report.groupby("model")[["accuracy", "roc_auc"]].mean().round(4))
    print(f"   상세 리포트 저장: {CV_REPORT_PATH}")

    print("3. 전체 데이터로 최종 다중 모델을 학습하고 저장합니다.")
    bundle = train_final_bundle(x_log, y)
    joblib.dump(bundle, MULTI_MODEL_PATH)
    print(f"   저장 완료: {MULTI_MODEL_PATH}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
