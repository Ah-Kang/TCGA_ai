from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from model_utils import FastBioPipelineTransformer, PlattProbabilityCalibrator, SampleRankTransformer
from train_combined_calibrated import (
    DEFAULT_TRAIN_LABELS_PATH,
    DEFAULT_TRAIN_MATRIX_PATH,
    DEFAULT_VALIDATION_LABELS_PATH,
    DEFAULT_VALIDATION_MATRIX_PATH,
    build_threshold_report,
    choose_threshold,
    load_split,
)
from train_external_augmented import (
    align_to_base_gene_columns,
    load_dataset_manifest,
    load_external_dataset,
    require_selected_columns,
)


DEFAULT_OUTPUT_PATH = Path("lung_cancer_rank_mlp_platt_calibrated.joblib")
DEFAULT_REPORT_PATH = Path("rank_mlp_platt_validation_report.csv")
DEFAULT_THRESHOLD_REPORT_PATH = Path("rank_mlp_platt_threshold_report.csv")
DEFAULT_EXTERNAL_REPORT_PATH = Path("rank_mlp_external_validation_report.csv")
DEFAULT_DATASET_MANIFEST_PATH = Path("external_datasets_manifest.json")


def build_rank_mlp_model() -> Pipeline:
    return Pipeline(
        [
            ("bio_selector", FastBioPipelineTransformer(n_markers=25)),
            ("sample_rank", SampleRankTransformer()),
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
                        max_iter=700,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=30,
                        random_state=42,
                    ),
                ),
            ),
        ]
    )


def selected_genes(model: Pipeline) -> list[str]:
    return list(model.named_steps["bio_selector"].selected_features_)


def predict_probability(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    genes = selected_genes(model)
    require_selected_columns(x, genes, "rank-MLP 입력")
    return model.predict_proba(x[genes])[:, 1]


def calibrated_probability(
    model: Pipeline,
    calibrator: PlattProbabilityCalibrator,
    x: pd.DataFrame,
) -> np.ndarray:
    return calibrator.predict(predict_probability(model, x))


def metrics_row(
    dataset_name: str,
    y: pd.Series,
    probability: np.ndarray,
    threshold: float,
    selected_marker_count: int,
) -> dict[str, float | int | str]:
    predicted = probability >= threshold / 100
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    roc_auc = roc_auc_score(y, probability) if y.nunique() == 2 else np.nan
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "dataset": dataset_name,
        "samples": int(len(y)),
        "positive_samples": int(y.sum()),
        "normal_samples": int((y == 0).sum()),
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y, predicted)), 4),
        "roc_auc": round(float(roc_auc), 4) if not np.isnan(roc_auc) else np.nan,
        "brier": round(float(brier_score_loss(y, probability)), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "selected_marker_count": int(selected_marker_count),
    }


def evaluate_external_datasets(
    model: Pipeline,
    calibrator: PlattProbabilityCalibrator,
    dataset_names: list[str],
    dataset_manifest_path: Path,
    threshold: float,
) -> pd.DataFrame:
    datasets = load_dataset_manifest(dataset_manifest_path)
    genes = selected_genes(model)
    rows = []
    for dataset_name in dataset_names:
        x, y, _ = load_external_dataset(dataset_name, datasets)
        x = align_to_base_gene_columns(x, pd.Index(genes))
        require_selected_columns(x, genes, f"{dataset_name} external validation")
        probability = calibrated_probability(model, calibrator, x[genes])
        rows.append(metrics_row(dataset_name, y, probability, threshold, len(genes)))
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample-rank preprocessing transformer와 MLP 신경망을 결합한 모델을 학습하고 "
            "combined validation 및 외부 데이터셋에서 성능을 평가합니다."
        )
    )
    parser.add_argument("--train-matrix", type=Path, default=DEFAULT_TRAIN_MATRIX_PATH)
    parser.add_argument("--train-labels", type=Path, default=DEFAULT_TRAIN_LABELS_PATH)
    parser.add_argument("--validation-matrix", type=Path, default=DEFAULT_VALIDATION_MATRIX_PATH)
    parser.add_argument("--validation-labels", type=Path, default=DEFAULT_VALIDATION_LABELS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--threshold-report", type=Path, default=DEFAULT_THRESHOLD_REPORT_PATH)
    parser.add_argument("--external-report", type=Path, default=DEFAULT_EXTERNAL_REPORT_PATH)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST_PATH)
    parser.add_argument(
        "--minimum-sensitivity",
        type=float,
        default=0.90,
        help="threshold 선택 시 유지할 최소 validation sensitivity",
    )
    parser.add_argument(
        "--external-datasets",
        nargs="*",
        default=["GSE198288_BLIND_FULL"],
        help="학습/threshold에 쓰지 않고 평가할 manifest 데이터셋",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_x, train_y, train_groups, _ = load_split(args.train_matrix, args.train_labels)
    validation_x, validation_y, _, _ = load_split(args.validation_matrix, args.validation_labels)

    model = build_rank_mlp_model()
    model.fit(train_x, train_y, bio_selector__sample_groups=train_groups)
    raw_validation_probability = predict_probability(model, validation_x)
    calibrator = PlattProbabilityCalibrator().fit(raw_validation_probability, validation_y)
    validation_probability = calibrator.predict(raw_validation_probability)

    threshold_report = build_threshold_report(validation_y, validation_probability)
    selected_threshold = choose_threshold(threshold_report, args.minimum_sensitivity)
    threshold = float(selected_threshold["threshold"])
    threshold_report.to_csv(args.threshold_report, index=False, encoding="utf-8-sig")

    validation_report = pd.DataFrame(
        [
            metrics_row(
                "COMBINED_80_20_VALIDATION",
                validation_y,
                validation_probability,
                threshold,
                len(selected_genes(model)),
            )
        ]
    )
    validation_report.insert(4, "calibration_method", "platt_logistic_regression")
    validation_report.insert(5, "preprocessing_transformer", "SampleRankTransformer")
    validation_report.to_csv(args.report, index=False, encoding="utf-8-sig")

    bundle = {
        "kind": "rank_mlp",
        "model": model,
        "probability_calibrator": calibrator,
        "calibrated_probability_threshold": threshold,
        "selected_features": selected_genes(model),
        "label_map": {0: "normal", 1: "lung_adenocarcinoma"},
        "training_sources": ["COMBINED_80_20_TRAIN"],
        "validation_sources": ["COMBINED_80_20_VALIDATION"],
        "notes": (
            "Experimental model: FastBioPipelineTransformer marker selection followed by "
            "sample-wise rank preprocessing and an MLP classifier. Combined validation is "
            "used for Platt calibration and threshold selection."
        ),
    }
    joblib.dump(bundle, args.output)

    external_report = None
    if args.external_datasets:
        external_report = evaluate_external_datasets(
            model,
            calibrator,
            args.external_datasets,
            args.dataset_manifest,
            threshold,
        )
        external_report.to_csv(args.external_report, index=False, encoding="utf-8-sig")

    print(f"rank-MLP 모델 저장: {args.output}")
    print(f"validation report 저장: {args.report}")
    print(f"threshold report 저장: {args.threshold_report}")
    print(validation_report.to_string(index=False))
    if external_report is not None:
        print(f"external validation report 저장: {args.external_report}")
        print(external_report.to_string(index=False))


if __name__ == "__main__":
    main()
