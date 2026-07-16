from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from model_utils import get_selected_features
from train_external_augmented import (
    align_to_base_gene_columns,
    load_dataset_manifest,
    load_external_dataset,
    predict_stacking_probability,
    require_selected_columns,
)


DEFAULT_MODEL_PATH = Path("lung_cancer_multimodel_full_matrix_stable50_strict_dev.joblib")
DEFAULT_OUTPUT_PATH = Path("lung_cancer_multimodel_full_matrix_stable50_calibrated_dev.joblib")
DEFAULT_REPORT_PATH = Path("probability_calibration_report.csv")
DEFAULT_MANIFEST_PATH = Path("external_datasets_manifest.json")


def load_calibration_predictions(
    bundle: dict[str, object],
    dataset_names: list[str],
    datasets: dict[str, dict[str, str]],
) -> pd.DataFrame:
    selected_genes = get_selected_features(bundle)
    rows = []
    for dataset_name in dataset_names:
        x, y, _ = load_external_dataset(dataset_name, datasets)
        x = align_to_base_gene_columns(x, pd.Index(selected_genes))
        require_selected_columns(x, selected_genes, f"{dataset_name} calibration")
        raw_probability = predict_stacking_probability(bundle, x[selected_genes])
        rows.append(
            pd.DataFrame(
                {
                    "dataset": dataset_name,
                    "raw_probability": raw_probability.to_numpy(),
                    "true_positive": y.to_numpy().astype(int),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def evaluate_probabilities(y: np.ndarray, probability: np.ndarray, prefix: str) -> dict[str, float]:
    predicted = probability >= 0.5
    return {
        f"{prefix}_accuracy_at_50": round(float(accuracy_score(y, predicted)), 4),
        f"{prefix}_roc_auc": round(float(roc_auc_score(y, probability)), 4),
        f"{prefix}_brier": round(float(brier_score_loss(y, probability)), 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="외부 개발 코호트 raw stacking probability로 isotonic probability calibrator를 학습합니다."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--calibration-datasets",
        nargs="+",
        default=[
            "GSE229705_FULL",
            "GSE81089_FULL",
            "GSE40419_FULL",
            "GSE37764_FULL",
            "GSE86958_FULL",
            "GSE159857_LUAD_FULL",
        ],
        help="calibrator 학습에 사용할 개발 코호트. 완전 블라인드 코호트는 넣지 마세요.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = joblib.load(args.model)
    datasets = load_dataset_manifest(args.dataset_manifest)

    calibration = load_calibration_predictions(bundle, args.calibration_datasets, datasets)
    y = calibration["true_positive"].to_numpy()
    raw_probability = calibration["raw_probability"].to_numpy()

    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(raw_probability, y)
    calibrated_probability = calibrator.predict(raw_probability)

    report = {
        "samples": int(len(calibration)),
        "positive_samples": int(y.sum()),
        "negative_samples": int((1 - y).sum()),
        "calibration_datasets": ", ".join(args.calibration_datasets),
        **evaluate_probabilities(y, raw_probability, "raw"),
        **evaluate_probabilities(y, calibrated_probability, "calibrated"),
    }
    pd.DataFrame([report]).to_csv(args.report, index=False, encoding="utf-8-sig")

    bundle["probability_calibrator"] = calibrator
    bundle["probability_calibration_method"] = "isotonic_regression"
    bundle["probability_calibration_sources"] = args.calibration_datasets
    bundle["calibrated_probability_threshold"] = 50.0
    bundle["notes"] = (
        f"{bundle.get('notes', '')} Probability calibration uses isotonic regression "
        "trained on probability_calibration_sources; those datasets are development "
        "calibration data and must not be reported as untouched blind validation."
    ).strip()
    joblib.dump(bundle, args.output)

    print(f"calibrated model 저장: {args.output}")
    print(f"calibration report 저장: {args.report}")
    print(pd.DataFrame([report]).to_string(index=False))


if __name__ == "__main__":
    main()
