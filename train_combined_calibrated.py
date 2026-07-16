from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, roc_auc_score

from model_utils import PlattProbabilityCalibrator, get_selected_features
from train_external_augmented import predict_stacking_probability, require_selected_columns, train_bundle


DEFAULT_TRAIN_MATRIX_PATH = Path("combined_80_20_train_matrix.csv")
DEFAULT_TRAIN_LABELS_PATH = Path("combined_80_20_train_labels.csv")
DEFAULT_VALIDATION_MATRIX_PATH = Path("combined_80_20_validation_matrix.csv")
DEFAULT_VALIDATION_LABELS_PATH = Path("combined_80_20_validation_labels.csv")
DEFAULT_OUTPUT_PATH = Path("lung_cancer_multimodel_combined_80_20_platt_calibrated.joblib")
DEFAULT_REPORT_PATH = Path("combined_80_20_platt_calibration_report.csv")
DEFAULT_THRESHOLD_REPORT_PATH = Path("combined_80_20_platt_threshold_report.csv")


def load_split(matrix_path: Path, labels_path: Path) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    matrix = pd.read_csv(matrix_path)
    patient_ids = matrix.pop("Patient_ID").astype(str)
    matrix.index = patient_ids
    features = matrix.apply(pd.to_numeric, errors="coerce").fillna(0)

    labels = pd.read_csv(labels_path)
    labels["환자 고유 ID"] = labels["환자 고유 ID"].astype(str)
    labels = labels.set_index("환자 고유 ID").reindex(features.index)
    if labels["label"].isna().any():
        missing = labels.index[labels["label"].isna()].tolist()
        preview = ", ".join(missing[:5])
        raise ValueError(f"라벨 파일에 없는 샘플이 있습니다: {preview}")

    y = labels["label"].astype(int)
    sources = labels["dataset"].astype(str).tolist()
    groups = features.index.astype(str).tolist()
    return features, y, groups, sources


def evaluate_probability(y: pd.Series, probability: np.ndarray, prefix: str) -> dict[str, float]:
    predicted = probability >= 0.5
    metrics = {
        f"{prefix}_accuracy_at_50": round(float(accuracy_score(y, predicted)), 4),
        f"{prefix}_brier": round(float(brier_score_loss(y, probability)), 4),
    }
    if y.nunique() == 2:
        metrics[f"{prefix}_roc_auc"] = round(float(roc_auc_score(y, probability)), 4)
    else:
        metrics[f"{prefix}_roc_auc"] = float("nan")
    return metrics


def build_threshold_report(y: pd.Series, probability: np.ndarray) -> pd.DataFrame:
    truth = y.astype(bool).to_numpy()
    rows = []
    for threshold in np.arange(0, 101, 1):
        predicted = probability >= threshold / 100
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
        specificity = tn / (tn + fp) if (tn + fp) else np.nan
        rows.append(
            {
                "threshold": int(threshold),
                "accuracy": round(float((predicted == truth).mean()), 4),
                "sensitivity": round(float(sensitivity), 4),
                "specificity": round(float(specificity), 4),
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "predicted_positive_count": int(predicted.sum()),
            }
        )
    return pd.DataFrame(rows)


def choose_threshold(threshold_report: pd.DataFrame, minimum_sensitivity: float) -> pd.Series:
    candidates = threshold_report[threshold_report["sensitivity"] >= minimum_sensitivity]
    if candidates.empty:
        candidates = threshold_report.copy()
    return candidates.sort_values(
        ["specificity", "accuracy", "threshold"],
        ascending=[False, False, False],
    ).iloc[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "combined 80/20 train split으로 모델을 학습하고 validation split에서 "
            "Platt probability calibration과 locked threshold를 결정합니다."
        )
    )
    parser.add_argument("--train-matrix", type=Path, default=DEFAULT_TRAIN_MATRIX_PATH)
    parser.add_argument("--train-labels", type=Path, default=DEFAULT_TRAIN_LABELS_PATH)
    parser.add_argument("--validation-matrix", type=Path, default=DEFAULT_VALIDATION_MATRIX_PATH)
    parser.add_argument("--validation-labels", type=Path, default=DEFAULT_VALIDATION_LABELS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--threshold-report", type=Path, default=DEFAULT_THRESHOLD_REPORT_PATH)
    parser.add_argument(
        "--minimum-sensitivity",
        type=float,
        default=0.90,
        help="threshold 선택 시 유지할 최소 sensitivity",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_x, train_y, train_groups, train_sources = load_split(args.train_matrix, args.train_labels)
    validation_x, validation_y, _, validation_sources = load_split(
        args.validation_matrix,
        args.validation_labels,
    )

    if list(train_x.columns) != list(validation_x.columns):
        raise ValueError("train/validation feature columns가 다릅니다. 통합 데이터셋을 다시 생성하세요.")

    bundle = train_bundle(
        train_x,
        train_y,
        train_groups,
        train_sources,
        train_external_names=sorted(set(train_sources)),
        marker_universe_names=sorted(set(train_sources + validation_sources)),
    )

    selected_genes = get_selected_features(bundle)
    require_selected_columns(validation_x, selected_genes, "combined validation")
    raw_probability = predict_stacking_probability(bundle, validation_x[selected_genes]).to_numpy()

    calibrator = PlattProbabilityCalibrator().fit(raw_probability, validation_y)
    calibrated_probability = calibrator.predict(raw_probability)
    threshold_report = build_threshold_report(validation_y, calibrated_probability)
    selected_threshold = choose_threshold(threshold_report, args.minimum_sensitivity)
    threshold_report.to_csv(args.threshold_report, index=False, encoding="utf-8-sig")

    threshold_value = float(selected_threshold["threshold"])
    predicted_locked = calibrated_probability >= threshold_value / 100
    tn, fp, fn, tp = confusion_matrix(validation_y, predicted_locked, labels=[0, 1]).ravel()
    report = {
        "train_samples": int(len(train_y)),
        "validation_samples": int(len(validation_y)),
        "features": int(train_x.shape[1]),
        "selected_marker_count": int(len(selected_genes)),
        "train_positive_samples": int(train_y.sum()),
        "train_normal_samples": int((train_y == 0).sum()),
        "validation_positive_samples": int(validation_y.sum()),
        "validation_normal_samples": int((validation_y == 0).sum()),
        "calibration_method": "platt_logistic_regression",
        "minimum_sensitivity_for_threshold": float(args.minimum_sensitivity),
        "locked_threshold": threshold_value,
        "locked_accuracy": round(float(accuracy_score(validation_y, predicted_locked)), 4),
        "locked_sensitivity": float(selected_threshold["sensitivity"]),
        "locked_specificity": float(selected_threshold["specificity"]),
        "locked_true_negative": int(tn),
        "locked_false_positive": int(fp),
        "locked_false_negative": int(fn),
        "locked_true_positive": int(tp),
        **evaluate_probability(validation_y, raw_probability, "raw"),
        **evaluate_probability(validation_y, calibrated_probability, "calibrated"),
    }
    pd.DataFrame([report]).to_csv(args.report, index=False, encoding="utf-8-sig")

    bundle["probability_calibrator"] = calibrator
    bundle["probability_calibration_method"] = "platt_logistic_regression"
    bundle["probability_calibration_sources"] = ["COMBINED_80_20_VALIDATION"]
    bundle["calibrated_probability_threshold"] = threshold_value
    bundle["threshold_selection_rule"] = (
        f"Choose the threshold with maximum specificity among validation thresholds "
        f"with sensitivity >= {args.minimum_sensitivity:.2f}; ties use higher accuracy "
        "then higher threshold."
    )
    bundle["training_sources"] = sorted(set(train_sources))
    bundle["validation_sources"] = sorted(set(validation_sources))
    bundle["notes"] = (
        f"{bundle.get('notes', '')} Combined 80/20 train split was used for model fitting. "
        "Combined 80/20 validation split was used only for Platt probability calibration "
        "and locked threshold selection, so it is development validation rather than "
        "untouched blind external validation."
    ).strip()
    joblib.dump(bundle, args.output)

    print(f"모델 저장: {args.output}")
    print(f"validation calibration report 저장: {args.report}")
    print(f"threshold report 저장: {args.threshold_report}")
    print(pd.DataFrame([report]).to_string(index=False))


if __name__ == "__main__":
    main()
