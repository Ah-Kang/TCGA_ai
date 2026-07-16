from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from model_utils import (
    HIGH_RISK_THRESHOLD,
    MULTI_MODEL_PATH,
    get_calibrated_probability_threshold,
    prepare_features,
    predict_cancer_probabilities,
    read_patient_csv,
)


DEFAULT_LOCKED_MODEL_PATH = Path("lung_cancer_multimodel_external_augmented_gse229705_gse81089_gse40419.joblib")
DEFAULT_CALIBRATION_PATH = Path("calibration_config.json")
DEFAULT_MANIFEST_PATH = Path("locked_blind_validation_manifest.json")
DEFAULT_OUTPUT_ROOT = Path("blind_validation_runs")
KNOWN_NON_BLIND_INPUTS = (
    Path("geo_gse229705_external_input.csv"),
    Path("geo_gse81089_external_input.csv"),
    Path("geo_gse40419_external_input.csv"),
    Path("geo_gse37764_external_input.csv"),
    Path("external_recount_test_input.csv"),
    Path("random_probability_test_input.csv"),
    Path("batch_input_samples.csv"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_calibration(calibration_path: Path) -> dict[str, float]:
    if not calibration_path.exists():
        return {
            "stacking_cancer_threshold": 47.0,
            "high_risk_threshold": float(HIGH_RISK_THRESHOLD),
        }
    config = json.loads(calibration_path.read_text(encoding="utf-8"))
    return {
        "stacking_cancer_threshold": float(config.get("stacking_cancer_threshold", 47.0)),
        "high_risk_threshold": float(config.get("high_risk_threshold", HIGH_RISK_THRESHOLD)),
    }


def load_model_bundle(model_path: Path) -> dict[str, object]:
    if not model_path.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {model_path}")
    return joblib.load(model_path)


def lock_manifest(model_path: Path, calibration_path: Path, manifest_path: Path) -> dict[str, object]:
    bundle = load_model_bundle(model_path)
    calibration = load_calibration(calibration_path)
    manifest = {
        "locked_at_utc": utc_now(),
        "intended_use": (
            "Research/education only. Blind clinical validation runner for lung adenocarcinoma "
            "RNA expression classification; not for diagnosis or treatment decisions."
        ),
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "calibration_path": str(calibration_path),
        "calibration_sha256": sha256_file(calibration_path) if calibration_path.exists() else None,
        "stacking_cancer_threshold": calibration["stacking_cancer_threshold"],
        "calibrated_probability_threshold": get_calibrated_probability_threshold(bundle),
        "high_risk_threshold": calibration["high_risk_threshold"],
        "training_sources": bundle.get("training_sources", "unknown") if isinstance(bundle, dict) else "unknown",
        "locked_rule": (
            "After this manifest is created, do not retrain the model, alter thresholds, inspect blind labels, "
            "or rerun with modified settings before recording the primary result."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(manifest: dict[str, object]) -> None:
    model_path = Path(str(manifest["model_path"]))
    expected_model_hash = str(manifest["model_sha256"])
    actual_model_hash = sha256_file(model_path)
    if actual_model_hash != expected_model_hash:
        raise ValueError(
            "잠금 이후 모델 파일이 바뀌었습니다: "
            f"expected {expected_model_hash}, actual {actual_model_hash}"
        )

    calibration_path = Path(str(manifest["calibration_path"]))
    expected_calibration_hash = manifest.get("calibration_sha256")
    if expected_calibration_hash is not None:
        actual_calibration_hash = sha256_file(calibration_path)
        if actual_calibration_hash != expected_calibration_hash:
            raise ValueError(
                "잠금 이후 calibration 파일이 바뀌었습니다: "
                f"expected {expected_calibration_hash}, actual {actual_calibration_hash}"
            )


def classify_probability(cancer_probability: float, cancer_threshold: float, high_risk_threshold: float) -> str:
    if cancer_probability < cancer_threshold:
        return "정상 범위"
    if cancer_probability >= high_risk_threshold:
        return "고위험 (정밀검사 요망)"
    return "추적관찰 필요"


def predict_locked(model_path: Path, input_path: Path, manifest: dict[str, object]) -> pd.DataFrame:
    model = load_model_bundle(model_path)
    patient_table = read_patient_csv(input_path, log2_transform=False)
    patient_ids, features = prepare_features(patient_table, model)
    probabilities = predict_cancer_probabilities(model, features)

    threshold = float(manifest["stacking_cancer_threshold"])
    high_risk_threshold = float(manifest["high_risk_threshold"])
    rows = []
    for idx, probability_row in probabilities.iterrows():
        if "Calibrated Stacking 폐선암 확률 (%)" in probability_row:
            final_probability = float(probability_row["Calibrated Stacking 폐선암 확률 (%)"])
            threshold = float(manifest.get("calibrated_probability_threshold", 50.0))
        elif "Stacking 앙상블 폐선암 확률 (%)" in probability_row:
            final_probability = float(probability_row["Stacking 앙상블 폐선암 확률 (%)"])
            threshold = float(manifest["stacking_cancer_threshold"])
        elif "RF-SVM 앙상블 폐선암 확률 (%)" in probability_row:
            final_probability = float(probability_row["RF-SVM 앙상블 폐선암 확률 (%)"])
            threshold = float(manifest["stacking_cancer_threshold"])
        elif "폐선암 평균 확률 (%)" in probability_row:
            final_probability = float(probability_row["폐선암 평균 확률 (%)"])
            threshold = float(manifest["stacking_cancer_threshold"])
        else:
            final_probability = float(probability_row["폐선암 확률 (%)"])
            threshold = float(manifest["stacking_cancer_threshold"])

        rows.append(
            {
                "환자 고유 ID": patient_ids.iloc[idx],
                **probability_row.to_dict(),
                "잠금 기준 최종 폐선암 확률 (%)": final_probability,
                "AI 최종 판정": classify_probability(final_probability, threshold, high_risk_threshold),
            }
        )
    return pd.DataFrame(rows)


def warn_if_known_non_blind(input_path: Path) -> str | None:
    input_hash = sha256_file(input_path)
    for known_path in KNOWN_NON_BLIND_INPUTS:
        if known_path.exists() and sha256_file(known_path) == input_hash:
            return (
                f"주의: 입력 파일이 이미 사용된 비블라인드/데모 데이터와 같습니다: {known_path}. "
                "이 결과는 완전한 블라인드 임상검증으로 보고하면 안 됩니다."
            )
    return None


def load_truth(
    labels_path: Path,
    id_column: str,
    label_column: str,
    positive_pattern: str,
) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    if id_column not in labels.columns or label_column not in labels.columns:
        raise ValueError(f"라벨 파일에는 `{id_column}`와 `{label_column}` 컬럼이 필요합니다.")
    truth = labels[[id_column, label_column]].copy()
    truth.columns = ["환자 고유 ID", "실제 라벨"]
    truth["true_positive"] = truth["실제 라벨"].astype(str).str.contains(
        positive_pattern,
        regex=True,
        na=False,
    )
    return truth


def evaluate_predictions(predictions: pd.DataFrame, truth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = predictions.merge(truth, on="환자 고유 ID", how="inner")
    if len(merged) != len(predictions):
        raise ValueError(
            f"예측 {len(predictions)}개 중 라벨 매칭은 {len(merged)}개입니다. "
            "환자 ID 컬럼을 확인해 주세요."
        )

    predicted_positive = merged["AI 최종 판정"].str.contains("고위험|추적관찰", regex=True, na=False)
    truth_positive = merged["true_positive"].astype(bool)
    cm = confusion_matrix(truth_positive, predicted_positive, labels=[False, True])
    probability = merged["잠금 기준 최종 폐선암 확률 (%)"].astype(float) / 100
    roc_auc = roc_auc_score(truth_positive, probability) if truth_positive.nunique() == 2 else np.nan

    metrics = pd.DataFrame(
        [
            {"metric": "samples", "value": int(len(merged))},
            {"metric": "accuracy", "value": round(float(accuracy_score(truth_positive, predicted_positive)), 4)},
            {"metric": "roc_auc", "value": round(float(roc_auc), 4) if not np.isnan(roc_auc) else np.nan},
            {"metric": "sensitivity", "value": round(float(predicted_positive[truth_positive].mean()), 4)},
            {"metric": "specificity", "value": round(float((~predicted_positive[~truth_positive]).mean()), 4)},
            {"metric": "true_negative", "value": int(cm[0, 0])},
            {"metric": "false_positive", "value": int(cm[0, 1])},
            {"metric": "false_negative", "value": int(cm[1, 0])},
            {"metric": "true_positive", "value": int(cm[1, 1])},
        ]
    )
    merged["예측 양성 여부"] = predicted_positive
    merged["정답 여부"] = predicted_positive.eq(truth_positive)
    return metrics, merged


def run_blind_validation(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_manifest(manifest)

    input_path = Path(args.input)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_ROOT / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    warning = warn_if_known_non_blind(input_path)
    predictions = predict_locked(Path(str(manifest["model_path"])), input_path, manifest)
    predictions_path = output_dir / "blind_predictions.csv"
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    audit = {
        "run_at_utc": utc_now(),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "input_path": str(input_path),
        "input_sha256": sha256_file(input_path),
        "labels_path": str(args.labels) if args.labels else None,
        "labels_sha256": sha256_file(Path(args.labels)) if args.labels else None,
        "warning": warning,
        "predictions_path": str(predictions_path),
    }

    if args.labels:
        truth = load_truth(Path(args.labels), args.id_column, args.label_column, args.positive_pattern)
        metrics, merged = evaluate_predictions(predictions, truth)
        metrics_path = output_dir / "blind_metrics.csv"
        merged_path = output_dir / "blind_labeled_results.csv"
        metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
        merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
        audit["metrics_path"] = str(metrics_path)
        audit["labeled_results_path"] = str(merged_path)
    else:
        metrics = None

    audit_path = output_dir / "audit_trail.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if warning:
        print(warning)
    print(f"예측 저장: {predictions_path}")
    print(f"감사 기록 저장: {audit_path}")
    if metrics is not None:
        print(metrics.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="잠금 모델로 블라인드 외부/임상 검증을 실행합니다.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    lock_parser = subparsers.add_parser("lock", help="모델과 threshold를 해시로 잠급니다.")
    lock_parser.add_argument("--model", type=Path, default=DEFAULT_LOCKED_MODEL_PATH)
    lock_parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION_PATH)
    lock_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)

    run_parser = subparsers.add_parser("run", help="잠금 manifest로 블라인드 검증을 실행합니다.")
    run_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    run_parser.add_argument("--input", required=True, type=Path, help="블라인드 환자 발현 입력 CSV/TSV/TXT")
    run_parser.add_argument("--labels", type=Path, help="검증 후 개봉할 정답 라벨 CSV")
    run_parser.add_argument("--output-dir", type=Path)
    run_parser.add_argument("--id-column", default="환자 고유 ID")
    run_parser.add_argument("--label-column", default="실제 라벨")
    run_parser.add_argument("--positive-pattern", default="폐선암|종양|암|cancer|tumor|tumour|positive")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "lock":
        manifest = lock_manifest(args.model, args.calibration, args.manifest)
        print(f"잠금 manifest 저장: {args.manifest}")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.command == "run":
        run_blind_validation(args)


if __name__ == "__main__":
    main()
