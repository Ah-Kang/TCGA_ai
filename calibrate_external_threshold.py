from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


CALIBRATION_CONFIG_PATH = Path("calibration_config.json")
CALIBRATION_REPORT_PATH = Path("external_threshold_calibration.csv")

VALIDATION_SETS = [
    {
        "dataset": "GSE229705",
        "results": Path("geo_gse229705_external_results.csv"),
        "labels": Path("geo_gse229705_external_labels.csv"),
        "positive_pattern": "폐선암|종양",
    },
    {
        "dataset": "GSE81089",
        "results": Path("geo_gse81089_external_results.csv"),
        "labels": Path("geo_gse81089_external_labels.csv"),
        "positive_pattern": "폐선암|종양",
    },
]


def load_validation_set(config: dict[str, object]) -> pd.DataFrame:
    results_path = Path(config["results"])
    labels_path = Path(config["labels"])
    if not results_path.exists() or not labels_path.exists():
        raise FileNotFoundError(f"검증 결과/라벨 파일이 없습니다: {results_path}, {labels_path}")

    results = pd.read_csv(results_path)
    labels = pd.read_csv(labels_path)
    merged = results.merge(labels, on="환자 고유 ID", how="inner")
    merged["dataset"] = str(config["dataset"])
    merged["true_positive"] = merged["실제 라벨"].str.contains(
        str(config["positive_pattern"]),
        regex=True,
        na=False,
    )
    return merged


def evaluate_thresholds(validation: pd.DataFrame) -> pd.DataFrame:
    probability = validation["Stacking 앙상블 폐선암 확률 (%)"].to_numpy()
    truth = validation["true_positive"].to_numpy()

    rows = []
    for threshold in np.arange(0, 101, 1):
        predicted = probability >= threshold
        rows.append(
            {
                "threshold": int(threshold),
                "accuracy": round(float((predicted == truth).mean()), 4),
                "sensitivity": round(float(predicted[truth].mean()), 4),
                "specificity": round(float((~predicted[~truth]).mean()), 4),
                "predicted_positive_count": int(predicted.sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    validation = pd.concat([load_validation_set(config) for config in VALIDATION_SETS], ignore_index=True)
    report = evaluate_thresholds(validation)
    report.to_csv(CALIBRATION_REPORT_PATH, index=False, encoding="utf-8-sig")

    best = report.sort_values(
        ["accuracy", "sensitivity", "specificity"],
        ascending=False,
    ).iloc[0]
    config = {
        "stacking_cancer_threshold": float(best["threshold"]),
        "high_risk_threshold": 70.0,
        "source": "GSE229705 balanced + GSE81089 balanced external validation",
        "accuracy": float(best["accuracy"]),
        "sensitivity": float(best["sensitivity"]),
        "specificity": float(best["specificity"]),
        "note": "Re-run this script after adding or refreshing external validation datasets.",
    }
    CALIBRATION_CONFIG_PATH.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"통합 threshold 리포트 저장: {CALIBRATION_REPORT_PATH}")
    print(f"calibration 설정 저장: {CALIBRATION_CONFIG_PATH}")
    print(pd.DataFrame([config]).to_string(index=False))


if __name__ == "__main__":
    main()
