from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from train_multimodel import build_models, load_training_data


DATASETS = {
    "GSE229705": {
        "input": Path("geo_gse229705_external_input.csv"),
        "labels": Path("geo_gse229705_external_labels.csv"),
        "positive_pattern": "폐선암|종양",
    },
    "GSE81089": {
        "input": Path("geo_gse81089_external_input.csv"),
        "labels": Path("geo_gse81089_external_labels.csv"),
        "positive_pattern": "폐선암|종양",
    },
    "GSE40419": {
        "input": Path("geo_gse40419_external_input.csv"),
        "labels": Path("geo_gse40419_external_labels.csv"),
        "positive_pattern": "폐선암|종양",
    },
    "GSE37764": {
        "input": Path("geo_gse37764_external_input.csv"),
        "labels": Path("geo_gse37764_external_labels.csv"),
        "positive_pattern": "폐선암|종양",
    },
}

DEFAULT_OUTPUT_PATH = Path("lung_cancer_multimodel_external_augmented.joblib")
DEFAULT_REPORT_PATH = Path("external_augmented_holdout_report.csv")
DEFAULT_THRESHOLD_REPORT_PATH = Path("external_augmented_threshold_report.csv")
DEFAULT_DATASET_MANIFEST_PATH = Path("external_datasets_manifest.json")
MARKER_ONLY_FEATURE_WARNING_THRESHOLD = 100


def load_dataset_manifest(manifest_path: Path) -> dict[str, dict[str, str]]:
    if not manifest_path.exists():
        return DATASETS

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent
    datasets = manifest.get("datasets", manifest)
    if not isinstance(datasets, dict):
        raise ValueError("외부 데이터 manifest는 `datasets` 객체를 포함해야 합니다.")

    normalized = {}
    for dataset_name, config in datasets.items():
        if not isinstance(config, dict):
            raise ValueError(f"{dataset_name} 설정은 객체여야 합니다.")
        missing_keys = {"input", "labels"} - set(config)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise ValueError(f"{dataset_name} 설정에 필수 항목이 없습니다: {missing}")
        input_path = Path(str(config["input"]))
        labels_path = Path(str(config["labels"]))
        normalized[str(dataset_name)] = {
            "input": str(input_path if input_path.is_absolute() else manifest_dir / input_path),
            "labels": str(labels_path if labels_path.is_absolute() else manifest_dir / labels_path),
            "positive_pattern": str(config.get("positive_pattern", "폐선암|종양")),
        }
    return normalized


def load_external_dataset(
    dataset_name: str,
    datasets: dict[str, dict[str, str]],
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    if dataset_name not in datasets:
        available = ", ".join(sorted(datasets))
        raise ValueError(f"알 수 없는 외부 데이터셋입니다: {dataset_name}. 사용 가능: {available}")

    config = datasets[dataset_name]
    input_path = Path(config["input"])
    labels_path = Path(config["labels"])
    if not input_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"{dataset_name} 입력/라벨 파일이 없습니다: {input_path}, {labels_path}"
        )

    expression = pd.read_csv(input_path)
    patient_ids = expression.pop("Patient_ID").astype(str)
    labels = pd.read_csv(labels_path)
    label_by_id = labels.set_index("환자 고유 ID")["실제 라벨"].astype(str)
    y = patient_ids.map(label_by_id).str.contains(
        str(config["positive_pattern"]),
        regex=True,
        na=False,
    )

    expression.index = patient_ids
    groups = [f"{dataset_name}:{patient_id}" for patient_id in patient_ids]
    return expression.astype(float), y.astype(int), groups


def normalize_gene_id(gene_id: object) -> str:
    return str(gene_id).strip().split(".", maxsplit=1)[0]


def align_to_base_gene_columns(external_x: pd.DataFrame, base_columns: pd.Index) -> pd.DataFrame:
    base_by_normalized = {normalize_gene_id(column): column for column in base_columns}
    rename_map = {}
    for column in external_x.columns:
        column_text = str(column).strip()
        if column_text in base_columns:
            rename_map[column] = column_text
            continue
        base_column = base_by_normalized.get(normalize_gene_id(column_text))
        if base_column is not None:
            rename_map[column] = base_column

    aligned = external_x.rename(columns=rename_map)
    aligned = aligned.loc[:, [column for column in aligned.columns if column in base_columns]]
    if aligned.columns.duplicated().any():
        aligned = aligned.T.groupby(level=0).mean().T
    return aligned


def build_external_augmented_data(
    train_external_names: list[str],
    datasets: dict[str, dict[str, str]],
    marker_universe_names: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str], list[str]]:
    base_x, base_y, base_groups = load_training_data()
    marker_universe_names = marker_universe_names or []
    external_sets = []
    for name in train_external_names:
        external_x, external_y, external_groups = load_external_dataset(name, datasets)
        external_sets.append((name, align_to_base_gene_columns(external_x, base_x.columns), external_y, external_groups))

    if external_sets:
        marker_columns = set(base_x.columns)
        for _, external_x, _, _ in external_sets:
            marker_columns &= set(external_x.columns)
        columns = [column for column in base_x.columns if column in marker_columns]
    else:
        columns = list(base_x.columns)

    for name in marker_universe_names:
        universe_x, _, _ = load_external_dataset(name, datasets)
        universe_x = align_to_base_gene_columns(universe_x, base_x.columns)
        universe_columns = set(universe_x.columns)
        columns = [column for column in columns if column in universe_columns]

    x_parts = [base_x[columns]]
    y_parts = [base_y]
    groups = list(base_groups)
    sources = ["TCGA_LUAD" if label == 1 else "GTEx_Lung" for label in base_y]
    for dataset_name, external_x, external_y, external_groups in external_sets:
        x_parts.append(external_x.reindex(columns=columns, fill_value=0))
        y_parts.append(external_y)
        groups.extend(external_groups)
        sources.extend([dataset_name] * len(external_y))

    x = pd.concat(x_parts, axis=0).fillna(0)
    y = pd.concat(y_parts, axis=0).astype(int)
    return x, y, groups, columns, sources


def missing_columns(features: pd.DataFrame, selected: list[str]) -> list[str]:
    return [gene for gene in selected if gene not in features.columns]


def require_selected_columns(features: pd.DataFrame, selected: list[str], context: str) -> None:
    missing = missing_columns(features, selected)
    if not missing:
        return
    preview = ", ".join(missing[:8])
    suffix = "" if len(missing) <= 8 else f" 외 {len(missing) - 8}개"
    raise ValueError(
        f"{context}에 모델 marker가 없습니다: {preview}{suffix}. "
        "missing marker를 0으로 채우면 실제 발현 0과 미측정을 혼동하므로 "
        "공식 검증에서는 full matrix/annotation을 보완하거나 marker universe를 제한하세요."
    )


def fit_model(model, x: pd.DataFrame, y: pd.Series, sample_groups: list[str] | None = None):
    fit_params = {}
    if sample_groups is not None and isinstance(model, Pipeline) and "bio_selector" in model.named_steps:
        fit_params["bio_selector__sample_groups"] = sample_groups
    model.fit(x, y, **fit_params)
    return model


def build_oof_meta_features(
    x: pd.DataFrame,
    y: pd.Series,
    groups: list[str],
    sources: list[str],
) -> pd.DataFrame:
    model_names = list(build_models())
    meta_features = pd.DataFrame(index=x.index, columns=model_names, dtype=float)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    for train_idx, test_idx in splitter.split(x, y, groups=groups):
        x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
        y_train = y.iloc[train_idx]
        train_sources = [sources[index] for index in train_idx]
        for model_name, model in build_models().items():
            fitted_model = clone(model)
            fit_model(fitted_model, x_train, y_train, train_sources)
            meta_features.loc[x_test.index, model_name] = fitted_model.predict_proba(x_test)[:, 1]

    return meta_features.astype(float)


def train_bundle(
    x: pd.DataFrame,
    y: pd.Series,
    groups: list[str],
    sources: list[str],
    train_external_names: list[str],
    marker_universe_names: list[str],
) -> dict[str, object]:
    meta_features = build_oof_meta_features(x, y, groups, sources)
    meta_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    meta_model.fit(meta_features, y)

    models = build_models()
    for model in models.values():
        fit_model(model, x, y, sources)

    return {
        "kind": "multi_model",
        "models": models,
        "meta_model": meta_model,
        "meta_features": list(meta_features.columns),
        "final_decision": "stacking_meta_model",
        "label_map": {0: "normal", 1: "lung_adenocarcinoma"},
        "training_sources": ["TCGA_LUAD", "GTEx_Lung", *train_external_names],
        "marker_universe_sources": marker_universe_names,
        "notes": (
            "External-augmented model. GEO datasets listed in training_sources were used "
            "for training/domain adaptation, so they must not be reported as untouched "
            "external validation evidence. Datasets listed in marker_universe_sources were "
            "used only to restrict marker candidates to genes present in those inputs."
        ),
    }


def predict_stacking_probability(
    bundle: dict[str, object],
    x: pd.DataFrame,
    allow_missing_fill_zero: bool = False,
) -> pd.Series:
    probabilities = pd.DataFrame(index=x.index)
    for model_name, model in bundle["models"].items():
        selected = model.named_steps["bio_selector"].selected_features_
        if allow_missing_fill_zero:
            model_input = x.reindex(columns=selected, fill_value=0)
        else:
            require_selected_columns(x, selected, f"{model_name} 입력")
            model_input = x[selected]
        probabilities[model_name] = model.predict_proba(model_input)[:, 1]

    meta_features = probabilities[bundle["meta_features"]]
    return pd.Series(bundle["meta_model"].predict_proba(meta_features)[:, 1], index=x.index)


def evaluate_holdout(
    bundle: dict[str, object],
    holdout_name: str,
    datasets: dict[str, dict[str, str]],
    report_path: Path,
    threshold_report_path: Path,
    allow_missing_fill_zero: bool = False,
) -> pd.DataFrame:
    holdout_x, holdout_y, _ = load_external_dataset(holdout_name, datasets)
    selected_genes = []
    for model in bundle["models"].values():
        selected_genes.extend(model.named_steps["bio_selector"].selected_features_)
    selected_genes = list(dict.fromkeys(selected_genes))

    holdout_x = align_to_base_gene_columns(holdout_x, pd.Index(selected_genes))
    missing = missing_columns(holdout_x, selected_genes)
    if missing and not allow_missing_fill_zero:
        require_selected_columns(holdout_x, selected_genes, f"{holdout_name} holdout")
    holdout_x = holdout_x.reindex(columns=selected_genes, fill_value=0) if allow_missing_fill_zero else holdout_x[selected_genes]
    probability = predict_stacking_probability(bundle, holdout_x, allow_missing_fill_zero=allow_missing_fill_zero)

    threshold_rows = []
    truth = holdout_y.astype(bool).to_numpy()
    probability_values = probability.to_numpy()
    for threshold in np.arange(0, 101, 1):
        predicted = probability_values >= threshold / 100
        threshold_rows.append(
            {
                "threshold": int(threshold),
                "accuracy": round(float((predicted == truth).mean()), 4),
                "sensitivity": round(float(predicted[truth].mean()), 4),
                "specificity": round(float((~predicted[~truth]).mean()), 4),
                "predicted_positive_count": int(predicted.sum()),
            }
        )
    threshold_report = pd.DataFrame(threshold_rows)
    threshold_report.to_csv(threshold_report_path, index=False, encoding="utf-8-sig")
    best = threshold_report.sort_values(
        ["accuracy", "sensitivity", "specificity"],
        ascending=False,
    ).iloc[0]

    predicted_50 = probability >= 0.5
    cm = confusion_matrix(holdout_y, predicted_50, labels=[0, 1])
    report = pd.DataFrame(
        [
            {
                "holdout_dataset": holdout_name,
                "samples": int(len(holdout_y)),
                "accuracy_at_50": round(float(accuracy_score(holdout_y, predicted_50)), 4),
                "roc_auc": round(float(roc_auc_score(holdout_y, probability)), 4),
                "true_negative": int(cm[0, 0]),
                "false_positive": int(cm[0, 1]),
                "false_negative": int(cm[1, 0]),
                "true_positive": int(cm[1, 1]),
                "selected_marker_count": int(len(selected_genes)),
                "missing_marker_count": int(len(missing)),
                "missing_marker_fill": "zero" if missing and allow_missing_fill_zero else "none",
                "best_threshold": int(best["threshold"]),
                "best_threshold_accuracy": float(best["accuracy"]),
                "best_threshold_sensitivity": float(best["sensitivity"]),
                "best_threshold_specificity": float(best["specificity"]),
            }
        ]
    )
    report.to_csv(report_path, index=False, encoding="utf-8-sig")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "TCGA/GTEx 기본 학습 데이터에 지정한 GEO 외부 데이터를 보강 학습하고, "
            "남겨둔 GEO 데이터셋으로 홀드아웃 성능을 평가합니다."
        )
    )
    parser.add_argument(
        "--train-external",
        nargs="*",
        default=["GSE229705"],
        help="학습 보강에 사용할 GEO 데이터셋",
    )
    parser.add_argument(
        "--holdout",
        default="GSE81089",
        help="학습에 넣지 않고 평가에만 사용할 GEO 데이터셋",
    )
    parser.add_argument(
        "--marker-universe",
        nargs="*",
        default=[],
        help=(
            "marker 후보 유전자가 반드시 존재해야 하는 추가 데이터셋. "
            "라벨은 학습하지 않고 feature availability 교집합에만 사용합니다."
        ),
    )
    parser.add_argument(
        "--allow-missing-fill-zero",
        action="store_true",
        help="실험용 옵션입니다. holdout에 없는 marker를 0으로 채워 평가합니다.",
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=DEFAULT_DATASET_MANIFEST_PATH,
        help="외부 데이터셋 입력/라벨/양성 라벨 패턴을 정의한 JSON manifest",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="저장할 모델 bundle 경로")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="홀드아웃 평가 요약 CSV")
    parser.add_argument(
        "--threshold-report",
        type=Path,
        default=DEFAULT_THRESHOLD_REPORT_PATH,
        help="threshold별 홀드아웃 평가 CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = load_dataset_manifest(args.dataset_manifest)
    if args.holdout in args.train_external:
        raise ValueError("holdout 데이터셋은 train-external에 함께 넣을 수 없습니다.")

    unknown = sorted(set([*args.train_external, *args.marker_universe, args.holdout]) - set(datasets))
    if unknown:
        available = ", ".join(sorted(datasets))
        raise ValueError(f"manifest에 없는 데이터셋입니다: {', '.join(unknown)}. 사용 가능: {available}")

    x, y, groups, columns, sources = build_external_augmented_data(
        args.train_external,
        datasets,
        marker_universe_names=args.marker_universe,
    )
    print(f"학습 샘플: {len(x)}개, 학습 feature: {len(columns)}개")
    if len(columns) <= MARKER_ONLY_FEATURE_WARNING_THRESHOLD:
        print(
            "주의: 학습 feature 수가 매우 적습니다. 현재 외부 입력이 기존 marker만 담은 "
            "검증용 CSV라면, 이 학습은 새 marker를 발견하지 못하고 기존 marker 안에서만 "
            "모델을 재학습합니다. 알고리즘 개선 근거로 쓰려면 full gene matrix를 준비하세요."
        )
    print(f"외부 데이터 manifest: {args.dataset_manifest}")
    print(f"학습 보강 데이터셋: {', '.join(args.train_external) if args.train_external else '없음'}")
    print(f"marker universe 데이터셋: {', '.join(args.marker_universe) if args.marker_universe else '없음'}")
    print(f"홀드아웃 데이터셋: {args.holdout}")

    bundle = train_bundle(x, y, groups, sources, args.train_external, args.marker_universe)
    joblib.dump(bundle, args.output)
    report = evaluate_holdout(
        bundle,
        args.holdout,
        datasets,
        args.report,
        args.threshold_report,
        allow_missing_fill_zero=args.allow_missing_fill_zero,
    )

    print(f"모델 저장: {args.output}")
    print(f"홀드아웃 리포트 저장: {args.report}")
    print(f"threshold 리포트 저장: {args.threshold_report}")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
