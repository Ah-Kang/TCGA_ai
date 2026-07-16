from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from train_external_augmented import (
    align_to_base_gene_columns,
    load_dataset_manifest,
    load_external_dataset,
)
from train_multimodel import load_training_data


DEFAULT_DATASET_MANIFEST_PATH = Path("external_datasets_manifest.json")
DEFAULT_DATASETS = [
    "GSE229705_FULL",
    "GSE81089_FULL",
    "GSE40419_FULL",
    "GSE37764_FULL",
    "GSE86958_FULL",
    "GSE159857_LUAD_FULL",
]
DEFAULT_OUTPUT_PREFIX = "combined_80_20"


def stable_seed(name: str, random_state: int) -> int:
    digest = hashlib.sha256(f"{random_state}:{name}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def split_one_dataset(
    y: pd.Series,
    dataset_name: str,
    validation_fraction: float,
    random_state: int,
) -> tuple[list[str], list[str], pd.DataFrame]:
    train_ids: list[str] = []
    validation_ids: list[str] = []
    report_rows = []
    rng = np.random.default_rng(stable_seed(dataset_name, random_state))

    for label_value, label_ids in y.groupby(y).groups.items():
        ids = np.array(list(label_ids), dtype=object)
        rng.shuffle(ids)
        if len(ids) <= 1:
            validation_count = 0
        else:
            validation_count = max(1, int(round(len(ids) * validation_fraction)))
            validation_count = min(validation_count, len(ids) - 1)

        validation_part = ids[:validation_count].tolist()
        train_part = ids[validation_count:].tolist()
        validation_ids.extend(validation_part)
        train_ids.extend(train_part)
        report_rows.append(
            {
                "dataset": dataset_name,
                "label": int(label_value),
                "total_samples": int(len(ids)),
                "train_samples": int(len(train_part)),
                "validation_samples": int(len(validation_part)),
                "validation_fraction_actual": round(float(len(validation_part) / len(ids)), 4),
            }
        )

    return train_ids, validation_ids, pd.DataFrame(report_rows)


def label_text(label: int) -> str:
    return "폐선암" if int(label) == 1 else "정상"


def add_patient_prefix(x: pd.DataFrame, y: pd.Series, dataset_name: str) -> tuple[pd.DataFrame, pd.Series]:
    prefixed_index = [f"{dataset_name}:{patient_id}" for patient_id in x.index.astype(str)]
    x = x.copy()
    y = y.copy()
    x.index = prefixed_index
    y.index = prefixed_index
    return x, y


def load_base_sources() -> list[tuple[str, pd.DataFrame, pd.Series]]:
    base_x, base_y, _ = load_training_data()
    sources = []
    for dataset_name, label_value in [("TCGA_LUAD", 1), ("GTEx_Lung", 0)]:
        mask = base_y.eq(label_value)
        x_part = base_x.loc[mask].copy()
        y_part = base_y.loc[mask].copy()
        sources.append((dataset_name, *add_patient_prefix(x_part, y_part, dataset_name)))
    return sources


def load_external_sources(
    dataset_names: list[str],
    manifest_path: Path,
    base_columns: pd.Index,
) -> list[tuple[str, pd.DataFrame, pd.Series]]:
    datasets = load_dataset_manifest(manifest_path)
    unknown = sorted(set(dataset_names) - set(datasets))
    if unknown:
        available = ", ".join(sorted(datasets))
        raise ValueError(f"manifest에 없는 데이터셋입니다: {', '.join(unknown)}. 사용 가능: {available}")

    sources = []
    for dataset_name in dataset_names:
        x, y, _ = load_external_dataset(dataset_name, datasets)
        x = align_to_base_gene_columns(x, base_columns)
        sources.append((dataset_name, *add_patient_prefix(x, y, dataset_name)))
    return sources


def build_common_gene_columns(
    sources: list[tuple[str, pd.DataFrame, pd.Series]],
    base_columns: pd.Index,
) -> list[str]:
    common = set(base_columns)
    for _, x, _ in sources:
        common &= set(x.columns)
    return [column for column in base_columns if column in common]


def write_matrix(path: Path, x: pd.DataFrame) -> None:
    output = x.copy()
    output.insert(0, "Patient_ID", output.index.astype(str))
    output.to_csv(path, index=False, encoding="utf-8-sig")


def write_labels(path: Path, y: pd.Series, dataset_by_id: dict[str, str], split_name: str) -> None:
    labels = pd.DataFrame(
        {
            "환자 고유 ID": y.index.astype(str),
            "실제 라벨": [label_text(value) for value in y],
            "label": y.astype(int).to_numpy(),
            "dataset": [dataset_by_id[patient_id] for patient_id in y.index.astype(str)],
            "split": split_name,
        }
    )
    labels.to_csv(path, index=False, encoding="utf-8-sig")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "TCGA/GTEx와 여러 GEO full matrix를 공통 gene feature로 정렬한 뒤, "
            "각 데이터셋/라벨별 80/20 split 통합 train/validation CSV를 생성합니다."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=DEFAULT_DATASETS,
        help="통합 데이터셋에 포함할 manifest 데이터셋 이름. 기본값은 준비된 FULL GEO 개발 데이터입니다.",
    )
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=DEFAULT_DATASET_MANIFEST_PATH,
        help="외부 데이터셋 manifest JSON 경로",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="각 데이터셋/라벨별 validation 비율",
    )
    parser.add_argument("--random-state", type=int, default=42, help="split 재현용 random seed")
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX, help="출력 파일 prefix")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation-fraction은 0과 1 사이여야 합니다.")

    base_x, _, _ = load_training_data()
    sources = load_base_sources()
    sources.extend(load_external_sources(args.datasets, args.dataset_manifest, base_x.columns))
    common_columns = build_common_gene_columns(sources, base_x.columns)
    if not common_columns:
        raise ValueError("공통 gene feature가 없습니다. gene ID mapping 또는 full matrix를 확인하세요.")

    train_parts = []
    train_y_parts = []
    validation_parts = []
    validation_y_parts = []
    split_reports = []
    dataset_by_id: dict[str, str] = {}
    summary_rows = []

    for dataset_name, x, y in sources:
        x = x.loc[:, common_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
        train_ids, validation_ids, split_report = split_one_dataset(
            y,
            dataset_name,
            args.validation_fraction,
            args.random_state,
        )
        train_parts.append(x.loc[train_ids])
        train_y_parts.append(y.loc[train_ids])
        validation_parts.append(x.loc[validation_ids])
        validation_y_parts.append(y.loc[validation_ids])
        split_reports.append(split_report)
        dataset_by_id.update({patient_id: dataset_name for patient_id in x.index.astype(str)})
        summary_rows.append(
            {
                "dataset": dataset_name,
                "samples": int(len(y)),
                "positive_samples": int(y.sum()),
                "normal_samples": int((y == 0).sum()),
                "input_features_after_alignment": int(x.shape[1]),
            }
        )

    train_x = pd.concat(train_parts, axis=0)
    train_y = pd.concat(train_y_parts, axis=0).astype(int)
    validation_x = pd.concat(validation_parts, axis=0)
    validation_y = pd.concat(validation_y_parts, axis=0).astype(int)

    prefix = Path(args.output_prefix)
    write_matrix(prefix.with_name(f"{prefix.name}_train_matrix.csv"), train_x)
    write_labels(prefix.with_name(f"{prefix.name}_train_labels.csv"), train_y, dataset_by_id, "train")
    write_matrix(prefix.with_name(f"{prefix.name}_validation_matrix.csv"), validation_x)
    write_labels(
        prefix.with_name(f"{prefix.name}_validation_labels.csv"),
        validation_y,
        dataset_by_id,
        "validation",
    )
    pd.DataFrame({"gene": common_columns}).to_csv(
        prefix.with_name(f"{prefix.name}_common_genes.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(split_reports, axis=0).to_csv(
        prefix.with_name(f"{prefix.name}_split_report.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(summary_rows).to_csv(
        prefix.with_name(f"{prefix.name}_dataset_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    print(f"통합 train 샘플: {len(train_x)}개")
    print(f"통합 validation 샘플: {len(validation_x)}개")
    print(f"공통 gene feature: {len(common_columns)}개")
    print(f"포함 데이터셋: {', '.join([name for name, _, _ in sources])}")
    print(f"출력 prefix: {args.output_prefix}")


if __name__ == "__main__":
    main()
