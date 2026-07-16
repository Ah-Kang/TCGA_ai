from __future__ import annotations

import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import get_selected_features, load_prediction_bundle, run_batch_diagnosis


GSE229705_RAW_COUNTS_URL = (
    "ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229705/suppl/"
    "GSE229705_counts-raw.csv.gz"
)
GENCODE_GTF_URL = (
    "ftp://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/"
    "gencode.v44.annotation.gtf.gz"
)
RAW_GZ_PATH = Path("GSE229705_counts-raw.csv.gz")
RAW_CSV_PATH = Path("GSE229705_counts-raw.csv")
GENCODE_GTF_GZ_PATH = Path("gencode.v44.annotation.gtf.gz")
OUTPUT_INPUT_PATH = Path("geo_gse229705_external_input.csv")
OUTPUT_LABELS_PATH = Path("geo_gse229705_external_labels.csv")
OUTPUT_FULL_MATRIX_PATH = Path("geo_gse229705_full_matrix.csv")
OUTPUT_RESULTS_PATH = Path("geo_gse229705_external_results.csv")
OUTPUT_METRICS_PATH = Path("geo_gse229705_external_metrics.csv")
OUTPUT_MISSING_MARKERS_PATH = Path("geo_gse229705_missing_markers.csv")


def download_file(url: str, output_path: Path) -> None:
    if output_path.exists():
        print(f"이미 다운로드됨: {output_path}")
        return

    print(f"다운로드 중: {url}")
    with urllib.request.urlopen(url) as response, output_path.open("wb") as output:
        shutil.copyfileobj(response, output)
    print(f"저장 완료: {output_path}")


def gunzip_file(gz_path: Path, csv_path: Path) -> None:
    if csv_path.exists():
        print(f"이미 압축 해제됨: {csv_path}")
        return

    print(f"압축 해제 중: {gz_path}")
    with gzip.open(gz_path, "rb") as source, csv_path.open("wb") as target:
        shutil.copyfileobj(source, target)
    print(f"저장 완료: {csv_path}")


def normalize_gene_id(gene_id: object) -> str:
    return str(gene_id).strip().split(".", maxsplit=1)[0]


def parse_gtf_attributes(attributes: str) -> dict[str, str]:
    parsed = {}
    for item in attributes.strip().split(";"):
        item = item.strip()
        if not item:
            continue
        if " " not in item:
            continue
        key, value = item.split(" ", maxsplit=1)
        parsed[key] = value.strip().strip('"')
    return parsed


def load_gene_symbol_map(selected_genes: list[str]) -> dict[str, str]:
    download_file(GENCODE_GTF_URL, GENCODE_GTF_GZ_PATH)
    needed = {normalize_gene_id(gene) for gene in selected_genes}
    gene_symbols = {}

    with gzip.open(GENCODE_GTF_GZ_PATH, "rt") as gtf:
        for line in gtf:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue

            attrs = parse_gtf_attributes(parts[8])
            gene_id = normalize_gene_id(attrs.get("gene_id", ""))
            if gene_id not in needed:
                continue

            gene_name = attrs.get("gene_name")
            if gene_name:
                gene_symbols[gene_id] = gene_name
            if len(gene_symbols) == len(needed):
                break

    return gene_symbols


def load_gencode_symbol_to_gene_id() -> dict[str, str]:
    download_file(GENCODE_GTF_URL, GENCODE_GTF_GZ_PATH)
    symbol_to_gene_id = {}

    with gzip.open(GENCODE_GTF_GZ_PATH, "rt") as gtf:
        for line in gtf:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue

            attrs = parse_gtf_attributes(parts[8])
            gene_name = attrs.get("gene_name")
            gene_id = attrs.get("gene_id")
            if gene_name and gene_id:
                symbol_to_gene_id.setdefault(gene_name, gene_id)

    return symbol_to_gene_id


def convert_symbol_index_to_ensembl(expression: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    symbol_to_gene_id = load_gencode_symbol_to_gene_id()
    mapped_index = []
    missing = []
    for symbol in expression.index.astype(str):
        gene_id = symbol_to_gene_id.get(symbol.strip())
        if gene_id:
            mapped_index.append(gene_id)
        else:
            mapped_index.append(None)
            missing.append(symbol)

    mapped = expression.copy()
    mapped.index = mapped_index
    mapped = mapped.loc[mapped.index.notna()]
    if mapped.index.duplicated().any():
        mapped = mapped.groupby(level=0).mean()

    missing_report = pd.DataFrame({"unmapped_gene_symbol": missing})
    return mapped, missing_report


def write_full_patient_matrix(
    expression_by_gene: pd.DataFrame,
    labels: pd.DataFrame,
    output_path: Path,
    log2_transform: bool = True,
) -> pd.DataFrame:
    patient_expression = expression_by_gene.T
    if log2_transform:
        patient_expression = np.log2(patient_expression.astype(np.float32).clip(lower=0) + 1)
    else:
        patient_expression = patient_expression.astype(np.float32)

    label_ids = labels["환자 고유 ID"].astype(str)
    patient_expression = patient_expression.loc[patient_expression.index.astype(str).isin(set(label_ids))]
    patient_expression = patient_expression.loc[label_ids[label_ids.isin(patient_expression.index)]]
    patient_expression.insert(0, "Patient_ID", patient_expression.index)
    patient_expression.to_csv(output_path, index=False, encoding="utf-8-sig")
    return patient_expression


def read_geo_counts(path: Path) -> pd.DataFrame:
    counts = pd.read_csv(path, index_col=0)

    # GEO count matrices sometimes include a gene symbol column after the gene id.
    non_sample_columns = [
        column
        for column in counts.columns
        if str(column).strip().lower() in {"gene", "genes", "symbol", "gene_symbol", "gene_name"}
    ]
    counts = counts.drop(columns=non_sample_columns, errors="ignore")
    counts = counts.apply(pd.to_numeric, errors="coerce").fillna(0)
    counts.index = counts.index.astype(str)
    return counts


def select_model_genes(counts: pd.DataFrame, selected_genes: list[str]) -> pd.DataFrame:
    exact_matches = [gene for gene in selected_genes if gene in counts.index]
    if len(exact_matches) == len(selected_genes):
        return counts.loc[selected_genes]

    base_to_count_index = {}
    for gene in counts.index:
        base_to_count_index.setdefault(normalize_gene_id(gene), gene)

    matched_rows = {}
    missing = []
    for selected_gene in selected_genes:
        count_gene = base_to_count_index.get(normalize_gene_id(selected_gene))
        if count_gene is None:
            missing.append(selected_gene)
        else:
            matched_rows[selected_gene] = counts.loc[count_gene]

    if missing:
        symbol_map = load_gene_symbol_map(selected_genes)
        symbol_index = {str(gene).strip(): gene for gene in counts.index}
        matched_rows = {}
        still_missing = []
        for selected_gene in selected_genes:
            gene_symbol = symbol_map.get(normalize_gene_id(selected_gene))
            count_gene = symbol_index.get(gene_symbol or "")
            if count_gene is None:
                still_missing.append(selected_gene)
            else:
                matched_rows[selected_gene] = counts.loc[count_gene]

        if still_missing:
            pd.DataFrame(
                {
                    "missing_model_marker": still_missing,
                    "normalized_ensembl_id": [normalize_gene_id(gene) for gene in still_missing],
                    "mapped_gene_symbol": [
                        symbol_map.get(normalize_gene_id(gene), "") for gene in still_missing
                    ],
                    "fill_value": 0,
                }
            ).to_csv(OUTPUT_MISSING_MARKERS_PATH, index=False, encoding="utf-8-sig")
            for selected_gene in still_missing:
                matched_rows[selected_gene] = pd.Series(0, index=counts.columns)
            print(
                f"주의: GEO 데이터에 없는 모델 marker {len(still_missing)}개는 0으로 채웠습니다. "
                f"목록: {OUTPUT_MISSING_MARKERS_PATH}"
            )

        selected_counts = pd.DataFrame.from_dict(matched_rows, orient="index")
        selected_counts.index.name = counts.index.name
        return selected_counts

    selected_counts = pd.DataFrame.from_dict(matched_rows, orient="index")
    selected_counts.index.name = counts.index.name
    return selected_counts


def infer_labels(sample_ids: pd.Index) -> pd.DataFrame:
    labels = []
    for sample_id in sample_ids.astype(str):
        if sample_id.endswith("-T") or "-T_" in sample_id or "-T." in sample_id:
            actual_label = "폐선암"
            expected_direction = "고위험 쪽"
        elif sample_id.endswith("-N") or "-N_" in sample_id or "-N." in sample_id:
            actual_label = "정상 인접 폐 조직"
            expected_direction = "정상 범위 쪽"
        else:
            actual_label = "미상"
            expected_direction = "검토 필요"

        labels.append(
            {
                "환자 고유 ID": sample_id,
                "GEO accession": "GSE229705",
                "실제 라벨": actual_label,
                "기대 판정 방향": expected_direction,
            }
        )

    return pd.DataFrame(labels)


def sample_balanced(
    expression: pd.DataFrame,
    labels: pd.DataFrame,
    tumor_count: int | None,
    normal_count: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if tumor_count is None and normal_count is None:
        return expression, labels

    tumor_ids = labels.loc[labels["실제 라벨"].eq("폐선암"), "환자 고유 ID"].head(tumor_count)
    normal_ids = labels.loc[labels["실제 라벨"].str.contains("정상", na=False), "환자 고유 ID"].head(normal_count)
    selected_ids = pd.concat([tumor_ids, normal_ids]).tolist()
    return expression.loc[selected_ids], labels[labels["환자 고유 ID"].isin(selected_ids)].copy()


def build_validation_input(
    counts_csv_path: Path,
    output_input_path: Path,
    output_labels_path: Path,
    tumor_count: int | None,
    normal_count: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = load_prediction_bundle()
    selected_genes = get_selected_features(model)

    counts = read_geo_counts(counts_csv_path)
    selected_counts = select_model_genes(counts, selected_genes)

    expression = selected_counts.T
    expression = np.log2(expression.astype(np.float32).clip(lower=0) + 1)
    labels = infer_labels(expression.index)

    expression, labels = sample_balanced(expression, labels, tumor_count, normal_count)
    full_counts, _ = convert_symbol_index_to_ensembl(counts)
    full_expression = full_counts.T
    full_expression = np.log2(full_expression.astype(np.float32).clip(lower=0) + 1)
    full_expression = full_expression.loc[expression.index]
    full_expression.insert(0, "Patient_ID", full_expression.index)
    expression.insert(0, "Patient_ID", expression.index)

    expression.to_csv(output_input_path, index=False, encoding="utf-8-sig")
    full_expression.to_csv(OUTPUT_FULL_MATRIX_PATH, index=False, encoding="utf-8-sig")
    labels.to_csv(output_labels_path, index=False, encoding="utf-8-sig")
    return expression, labels


def summarize_external_metrics(results: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    merged = results.merge(labels, on="환자 고유 ID", how="left")
    merged["예측 라벨"] = np.where(merged["AI 최종 판정"].str.contains("고위험|추적관찰"), "폐선암", "정상")
    merged["정답 라벨"] = np.where(merged["실제 라벨"].eq("폐선암"), "폐선암", "정상")
    merged["정답 여부"] = merged["예측 라벨"].eq(merged["정답 라벨"])

    total = len(merged)
    correct = int(merged["정답 여부"].sum())
    tumor = merged["정답 라벨"].eq("폐선암")
    normal = merged["정답 라벨"].eq("정상")

    metrics = pd.DataFrame(
        [
            {"지표": "전체 샘플 수", "값": total},
            {"지표": "정답 수", "값": correct},
            {"지표": "정확도", "값": round(correct / total, 4) if total else 0},
            {
                "지표": "폐선암 민감도",
                "값": round((merged.loc[tumor, "예측 라벨"].eq("폐선암").mean()), 4) if tumor.any() else np.nan,
            },
            {
                "지표": "정상 특이도",
                "값": round((merged.loc[normal, "예측 라벨"].eq("정상").mean()), 4) if normal.any() else np.nan,
            },
            {"지표": "모델 불일치 샘플 수", "값": int(merged["진단 일치 여부"].eq("불일치").sum())},
        ]
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GEO GSE229705 독립 bulk RNA-seq 데이터로 앱 외부검증 CSV와 결과를 생성합니다."
    )
    parser.add_argument("--skip-download", action="store_true", help="이미 받은 raw CSV/GZ 파일을 사용합니다.")
    parser.add_argument("--tumor-count", type=int, default=30, help="사용할 종양 샘플 수")
    parser.add_argument("--normal-count", type=int, default=30, help="사용할 정상 인접 조직 샘플 수")
    parser.add_argument("--all-samples", action="store_true", help="전체 샘플을 사용합니다.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.skip_download:
        download_file(GSE229705_RAW_COUNTS_URL, RAW_GZ_PATH)
    if RAW_GZ_PATH.exists():
        gunzip_file(RAW_GZ_PATH, RAW_CSV_PATH)
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"raw count CSV가 없습니다: {RAW_CSV_PATH}")

    tumor_count = None if args.all_samples else args.tumor_count
    normal_count = None if args.all_samples else args.normal_count

    expression, labels = build_validation_input(
        counts_csv_path=RAW_CSV_PATH,
        output_input_path=OUTPUT_INPUT_PATH,
        output_labels_path=OUTPUT_LABELS_PATH,
        tumor_count=tumor_count,
        normal_count=normal_count,
    )
    results = run_batch_diagnosis(OUTPUT_INPUT_PATH, output_path=OUTPUT_RESULTS_PATH, log2_transform=False)
    metrics = summarize_external_metrics(results, labels)
    metrics.to_csv(OUTPUT_METRICS_PATH, index=False, encoding="utf-8-sig")

    print(f"앱 입력 CSV 저장: {OUTPUT_INPUT_PATH} ({len(expression)} samples)")
    print(f"full gene matrix CSV 저장: {OUTPUT_FULL_MATRIX_PATH}")
    print(f"정답 라벨 CSV 저장: {OUTPUT_LABELS_PATH}")
    print(f"외부검증 결과 저장: {OUTPUT_RESULTS_PATH}")
    print(f"외부검증 요약 저장: {OUTPUT_METRICS_PATH}")
    if OUTPUT_MISSING_MARKERS_PATH.exists():
        print(f"결측 marker 목록 저장: {OUTPUT_MISSING_MARKERS_PATH}")
    print(metrics.to_string(index=False))
    print("앱에 업로드할 때 log2 변환 옵션은 끄세요. 이 파일은 이미 log2(count + 1) 값입니다.")


if __name__ == "__main__":
    main()
