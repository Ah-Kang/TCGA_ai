from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import get_selected_features, load_prediction_bundle, run_batch_diagnosis


GSE81089_COUNTS_URL = (
    "ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE81nnn/GSE81089/suppl/"
    "GSE81089_readcounts_featurecounts.tsv.gz"
)
COUNTS_PATH = Path("GSE81089_readcounts_featurecounts.tsv.gz")
OUTPUT_INPUT_PATH = Path("geo_gse81089_external_input.csv")
OUTPUT_LABELS_PATH = Path("geo_gse81089_external_labels.csv")
OUTPUT_FULL_MATRIX_PATH = Path("geo_gse81089_full_matrix.csv")
OUTPUT_RESULTS_PATH = Path("geo_gse81089_external_results.csv")
OUTPUT_METRICS_PATH = Path("geo_gse81089_external_metrics.csv")
OUTPUT_MISSING_MARKERS_PATH = Path("geo_gse81089_missing_markers.csv")


def download_file(url: str, output_path: Path) -> None:
    if output_path.exists():
        print(f"이미 다운로드됨: {output_path}")
        return
    print(f"다운로드 중: {url}")
    urllib.request.urlretrieve(url, output_path)
    print(f"저장 완료: {output_path}")


def normalize_gene_id(gene_id: object) -> str:
    return str(gene_id).strip().split(".", maxsplit=1)[0]


def read_counts(path: Path) -> pd.DataFrame:
    counts = pd.read_csv(path, sep="\t", index_col=0)
    counts.index = counts.index.astype(str)
    counts = counts.apply(pd.to_numeric, errors="coerce").fillna(0)
    return counts


def select_model_genes(counts: pd.DataFrame, selected_genes: list[str]) -> pd.DataFrame:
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
        pd.DataFrame(
            {
                "missing_model_marker": missing,
                "normalized_ensembl_id": [normalize_gene_id(gene) for gene in missing],
                "fill_value": 0,
            }
        ).to_csv(OUTPUT_MISSING_MARKERS_PATH, index=False, encoding="utf-8-sig")
        for selected_gene in missing:
            matched_rows[selected_gene] = pd.Series(0, index=counts.columns)
        print(
            f"주의: GSE81089에 없는 모델 marker {len(missing)}개는 0으로 채웠습니다. "
            f"목록: {OUTPUT_MISSING_MARKERS_PATH}"
        )

    selected_counts = pd.DataFrame.from_dict(matched_rows, orient="index")
    selected_counts.index.name = counts.index.name
    return selected_counts


def infer_labels(sample_ids: pd.Index) -> pd.DataFrame:
    rows = []
    for sample_id in sample_ids.astype(str):
        if sample_id.endswith("T"):
            actual_label = "NSCLC 종양"
            expected_direction = "폐선암/암 쪽"
        elif sample_id.endswith("N"):
            actual_label = "정상 폐 조직"
            expected_direction = "정상 범위 쪽"
        else:
            actual_label = "미상"
            expected_direction = "검토 필요"
        rows.append(
            {
                "환자 고유 ID": sample_id,
                "GEO accession": "GSE81089",
                "실제 라벨": actual_label,
                "기대 판정 방향": expected_direction,
            }
        )
    return pd.DataFrame(rows)


def sample_balanced(
    expression: pd.DataFrame,
    labels: pd.DataFrame,
    tumor_count: int | None,
    normal_count: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if tumor_count is None and normal_count is None:
        return expression, labels

    tumor_ids = labels.loc[labels["실제 라벨"].str.contains("종양", na=False), "환자 고유 ID"].head(tumor_count)
    normal_ids = labels.loc[labels["실제 라벨"].str.contains("정상", na=False), "환자 고유 ID"].head(normal_count)
    selected_ids = pd.concat([tumor_ids, normal_ids]).tolist()
    return expression.loc[selected_ids], labels[labels["환자 고유 ID"].isin(selected_ids)].copy()


def build_validation_input(
    output_input_path: Path,
    output_labels_path: Path,
    tumor_count: int | None,
    normal_count: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = load_prediction_bundle()
    selected_genes = get_selected_features(model)

    counts = read_counts(COUNTS_PATH)
    selected_counts = select_model_genes(counts, selected_genes)
    expression = selected_counts.T
    expression = np.log2(expression.astype(np.float32).clip(lower=0) + 1)
    labels = infer_labels(expression.index)

    expression, labels = sample_balanced(expression, labels, tumor_count, normal_count)
    full_expression = counts.T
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
    merged["예측 라벨"] = np.where(merged["AI 최종 판정"].str.contains("고위험|추적관찰"), "암", "정상")
    merged["정답 라벨"] = np.where(merged["실제 라벨"].str.contains("종양", na=False), "암", "정상")
    merged["정답 여부"] = merged["예측 라벨"].eq(merged["정답 라벨"])

    total = len(merged)
    correct = int(merged["정답 여부"].sum())
    tumor = merged["정답 라벨"].eq("암")
    normal = merged["정답 라벨"].eq("정상")

    return pd.DataFrame(
        [
            {"지표": "전체 샘플 수", "값": total},
            {"지표": "정답 수", "값": correct},
            {"지표": "정확도", "값": round(correct / total, 4) if total else 0},
            {
                "지표": "암 민감도",
                "값": round(merged.loc[tumor, "예측 라벨"].eq("암").mean(), 4) if tumor.any() else np.nan,
            },
            {
                "지표": "정상 특이도",
                "값": round(merged.loc[normal, "예측 라벨"].eq("정상").mean(), 4) if normal.any() else np.nan,
            },
            {"지표": "모델 불일치 샘플 수", "값": int(merged["진단 일치 여부"].eq("불일치").sum())},
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GEO GSE81089 NSCLC bulk RNA-seq featureCounts 데이터로 외부검증을 실행합니다."
    )
    parser.add_argument("--skip-download", action="store_true", help="이미 받은 count 파일을 사용합니다.")
    parser.add_argument("--tumor-count", type=int, default=19, help="사용할 종양 샘플 수")
    parser.add_argument("--normal-count", type=int, default=19, help="사용할 정상 샘플 수")
    parser.add_argument("--all-samples", action="store_true", help="전체 샘플을 사용합니다.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_download:
        download_file(GSE81089_COUNTS_URL, COUNTS_PATH)
    if not COUNTS_PATH.exists():
        raise FileNotFoundError(f"count 파일이 없습니다: {COUNTS_PATH}")

    tumor_count = None if args.all_samples else args.tumor_count
    normal_count = None if args.all_samples else args.normal_count

    expression, labels = build_validation_input(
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
