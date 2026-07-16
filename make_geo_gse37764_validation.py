from __future__ import annotations

import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from make_geo_external_validation import convert_symbol_index_to_ensembl, load_gene_symbol_map, normalize_gene_id
from model_utils import get_selected_features, load_prediction_bundle, run_batch_diagnosis


GSE37764_GFVK_URL = (
    "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE37764&format=file&"
    "file=GSE37764%5FmRNA%5FNEUMA%5FgFVKM%2Exlsx%2Egz"
)
GFVK_GZ_PATH = Path("GSE37764_mRNA_NEUMA_gFVKM.xlsx.gz")
GFVK_XLSX_PATH = Path("GSE37764_mRNA_NEUMA_gFVKM.xlsx")
OUTPUT_INPUT_PATH = Path("geo_gse37764_external_input.csv")
OUTPUT_LABELS_PATH = Path("geo_gse37764_external_labels.csv")
OUTPUT_FULL_MATRIX_PATH = Path("geo_gse37764_full_matrix.csv")
OUTPUT_RESULTS_PATH = Path("geo_gse37764_external_results.csv")
OUTPUT_METRICS_PATH = Path("geo_gse37764_external_metrics.csv")
OUTPUT_MISSING_MARKERS_PATH = Path("geo_gse37764_missing_markers.csv")


def download_file(url: str, output_path: Path) -> None:
    if output_path.exists():
        print(f"이미 다운로드됨: {output_path}")
        return
    print(f"다운로드 중: {url}")
    with urllib.request.urlopen(url) as response, output_path.open("wb") as output:
        shutil.copyfileobj(response, output)
    print(f"저장 완료: {output_path}")


def gunzip_file(gz_path: Path, output_path: Path) -> None:
    if output_path.exists():
        print(f"이미 압축 해제됨: {output_path}")
        return
    with gzip.open(gz_path, "rb") as source, output_path.open("wb") as target:
        shutil.copyfileobj(source, target)
    print(f"압축 해제 완료: {output_path}")


def read_gfvk(path: Path) -> pd.DataFrame:
    data = pd.read_excel(path, sheet_name=0)
    data.columns = [str(column).strip() for column in data.columns]
    data["gene.symbol"] = data["gene.symbol"].astype(str).str.strip()
    data = data.drop_duplicates("gene.symbol", keep="first").set_index("gene.symbol")
    sample_columns = [column for column in data.columns if column not in {"gene.id"}]
    return data[sample_columns].apply(pd.to_numeric, errors="coerce").fillna(0)


def select_model_genes(gfvk: pd.DataFrame, selected_genes: list[str]) -> pd.DataFrame:
    symbol_map = load_gene_symbol_map(selected_genes)
    matched_rows = {}
    missing = []

    for selected_gene in selected_genes:
        gene_symbol = symbol_map.get(normalize_gene_id(selected_gene), "")
        if gene_symbol in gfvk.index:
            matched_rows[selected_gene] = gfvk.loc[gene_symbol]
        else:
            missing.append(
                {
                    "missing_model_marker": selected_gene,
                    "normalized_ensembl_id": normalize_gene_id(selected_gene),
                    "mapped_gene_symbol": gene_symbol,
                    "fill_value": 0,
                }
            )
            matched_rows[selected_gene] = pd.Series(0, index=gfvk.columns)

    if missing:
        pd.DataFrame(missing).to_csv(OUTPUT_MISSING_MARKERS_PATH, index=False, encoding="utf-8-sig")
        print(
            f"주의: GSE37764에 없는 모델 marker {len(missing)}개는 0으로 채웠습니다. "
            f"목록: {OUTPUT_MISSING_MARKERS_PATH}"
        )

    selected = pd.DataFrame.from_dict(matched_rows, orient="index")
    selected.index.name = "gene"
    return selected


def infer_labels(sample_ids: pd.Index) -> pd.DataFrame:
    rows = []
    for sample_id in sample_ids.astype(str):
        if sample_id.endswith("N"):
            actual_label = "인접 정상 폐 조직"
            expected_direction = "정상 범위 쪽"
        elif sample_id.endswith("T"):
            actual_label = "폐선암"
            expected_direction = "폐선암/암 쪽"
        else:
            actual_label = "미상"
            expected_direction = "검토 필요"
        rows.append(
            {
                "환자 고유 ID": sample_id,
                "GEO accession": "GSE37764",
                "실제 라벨": actual_label,
                "기대 판정 방향": expected_direction,
            }
        )
    return pd.DataFrame(rows)


def build_validation_input() -> tuple[pd.DataFrame, pd.DataFrame]:
    model = load_prediction_bundle()
    selected_genes = get_selected_features(model)

    gfvk = read_gfvk(GFVK_XLSX_PATH)
    selected_gfvk = select_model_genes(gfvk, selected_genes)

    expression = selected_gfvk.T
    expression = np.log2(expression.astype(np.float32).clip(lower=0) + 1)
    labels = infer_labels(expression.index)
    full_gfvk, _ = convert_symbol_index_to_ensembl(gfvk)
    full_expression = full_gfvk.T
    full_expression = np.log2(full_expression.astype(np.float32).clip(lower=0) + 1)
    full_expression.insert(0, "Patient_ID", full_expression.index)
    expression.insert(0, "Patient_ID", expression.index)

    expression.to_csv(OUTPUT_INPUT_PATH, index=False, encoding="utf-8-sig")
    full_expression.to_csv(OUTPUT_FULL_MATRIX_PATH, index=False, encoding="utf-8-sig")
    labels.to_csv(OUTPUT_LABELS_PATH, index=False, encoding="utf-8-sig")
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

    return pd.DataFrame(
        [
            {"지표": "전체 샘플 수", "값": total},
            {"지표": "정답 수", "값": correct},
            {"지표": "정확도", "값": round(correct / total, 4) if total else 0},
            {
                "지표": "폐선암 민감도",
                "값": round(merged.loc[tumor, "예측 라벨"].eq("폐선암").mean(), 4) if tumor.any() else np.nan,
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
        description="GEO GSE37764 폐선암 paired gene-level FPKM 데이터로 외부검증을 실행합니다."
    )
    parser.add_argument("--skip-download", action="store_true", help="이미 받은 gFVKM 파일을 사용합니다.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_download:
        download_file(GSE37764_GFVK_URL, GFVK_GZ_PATH)
    if not GFVK_GZ_PATH.exists():
        raise FileNotFoundError(f"gFVKM 압축 파일이 없습니다: {GFVK_GZ_PATH}")
    gunzip_file(GFVK_GZ_PATH, GFVK_XLSX_PATH)

    expression, labels = build_validation_input()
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
    print("앱에 업로드할 때 log2 변환 옵션은 끄세요. 이 파일은 이미 log2(FPKM + 1) 값입니다.")


if __name__ == "__main__":
    main()
