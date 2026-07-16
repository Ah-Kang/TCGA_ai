from __future__ import annotations

import argparse
import gzip
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from make_geo_external_validation import convert_symbol_index_to_ensembl, load_gene_symbol_map, normalize_gene_id
from model_utils import get_selected_features


GSE86958_RAW_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE86nnn/GSE86958/suppl/GSE86958_RAW.tar"
RAW_TAR_PATH = Path("GSE86958_RAW.tar")
RAW_DIR = Path("GSE86958_RAW")
DEFAULT_MODEL_PATH = Path("lung_cancer_multimodel_external_augmented_gse229705_gse81089_gse40419.joblib")
OUTPUT_INPUT_PATH = Path("geo_gse86958_external_input.csv")
OUTPUT_LABELS_PATH = Path("geo_gse86958_external_labels.csv")
OUTPUT_FULL_MATRIX_PATH = Path("geo_gse86958_full_matrix.csv")
OUTPUT_MISSING_MARKERS_PATH = Path("geo_gse86958_missing_markers.csv")


def download_file(url: str, output_path: Path) -> None:
    if output_path.exists():
        print(f"이미 다운로드됨: {output_path}")
        return
    print(f"다운로드 중: {url}")
    with urllib.request.urlopen(url) as response, output_path.open("wb") as output:
        shutil.copyfileobj(response, output)
    print(f"저장 완료: {output_path}")


def extract_tar(tar_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(exist_ok=True)
    if any(output_dir.glob("*_fpkm.txt.gz")):
        print(f"이미 압축 해제됨: {output_dir}")
        return
    with tarfile.open(tar_path) as tar:
        tar.extractall(output_dir, filter="data")
    print(f"압축 해제 완료: {output_dir}")


def sample_id_from_path(path: Path) -> str:
    return re.sub(r"_fpkm\.txt\.gz$", "", path.name)


def read_sample_fpkm(path: Path) -> pd.Series:
    with gzip.open(path, "rt") as handle:
        data = pd.read_csv(handle, sep="\t")
    data.columns = [str(column).strip() for column in data.columns]
    data["gene_id"] = data["gene_id"].astype(str).str.strip()
    data = data.drop_duplicates("gene_id", keep="first").set_index("gene_id")
    return pd.to_numeric(data["FPKM"], errors="coerce").fillna(0)


def read_expression(raw_dir: Path) -> pd.DataFrame:
    sample_paths = sorted(raw_dir.glob("*_fpkm.txt.gz"))
    if not sample_paths:
        raise FileNotFoundError(f"GSE86958 FPKM 파일이 없습니다: {raw_dir}")

    columns = {}
    for path in sample_paths:
        columns[sample_id_from_path(path)] = read_sample_fpkm(path)
    expression = pd.DataFrame(columns).fillna(0)
    expression.index.name = "gene_symbol"
    return expression


def select_model_genes(expression: pd.DataFrame, selected_genes: list[str]) -> pd.DataFrame:
    symbol_map = load_gene_symbol_map(selected_genes)
    symbol_index = {str(gene).strip(): gene for gene in expression.index}
    matched_rows = {}
    missing = []

    for selected_gene in selected_genes:
        gene_symbol = symbol_map.get(normalize_gene_id(selected_gene), "")
        source_gene = symbol_index.get(gene_symbol)
        if source_gene is None:
            missing.append(
                {
                    "missing_model_marker": selected_gene,
                    "normalized_ensembl_id": normalize_gene_id(selected_gene),
                    "mapped_gene_symbol": gene_symbol,
                    "fill_value": 0,
                }
            )
            matched_rows[selected_gene] = pd.Series(0, index=expression.columns)
        else:
            matched_rows[selected_gene] = expression.loc[source_gene]

    if missing:
        pd.DataFrame(missing).to_csv(OUTPUT_MISSING_MARKERS_PATH, index=False, encoding="utf-8-sig")
        print(
            f"주의: GSE86958에 없는 모델 marker {len(missing)}개는 0으로 채웠습니다. "
            f"목록: {OUTPUT_MISSING_MARKERS_PATH}"
        )

    selected = pd.DataFrame.from_dict(matched_rows, orient="index")
    selected.index.name = "gene"
    return selected


def infer_labels(sample_ids: pd.Index) -> pd.DataFrame:
    rows = []
    for sample_id in sample_ids.astype(str):
        if "_Tumor" in sample_id:
            actual_label = "폐선암"
            expected_direction = "폐선암/암 쪽"
        elif "_Normal" in sample_id or "_Nomal" in sample_id:
            actual_label = "인접 정상 폐 조직"
            expected_direction = "정상 범위 쪽"
        else:
            actual_label = "미상"
            expected_direction = "검토 필요"
        rows.append(
            {
                "환자 고유 ID": sample_id,
                "GEO accession": "GSE86958",
                "실제 라벨": actual_label,
                "기대 판정 방향": expected_direction,
            }
        )
    return pd.DataFrame(rows)


def build_validation_input(model_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not model_path.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {model_path}")
    model = joblib.load(model_path)
    selected_genes = get_selected_features(model)

    expression = read_expression(RAW_DIR)
    selected_expression = select_model_genes(expression, selected_genes)
    patient_expression = selected_expression.T
    patient_expression = np.log2(patient_expression.astype(np.float32).clip(lower=0) + 1)
    labels = infer_labels(patient_expression.index)
    full_expression, _ = convert_symbol_index_to_ensembl(expression)
    full_patient_expression = full_expression.T
    full_patient_expression = np.log2(full_patient_expression.astype(np.float32).clip(lower=0) + 1)
    full_patient_expression.insert(0, "Patient_ID", full_patient_expression.index)
    patient_expression.insert(0, "Patient_ID", patient_expression.index)

    patient_expression.to_csv(OUTPUT_INPUT_PATH, index=False, encoding="utf-8-sig")
    full_patient_expression.to_csv(OUTPUT_FULL_MATRIX_PATH, index=False, encoding="utf-8-sig")
    labels.to_csv(OUTPUT_LABELS_PATH, index=False, encoding="utf-8-sig")
    return patient_expression, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GEO GSE86958 IMA/adjacent normal RNA-seq FPKM 데이터로 외부검증 입력을 생성합니다."
    )
    parser.add_argument("--skip-download", action="store_true", help="이미 받은 RAW tar를 사용합니다.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="marker를 읽을 잠금 모델 파일")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_download:
        download_file(GSE86958_RAW_URL, RAW_TAR_PATH)
    if not RAW_TAR_PATH.exists():
        raise FileNotFoundError(f"RAW tar 파일이 없습니다: {RAW_TAR_PATH}")
    extract_tar(RAW_TAR_PATH, RAW_DIR)

    expression, labels = build_validation_input(args.model)
    print(f"앱/블라인드 입력 CSV 저장: {OUTPUT_INPUT_PATH} ({len(expression)} samples)")
    print(f"full gene matrix CSV 저장: {OUTPUT_FULL_MATRIX_PATH}")
    print(f"정답 라벨 CSV 저장: {OUTPUT_LABELS_PATH}")
    print(labels["실제 라벨"].value_counts().to_string())
    print("블라인드 검증에 넣을 때 log2 변환 옵션은 끄세요. 이 파일은 이미 log2(FPKM + 1) 값입니다.")


if __name__ == "__main__":
    main()
