from __future__ import annotations

import argparse
import gzip
import re
import shutil
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from make_geo_external_validation import convert_symbol_index_to_ensembl, load_gene_symbol_map, normalize_gene_id
from model_utils import get_selected_features


GSE159857_EXPRESSION_URL = (
    "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE159857&format=file&"
    "file=GSE159857%5FREZ%2EJuly2017%2Ecoding%5Fgenes%2Eqn%2Esubmission%2Exls%2Egz"
)
EXPRESSION_GZ_PATH = Path("GSE159857_REZ.July2017.coding_genes.qn.submission.xls.gz")
EXPRESSION_XLS_PATH = Path("GSE159857_REZ.July2017.coding_genes.qn.submission.xls")
DEFAULT_MODEL_PATH = Path("lung_cancer_multimodel_external_augmented_gse229705_gse81089_gse40419.joblib")
OUTPUT_INPUT_PATH = Path("geo_gse159857_luad_external_input.csv")
OUTPUT_LABELS_PATH = Path("geo_gse159857_luad_external_labels.csv")
OUTPUT_FULL_MATRIX_PATH = Path("geo_gse159857_luad_full_matrix.csv")
OUTPUT_MISSING_MARKERS_PATH = Path("geo_gse159857_luad_missing_markers.csv")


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


def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {model_path}")
    return joblib.load(model_path)


def read_expression(path: Path, cohort: str) -> pd.DataFrame:
    expression = pd.read_excel(path, sheet_name=0)
    expression.columns = [str(column).strip() for column in expression.columns]
    expression["GeneSymbol"] = expression["GeneSymbol"].astype(str).str.strip()
    expression = expression.drop_duplicates("GeneSymbol", keep="first").set_index("GeneSymbol")
    expression = expression.apply(pd.to_numeric, errors="coerce").fillna(0)

    if cohort == "luad":
        sample_columns = [column for column in expression.columns if str(column).startswith("A")]
    elif cohort == "lusc":
        sample_columns = [column for column in expression.columns if str(column).startswith("S")]
    else:
        sample_columns = list(expression.columns)

    return expression[sample_columns]


def select_model_genes(expression: pd.DataFrame, selected_genes: list[str]) -> pd.DataFrame:
    symbol_map = load_gene_symbol_map(selected_genes)
    matched_rows = {}
    missing = []

    for selected_gene in selected_genes:
        gene_symbol = symbol_map.get(normalize_gene_id(selected_gene), "")
        if gene_symbol in expression.index:
            matched_rows[selected_gene] = expression.loc[gene_symbol]
        else:
            missing.append(
                {
                    "missing_model_marker": selected_gene,
                    "normalized_ensembl_id": normalize_gene_id(selected_gene),
                    "mapped_gene_symbol": gene_symbol,
                    "fill_value": 0,
                }
            )
            matched_rows[selected_gene] = pd.Series(0, index=expression.columns)

    if missing:
        pd.DataFrame(missing).to_csv(OUTPUT_MISSING_MARKERS_PATH, index=False, encoding="utf-8-sig")
        print(
            f"주의: GSE159857에 없는 모델 marker {len(missing)}개는 0으로 채웠습니다. "
            f"목록: {OUTPUT_MISSING_MARKERS_PATH}"
        )

    selected = pd.DataFrame.from_dict(matched_rows, orient="index")
    selected.index.name = "gene"
    return selected


def is_tumor_sample(sample_id: str) -> bool:
    return bool(re.search(r"T(?:-|_|$)", sample_id))


def is_normal_sample(sample_id: str) -> bool:
    return bool(re.search(r"N(?:-|_|$)", sample_id))


def infer_labels(sample_ids: pd.Index, cohort: str) -> pd.DataFrame:
    rows = []
    tumor_label = "폐선암" if cohort == "luad" else "폐암 종양"
    accession_suffix = {"luad": "LUAD only", "lusc": "LUSC only", "all": "NSCLC all"}[cohort]
    for sample_id in sample_ids.astype(str):
        if is_tumor_sample(sample_id):
            actual_label = tumor_label
            expected_direction = "폐선암/암 쪽"
        elif is_normal_sample(sample_id):
            actual_label = "인접 정상 폐 조직"
            expected_direction = "정상 범위 쪽"
        else:
            actual_label = "미상"
            expected_direction = "검토 필요"
        rows.append(
            {
                "환자 고유 ID": sample_id,
                "GEO accession": f"GSE159857 {accession_suffix}",
                "실제 라벨": actual_label,
                "기대 판정 방향": expected_direction,
            }
        )
    return pd.DataFrame(rows)


def build_validation_input(model_path: Path, cohort: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = load_model(model_path)
    selected_genes = get_selected_features(model)

    expression = read_expression(EXPRESSION_XLS_PATH, cohort)
    selected_expression = select_model_genes(expression, selected_genes)

    patient_expression = selected_expression.T
    patient_expression = np.log2(patient_expression.astype(np.float32).clip(lower=0) + 1)
    labels = infer_labels(patient_expression.index, cohort)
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
        description="GEO GSE159857 NSCLC paired RNA-seq expression 데이터에서 새 외부검증 입력을 생성합니다."
    )
    parser.add_argument("--skip-download", action="store_true", help="이미 받은 expression 파일을 사용합니다.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="marker를 읽을 잠금 모델 파일")
    parser.add_argument(
        "--cohort",
        choices=["luad", "lusc", "all"],
        default="luad",
        help="검증에 사용할 샘플 subset. 폐선암 모델 검증 기본값은 luad입니다.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_download:
        download_file(GSE159857_EXPRESSION_URL, EXPRESSION_GZ_PATH)
    if not EXPRESSION_GZ_PATH.exists():
        raise FileNotFoundError(f"expression 압축 파일이 없습니다: {EXPRESSION_GZ_PATH}")
    gunzip_file(EXPRESSION_GZ_PATH, EXPRESSION_XLS_PATH)

    expression, labels = build_validation_input(args.model, args.cohort)
    print(f"앱/블라인드 입력 CSV 저장: {OUTPUT_INPUT_PATH} ({len(expression)} samples)")
    print(f"full gene matrix CSV 저장: {OUTPUT_FULL_MATRIX_PATH}")
    print(f"정답 라벨 CSV 저장: {OUTPUT_LABELS_PATH}")
    print(labels['실제 라벨'].value_counts().to_string())
    print("블라인드 검증에 넣을 때 log2 변환 옵션은 끄세요. 이 파일은 이미 log2(expression + 1) 값입니다.")


if __name__ == "__main__":
    main()
