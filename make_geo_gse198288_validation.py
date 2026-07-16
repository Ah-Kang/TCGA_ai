from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


GSE198288_COUNTS_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE198nnn/GSE198288/suppl/"
    "GSE198288_All.HTSeq.counts.txt.gz"
)
COUNTS_PATH = Path("GSE198288_All.HTSeq.counts.txt.gz")
OUTPUT_INPUT_PATH = Path("geo_gse198288_blind_full_matrix.csv")
OUTPUT_LABELS_PATH = Path("geo_gse198288_blind_labels.csv")


def download_file(url: str, output_path: Path) -> None:
    if output_path.exists():
        print(f"이미 다운로드됨: {output_path}")
        return
    print(f"다운로드 중: {url}")
    with urllib.request.urlopen(url) as response, output_path.open("wb") as output:
        shutil.copyfileobj(response, output)
    print(f"저장 완료: {output_path}")


def read_counts(path: Path) -> pd.DataFrame:
    counts = pd.read_csv(path, sep="\t", index_col=0)
    counts.index = counts.index.astype(str)
    counts = counts.apply(pd.to_numeric, errors="coerce").fillna(0)
    return counts


def infer_labels(sample_ids: pd.Index) -> pd.DataFrame:
    rows = []
    for sample_id in sample_ids.astype(str):
        if sample_id.endswith("CA"):
            actual_label = "폐선암"
            expected_direction = "폐선암/암 쪽"
        elif sample_id.endswith("PC"):
            actual_label = "인접 정상 폐 조직"
            expected_direction = "정상 범위 쪽"
        else:
            actual_label = "미상"
            expected_direction = "검토 필요"
        rows.append(
            {
                "환자 고유 ID": sample_id,
                "GEO accession": "GSE198288",
                "실제 라벨": actual_label,
                "기대 판정 방향": expected_direction,
            }
        )
    return pd.DataFrame(rows)


def build_validation_input() -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = read_counts(COUNTS_PATH)
    expression = counts.T
    expression = np.log2(expression.astype(np.float32).clip(lower=0) + 1)
    labels = infer_labels(expression.index)
    expression.insert(0, "Patient_ID", expression.index)

    expression.to_csv(OUTPUT_INPUT_PATH, index=False, encoding="utf-8-sig")
    labels.to_csv(OUTPUT_LABELS_PATH, index=False, encoding="utf-8-sig")
    return expression, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GEO GSE198288 LUAD RNA-seq HTSeq counts로 블라인드 검증 입력을 생성합니다."
    )
    parser.add_argument("--skip-download", action="store_true", help="이미 받은 count 파일을 사용합니다.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.skip_download:
        download_file(GSE198288_COUNTS_URL, COUNTS_PATH)
    if not COUNTS_PATH.exists():
        raise FileNotFoundError(f"count 파일이 없습니다: {COUNTS_PATH}")

    expression, labels = build_validation_input()
    print(f"블라인드 입력 CSV 저장: {OUTPUT_INPUT_PATH} ({len(expression)} samples)")
    print(f"정답 라벨 CSV 저장: {OUTPUT_LABELS_PATH}")
    print(labels["실제 라벨"].value_counts().to_string())
    print("블라인드 검증에 넣을 때 log2 변환 옵션은 끄세요. 이 파일은 이미 log2(count + 1) 값입니다.")


if __name__ == "__main__":
    main()
