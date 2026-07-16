from __future__ import annotations

import gzip
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


RAW_TAR_PATH = Path("GSE140343_RAW.tar")
GENCODE_GTF_PATH = Path("gencode.v44.annotation.gtf.gz")
OUTPUT_MATRIX_PATH = Path("geo_gse140343_full_matrix.csv")
OUTPUT_LABELS_PATH = Path("geo_gse140343_labels.csv")
OUTPUT_MAPPING_REPORT_PATH = Path("geo_gse140343_mapping_report.csv")


ATTRIBUTE_PATTERN = re.compile(r'(\S+)\s+"([^"]*)"')


def gene_id_without_version(gene_id: object) -> str:
    return str(gene_id).strip().split(".", maxsplit=1)[0]


def parse_attributes(attribute_text: str) -> dict[str, str]:
    return {key: value for key, value in ATTRIBUTE_PATTERN.findall(attribute_text)}


def load_gene_symbol_to_ensembl(path: Path) -> dict[str, str]:
    symbol_to_ensembl: dict[str, str] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attrs = parse_attributes(parts[8])
            gene_id = attrs.get("gene_id")
            gene_name = attrs.get("gene_name")
            if not gene_id or not gene_name:
                continue
            symbol_to_ensembl.setdefault(gene_name.upper(), gene_id_without_version(gene_id))
    return symbol_to_ensembl


def sample_id_from_member_name(member_name: str) -> str:
    return Path(member_name).name.replace(".gtf.gz", "")


def label_from_sample_id(sample_id: str) -> str:
    return "폐선암" if sample_id.endswith("T") else "인접 정상 폐 조직"


def is_positive_sample(sample_id: str) -> bool:
    return sample_id.endswith("T")


def normalized_gene_id(attrs: dict[str, str], symbol_to_ensembl: dict[str, str]) -> str | None:
    for key in ("ref_gene_id", "gene_id"):
        value = attrs.get(key)
        if value and value.startswith("ENSG"):
            return gene_id_without_version(value)

    for key in ("gene_name", "ref_gene_name", "gene_id"):
        value = attrs.get(key)
        if not value:
            continue
        mapped = symbol_to_ensembl.get(value.upper())
        if mapped:
            return mapped
    return None


def extract_fpkm(attrs: dict[str, str]) -> float | None:
    value = attrs.get("FPKM") or attrs.get("fpkm")
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_gtf_expression(handle, symbol_to_ensembl: dict[str, str]) -> tuple[dict[str, float], dict[str, int]]:
    expression_by_gene: defaultdict[str, float] = defaultdict(float)
    stats = {
        "gtf_rows": 0,
        "expression_rows": 0,
        "mapped_rows": 0,
        "unmapped_rows": 0,
    }
    with gzip.open(handle, "rt") as gtf:
        for line in gtf:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            feature_type = parts[2]
            if feature_type not in {"transcript", "gene"}:
                continue
            stats["gtf_rows"] += 1
            attrs = parse_attributes(parts[8])
            fpkm = extract_fpkm(attrs)
            if fpkm is None:
                continue
            stats["expression_rows"] += 1
            gene_id = normalized_gene_id(attrs, symbol_to_ensembl)
            if gene_id is None:
                stats["unmapped_rows"] += 1
                continue
            expression_by_gene[gene_id] += fpkm
            stats["mapped_rows"] += 1
    return dict(expression_by_gene), stats


def build_matrix() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not RAW_TAR_PATH.exists():
        raise FileNotFoundError(f"{RAW_TAR_PATH} 파일이 없습니다.")
    if not GENCODE_GTF_PATH.exists():
        raise FileNotFoundError(f"{GENCODE_GTF_PATH} 파일이 없습니다.")

    symbol_to_ensembl = load_gene_symbol_to_ensembl(GENCODE_GTF_PATH)
    rows = []
    labels = []
    reports = []

    with tarfile.open(RAW_TAR_PATH) as tar:
        members = [
            member
            for member in tar.getmembers()
            if member.isfile() and member.name.endswith(".gtf.gz")
        ]
        if not members:
            raise ValueError(f"{RAW_TAR_PATH} 안에 .gtf.gz 파일이 없습니다.")

        for index, member in enumerate(sorted(members, key=lambda item: item.name), start=1):
            sample_id = sample_id_from_member_name(member.name)
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            expression, stats = parse_gtf_expression(extracted, symbol_to_ensembl)
            rows.append(pd.Series(expression, name=sample_id, dtype=float))
            labels.append(
                {
                    "환자 고유 ID": sample_id,
                    "실제 라벨": label_from_sample_id(sample_id),
                    "label": int(is_positive_sample(sample_id)),
                }
            )
            reports.append(
                {
                    "sample_id": sample_id,
                    "member_name": member.name,
                    "genes_mapped": int(len(expression)),
                    **stats,
                }
            )
            if index % 10 == 0 or index == len(members):
                print(f"{index}/{len(members)} samples parsed")

    matrix = pd.DataFrame(rows).fillna(0)
    matrix = np.log2(matrix.clip(lower=0) + 1)
    matrix.insert(0, "Patient_ID", matrix.index.astype(str))
    labels_df = pd.DataFrame(labels)
    report_df = pd.DataFrame(reports)
    return matrix, labels_df, report_df


def main() -> None:
    matrix, labels, report = build_matrix()
    matrix.to_csv(OUTPUT_MATRIX_PATH, index=False, encoding="utf-8-sig")
    labels.to_csv(OUTPUT_LABELS_PATH, index=False, encoding="utf-8-sig")
    report.to_csv(OUTPUT_MAPPING_REPORT_PATH, index=False, encoding="utf-8-sig")
    print(f"matrix 저장: {OUTPUT_MATRIX_PATH} {matrix.shape}")
    print(f"labels 저장: {OUTPUT_LABELS_PATH} {labels.shape}")
    print(f"mapping report 저장: {OUTPUT_MAPPING_REPORT_PATH}")
    print(labels['실제 라벨'].value_counts().to_string())


if __name__ == "__main__":
    main()
