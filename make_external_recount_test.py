from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model_utils import get_selected_features, load_prediction_bundle


TCGA_COUNTS_PATH = Path("tcga_luad_counts.csv")
GTEX_COUNTS_PATH = Path("gtex_lung_counts.csv")
OUTPUT_INPUT_PATH = Path("external_recount_test_input.csv")
OUTPUT_LABELS_PATH = Path("external_recount_test_labels.csv")


def load_selected_expression(path: Path, selected_genes: list[str], sample_count: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"recount3 count 파일이 없습니다: {path}")

    counts_by_gene = pd.read_csv(path, index_col=0)
    missing = [gene for gene in selected_genes if gene not in counts_by_gene.index]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "" if len(missing) <= 5 else f" 외 {len(missing) - 5}개"
        raise ValueError(f"{path}에 모델 marker 유전자가 없습니다: {preview}{suffix}")

    selected_counts = counts_by_gene.loc[selected_genes]
    selected_samples = selected_counts.columns[:sample_count]
    expression_by_patient = selected_counts[selected_samples].T
    expression_by_patient.index.name = "Patient_ID"
    return expression_by_patient


def make_external_recount_test(
    tcga_count: int,
    gtex_count: int,
    output_input_path: Path,
    output_labels_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model = load_prediction_bundle()
    selected_genes = get_selected_features(model)

    tcga_expression = load_selected_expression(TCGA_COUNTS_PATH, selected_genes, tcga_count)
    gtex_expression = load_selected_expression(GTEX_COUNTS_PATH, selected_genes, gtex_count)

    tcga_expression.index = [f"External_TCGA_LUAD_{i + 1:03d}" for i in range(len(tcga_expression))]
    gtex_expression.index = [f"External_GTEX_LUNG_{i + 1:03d}" for i in range(len(gtex_expression))]

    expression = pd.concat([tcga_expression, gtex_expression], axis=0).fillna(0)
    expression = np.log2(expression.astype(np.float32).clip(lower=0) + 1)
    expression.insert(0, "Patient_ID", expression.index)

    labels = pd.DataFrame(
        {
            "환자 고유 ID": expression["Patient_ID"],
            "실제 데이터 출처": ["TCGA-LUAD"] * len(tcga_expression)
            + ["GTEx-Lung"] * len(gtex_expression),
            "실제 라벨": ["폐선암"] * len(tcga_expression) + ["정상 폐 조직"] * len(gtex_expression),
            "기대 판정 방향": ["고위험 쪽"] * len(tcga_expression)
            + ["정상 범위 쪽"] * len(gtex_expression),
        }
    )

    expression.to_csv(output_input_path, index=False, encoding="utf-8-sig")
    labels.to_csv(output_labels_path, index=False, encoding="utf-8-sig")
    return expression, labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="recount3 TCGA-LUAD/GTEx-Lung count 파일에서 앱 테스트용 CSV를 만듭니다."
    )
    parser.add_argument("--tcga-count", type=int, default=5, help="TCGA-LUAD 샘플 수")
    parser.add_argument("--gtex-count", type=int, default=5, help="GTEx-Lung 샘플 수")
    parser.add_argument("--output-input", type=Path, default=OUTPUT_INPUT_PATH)
    parser.add_argument("--output-labels", type=Path, default=OUTPUT_LABELS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expression, labels = make_external_recount_test(
        tcga_count=args.tcga_count,
        gtex_count=args.gtex_count,
        output_input_path=args.output_input,
        output_labels_path=args.output_labels,
    )

    print(f"앱 입력 CSV 저장: {args.output_input} ({len(expression)} samples)")
    print(f"정답 라벨 CSV 저장: {args.output_labels} ({len(labels)} labels)")
    print("앱에 업로드할 때 log2 변환 옵션은 끄세요. 이 파일은 이미 log2(count + 1) 값입니다.")


if __name__ == "__main__":
    main()
