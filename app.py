from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from model_utils import (
    DEFAULT_RESULT_PATH,
    MULTI_MODEL_PATH,
    get_calibrated_probability_threshold,
    get_model_map,
    get_stacking_threshold,
    is_multi_model_bundle,
    load_prediction_bundle,
    run_batch_diagnosis,
    summarize_results,
)


SAMPLE_PATH = Path("batch_input_samples.csv")


st.set_page_config(
    page_title="폐선암 AI 분석 대시보드",
    page_icon="🧬",
    layout="wide",
)



st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    .app-title {
        font-size: 2.1rem;
        font-weight: 760;
        letter-spacing: 0;
        margin: 0 0 .25rem;
    }
    .app-subtitle {
        color: #56616f;
        font-size: 1rem;
        margin-bottom: 1.25rem;
    }
    .notice {
        border-left: 4px solid #4878d0;
        background: #f4f7fb;
        padding: .85rem 1rem;
        border-radius: 6px;
        color: #243246;
        margin: .75rem 0 1.25rem;
    }
    .result-band {
        border: 1px solid #e1e6ef;
        border-radius: 8px;
        padding: 1rem;
        background: #ffffff;
    }
    .summary-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(130px, 1fr));
        gap: .75rem;
        margin: .5rem 0 1.25rem;
    }
    .summary-card {
        border: 1px solid #dfe6ef;
        border-radius: 8px;
        padding: .95rem 1rem;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 1px 2px rgba(19, 32, 51, .04);
    }
    .summary-label {
        color: #4c5969;
        font-size: .88rem;
        font-weight: 680;
    }
    .summary-value {
        color: #151c28;
        font-size: 2rem;
        font-weight: 780;
        line-height: 1.08;
        margin-top: .35rem;
    }
    .summary-note {
        color: #657386;
        font-size: .78rem;
        margin-top: .25rem;
    }
    .summary-card.total {
        background: #f5f8fc;
        border-color: #d7e0ec;
    }
    .summary-card.high {
        background: #fff1f0;
        border-color: #ffcbc4;
    }
    .summary-card.high .summary-value {
        color: #a62313;
    }
    .summary-card.watch {
        background: #fff8e5;
        border-color: #f5d889;
    }
    .summary-card.watch .summary-value {
        color: #7a5600;
    }
    .summary-card.normal {
        background: #f0faf5;
        border-color: #bae6cf;
    }
    .summary-card.normal .summary-value {
        color: #17613a;
    }
    .summary-card.average {
        background: #eff7ff;
        border-color: #c8def8;
    }
    .summary-card.average .summary-value {
        color: #185e9d;
    }
    @media (max-width: 900px) {
        .summary-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    @media (max-width: 520px) {
        .summary-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def result_to_csv_bytes(result: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    result.to_csv(buffer, index=False, encoding="utf-8-sig")
    return buffer.getvalue()


def style_risk_rows(row: pd.Series) -> list[str]:
    status = row["AI 최종 판정"]
    if "고위험" in status:
        return ["background-color: #fff1f0; color: #8a1f11"] * len(row)
    if "추적관찰" in status:
        return ["background-color: #fff8e5; color: #6f4e00"] * len(row)
    return ["background-color: #f1faf5; color: #155f35"] * len(row)


def render_summary_cards(summary: dict[str, float | int]) -> None:
    model = load_prediction_bundle()
    final_threshold = get_calibrated_probability_threshold(model)
    if final_threshold == 50.0:
        final_threshold = get_stacking_threshold()
    st.markdown(
        f"""
        <div class="summary-grid">
            <div class="summary-card total">
                <div>
                    <div class="summary-label">전체 샘플</div>
                    <div class="summary-value">{summary["total"]}명</div>
                </div>
                <div class="summary-note">분석 완료된 CSV 행 수</div>
            </div>
            <div class="summary-card high">
                <div>
                    <div class="summary-label">고위험</div>
                    <div class="summary-value">{summary["high_risk"]}명</div>
                </div>
                <div class="summary-note">최종 양성 기준 통과 후 70% 이상</div>
            </div>
            <div class="summary-card watch">
                <div>
                    <div class="summary-label">추적관찰</div>
                    <div class="summary-value">{summary["follow_up"]}명</div>
                </div>
                <div class="summary-note">최종 기준 {final_threshold:.0f}% 이상</div>
            </div>
            <div class="summary-card normal">
                <div>
                    <div class="summary-label">정상 범위</div>
                    <div class="summary-value">{summary["normal"]}명</div>
                </div>
                <div class="summary-note">최종 기준 {final_threshold:.0f}% 미만</div>
            </div>
            <div class="summary-card average">
                <div>
                    <div class="summary-label">평균 최종 기준 확률</div>
                    <div class="summary-value">{summary["average_cancer_probability"]:.1f}%</div>
                </div>
                <div class="summary-note">Stacking 앙상블 우선</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.markdown('<h1 class="app-title">폐선암 AI 분석 대시보드</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="app-subtitle">유전자 발현 CSV를 업로드해 환자별 폐선암 위험도와 stacking 앙상블 기준 최종 판정을 계산합니다.</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="notice">이 앱은 연구 및 교육용 분석 도구입니다. 실제 진단, 치료 결정, 의료 상담을 대체하지 않습니다.</div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.2], gap="large")

with left:
    st.subheader("파일 입력")
    uploaded_file = st.file_uploader(
        "환자 유전자 발현 파일",
        type=["csv", "txt", "tsv"],
        help="CSV, TSV, TXT를 지원합니다. gene이 행이고 sample이 열인 표는 자동으로 변환합니다.",
    )

    use_sample = st.toggle(
        "샘플 CSV로 분석",
        value=uploaded_file is None and SAMPLE_PATH.exists(),
        disabled=not SAMPLE_PATH.exists(),
    )

    preprocessing_choice = st.selectbox(
        "입력값 전처리",
        options=[
            "자동 감지",
            "변환 없음",
            "log2(count + 1) 강제",
        ],
        index=0,
        disabled=uploaded_file is None,
        help=(
            "1명 또는 새 RNA expression 파일은 자동 감지를 권장합니다. "
            "raw count/TPM/FPKM처럼 값이 큰 선형 스케일이면 log2 변환하고, "
            "이미 log scale처럼 보이면 유지합니다."
        ),
    )

    st.caption("권장 형식: Patient_ID + 유전자 발현량 컬럼 또는 gene_id + sample 컬럼")

    analyze = st.button("분석 시작", type="primary", width="stretch")

with right:
    st.subheader("분석 흐름")
    loaded_model = load_prediction_bundle()
    model_names = " + ".join(get_model_map(loaded_model))
    model_mode = f"{model_names}, 최종 판정은 stacking 앙상블" if is_multi_model_bundle(loaded_model) else model_names
    st.markdown(
        f"""
        1. CSV/TXT/TSV 파일을 읽고 표 구조를 확인합니다.
        2. gene이 행이고 sample이 열인 외부 데이터는 자동으로 환자별 행 구조로 변환합니다.
        3. 학습된 {model_mode} 모델이 필요한 유전자 컬럼을 확인합니다.
        4. 모델별 확률, 평균 확률, 모델 간 차이폭, 진단 일치 여부를 계산합니다.
        5. 다중 모델에서는 각 모델 확률을 입력으로 받는 stacking 앙상블로 최종 판정합니다.
        """
    )


source = uploaded_file
if use_sample and SAMPLE_PATH.exists():
    source = SAMPLE_PATH

if analyze:
    if source is None:
        st.warning("분석할 CSV 파일을 업로드하거나 샘플 CSV를 선택해 주세요.")
        st.stop()

    try:
        with st.spinner("AI 분석 중입니다..."):
            result_df = run_batch_diagnosis(
                source,
                output_path=DEFAULT_RESULT_PATH,
                preprocessing_mode={
                    "자동 감지": "auto",
                    "변환 없음": "none",
                    "log2(count + 1) 강제": "log2",
                }[preprocessing_choice],
            )
        st.session_state["result_df"] = result_df
    except Exception as exc:
        st.error(f"분석 중 문제가 발생했습니다: {exc}")
        st.stop()


result_df = st.session_state.get("result_df")
if result_df is not None:
    summary = summarize_results(result_df)
    st.divider()
    st.subheader("종합 결과")

    render_summary_cards(summary)

    st.markdown("#### 환자별 판정")
    st.dataframe(
        result_df.style.apply(style_risk_rows, axis=1),
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "결과 CSV 다운로드",
        data=result_to_csv_bytes(result_df),
        file_name="final_diagnostic_results.csv",
        mime="text/csv",
        width="stretch",
    )
else:
    st.divider()
    if DEFAULT_RESULT_PATH.exists():
        st.subheader("최근 저장된 결과")
        previous_result = pd.read_csv(DEFAULT_RESULT_PATH)
        st.dataframe(previous_result, width="stretch", hide_index=True)
    else:
        st.info("아직 분석 결과가 없습니다.")
