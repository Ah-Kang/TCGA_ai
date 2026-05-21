# 폐선암 AI 분석 대시보드

Streamlit으로 만든 연구/교육용 폐선암 유전자 발현 분석 데모입니다.

## 실행

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

## Streamlit Community Cloud 배포 파일

아래 파일을 GitHub 저장소에 올린 뒤 Streamlit Community Cloud에서 `app.py`를 entrypoint로 지정합니다.

```text
app.py
model_utils.py
requirements.txt
lung_cancer_diagnostic_model.joblib
batch_input_samples.csv
random_probability_test_input.csv
random_probability_expected_results.csv
```

## 주의

이 앱은 연구 및 교육용 도구입니다. 실제 진단, 치료 결정, 의료 상담을 대체하지 않습니다.
