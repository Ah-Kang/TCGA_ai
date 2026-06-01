# 폐선암 AI 분석 대시보드

Streamlit으로 만든 연구/교육용 폐선암 유전자 발현 분석 데모입니다.

## 실행

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

## XGBoost, SVM, DNN 추가 학습

다중 모델 교차 검증과 최종 모델 저장은 아래 명령으로 실행합니다.

```bash
python3 train_multimodel.py
```

실행 후 생성되는 파일:

```text
multimodel_cv_report.csv
lung_cancer_multimodel.joblib
```

`lung_cancer_multimodel.joblib`이 있으면 대시보드는 RandomForest, XGBoost, SVM, DNN의 폐선암 확률을 함께 계산하고, 평균 확률과 모델 간 차이폭 및 진단 일치 여부를 표시합니다. 파일이 없으면 기존 `lung_cancer_diagnostic_model.joblib` 단일 모델로 동작합니다.

## Streamlit Community Cloud 배포 파일

아래 파일을 GitHub 저장소에 올린 뒤 Streamlit Community Cloud에서 `app.py`를 entrypoint로 지정합니다.

```text
app.py
model_utils.py
requirements.txt
lung_cancer_diagnostic_model.joblib
lung_cancer_multimodel.joblib
batch_input_samples.csv
random_probability_test_input.csv
random_probability_expected_results.csv
```

## 주의

이 앱은 연구 및 교육용 도구입니다. 실제 진단, 치료 결정, 의료 상담을 대체하지 않습니다.
