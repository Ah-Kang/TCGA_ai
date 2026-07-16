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

`lung_cancer_multimodel.joblib`이 있으면 대시보드는 RandomForest, XGBoost, SVM, DNN의 폐선암 확률을 함께 계산하고, 평균 확률과 모델 간 차이폭 및 진단 일치 여부를 표시합니다. 새로 학습한 모델 파일에는 4개 모델 확률을 입력으로 받는 stacking meta-model이 포함되며, 최종 판정은 이 stacking 앙상블 확률을 우선 사용합니다. 추적관찰 기준은 `calibration_config.json`의 외부검증 통합 threshold를 사용하고, 현재 기준은 70% 이상 고위험, 22~69.9% 추적관찰, 22% 미만 정상 범위입니다. 파일이 없으면 기존 `lung_cancer_diagnostic_model.joblib` 단일 모델로 동작합니다.

## 외부 데이터 보강 학습

외부 데이터셋을 학습에 추가해 batch effect에 적응시키는 실험은 아래 명령으로 실행합니다. 이때 학습에 넣은 GEO 데이터셋은 더 이상 독립 외부검증 근거로 쓰지 않고, `--holdout`으로 남긴 데이터셋만 검증 근거로 사용합니다.

```bash
python3 train_external_augmented.py
```

외부 데이터셋 목록은 `external_datasets_manifest.json`에서 관리합니다. 새 코호트를 추가할 때는 입력 CSV, 라벨 CSV, 양성 라벨 판별 패턴을 manifest에 등록한 뒤 `--train-external` 또는 `--holdout` 이름으로 지정하면 됩니다.

```json
{
  "datasets": {
    "NEW_COHORT": {
      "input": "new_external_input.csv",
      "labels": "new_external_labels.csv",
      "positive_pattern": "폐선암|종양"
    }
  }
}
```

`geo_*_external_input.csv` 파일은 앱/블라인드 예측용으로 모델 marker만 담은 축약 입력입니다. 알고리즘이 새 marker를 다시 고르게 하려면 각 `make_geo_*_validation.py` 스크립트가 함께 생성하는 `geo_*_full_matrix.csv` 항목을 manifest에서 `*_FULL` 이름으로 사용합니다.

현재 marker 선택기는 housekeeping gene을 제외하고, 평균 발현량/저발현 비율/effect size/코호트별 방향성 일치도를 함께 사용합니다. 기본 marker 수는 down-regulated 25개와 up-regulated 25개, 총 50개입니다.

```bash
python3 train_external_augmented.py \
  --train-external GSE229705_FULL GSE81089_FULL GSE40419_FULL GSE37764_FULL GSE86958_FULL \
  --marker-universe GSE159857_LUAD_FULL \
  --holdout GSE159857_LUAD_FULL \
  --output lung_cancer_multimodel_full_matrix_stable50_strict_dev.joblib \
  --report full_matrix_stable50_strict_holdout_gse159857_report.csv \
  --threshold-report full_matrix_stable50_strict_holdout_gse159857_threshold_report.csv
```

`--marker-universe`는 지정한 데이터셋에 실제로 존재하는 유전자만 marker 후보로 남깁니다. 기본 평가에서는 holdout에 marker가 없으면 0으로 채우지 않고 실패하며, 0 대체는 `--allow-missing-fill-zero`를 명시한 실험에서만 허용합니다.

기본 설정은 `GSE229705`를 학습 보강에 사용하고 `GSE81089`를 홀드아웃으로 평가합니다. 현재 실험 결과는 `GSE81089` 홀드아웃 기준 정확도 86.84%, ROC-AUC 1.0이며, threshold 리포트에서는 최적 threshold 기준 100%까지 가능하게 나왔습니다. 다만 threshold를 홀드아웃에 맞춰 고르면 검증 누수가 생기므로, 90% 이상을 주장하려면 추가 외부 데이터셋을 하나 더 확보해 최종 검증으로 남겨야 합니다.

추가 후보로 `GSE40419` 폐선암/인접정상 RPKM 데이터셋을 붙였습니다. 기존 모델로 바로 평가하면 marker 13개 결측 때문에 정확도 55.49%로 낮지만, 보강 학습에 포함하면 홀드아웃 성능이 개선됩니다.

```bash
python3 make_geo_gse40419_validation.py --skip-download
python3 train_external_augmented.py --train-external GSE229705 GSE40419 --holdout GSE81089
python3 train_external_augmented.py --train-external GSE81089 GSE40419 --holdout GSE229705
```

현재 추가 실험 결과:

```text
GSE229705 + GSE40419 학습 -> GSE81089 홀드아웃: 정확도 89.47%, ROC-AUC 1.0
GSE81089 + GSE40419 학습 -> GSE229705 홀드아웃: 정확도 88.33%, ROC-AUC 0.9222
GSE229705 + GSE81089 학습 -> GSE40419 홀드아웃: 기본 threshold 정확도 53.05%, 최적 threshold 정확도 93.90%
```

제4 외부검증 후보로 `GSE37764` paired 폐선암/인접정상 RNA-seq gene-level FPKM 데이터셋을 추가했습니다. 샘플 수는 12개로 작지만, 앞의 세 외부 데이터셋을 보강 학습에 사용하고 `GSE37764`를 최종 홀드아웃으로 남기면 정확도 100%, ROC-AUC 1.0이 나옵니다.

```bash
python3 make_geo_gse37764_validation.py --skip-download
python3 train_external_augmented.py --train-external GSE229705 GSE81089 GSE40419 --holdout GSE37764 \
  --output lung_cancer_multimodel_external_augmented_gse229705_gse81089_gse40419.joblib \
  --report external_augmented_gse229705_gse81089_gse40419_holdout_gse37764_report.csv \
  --threshold-report external_augmented_gse229705_gse81089_gse40419_holdout_gse37764_threshold_report.csv
```

이미 사용한 외부 데이터셋을 제외한 추가 공개 코호트로 `GSE159857` LUAD subset을 검증했습니다. 이 데이터셋은 Houston Methodist NSCLC paired RNA-seq expression 자료이며, 폐선암 subset만 사용하면 정상 15개, 폐선암 14개, 총 29개 샘플입니다. 잠금 모델로 평가한 결과 정확도 86.21%, ROC-AUC 0.9190, 민감도 92.86%, 특이도 80.00%가 나왔습니다.

```bash
python3 make_geo_gse159857_validation.py --skip-download --cohort luad
python3 blind_validation.py run \
  --manifest locked_blind_validation_manifest.json \
  --input geo_gse159857_luad_external_input.csv \
  --labels geo_gse159857_luad_external_labels.csv \
  --output-dir blind_validation_runs/gse159857_luad_holdout
```

이 결과는 90%에는 못 미치지만, 앞선 학습/보정/스모크 테스트에 쓰지 않은 공개 외부 코호트에서 얻은 더 보수적인 일반화 성능입니다.

실행 후 생성되는 파일:

```text
lung_cancer_multimodel_external_augmented.joblib
external_augmented_holdout_report.csv
external_augmented_threshold_report.csv
```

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

## 블라인드 임상검증 절차

완전한 블라인드 검증은 [BLIND_CLINICAL_VALIDATION_PROTOCOL.md](BLIND_CLINICAL_VALIDATION_PROTOCOL.md)의 절차를 따릅니다. 핵심은 검증 전에 모델과 threshold를 해시로 잠그고, 새 임상 입력 파일을 학습/보정에 쓰지 않은 상태에서 1회 예측한 뒤 라벨을 개봉해 평가하는 것입니다.

```bash
python3 blind_validation.py lock \
  --model lung_cancer_multimodel_external_augmented_gse229705_gse81089_gse40419.joblib \
  --calibration calibration_config.json \
  --manifest locked_blind_validation_manifest.json

python3 blind_validation.py run \
  --manifest locked_blind_validation_manifest.json \
  --input NEW_BLIND_CLINICAL_INPUT.csv \
  --labels NEW_BLIND_CLINICAL_LABELS.csv
```

이미 학습/보정/데모에 사용한 GEO CSV를 넣으면 스크립트가 경고를 출력합니다. 그런 결과는 완전한 블라인드 임상검증으로 보고하지 않습니다.

## 주의

이 앱은 연구 및 교육용 도구입니다. 실제 진단, 치료 결정, 의료 상담을 대체하지 않습니다.
