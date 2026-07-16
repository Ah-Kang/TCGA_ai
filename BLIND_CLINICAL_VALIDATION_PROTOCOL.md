# Blind Clinical Validation Protocol

이 문서는 폐선암 유전자 발현 분류 모델을 새 임상/외부 데이터로 블라인드 검증하기 위한 잠금 절차입니다. 이 저장소의 앱은 연구/교육용이며, 이 절차만으로 실제 진단용 의료기기 허가나 임상 사용 가능성을 의미하지 않습니다.

## 원칙

1. 검증 전에 모델 파일과 threshold를 고정한다.
2. 블라인드 입력 파일은 학습, feature 선택, threshold 보정, 오류 분석에 사용하지 않는다.
3. 정답 라벨은 예측 CSV가 생성된 뒤에만 열어 평가한다.
4. 모델, calibration, 입력, 라벨 파일의 SHA-256 해시를 감사 기록으로 남긴다.
5. 한 번 본 블라인드 데이터로 모델이나 threshold를 조정하면, 그 데이터는 더 이상 블라인드 검증 근거가 아니다.

## 권장 데이터 조건

- 같은 환자의 중복 샘플은 하나의 분석 단위로 사전에 정의한다.
- 라벨은 병리 결과 등 독립 기준으로 확정되어야 한다.
- 환자 ID는 비식별화되어야 한다.
- 정상/폐선암 양쪽 class가 모두 있어야 accuracy, sensitivity, specificity, ROC-AUC를 계산할 수 있다.
- 입력 발현값이 이미 `log2(count + 1)`, `log2(FPKM + 1)`, 또는 동일 계열으로 변환됐는지 기록한다.

## 모델 잠금

아래 명령은 현재 최종 보강 모델과 calibration 설정을 잠근다.

```bash
python3 blind_validation.py lock \
  --model lung_cancer_multimodel_external_augmented_gse229705_gse81089_gse40419.joblib \
  --calibration calibration_config.json \
  --manifest locked_blind_validation_manifest.json
```

`locked_blind_validation_manifest.json`이 생성된 뒤에는 모델 파일과 calibration 파일을 바꾸지 않는다.

## 블라인드 예측

정답 라벨을 열기 전에 입력 파일만으로 예측을 먼저 생성한다.

```bash
python3 blind_validation.py run \
  --manifest locked_blind_validation_manifest.json \
  --input NEW_BLIND_CLINICAL_INPUT.csv
```

출력:

```text
blind_validation_runs/run_YYYYMMDD_HHMMSS/blind_predictions.csv
blind_validation_runs/run_YYYYMMDD_HHMMSS/audit_trail.json
```

## 라벨 개봉 후 평가

예측 파일이 생성된 뒤 라벨 파일을 연결해 최종 성능을 계산한다.

```bash
python3 blind_validation.py run \
  --manifest locked_blind_validation_manifest.json \
  --input NEW_BLIND_CLINICAL_INPUT.csv \
  --labels NEW_BLIND_CLINICAL_LABELS.csv
```

라벨 CSV 기본 컬럼:

```text
환자 고유 ID,실제 라벨
Patient_001,폐선암
Patient_002,정상
```

다른 컬럼명을 쓰면 `--id-column`, `--label-column`, `--positive-pattern` 옵션으로 지정한다.

## 보고 문구

권장 표현:

> 사전에 잠근 모델과 threshold로, 학습 및 보정에 사용하지 않은 블라인드 데이터셋에서 1회 평가를 수행했다. 모델/입력/라벨 파일의 해시와 감사 기록을 보존했다.

피해야 할 표현:

> 완전한 임상 검증이 끝났으므로 실제 진단에 사용할 수 있다.

실제 임상적 사용 가능성을 주장하려면 기관 IRB, 사전 통계계획, 독립 데이터 관리, 충분한 표본 수, intended-use 환경 검증, 위험관리와 독립 검토가 필요하다.
