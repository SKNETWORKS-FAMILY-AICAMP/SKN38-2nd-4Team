# Laptop & Accessory — ML 특화 모델

## 폴더의 역할
Laptop & Accessory 고객군으로 학습한 모델 및 필요한 전처리기를 저장한다.

## 들어갈 파일 (예정)

| 파일 또는 폴더 | 작성할 내용 |
|---|---|
| `random_forest.pkl` | 특화 RF 후보 |
| `lightgbm.pkl` | 특화 LightGBM 후보 |
| `random_forest_small.pkl` | 비교용 후보 |
| `preprocessor.joblib` | 그룹 전용 전처리기가 필요한 경우 |

## 수행할 작업

- [ ] 해당 고객군 데이터의 표본 수 및 이탈률 확인
- [ ] 고객군 전용 머신러닝 학습 및 트리 복잡도별 비교
- [ ] 선정된 모델 및 필요한 전처리기 저장
