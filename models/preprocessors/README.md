# preprocessors — 전처리기

## 폴더의 역할
학습 데이터로 fit한 전처리기를 저장한다.

## 들어갈 파일 (예정)

| 파일 또는 폴더 | 작성할 내용 |
|---|---|
| `preprocessor.joblib` | 공통 전처리기. 모델별 차이가 있으면 <model_id>_preprocessor.joblib |
| `feature_columns.json` | 변환 후 피처명과 순서 (공통인 경우) |

## 수행할 작업

- [ ] 학습 데이터에서 결측 대치기, 인코더, 스케일러 적합
- [ ] 전처리기를 저장하고 신규 데이터 변환 결과 확인
