# Laptop & Accessory — DL 특화 모델

## 폴더의 역할
Laptop & Accessory 고객군으로 학습한 모델 및 필요한 전처리기를 저장한다.

## 들어갈 파일 (예정)

| 파일 또는 폴더 | 작성할 내용 |
|---|---|
| `mlp.pt` | 독립 학습 MLP |
| `mlp_finetuned.pt` | 통합 모델을 추가 학습한 MLP |
| `mlp_small.pt` | 비교용 MLP |
| `mlp_config.json` | 모델 구조 설정 |
| `preprocessor.joblib` | 그룹 전용 전처리기가 필요한 경우 |

## 수행할 작업

- [ ] 해당 고객군 표본 수 및 이탈률 확인
- [ ] 독립 학습과 파인튜닝 비교
- [ ] MLP 크기별 검증 성능 비교 및 선정 모델·설정 저장
