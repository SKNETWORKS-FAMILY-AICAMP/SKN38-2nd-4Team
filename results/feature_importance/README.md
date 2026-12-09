# feature_importance — 이탈 관련 변수 분석

## 폴더의 역할
전체와 고객군별 예측 기여도 결과를 저장한다.

## 들어갈 파일 (예정)

| 파일 또는 폴더 | 작성할 내용 |
|---|---|
| `global_importance.csv` | 전체 고객 변수별 중요도 |
| `group_importance.csv` | 고객군별 변수 중요도 및 순위 |
| `group_effects.csv` | 영향 방향 또는 예측확률 변화(선택) |

## 수행할 작업

- [ ] 전체 고객 SHAP 또는 Permutation Importance 산출
- [ ] 고객군별 동일 방법으로 중요도 및 순위 산출
- [ ] 변수의 예측 영향 방향 비교, 원핫 변수별 중요도를 원래 변수로 집계하는 방법 검토
