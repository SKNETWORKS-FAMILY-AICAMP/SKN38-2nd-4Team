# metrics — 모델 평가표

## 폴더의 역할
동일한 평가 분할에 대해 모델 성능과 효율을 비교한다.

## 들어갈 파일 (예정)

| 파일 또는 폴더 | 작성할 내용 |
|---|---|
| `baseline_metrics.csv` | 통합 모델별 Precision, Recall, F1, ROC-AUC, PR-AUC |
| `group_metrics.csv` | 고객군별 및 전체 합산 성능 |
| `complexity_metrics.csv` | ML 트리 수/깊이/노드 수, MLP 파라미터 수 |
| `inference_metrics.csv` | 동일 환경 추론 시간, 모델 저장 크기, 전체 저장량 |
| `marketing_simulation.csv` | 선별 대상 수, Precision@K, Recall@K, 가정한 비용에 따른 비교 |

## 수행할 작업

- [ ] Precision, Recall, F1, ROC-AUC, PR-AUC 계산
- [ ] 동일 분할에서 고객군별·전체 성능 비교
- [ ] 트리 노드/파라미터 수, 고객당 추론 시간 및 전체 모델 용량 비교
- [ ] Precision@K, Recall@K 및 가정 기반 마케팅 비용 비교
