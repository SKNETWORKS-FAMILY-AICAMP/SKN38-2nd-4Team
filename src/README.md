# src — 공통 실행 코드

## 폴더의 역할
노트북에서 검증한 로직을 함수로 분리한다. 다른 팀원이 동일한 코드를 불러 쓰고, Streamlit에서도 사용할 수 있게 한다.

## 들어갈 파일 (예정)

| 파일 또는 폴더 | 작성할 내용 |
|---|---|
| `preprocessing.py` | 원본 정제 및 학습용 전처리기 생성/변환 |
| `feature_engineering.py` | 파생변수 생성, 입력 피처 정의 |
| `segmentation.py` | 고객군 선택 규칙과 신규 고객 분류 |
| `train_ml.py` | 통합·고객군별 ML 모델 학습 함수 |
| `train_dl.py` | MLP 정의, 학습, 파인튜닝 함수 |
| `train_group.py` | 고객군 순회 학습 및 통합 모델 대체 규칙 |
| `explain.py` | 전체·고객군별 변수 중요도와 예측 기여도 계산 |
| `evaluate.py` | 공통 평가 지표, 임계값, 고객군별 평가 |
| `benchmark.py` | 파라미터, 트리 노드·깊이, 모델 크기, 동일 조건 추론 시간 측정 |
| `predict.py` | 전처리기와 모델 로드, 고객군별 모델 선택, 이탈 확률 반환 |

## 수행할 작업

- [ ] preprocessing.py: 정확 중복 제거, 범주 통일, 결측 대치, 이상치 처리, 원핫 인코딩, 수치형 스케일링 함수
- [ ] feature_engineering.py: 구매 관련 파생변수 생성 함수
- [ ] segmentation.py: 신규 고객의 상품군 및 행동 기준 분류 함수
- [ ] train_ml.py: LR/RF/XGBoost/LightGBM 학습 및 튜닝 함수
- [ ] train_dl.py: MLP 구조, 학습·검증, 가중치 저장 및 파인튜닝 함수
- [ ] train_group.py: 고객군 단위 데이터 분리 및 특화 모델 학습 함수
- [ ] explain.py: 전체·고객군별 SHAP/PFI 추출 및 중요도 정리
- [ ] evaluate.py: 분류 지표, 혼동행렬, 임계값 및 그룹별 평가
- [ ] benchmark.py: 파라미터 수, 트리 수·깊이·노드, 모델 용량, 동일 조건 추론 시간 측정
- [ ] predict.py: 저장한 전처리기 적용, 고객군 판별, 모델 선택, 이탈 확률 산출
