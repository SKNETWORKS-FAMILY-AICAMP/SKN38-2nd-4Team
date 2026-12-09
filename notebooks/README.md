# notebooks — 분석·모델링 실험

## 폴더의 역할
Jupyter Notebook에서 실험 과정, 그래프, 해석 및 비교를 기록한다.

## 들어갈 파일 (예정)

| 파일 또는 폴더 | 작성할 내용 |
|---|---|
| `01_EDA.ipynb` | 원본 분포, 결측, 이상치, 클래스 비율 및 중복 |
| `02_Preprocessing.ipynb` | 전처리 방식 비교, 분리 및 적용 근거 |
| `03_Feature_Analysis.ipynb` | 전체 고객 변수 중요도 및 이탈 관련성 분석 |
| `04_Customer_Segmentation.ipynb` | 상품군 및 행동 기준 고객군 후보 탐색 |
| `05_Group_Feature_Analysis.ipynb` | 고객군별 중요도·방향·표본 수 비교 |
| `06_ML_Baseline.ipynb` | 통합 LR, RF, XGBoost, LightGBM 비교 |
| `07_DL_Baseline.ipynb` | 통합 MLP 구조 및 학습 결과 |
| `08_Group_ML.ipynb` | 고객군별 ML 학습, 복잡도별 성능 |
| `09_Group_DL.ipynb` | 고객군별 MLP 독립 학습 또는 파인튜닝 |
| `10_Model_Comparison.ipynb` | 통합/특화 모델 비교, 연산 효율, 최종 선정 |

## 수행할 작업

- [ ] 01_EDA: 행·열 수, 타입, 중복, 결측치, IQR/박스플롯 이상치 후보, 변수 분포 및 이탈률 시각화
- [ ] 02_Preprocessing: 정확 중복 제거, 범주 통일, 이상치 처리 여부 결정, 삭제·중앙값·최빈값·KNN 등 결측 처리 비교, 범주형 원핫 인코딩, 수치형 스케일링, 데이터 분리 및 클래스 불균형 대응 검토
- [ ] 03_Feature_Analysis: 이탈 여부별 분포, 상관관계, SHAP/PFI, 전체 중요 변수와 영향 방향 파악
- [ ] 04_Customer_Segmentation: 상품군, 가입 기간, 주문 빈도, 불만 접수 등 분류 후보의 표본 수 및 이탈률 비교
- [ ] 05_Group_Feature_Analysis: 동일한 변수 중요도 방법으로 고객군별 순위·크기·방향 비교
- [ ] 06_ML_Baseline: LR, RF, XGBoost, LightGBM 학습·검증 및 하이퍼파라미터 비교
- [ ] 07_DL_Baseline: MLP 은닉층 수·너비, 학습률, 에폭 비교
- [ ] 08_Group_ML: 고객군별 모델 학습, 트리 수·깊이 조정 및 통합 모델 대비 비교
- [ ] 09_Group_DL: 고객군별 MLP 독립 학습·파인튜닝, 은닉층 경량화 비교
- [ ] 10_Model_Comparison: 동일 테스트 집합에 대한 F1·PR-AUC·Recall과 추론 시간·복잡도·용량 비교, 최종 모델 선정
