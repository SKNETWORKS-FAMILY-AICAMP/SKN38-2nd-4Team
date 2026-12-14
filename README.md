# 이커머스 고객 이탈 예측 및 고객군별 모델 최적화

> E-Commerce Customer Churn Prediction & Segment-specific Model Optimization

## 1. 프로젝트 소개

### 프로젝트 배경

이커머스 기업의 고객 유지 비용을 절감하기 위해서는 이탈 가능성이 높은 고객을 사전에 식별하고, 주요 이탈 관련 요인에 따른 대응 전략을 수립할 필요가 있다. 고객의 구매 특성에 따라 이탈 관련 요인이 달라지는지를 분석하고, 이를 모델 학습에 반영하여 예측 성능 및 연산 효율을 개선할 수 있는지 검증한다.

### 프로젝트 목표

**1. 고객 이탈 요인 분석 및 예측**
- 고객 특성 및 주요 이탈 관련 요인 분석
- 머신러닝 및 딥러닝 기반 이탈 예측 모델 구축
- 고위험 고객 식별 및 마케팅 효율화 가능성 검토

**2. 고객군별 모델 최적화**
- 고객군에 따른 주요 예측 변수의 차이 분석
- 통합 모델과 고객군별 특화 모델의 성능 비교
- 동일 복잡도에서의 예측 성능 향상 또는 유사한 성능에서의 모델 비용 절감 가능성 검증

## 2. 팀원 소개

| | 팀장 | 팀원 | 팀원 | 팀원 | 팀원 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 프로필 | <img src="docs/images/member_01.png" width="110" alt="둘리"> | <img src="docs/images/member_02.png" width="110" alt="고길동"> |  <img src="docs/images/member_03.png" width="110" alt="또치"> | <img src="docs/images/member_04.png" width="110" alt="마이콜"> | <img src="docs/images/member_05.png" width="110" alt="도우너"> |
| 이름 | 박채영 | 김지웅 | 송건경 | 이용의 | 최 웅 |
| 담당 업무 | PM<br>백엔드<br>발표 | 자료<br>백엔드<br>기획 | 전처리<br>프론트엔드 | 전처리<br>백엔드 | 문제정의<br>프론트엔드 |

## 3. 기술 스택

| 분류 | 기술 (후보) |
|---|---|
| Language | ![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Deep Learning | PyTorch |
| Explainable AI | SHAP, Permutation Importance |
| Visualization | Matplotlib, Seaborn, Plotly |
| Application | Streamlit |
| Database (선택) | SQLite |
| Collaboration | Git, GitHub, Jupyter Notebook |

## 4. 프로젝트 일정 (WBS)

| 작업 | Day 1 | Day 2 | Day 3 | Day 4 | Day 5 | Day 6 | Day 7 | 담당자 |
|---|---|---|---|---|---|---|---|---|
| 기획 및 설계 | | | | | | | | |
| EDA 및 전처리 | | | | | | | | |
| 전체 이탈 요인 분석 | | | | | | | | |
| 통합 ML/DL 학습 | | | | | | | | |
| 고객군별 분석 | | | | | | | | |
| 특화 모델 학습 | | | | | | | | |
| 성능·비용 비교 | | | | | | | | |
| Streamlit 구현 | | | | | | | | |
| 결과서 및 발표 | | | | | | | | |

## 5. 데이터셋

| 항목 | 내용 |
|---|---|
| 데이터 출처 | [E-Commerce Customer Churn Dataset](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) |
| 원본 크기 | 5,630행 × 20열 |
| 데이터 단위 | 고객별 단일 관측치 |
| 목표변수 | Churn (0: 유지, 1: 이탈) |
| 원본 이탈률 | 16.84% |
| 관측 기간 및 실측 여부 | 확인되지 않음 |

### 주요 변수

| 변수 | 의미 | 유형 |
|---|---|---|
| CustomerID | 고객 식별자 | ID |
| Churn | 이탈 여부 | Target |
| Tenure | 이용 기간 | 수치형 |
| PreferredLoginDevice | 선호 접속 기기 | 범주형 |
| CityTier | 도시 등급 | 범주형 |
| WarehouseToHome | 물류창고와 거주지 간 거리 | 수치형 |
| PreferredPaymentMode | 선호 결제 방식 | 범주형 |
| Gender | 성별 | 범주형 |
| HourSpendOnApp | 앱 이용 시간 | 수치형 |
| NumberOfDeviceRegistered | 등록 기기 수 | 수치형 |
| PreferedOrderCat | 선호 구매 상품군 | 범주형 |
| SatisfactionScore | 만족도 | 순서형 |
| MaritalStatus | 결혼 여부 | 범주형 |
| NumberOfAddress | 등록 주소 수 | 수치형 |
| Complain | 불만 접수 여부 | 이진형 |
| OrderAmountHikeFromlastYear | 전년 대비 주문 금액 증가율 | 수치형 |
| CouponUsed | 쿠폰 사용 횟수 | 수치형 |
| OrderCount | 주문 횟수 | 수치형 |
| DaySinceLastOrder | 마지막 주문 이후 경과일 | 수치형 |
| CashbackAmount | 캐시백 금액 | 수치형 |

## 6. 요구사항 및 시스템 설계

### 요구사항 정의

| ID | 기능 | 설명 | 구현 여부 |
|---|---|---|---|
| F-01 | 전체 현황 | 고객 수, 이탈률, 분포 조회 | |
| F-02 | 이탈 요인 분석 | 중요 변수 및 예측 기여도 조회 | |
| F-03 | 고객군별 분석 | 그룹별 이탈률 및 중요도 비교 | |
| F-04 | 모델 비교 | 통합/특화 모델의 성능 및 비용 비교 | |
| F-05 | 고객 이탈 예측 | 고객 정보 입력 및 이탈 확률 조회 | |
| F-06 | 마케팅 | 고위험 고객 선별 및 대응 전략 | |

### 시스템 구성도

<img src="docs/images/system_architecture.png" width="760" alt="시스템 구성도 삽입란">

### ERD (DB 구현 시)

<img src="docs/images/erd.png" width="760" alt="ERD 삽입란">

## 7. 프로젝트 구조

| 폴더 | 내용 |
|---|---|
| [data](data/README.md) | 원본·정제·가공 데이터 및 분할 정보 |
| [notebooks](notebooks/README.md) | 분석 및 모델링 실험 |
| [src](src/README.md) | 전처리·학습·평가·예측 코드 |
| [models](models/README.md) | 전처리기 및 학습 모델 |
| [results](results/README.md) | 평가·중요도·그래프·예측 결과 |
| [database](database/README.md) | 서비스 데이터베이스 (선택) |
| [streamlit](streamlit/README.md) | 웹 화면 |
| [tests](tests/README.md) | 기능 검증 |
| [docs](docs/README.md) | 설계 및 결과 문서 |

## 8. 데이터 탐색 및 전처리

### EDA

<img src="docs/images/eda.png" width="760" alt="EDA 그래프 삽입란">

- 이탈 고객과 유지 고객의 특징:
- 결측치 및 이상치 분포:
- 주요 변수 간 관계:

### 전처리 결과

| 처리 항목 | 처리 전 | 처리 후 | 선정 방법 및 근거 |
|---|---|---|---|
| 정확 중복 | | | |
| 범주 명칭 통일 | | | |
| 결측치 | | | |
| 이상치 | | | |
| 범주형 인코딩 | | | |
| 수치형 스케일링 | | | |
| 파생변수 | | | |
| 클래스 불균형 | | | |

<img src="docs/images/preprocessing.png" width="760" alt="전처리 전후 비교 삽입란">

### 데이터 분할

| 구분 | 고객 수 | 이탈 고객 수 | 이탈률 |
|---|---:|---:|---:|
| Train | | | |
| Validation | | | |
| Test | | | |

- 분할 방법:
- 유사 행 간 정보 누출 점검 결과:

## 9. 목표 1 — 전체 고객 이탈 요인 분석 및 예측

### 주요 이탈 관련 변수

> 가중 XGBoost 통합 모델의 순열 중요도. 테스트 고객의 변수 값을 무작위로 섞었을 때 AP가 감소한 양의 5회 평균. 원-핫 열과 결측 표시 열은 원래 변수 단위로 묶어 계산함.

| 순위 | 변수 | 중요도 | 해석 |
|---|---|---:|---|
| 1 | Tenure | 0.511 | 가입 기간이 0~1이면서 불만을 제기한 고객의 이탈률은 72.75%, 2 이상이면서 불만이 없는 고객은 3.69%. 가입 초기 고객의 이탈 위험이 가장 큼 |
| 2 | Complain | 0.151 | 불만을 제기한 고객의 이탈률은 31.31%, 제기하지 않은 고객은 10.78% (+20.54%p) |
| 3 | NumberOfAddress | 0.081 | |
| 4 | CashbackAmount | 0.050 | 평균 캐시백이 중앙값 이하인 고객의 이탈률은 21.52%, 중앙값 초과는 11.64% |

### 통합 모델 성능

> 결측 표시 유지, 클래스 가중치 미적용, 모델별 기준 설정. 임계값은 검증 F1이 최대가 되는 값으로 정하고 테스트 1,015명(이탈 168명)에 적용함. PR-AUC는 AP 값.

| 모델 | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 75.15 | 75.60 | 75.37 | 85.12 | 67.67 |
| Random Forest | 86.75 | 85.71 | 86.23 | 97.77 | 92.42 |
| Extra Trees | 82.82 | 80.36 | 81.57 | 97.55 | 90.89 |
| KNN | 83.75 | 79.76 | 81.71 | 93.91 | 85.17 |
| SVM | 88.27 | 85.12 | 86.67 | 97.06 | 89.35 |
| XGBoost | 82.35 | 91.67 | 86.76 | 97.78 | 92.64 |
| LightGBM | 86.36 | 90.48 | **88.37** | **98.49** | **94.27** |
| MLP | **89.40** | 80.36 | 84.64 | 97.32 | 91.71 |

- XGBoost는 이탈자 168명 중 154명을 탐지해 Recall이 가장 높음 (오탐 33명)
- LightGBM은 152명을 탐지했고 오탐은 24명으로, F1·ROC-AUC·PR-AUC 모두 1위
- MLP는 151명을 이탈로 판정해 135명을 맞혀 Precision이 가장 높음

### 마케팅 활용 방안

| 고객 특성 및 위험 요인 | 대응 전략 | 기대 효과 |
|---|---|---|
| 가입 기간 0~1 + 불만 제기 (이탈률 72.75%) | 불만 접수 즉시 우선 처리, 신규 고객 전용 보상 제공 | 이탈률이 가장 높은 집단을 먼저 관리 |
| 가입 기간 0~1 + 등록 주소 7개 이상 (이탈률 75.76%) | 가입 초기 고객 중 주소 변경이 잦은 고객을 관리 대상으로 지정 | 불만 여부만으로 놓치는 신규 위험 고객 보완 |
| 불만 제기 고객 (이탈률 31.31%) | 불만 처리 후 만족도 재확인, 재구매 쿠폰 제공 | 불만 제기 고객과 비제기 고객의 이탈률 차이(20.54%p) 축소 |
| 평균 캐시백 중앙값 이하 (이탈률 21.52%) | 캐시백 혜택 확대 대상 선정 | 캐시백 중앙값 초과 고객의 이탈률(11.64%) 수준으로 유도 |
| 모델 예측 고위험 고객 (가중 XGBoost 통합) | 이탈 확률이 임계값 이상인 고객만 집중 관리 | 테스트 1,015명 중 184명(18.1%)만 관리해도 실제 이탈자 168명 중 155명(92.26%)을 포함 |

## 10. 목표 2 — 고객군별 모델 최적화

### 고객군별 특화 모델 학습

| 방법 | 모델 구조 및 설정 | 학습 방법 |
|---|---|---|
| 통합 ML | DT 10/1, RF 200/15, ET 200/15, KNN 3/2, SVM 10/0.1, XGB 200/7, LGBM 200/15/31 | 전체 고객으로 학습 |
| 특화 ML | 통합 ML과 같은 설정 | 고객군별 학습 (6개 군 + 통합 모델 대체용 1개) |
| 통합 MLP | 은닉층 128–128, 학습률 0.01, Adam, 배치 64, 최대 100 epoch, 조기 종료 20, 드롭아웃 0.1, 가중치 감쇠 0.0001 | 전체 고객으로 학습 |
| 통합 MLP 추가 학습 (비교용) | 통합 MLP와 같은 구조·학습률, 추가 10 epoch | 학습된 통합 모델을 전체 고객으로 추가 학습 |
| Fine-tuning MLP | 통합 MLP와 같은 구조·학습률, 추가 10 epoch | 학습된 통합 모델을 고객군별로 추가 학습 |

> 설정값 순서: DT 깊이/잎 최소 표본 수, RF·ET·XGB 트리 수/깊이, LGBM 트리 수/깊이/잎 수, KNN 이웃 수/거리 지수, SVM C/감마
> 통합 MLP 추가 학습은 Fine-tuning의 효과가 단순히 학습을 더 한 효과인지 구분하기 위한 비교 조건임.

### 고객군별 이탈 관련 변수 비교

> 가중 XGBoost 통합 모델의 순열 중요도(AP 감소량). 전체 중요도 상위 4개 변수(Tenure, Complain, NumberOfAddress, CashbackAmount) 안에서만 순위를 매김.

| 고객군 | 중요도 1위 | 중요도 2위 | 중요도 3위 | 분석 결과 |
|---|---|---|---|---|
| Mobile Phone | Tenure (0.435) | Complain (0.157) | NumberOfAddress (0.087) | 전체 순위와 같음 |
| Mobile | Tenure (0.245) | Complain (0.165) | NumberOfAddress (0.045) | Tenure 중요도가 6개 군 중 가장 낮음 |
| Fashion | Tenure (0.437) | Complain (0.103) | NumberOfAddress (0.031) | CashbackAmount가 −0.002로 영향 없음 |
| Laptop & Accessory | Tenure (0.562) | NumberOfAddress (0.174) | Complain (0.126) | Tenure 중요도가 가장 높고, NumberOfAddress가 2위 |
| Grocery | Tenure (0.497) | Complain (0.474) | NumberOfAddress (0.078) | Complain 비중이 큼. 다만 테스트 이탈자가 3명이라 해석에 주의 |
| Others | Tenure (0.307) | Complain (0.087) | CashbackAmount (0.000) | NumberOfAddress가 −0.067. 값을 섞은 뒤 AP가 오히려 오름 |

### 고객군별 특화 모델 학습

| 방법 | 모델 구조 및 설정 | 학습 방법 |
|---|---|---|
| 통합 ML | DT 10/1, RF 200/15, ET 200/15, KNN 3/2, SVM 10/0.1, XGB 200/7, LGBM 200/15/31 | 전체 고객으로 학습 |
| 특화 ML | 통합 ML과 같은 설정 | 고객군별 학습 |
| 통합 MLP | 은닉층 128–128, 학습률 0.01 | 전체 고객으로 학습 |
| 특화 MLP | | 고객군별 독립 학습 |
| Fine-tuning MLP | 통합 MLP와 같은 구조 | 통합 모델을 고객군별 추가 학습 |

> 설정값 순서: DT 깊이/잎 최소 표본 수, RF·ET·XGB 트리 수/깊이, LGBM 트리 수/깊이/잎 수, KNN 이웃 수/거리 지수, SVM C/감마

### 예측 성능 및 모델 비용

> 클래스 가중치 미적용, 결측 표시 유지, 테스트 1,015명 기준. MLP 특화는 Fine-tuning.
> 파라미터/트리 노드 수: 특화는 고객 1명을 예측할 때 쓰이는 모델의 평균. 추론 시간: CPU 1스레드에서 고객 1명 예측(100회 중앙값). 총 저장 용량: 특화는 모델 7개의 합.

| 모델 | 통합/특화 | F1 | PR-AUC | 파라미터/트리 노드 수 | 추론 시간 | 총 저장 용량 |
|---|---|---:|---:|---:|---:|---:|
| ML 기준 모델 (XGBoost 200/7) | 통합 | 86.76 | 92.64 | 14,546 | 0.572 ms | 622 KB |
| ML 특화 모델 (XGBoost 200/7) | 특화 | 86.35 | 89.77 | 4,872 | 0.542 ms | 2,229 KB |
| ML 경량 모델 (XGBoost 200/4) | 특화 | 85.89 | 90.05 | 3,503 | 0.386 ms | 1,701 KB |
| MLP 기준 모델 (128–128) | 통합 | 84.64 | 91.71 | 22,017 | 0.321 ms | 89 KB |
| MLP 특화 모델 (128–128) | 특화 | 85.98 | 92.89 | 22,017 | 0.202 ms | 625 KB |
| MLP 경량 모델 (48–32) | 특화 | 86.88 | 91.29 | 3,617 | 0.186 ms | 122 KB |

<img src="docs/images/performance_vs_cost.png" width="760" alt="성능 및 비용 비교 그래프 삽입란">

### 고객군별 실제 이탈자 탐지 결과

> 클래스 가중치 적용, 결측 표시 유지, 기준 설정. 통합 → 특화 순서. 탐지·오탐 단위는 명.

| 선호 상품군 | 테스트 이탈자 | XGBoost 탐지 | XGBoost 오탐 | MLP 탐지 | MLP 오탐 |
|---|---:|---|---|---|---|
| Mobile Phone | 51 | 49 → 44 | 10 → 3 | 44 → 41 | 4 → 4 |
| Mobile | 44 | 42 → 40 | 8 → 5 | 39 → 40 | 6 → 5 |
| Laptop & Accessory | 40 | 33 → 32 | 10 → 1 | 32 → 36 | 4 → 7 |
| Fashion | 26 | 25 → 23 | 0 → 0 | 24 → 24 | 0 → 4 |
| Grocery | 3 | 3 → 1 | 0 → 0 | 3 → 3 | 0 → 0 |
| Others | 4 | 3 → 3 | 1 → 1 | 4 → 4 | 1 → 1 |
| 전체 | 168 | 155 → 143 | 29 → 10 | 146 → 148 | 15 → 21 |

- 동일 복잡도에서의 성능 향상: 기준 설정에서는 특화 후 F1이 소폭 하락함 (RF 86.23 → 84.40, XGB 86.76 → 86.35, LGBM 88.37 → 86.36). 트리 수가 적고 깊이가 얕은 설정에서는 상승함 (RF 12/5 64.86 → 74.59, RF 50/7 72.38 → 77.51, XGB 50/3 73.58 → 75.50). MLP 128–128은 84.64 → 85.98로 상승함 (추가 학습 포함)
- 유사 성능에서의 모델 비용 절감: XGBoost 200/4 특화는 F1 85.89로 기준 통합(86.76)보다 0.87%p 낮고, 노드 수는 14,546에서 4,910으로 줄어듦. MLP 48–32 특화는 F1 86.88로 기준 통합(84.64)보다 높고, 파라미터는 22,017에서 3,617로 약 84% 줄어듦
- 적용 가능한 고객군 및 제한사항: Grocery(테스트 이탈자 3명)와 Others(4명)는 1명의 판정으로 Recall이 각각 33.33%p, 25.00%p 바뀜. 가중 XGBoost 특화는 Grocery Recall이 100% → 33.33%로 떨어짐. Laptop & Accessory는 XGBoost에서 오탐이 9명 줄고, MLP에서는 탐지가 4명 늘어 모델마다 변화 방향이 다름. KNN은 특화 후 이웃 후보가 줄어 F1이 떨어졌을 가능성이 있음

## 11. 최종 모델

> 클래스 가중치 적용, 각 모델의 기준 설정, 테스트 1,015명(이탈 168명) 결과. 성능 단위는 %, 오탐·미탐 단위는 명.

| 항목 | 가중 XGBoost 통합 | 가중 XGBoost 특화 | 가중 LightGBM 통합 |
|---|---|---|---|
| 선정 기준 | 이탈자 누락 최소화 | F1 최고 | 위험 순위(AP) 최고 |
| 입력 피처 | 41개 | 41개 | 34개 (결측 표시 7개 제거) |
| 분류 임계값 | 검증 F1 최대값 | 검증 F1 최대값 | 검증 F1 최대값 |
| 모델 구조 및 하이퍼파라미터 | 트리 200 / 깊이 7 | 트리 200 / 깊이 7, 상품군 6개별 | 트리 200 / 깊이 15 / 잎 31 |
| 테스트 Recall | **92.26** | 85.12 | 88.69 |
| 테스트 Precision | 84.24 | **93.46** | 86.13 |
| 테스트 F1-score | 88.07 | **89.10** | 87.39 |
| 테스트 PR-AUC | 94.11 | 90.91 | **94.29** |
| 오탐 / 미탐 | 29 / 13 | 10 / 25 | 24 / 19 |
| 모델 용량 및 추론 시간 | | | |
| 통합/특화 모델 선택 방식 | 통합 | 상품군별 특화 | 통합 |

- 선정 이유: Recall 우선이면 가중 XGBoost 통합(미탐 13명), F1 우선이면 가중 XGBoost 특화, 위험 순위 우선이면 가중 LightGBM 통합이 테스트 최고 성능임
- 특화 후 변화: 가중 XGBoost는 특화 후 오탐이 29명에서 10명으로, 미탐이 13명에서 25명으로 바뀜. Precision은 +9.22%p, Recall은 −7.14%p, F1은 +1.03%p
- 대안: 가중 MLP 통합(Recall 86.90, Precision 90.68, F1 88.75, PR-AUC 93.57, 오탐 15명, 미탐 22명)은 가중 XGBoost 특화보다 이탈자를 3명 더 찾고, F1 차이는 0.34%p임
- 운영 기준: 검증 데이터에서 허용할 미탐·오탐 범위를 먼저 정하고, 그 범위 안에서 F1을 비교해 선정함
## 12. Streamlit 구현 결과

| 전체 현황 | 고객군별 분석 |
|---|---|
| <img src="docs/images/home.png" width="430"> | <img src="docs/images/segment_analysis.png" width="430"> |
| 모델 성능 비교 | 고객 이탈 예측 |
| <img src="docs/images/model_dashboard.png" width="430"> | <img src="docs/images/prediction.png" width="430"> |

## 13. 실행 방법

### 환경

| 항목 | 버전 |
|---|---|
| Python | |
| 운영체제 | |

### 패키지 설치 (구현 완료 후)

```bash
pip install -r requirements.txt
```

### 앱 실행 (구현 완료 후)

```bash
streamlit run streamlit/Home.py
```

## 14. 프로젝트 산출물

| 문서 | 파일 (예정) |
|---|---|
| 기획서 | docs/project_plan.md |
| 요구사항 정의서 | docs/requirements_definition.md |
| 화면설계서 | docs/screen_design.md |
| 인공지능 데이터 전처리 결과서 | docs/data_preprocessing_report.md |
| 인공지능 모델 학습 결과서 | docs/model_training_report.md |
| 발표 자료 | docs/presentation.pptx |
| 모델 메타데이터 | models/final/model_metadata.json |

## 15. 한계 및 향후 개선 방향

| 한계 | 개선 방향 |
|---|---|
| 데이터 출처 및 대표성 | |
| 유사 데이터 간 정보 누출 가능성 | |
| 고객군별 표본 부족 | |
| 중요도 해석 및 인과 관계 검증 | |
| 실제 마케팅 효과 및 운영 비용 검증 | |

