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

| | 팀원 1 | 팀원 2 | 팀원 3 | 팀원 4 | 팀원 5 |
|---|---|---|---|---|---|
| 프로필 | <img src="docs/images/character-dooly.png" width="110" alt="둘리"> | <img src="docs/images/character-gil-dong.png" width="110" alt="고길동"> | <img src="docs/images/character-ddochi.png" width="110" alt="또치"> | <img src="docs/images/character-maicol.png" width="110" alt="마이콜"> | <img src="docs/images/character-douner.png" width="110" alt="도우너"> |
| 이름 | 박채영 | 김지웅 | 송건경 | 이용의 | 최웅 |
| 역할 | 팀장 | 팀원 | 팀원 | 팀원 | 팀원 |
| 담당 업무 | - | - | - | - | - |
| GitHub | - | - | - | - | - |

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
## EDA 전체 그래프
<img src="docs/images/eda_ toal.png" width="760" alt="EDA 그래프 삽입란">




## 1) 이탈 고객과 유지 고객의 특징:
정제 후 고객 5,072명 중 841명이 이탈해 이탈률은 16.58%, 비이탈 고객은 4,231명으로 이탈 고객의 5.03배였음.
그중 가입 기간과 불만 제기가 가장 큰 차이를 보였음. 가입 기간 0~1이면서 불만을 제기한 고객은 400명 중 291명이 이탈해 이탈률 72.75%를 기록했고, 가입 기간 2 이상이면서 불만이 없는 고객은 3.69%에 그쳤음.

불만 제기 고객의 이탈률은 31.31%로, 불만이 없는 고객의 10.78%보다 20.54%p 높았음.
선호 상품군별로는 Mobile Phone 26.48%, Mobile 26.07%로 가장 높았고 Grocery는 4.37%로 가장 낮아 약 6배 차이를 보였음. 두 휴대폰 상품군의 이탈 고객 488명이 전체 이탈 고객의 58.03%를 차지했음.

마지막 주문 후 경과일이 0~1일인 고객의 이탈률은 30.61%로, 2일 이상인 고객의 12,89%보다 오히려 높았음.
평균 캐시백이 중앙값 이하인 고객의 이탈률은 21.52%로, 중앙값 초과 고객의 11.64%보다 약 2배 높았음.
만족도 5점 고객의 이탈률이 23.05%로 가장 높았고, 점수가 높아질수록 이탈률이 낮아지는 경향은 확인되지 않았음.
최근 1개월 주문 횟수는 1~2회 17.73%, 3회이상 15.66%로 이탈과 큰 관계가 없었음.

<img src="docs/images/1_tenure_complain_churn.png" width="760" alt="EDA 그래프 삽입란">
# 이탈 고객과 유지 고객의 특징 → 가입 기간 구간별 이탈률 막대그래프 (0~1개월 51.3%, 29개월 이상 0%). 이탈을 가장 잘 보여주는 그래프임.



## 2) 결측치 및 이상치 분포
결측 여부에 따른 이탈률 : 가입 기간과 창고 거리가 결측인 고객은 이탈률이 관측 고객의 2배 이상이었고, 쿠폰 사용 수와 주문 횟수가 결측인 고객은 크게 낮아 결측 자체가 이탈 신호였음.

원본에서 7개 수치형 변수에 결측값 1,856개를 확인했음. 정제 후에는 고객 1,675명(33.02%)에게 결측값이 한 개씩 남았으며, 한 고객에게 두 개 이상의 결측은 없었으며, 결측은 무작위가 아니라 선호 상품군에 집중됐음.

| 결측 변수 | 결측 고객 수 | 결측이 집중된 선호 상품군 |
|---|---:|---|
| 가입 기간 (Tenure) | 231 | 휴대폰(Mobile) 185, Mobile Phone 38, Laptop & Accessory 8 |
| 창고 거리 (WarehouseToHome) | 221 | 휴대폰(Mobile) 214, Laptop & Accessory 7 |
| 앱 사용 시간 (HourSpendOnApp) | 230 | 휴대폰(Mobile) 217, Laptop & Accessory 13 |
| 쿠폰 사용 수 (CouponUsed) | 210 | 식료품(Grocery) 154, 기타(Others) 47, 패션(Fashion) 9 |
| 주문 횟수 (OrderCount) | 243 | 패션(Fashion) 130, 식료품(Grocery) 113 |
| 주문금액 증가율 (OrderAmountHikeFromlastYear) | 252 | 기타(Others) 178, 식료품(Grocery) 74 |
| 마지막 주문 후 경과일 (DaySinceLastOrder) | 288 | 패션(Fashion) 218, Laptop & Accessory 51, 식료품(Grocery) 19 |

결측 고객의 이탈률도 달랐음. 학습 데이터 기준으로 가입 기간 결측 고객은 32.33%로 관측 고객 15.88%의 두 배 이상이었고, 쿠폰 사용 수 결측 고객은 112명 중 2명(1.79%)만 이탈했음.

0은 빈칸과 따로 기록된 실제 값이었음. 가입 기간 0 고객의 이탈률은 53.2%, 경과일 0 고객은 33.3%로 높았고, 쿠폰 사용 0 고객은 17.5%로 전체와 비슷했음.

창고와 고객 주소 간 거리(WarehouseToHome)는 126과 127 두 값을 제외하면 모두 5~36에 분포했음. 37~125 구간에 관측값이 없어 두 행(CustomerID 51310, 54125)을 이상치로 판단했음.

<img src="docs/images/2_missing_churn.png" width="760" alt="EDA 그래프 삽입란">
# 결측 여부에 따른 이탈률: 가입 기간과 창고 거리가 결측인 고객은 이탈률이 관측 고객의 2배 이상이었고, 쿠폰 사용 수와 주문 횟수가 결측인 고객은 크게 낮아 결측 자체가 이탈 신호였음.

<img src="docs/images/3_complain_order_churn.png" width="760" alt="EDA 그래프 삽입란">
# 불만 제기나 주문 행동에 따른 이탈률  :불만 제기, 최근 주문, 적은 캐시백은 이탈률을 높였지만 주문 횟수는 이탈과 큰 관계가 없었음.




## 3) 주요 변수 간 이탈여부의 관계
<img src="docs/images/4_churn_correlation.png" width="760" alt="EDA 그래프 삽입란">
각 변수와의 이탈 여부 상관관계 : 이탈 여부와는 가입 기간(-0.34)과 불만 제기(+0.25)의 상관이 가장 컸고, 주문 횟수, 쿠폰 사용 수, 앱 사용 시간은 거의 0이었음.

주문 횟수와 쿠폰 사용 수가 모두 관측된 4,619명에서 두 변수의 피어슨 상관계수는 0.742였음. 주문이 많을수록 쿠폰 사용도 많은 경향을 보였음.
결측 위치가 선호 상품군과 겹치므로, 결측 표시 변수와 상품군 정보가 서로 겹칠 수 있음을 확인했음.
가입 기간과 불만 제기를 함께 보면, 두 위험 요인이 겹치는 고객군에서 이탈률이 가장 높게 나타났음.

# 전처리 결과
# 처리 항목	처리 전	처리 후	선정 방법 및 근거

# 정확 중복	5,630행 (이탈 948명, 16.84%)	-> 5,074행 (이탈 841명, 16.57%)	
CustomerID를 제외한 19개 컬럼(Churn 포함)이 모두 같은 556쌍을 확인했음. 동일 기록이 Train과 Test에 나뉘어 들어가는 데이터 누수를 막기 위해 각 쌍에서 CustomerID가 작은 행만 남겼음

# 범주 명칭 통일	
Phone / Mobile Phone, CC / Credit Card, COD / Cash on Delivery, Mobile / Mobile Phone 등 표기가 다른 범주 존재 통일하지 않고 원본 표기 유지	같은 의미로 보이는 범주끼리도 이탈률 차이가 유의하여(원본 기준 Phone 22.4% vs Mobile Phone 12.6%, CC 21.6% vs Credit Card 12.9%, COD 28.8% vs Cash on Delivery 15.4%, 모두 p<0.05). 수집 경로 차이일 가능성이 있어 팀 결정으로 원본대로 구분하여 비교했음.

# 결측치
결측치 원본 결측 1,856개 (7개 변수, 변수별 4~6%)	결측 0건 + 결측 여부 변수 7개(_na) 추가	결측 자체가 이탈과 관련 있어(가입 기간 결측 이탈률 32.33% vs 관측 15.88%) 대체 전에 결측 여부를 이진 변수로 남겼음. 대체값은 학습 데이터에서 결측을 제외하고 구한 중앙값을 사용했음.

# 이상치	
WarehouseToHome 126, 127 (2행)	5,072행 (이탈 841명, 16.58%) 나머지 관측값이 모두 5~36이고 37~125 구간이 비어 있어 입력 오류로 판단하고 제외, 0값은 빈칸과 따로 기록된 실제 값이므로 결측으로 보지 않고 유지했음

# 데이터 정제 
범주형 인코딩	범주형 변수 5개	원-핫 변수 21개	학습 데이터에 등장한 범주를 기준으로 원-핫 인코딩했음(로그인 기기 3, 결제 수단 7, 성별 2, 상품군 6, 혼인 상태 3)

수치형 스케일링 수치형 변수 12개 (원 단위)	표준화 검증·테스트 정보가 섞이지 않도록 학습 데이터의 평균과 표본표준편차만 사용해 세 집합을 변환했음. Complain은 0/1 그대로 유지했음

# 결측 여부 변수 7개(_na)	추가
중앙값 대체 후에도 원래 값이 9였던 고객과 결측이었던 고객을 구분하기 위해 추가했음. 최종 입력 변수는 41개(수치 12 + Complain 1 + 결측 표시 7 + 원-핫 21)이며, CSV에는 CustomerID와 Churn을 더해 43열로 저장했음

# 클래스 불균형	
비이탈 4,231 : 이탈 841 (약 5 : 1)	리샘플링 없이 원본 비율 유지	모든 고객을 비이탈로 분류해도 정확도가 83.42%이지만 실제 이탈자 841명을 모두 놓치게 됨. 이에 따라 정확도 대신 이탈자를 얼마나 탐지하는지(Recall 등)를 확인하고, 학습 시 이탈 사례에 가중치를 부여하는 조건을 비교 대상으로 설정했음

# 데이터 분할
구분	고객 수	이탈 고객 수	이탈률
| 구분 | 고객 수 | 이탈 고객 수 | 이탈률 |
|---|---:|---:|---:|
| Train | 3,042 | 505 | 16.60% |
| Validation | 1,015 | 168 | 16.55% |
| Test | 1,015 | 168 | 16.55% |

# 분할 방법 
정제한 5,072명을 Churn 기준으로 층화해 약 6 : 2 : 2 비율로 무작위 분할했음. 결측 대체값, 표준화 기준, 원-핫 범주는 모두 Train에서만 구해 세 집합에 동일하게 적용했음.

# 유사 행 간 정보 누출 점검 결과
CustomerID만 다른 정확 중복 556쌍을 분할 전에 제거해 같은 기록이 여러 집합에 들어가지 않도록 했음. 세 집합 간 중복 고객 ID, 정제 후 누락된 고객 ID, 원본과 다른 이탈값, 전처리 후 결측값이 모두 0건이었음. 원본에서 변환을 다시 재현한 결과와 저장된 CSV의 최대 절대 오차는 약 1.78 × 10⁻¹⁵로 부동소수점 계산 오차 수준이었음.


## 9. 목표 1 — 전체 고객 이탈 요인 분석 및 예측

### 주요 이탈 관련 변수

<img src="docs/images/global_importance.png" width="760" alt="전체 변수 중요도 삽입란">

| 순위 | 변수 | 중요도 | 해석 |
|---|---|---:|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |
| 5 | | | |

### 통합 모델 성능

| 모델 | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | | | | | |
| Random Forest | | | | | |
| XGBoost | | | | | |
| LightGBM | | | | | |
| MLP | | | | | |

<img src="docs/images/model_comparison.png" width="760" alt="통합 모델 성능 그래프 삽입란">

### 마케팅 활용 방안

| 고객 특성 및 위험 요인 | 대응 전략 | 기대 효과 |
|---|---|---|
| | | |
| | | |
| | | |

## 10. 목표 2 — 고객군별 모델 최적화

### 고객군 분류

| 분류 기준 | 고객군 | 고객 수 | 이탈률 |
|---|---|---:|---:|
| 선호 상품군 | Mobile Phone | | |
| 선호 상품군 | Fashion | | |
| 선호 상품군 | Laptop & Accessory | | |
| 선호 상품군 | Grocery | | |
| 선호 상품군 | Others | | |

### 고객군별 이탈 관련 변수 비교

<img src="docs/images/group_importance.png" width="760" alt="고객군별 변수 중요도 삽입란">

| 고객군 | 중요도 1위 | 중요도 2위 | 중요도 3위 | 분석 결과 |
|---|---|---|---|---|
| Mobile Phone | | | | |
| Fashion | | | | |
| Laptop & Accessory | | | | |
| Grocery | | | | |
| Others | | | | |

### 고객군별 특화 모델 학습

| 방법 | 모델 구조 및 설정 | 학습 방법 |
|---|---|---|
| 통합 ML | | 전체 고객으로 학습 |
| 특화 ML | | 고객군별 학습 |
| 통합 MLP | | 전체 고객으로 학습 |
| 특화 MLP | | 고객군별 독립 학습 |
| Fine-tuning MLP | | 통합 모델을 고객군별 추가 학습 |

### 예측 성능 및 모델 비용

| 모델 | 통합/특화 | F1 | PR-AUC | 파라미터/트리 노드 수 | 추론 시간 | 총 저장 용량 |
|---|---|---:|---:|---:|---:|---:|
| ML 기준 모델 | 통합 | | | | | |
| ML 특화 모델 | 특화 | | | | | |
| ML 경량 모델 | 특화 | | | | | |
| MLP 기준 모델 | 통합 | | | | | |
| MLP 특화 모델 | 특화 | | | | | |
| MLP 경량 모델 | 특화 | | | | | |

<img src="docs/images/performance_vs_cost.png" width="760" alt="성능 및 비용 비교 그래프 삽입란">

- 동일 복잡도에서의 성능 향상:
- 유사 성능에서의 모델 비용 절감:
- 적용 가능한 고객군 및 제한사항:

## 11. 최종 모델

| 항목 | 결과 |
|---|---|
| 선정 모델 | |
| 선정 이유 | |
| 입력 피처 | |
| 분류 임계값 | |
| 모델 구조 및 하이퍼파라미터 | |
| 테스트 F1-score | |
| 테스트 PR-AUC | |
| 모델 용량 및 추론 시간 | |
| 통합/특화 모델 선택 방식 | |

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

