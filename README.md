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
| 프로필 | <img src="<img width="1441" height="1092" alt="12월 둘리" src="https://github.com/user-attachments/assets/6aa49f13-a98a-43ff-b8b5-546b7db5b8c2" />
" width="110"> | <img src="<img width="1199" height="1312" alt="12월 고길동" src="https://github.com/user-attachments/assets/b6759139-0a37-4ee1-908d-ee6bc682e0c2" />
" width="110"> | <img src="<img width="1442" height="1091" alt="12월 또치" src="https://github.com/user-attachments/assets/5b3664af-b1b6-4e25-9b13-0ef9753ea632" />
" width="110"> | <img src="<img width="1311" height="1200" alt="12월 마이콜" src="https://github.com/user-attachments/assets/49b3a121-18b8-4316-8ffb-78bce9f1c174" />
" width="110"> | <img src="<img width="1441" height="1092" alt="12월 도우너" src="https://github.com/user-attachments/assets/c0a92e83-a1b2-4df0-8268-260a61dd9bc8" />
" width="110"> |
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

