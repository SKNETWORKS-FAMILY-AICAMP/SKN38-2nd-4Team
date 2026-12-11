"""scikit-learn 모델 하나의 학습, 저장, 예측을 수행하도록 했음."""
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from threadpoolctl import threadpool_limits

def predict(model, x):
    return model.predict_proba(x)[:, 1]

# 모델 종류에 따라 분류기를 생성하고 주어진 학습 데이터로만 학습하도록 했음.
def train_model(family, params, x, y, path, seed=42):
    if family == 'DecisionTree':
        model = DecisionTreeClassifier(**params, random_state=seed)
    elif family == 'XGBoost':
        from xgboost import XGBClassifier
        model = XGBClassifier(**params, random_state=seed, n_jobs=1,
                              objective='binary:logistic', eval_metric='logloss')
    elif family == 'SVM':
        model = SVC(**params, probability=True, random_state=seed)
    elif family == 'RandomForest':
        model = RandomForestClassifier(**params, random_state=seed, n_jobs=1)
    elif family == 'ExtraTrees':
        model = ExtraTreesClassifier(**params, random_state=seed, n_jobs=1)
    else:
        raise ValueError(family)
    start = perf_counter()
    with threadpool_limits(limits=1):
        model.fit(x, y)
    elapsed = perf_counter() - start
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=0)
    return model, elapsed

def load_model(path):
    # 직접 생성한 신뢰 가능한 파일만 로드하도록 했음.
    return joblib.load(path)
