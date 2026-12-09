"""전처리가 끝난 CSV 로딩과 X/y 분리만 수행하도록 했음. 고객군 정의는 노트북에서 진행하도록 했음."""
import numpy as np
import pandas as pd

ID = "CustomerID"
TARGET = "Churn"

def load_csvs(train_path, val_path, test_path):
    """원래 DataFrame, float32 입력 행렬, 정답 배열, 피처명을 반환하도록 했음.
    결측치 대체, 원핫 인코딩, 스케일링, 데이터 분할을 다시 수행하지 않도록 했음.
    """
    frames, X, y = {}, {}, {}
    feature_names = None
    for split, path in zip(("train", "val", "test"), (train_path, val_path, test_path)):
        df = pd.read_csv(path)
        if df.empty or not {ID, TARGET}.issubset(df.columns):
            raise ValueError(f"{split}: CustomerID, Churn이 포함된 비어 있지 않은 CSV 필요")
        if not df[TARGET].isin([0, 1]).all():
            raise ValueError(f"{split}: Churn은 0 또는 1이어야 함")
        # ID와 정답, 모델 입력용이 아닌 메타데이터만 제외하도록 했음.
        features = df.drop(columns=[ID, TARGET, "split", "PreferedOrderCat"], errors="ignore")
        if feature_names is None:
            feature_names = list(features.columns)
        if set(features.columns) != set(feature_names):
            raise ValueError(f"{split}: 학습 CSV와 입력 컬럼이 다름")
        matrix = features[feature_names].to_numpy(dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError(f"{split}: 전처리 완료된 수치형 데이터 필요")
        frames[split] = df
        X[split] = matrix
        y[split] = df[TARGET].to_numpy(dtype=np.float32)
    return frames, X, y, feature_names
