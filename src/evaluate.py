"""분류 지표 계산 및 validation 임계값 선택을 수행하도록 했음. 단일 클래스 AUC는 NaN으로 처리했음."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             precision_recall_curve)

# Validation에서 F1-score가 가장 높은 임계값을 선택하도록 했음.
def select_threshold(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    pr, re, th = precision_recall_curve(y,p)
    f = 2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12)
    return float(th[np.argmax(f)]) if len(th) else 0.5

# 정답과 예측값으로 동일한 분류 지표를 계산하도록 했음.
def metrics(y,p,threshold=0.5):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    both = len(np.unique(y))==2
    return dict(n=len(y), positives=int(y.sum()), churn_rate=float(y.mean()),
                accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
                roc_auc=roc_auc_score(y,p) if both else np.nan,
                pr_auc=average_precision_score(y,p) if both else np.nan,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                predicted_churn_rate=float(pred.mean()))

# 고객군별 마스크를 적용해 동일 지표를 계산하도록 했음.
def by_group(y,p,groups,threshold=0.5):
    for g in sorted(set(groups)):
        mask = groups==g
        yield dict(group=g, **metrics(y[mask],p[mask],threshold if np.isscalar(threshold) else threshold[mask]))
