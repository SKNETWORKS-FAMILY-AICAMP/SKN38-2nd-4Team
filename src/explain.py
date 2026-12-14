"""공통 PFI를 validation AP 하락량으로 계산하도록 했음. 고객군별 데이터는 호출 측에서 선택하도록 했음."""
import numpy as np
from sklearn.metrics import average_precision_score

def permutation_importance(probability_fn, x, y, names, seed=42, repeats=5):
    if len(np.unique(y)) < 2:
        return []
    rng = np.random.default_rng(seed)
    ref = average_precision_score(y, probability_fn(x))
    blocks = {}
    categories = ('PreferredLoginDevice','PreferredPaymentMode','Gender','PreferedOrderCat','MaritalStatus')
    for i, col in enumerate(names):
        name = next((c for c in categories if col.startswith(c+'_')), col.removesuffix('_na'))
        blocks.setdefault(name, []).append(i)
    rows = []
    # 원핫 블록과 결측 표시 컬럼을 함께 섞어 변수 단위 중요도를 계산하도록 했음.
    for name, idx in blocks.items():
        drops = []
        for _ in range(repeats):
            xp = x.copy()
            xp[:, idx] = x[rng.permutation(len(x))][:, idx]
            drops.append(ref-average_precision_score(y, probability_fn(xp)))
        rows.append(dict(feature=name, importance=float(np.mean(drops)), std=float(np.std(drops))))
    return rows
