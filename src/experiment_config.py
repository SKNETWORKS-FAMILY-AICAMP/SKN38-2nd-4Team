"""공통 실험 설정. 기존 통합 모델 탐색 범위를 유지하고 비교 후보를 확장한다."""
from itertools import product

SEED = 42
TOLERANCE = 0.01
TIMING_REPEATS = 100

# 기존 통합 모델의 탐색 범위(9/27개)는 유지.
def grid(family):
    if family == 'DecisionTree':
        return [dict(max_depth=d, min_samples_leaf=m)
                for d, m in product((5, 10, 15), (1, 2, 4))]
    if family == 'XGBoost':
        return [dict(n_estimators=n, max_depth=d, learning_rate=0.1)
                for n, d in product((50, 100, 200), (3, 5, 7))]
    if family == 'SVM':
        return [dict(kernel='rbf', C=float(c), gamma=float(g))
                for c, g in product((0.1, 1, 10), (0.01, 0.1, 1))]
    if family in ('RandomForest', 'ExtraTrees'):
        return [dict(n_estimators=n, max_depth=d)
                for n, d in product((50, 100, 200), (5, 10, 15))]
    if family == 'MLP':
        return [dict(depth=d, width=w, lr=lr)
                for d, w, lr in product((1, 2, 3), (32, 64, 128), (0.0001, 0.001, 0.01))]
    raise ValueError(family)


# 비교용 MLP의 은닉층 구조와 비교용 추가 학습 횟수.
MLP_LIGHT_ARCHS = (
    (4,), (8,), (8, 4), (16,), (16, 8),
    (24, 8), (24, 12), (24, 16), (32, 16),
)
MLP_EXTRA_EPOCHS = 10


def reduced_candidates(family, best):
    """기존 최적 통합 모델을 기준으로 모델 설정 탐색 후보를 생성한다.

    각 후보는 동일 설정의 통합 및 고객군 특화 모델에서 공통으로 사용한다.
    SVM은 C/gamma만으로 SV 수 감소를 보장할 수 없어 실제 SV 수를 확인한다.
    """
    if family == 'DecisionTree':
        candidates = [
            dict(best, max_depth=max(1, best['max_depth'] // 2)),
            dict(best, min_samples_leaf=best['min_samples_leaf'] * 2),
            dict(best, max_depth=max(1, best['max_depth'] // 2),
                 min_samples_leaf=best['min_samples_leaf'] * 2),
        ]
    elif family == 'SVM':
        candidates = [
            dict(best, C=best['C'] * 0.1),
            dict(best, C=best['C'] * 10),
            dict(best, gamma=best['gamma'] * 0.1),
            dict(best, C=best['C'] * 10, gamma=best['gamma'] * 0.1),
            dict(best, C=best['C'] * 100),
        ]
    elif family in ('RandomForest', 'ExtraTrees', 'XGBoost'):
        n, d = best['n_estimators'], best['max_depth']
        candidates = [
            # 기존 세 후보 유지.
            dict(best, n_estimators=max(1, n // 2)),
            dict(best, max_depth=max(1, 2 * d // 3)),
            dict(best, n_estimators=max(1, n // 4), max_depth=max(1, d // 2)),
            # 보다 작은 트리 수와 깊이 조합 추가.
            dict(best, n_estimators=max(1, n // 4), max_depth=max(1, 2 * d // 3)),
            dict(best, n_estimators=max(1, n // 8), max_depth=max(1, d // 2)),
            dict(best, n_estimators=max(1, n // 16), max_depth=max(1, d // 3)),
        ]
    elif family == 'MLP':
        if 'hidden_dims' in best:
            # 복원판 MLP 노트북: 비대칭 은닉층을 포함한 비교용 구조.
            candidates = [dict(best, hidden_dims=list(dims)) for dims in MLP_LIGHT_ARCHS]
        else:
            # 기존 depth/width 기반 노트북 호환 유지.
            d, w = best['depth'], best['width']
            candidates = [
                dict(best, width=max(4, w // 2)),
                dict(best, depth=max(1, d - 1)),
                dict(best, width=max(4, w // 4), depth=max(1, d - 1)),
            ]
    else:
        raise ValueError(family)
    out = []
    for candidate in candidates:
        if candidate != best and candidate not in out:
            out.append(candidate)
    return out
