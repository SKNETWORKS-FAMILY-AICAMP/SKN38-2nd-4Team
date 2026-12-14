"""실제 복잡도 및 동일 CPU 조건에서 단건 확률 예측 비용을 측정하도록 했음."""
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

# 모델별 실제 복잡도 지표를 구분하도록 했음.
def complexity(model, family):
    if family == 'DecisionTree':
        return 'tree_nodes', model.tree_.node_count
    if family == 'XGBoost':
        return 'tree_nodes', len(model.get_booster().trees_to_dataframe())
    if family == 'MLP':
        return 'parameters', sum(p.numel() for p in model.parameters() if p.requires_grad)
    if family == 'SVM':
        return 'support_vectors', int(model.n_support_.sum())
    return 'tree_nodes', sum(t.tree_.node_count for t in model.estimators_)

def benchmark(model, predict_fn, x, path, family, repeats=100):
    kind, count = complexity(model, family)
    # 모델 로딩, CSV, 그룹 판별을 제외하고 확률 예측 함수 전체를 측정하도록 했음.
    rng = np.random.default_rng(42)
    samples = x[rng.integers(0, len(x), size=repeats)]
    times = []
    with threadpool_limits(limits=1):
        for i in range(10):
            predict_fn(model, samples[i % len(samples):i % len(samples)+1])
        for i in range(repeats):
            sample = samples[i:i+1]
            t = perf_counter()
            predict_fn(model, sample)
            times.append((perf_counter() - t) * 1000)
    return dict(complexity_type=kind, complexity=int(count),
                checkpoint_bytes=Path(path).stat().st_size,
                single_ms=float(np.median(times)))
