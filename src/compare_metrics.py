import pandas as pd

SCORES = ('precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'accuracy')
COSTS = ('active_complexity', 'active_single_ms', 'total_checkpoint_bytes')


def compare_to_global(frame, keys, baseline='global', metrics=SCORES):
    source = frame.loc[frame.method.eq(baseline), [*keys, *metrics]]
    prefix = 'matched_global_' if baseline == 'global' else 'matched_extra_'
    source = source.rename(columns={metric: prefix + metric for metric in metrics})
    result = frame.merge(source, on=keys, how='left', validate='many_to_one', indicator=True)
    if not result.pop('_merge').eq('both').all():
        raise ValueError(f'Missing comparison rows for {baseline}')
    suffix = '' if baseline == 'global' else '_vs_extra'
    for metric in metrics:
        delta = result[metric] - result[prefix + metric]
        higher = metric in SCORES
        unit = '_pp' if higher else ''
        result[f'vs_{prefix}{metric}{unit}'] = delta * 100 if higher else delta
        flag = delta.gt(0) if higher else delta.lt(0)
        result[metric + '_improved' + suffix] = flag.astype('boolean').mask(
            delta.isna() | result.method.eq(baseline), pd.NA)
    return result


def format_results(policy_results, group_results, fit_results, preliminary_results=None):
    import json

    tables = [policy_results, group_results, fit_results]
    if preliminary_results:
        tables.append(pd.DataFrame(preliminary_results))
    result = pd.concat(tables, ignore_index=True, sort=False)
    result['specialized'] = result.method.eq('group').map({True: 'Yes', False: 'No'})
    params = pd.DataFrame(result.pop('hyperparameters').map(json.loads).tolist(), index=result.index)
    if 'hidden_dims' in params:
        dims = params.pop('hidden_dims')
        params['depth'] = dims.map(len)
        for i in range(max(params.depth)):
            params[f'hidden_{i + 1}'] = dims.map(lambda values: values[i] if i < len(values) else None)
    result = pd.concat([result, params], axis=1)
    result = result.rename(columns={'n': 'eval_n'})
    result['variant'] = result.variant.fillna('tuning')
    result = result.sort_values(
        ['record_type', 'split', 'group', 'variant', 'config_id', 'method'],
        kind='stable', ignore_index=True)
    for target, source in (('complexity', 'active_complexity'),
                           ('single_ms', 'active_single_ms'),
                           ('checkpoint_bytes', 'total_checkpoint_bytes')):
        result[target] = result[target].combine_first(result[source])

    leading = ['variant', *params.columns, 'specialized', 'record_type', 'split',
               'group', 'threshold', 'train_n', 'eval_n', *SCORES,
               *[metric + '_improved' for metric in SCORES],
               'tp', 'fp', 'fn', 'tn', 'complexity_type', 'complexity',
               'single_ms', 'checkpoint_bytes', 'train_seconds', 'model_count',
               'active_complexity_improved', 'active_single_ms_improved',
               'total_checkpoint_bytes_improved', 'is_tuning_candidate', 'is_best_tuning']
    if 'effective_n_neighbors' in result:
        leading.extend(['fitted_train_n', 'effective_n_neighbors', 'actual_train_fraction'])
    if result.model.eq('MLP').any():
        leading.insert(leading.index('specialized') + 1, 'method')
        leading.extend(['epochs', 'best_epoch',
                        *[metric + '_improved_vs_extra' for metric in (*SCORES, *COSTS)]])
    leading = [column for column in leading if column in result]
    return result[leading]


def preliminary_result(model, x_val, y_val, train_n, family, name, params):
    import hashlib
    import json
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 roc_auc_score, average_precision_score, confusion_matrix)

    probability = model.predict_proba(x_val)[:, 1]
    prediction = model.predict(x_val)
    tn, fp, fn, tp = confusion_matrix(y_val, prediction, labels=[0, 1]).ravel()
    settings = json.dumps(params, sort_keys=True)
    return dict(model=family, variant=name, config_id=hashlib.sha256(settings.encode()).hexdigest()[:12],
                hyperparameters=settings, method='global', record_type='preliminary',
                split='val', group='ALL', threshold=0.5, train_n=train_n, n=len(y_val),
                precision=precision_score(y_val, prediction, zero_division=0),
                recall=recall_score(y_val, prediction, zero_division=0),
                f1=f1_score(y_val, prediction, zero_division=0),
                accuracy=accuracy_score(y_val, prediction),
                roc_auc=roc_auc_score(y_val, probability), pr_auc=average_precision_score(y_val, probability),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
