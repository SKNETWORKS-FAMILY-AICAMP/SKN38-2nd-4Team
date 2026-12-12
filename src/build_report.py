import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    average_precision_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
DATA = ROOT / "data/processed"
MODELS = [
    "DecisionTree",
    "RandomForest",
    "ExtraTrees",
    "KNN",
    "SVM",
    "XGBoost",
    "LightGBM",
    "MLP",
]
SCORES = ["recall", "precision", "f1", "pr_auc", "roc_auc", "accuracy"]
COSTS = ["complexity", "single_ms", "checkpoint_bytes", "train_seconds"]
LABELS = ["Recall", "Precision", "F1", "AP", "ROC-AUC", "Accuracy"]
NAVY, TEAL, RUST, BLUE = "#16354c", "#007b76", "#bd522e", "#4168b1"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "text.usetex": False,
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c4d3da",
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
    }
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def folder(name):
    return (
        "LGBM"
        if name == "LightGBM"
        and (RESULTS / "metrics/LGBM/unified/policies.json").exists()
        and not (RESULTS / "metrics/LightGBM/unified/policies.json").exists()
        else name
    )


def load():
    tables, predictions = [], {}
    inputs = {
        s: pd.read_csv(DATA / f"model_input_{s}.csv")
        .set_index("CustomerID", verify_integrity=True)
        .sort_index()
        for s in ["train", "val", "test"]
    }
    test = inputs["test"]
    if len(set().union(*(set(t.index) for t in inputs.values()))) != sum(
        map(len, inputs.values())
    ):
        raise ValueError("CustomerID split overlap")
    for model in MODELS:
        for weight in ([False] if model == "KNN" else [False, True]):
            for removed in [False, True]:
                name = model + "_weighted" * weight + "_no_missing_flag" * removed
                key = folder(name)
                meta = RESULTS / "metrics" / key / "unified"
                manifest = read(meta / "manifest.json")
                for split, signature in manifest["files"].items():
                    path = DATA / (
                        "model_input_" + split + "_no_missing_flag" * removed + ".csv"
                    )
                    if (
                        path.exists()
                        and hashlib.sha256(path.read_bytes()).hexdigest() != signature
                    ):
                        raise ValueError(f"Input file differs from run: {name}, {path}")
                policies = pd.DataFrame(read(meta / "policies.json"))
                policies["hp"] = policies.hyperparameters.map(
                    lambda v: json.dumps(v, sort_keys=True)
                )
                d = pd.read_csv(RESULTS / "metrics" / (name + ".csv"))
                d = d[(d.record_type == "policy") & (d.split == "test")].copy()
                if d.empty:
                    raise ValueError(f"Missing test policy rows: {name}.csv")
                if "method" not in d:
                    d["method"] = d.specialized.map({"Yes": "group", "No": "global"})
                for target, source in zip(
                    COSTS,
                    [
                        "active_complexity",
                        "active_single_ms",
                        "total_checkpoint_bytes",
                        "train_seconds",
                    ],
                ):
                    if source in d:
                        d[target] = (
                            d[target].fillna(d[source]) if target in d else d[source]
                        )
                d = d.merge(
                    policies[["variant", "method", "hp"]],
                    on=["variant", "method"],
                    how="outer",
                    validate="1:1",
                )
                if d[SCORES + COSTS + ["hp"]].isna().any().any():
                    raise ValueError(f"Incomplete policy data: {name}")
                d = d.assign(model=model, weighted=weight, removed=removed, run=name)
                tables.append(d)
                pred = pd.DataFrame(
                    read(
                        RESULTS / "predictions" / key / "unified/test_predictions.json"
                    )
                )
                grouped = pred.groupby(["variant", "method"])
                if len(grouped) != len(d):
                    raise ValueError(name)
                for row in d.itertuples():
                    b = (
                        grouped.get_group((row.variant, row.method))
                        .set_index("CustomerID", verify_integrity=True)
                        .sort_index()
                    )
                    y = b.Churn.astype(int)
                    if (
                        not y.equals(test.Churn.astype(int))
                        or (b.prediction * y).sum() != row.tp
                        or b.prediction.sum() != row.tp + row.fp
                        or row.tp + row.fn != y.sum()
                        or row.tn + row.fp != len(y) - y.sum()
                    ):
                        raise ValueError(
                            f"Check predictions: {name} {row.variant} {row.method}"
                        )
                    predictions[name, row.variant, row.method] = b
    return pd.concat(tables, ignore_index=True), predictions, inputs


def verify_test_scores(d, pred):
    rows = []
    for r in d.itertuples():
        b = pred[r.run, r.variant, r.method]
        y = b.Churn
        tp, fp, fn, tn = r.tp, r.fp, r.fn, r.tn
        calculated = [
            tp / (tp + fn) if tp + fn else 0,
            tp / (tp + fp) if tp + fp else 0,
            2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            average_precision_score(y, b.probability),
            roc_auc_score(y, b.probability),
            (tp + tn) / len(b),
        ]
        error = np.abs(np.array(calculated) - [getattr(r, k) for k in SCORES])
        if max(error[[0, 1, 2, 5]]) > 1e-8:
            raise ValueError(
                f"Test scores differ from predictions: {r.run} {r.variant} {r.method}"
            )
        if max(error[3:5]) > 1e-8:
            rows.append([r.run, r.variant, r.method, *error[3:5] * 100])
    if not rows:
        return ""
    diffs = pd.DataFrame(rows, columns=["run", "variant", "method", "AP", "ROC-AUC"])
    return markdown(diffs, ["Run", "Variant", "Method", "AP difference (%p)", "ROC-AUC difference (%p)"])


def test_importance(pred, inputs):
    from xgboost import XGBClassifier

    meta = RESULTS / "metrics/XGBoost_weighted/unified"
    run = read(meta / "manifest.json")
    params = next(
        r["hyperparameters"]
        for r in read(meta / "policies.json")
        if r["variant"] == "reference" and r["method"] == "global"
    )
    seed = run["seed"]
    features = run["features"]
    test = inputs["test"]
    train = pd.read_csv(DATA / "model_input_train.csv")
    saved = pred["XGBoost_weighted", "reference", "global"]
    model = XGBClassifier(
        **params,
        n_jobs=1,
        scale_pos_weight=run["pos_weights"]["ALL"],
        random_state=seed,
        objective="binary:logistic",
        eval_metric="logloss",
    )
    model.fit(train[features].to_numpy(np.float32), train.Churn)
    X = test[features].to_numpy(np.float32)
    y = test.Churn.to_numpy()

    def probability(x):
        return model.predict_proba(x)[:, 1]

    error = np.max(np.abs(probability(X) - saved.probability.to_numpy()))
    if not np.isfinite(error) or error > 1e-6:
        raise ValueError(
            f"Test probability mismatch for XGBoost_weighted ({error}). Check xgboost version (tested with 3.4.1)."
        )
    blocks = {}
    categories = (
        "PreferredLoginDevice",
        "PreferredPaymentMode",
        "Gender",
        "PreferedOrderCat",
        "MaritalStatus",
    )
    for i, c in enumerate(features):
        block = next(
            (k for k in categories if c.startswith(k + "_")), c.removesuffix("_na")
        )
        blocks.setdefault(block, []).append(i)
    groups = saved.group.to_numpy()
    rows = []
    for group in ["ALL", *np.unique(groups)]:
        mask = np.ones(len(y), bool) if group == "ALL" else groups == group
        x, target = X[mask], y[mask]
        if np.unique(target).size < 2:
            raise ValueError(f"Test PFI needs both classes: {group}")
        ref = average_precision_score(target, probability(x))
        rng = np.random.default_rng(seed)
        for feature, cols in blocks.items():
            drops = []
            for _ in range(5):
                xp = x.copy()
                xp[:, cols] = x[rng.permutation(len(x))][:, cols]
                drops.append(ref - average_precision_score(target, probability(xp)))
            rows.append(dict(group=group, feature=feature, importance=np.mean(drops)))
    return pd.DataFrame(rows)


def compare(d, field, left, right):
    keys = [k for k in ["model", "removed", "weighted", "method", "hp"] if k != field]
    a = d[d[field] == left].set_index(keys, verify_integrity=True)
    b = d[d[field] == right].set_index(keys, verify_integrity=True)
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx], b.loc[idx]
    delta = (b[SCORES] - a[SCORES]) * 100
    delta[COSTS] = (b[COSTS] / a[COSTS] - 1) * 100
    return delta.reset_index(), a, b


def canvas(title, subtitle, height=5):
    fig, ax = plt.subplots(figsize=(11, height))
    fig.subplots_adjust(
        top=1 - 1.04 / height, bottom=0.56 / height, left=0.22, right=0.95
    )
    fig.text(0.025, 1 - 0.32 / height, title, fontsize=18, weight="bold")
    fig.text(0.025, 1 - 0.65 / height, subtitle, color="#4c6476", fontsize=10.5)
    return fig, ax


def save(fig, name):
    fig.savefig(
        FIG / (name + ".png"),
        dpi=180,
        bbox_inches="tight",
        pad_inches=0.23,
        facecolor="white",
    )
    plt.close(fig)


def cells(ax, frame, digits=2, cost=False, signed=True):
    v = frame.to_numpy(dtype=float)
    limits = np.maximum(np.nanmax(abs(v), axis=0 if cost else None), 0.001)
    scale = (v / limits) * (-1 if cost else 1)
    cmap = LinearSegmentedColormap.from_list("effects", [RUST, "#f5f8fa", TEAL])
    ax.imshow(scale, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(frame.columns)), frame.columns, fontsize=10)
    ax.set_yticks(range(len(frame)), frame.index, fontsize=10)
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), x in np.ndenumerate(v):
        label = (
            "N/A"
            if pd.isna(x)
            else format(x, ("+" if signed else "") + "." + str(digits) + "f")
        )
        ax.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            color="white" if abs(scale[i, j]) > 0.69 else NAVY,
            weight="bold",
            fontsize=10,
        )


def heat(name, title, sub, frame, digits=2, cost=False, signed=True):
    fig, ax = canvas(title, sub, 2.2 + len(frame) * 0.49)
    ax.set_position([0.21, 0.10, 0.77, 0.90 - 1.02 / fig.get_figheight()])
    cells(ax, frame, digits, cost, signed)
    save(fig, name)


def missing_figure(train, flags, summary, n):
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    fig.subplots_adjust(left=0.15, right=0.98, top=0.72, bottom=0.15, wspace=0.52)
    fig.text(
        0.025,
        0.91,
        "Churn rates and the effect of removing missing flags",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.025,
        0.835,
        f"Train churn rate (%)  |  Test score change (pp)  |  {n} matched pairs",
        color="#4c6476",
    )
    ax = axes[0]
    for i, c in enumerate(flags):
        pair = train.groupby(c).Churn.mean().reindex([0, 1]) * 100
        ax.plot(pair, [i, i], color="#bdcbd6", lw=2)
        for j, (color, label) in enumerate([(BLUE, "Observed"), (RUST, "Missing")]):
            x = pair.iloc[j]
            ax.scatter(
                x, i, color=color, s=52, label=label if not i else None, zorder=3
            )
            off = -7 if x < pair.iloc[1 - j] or (x == pair.iloc[1 - j] and not j) else 7
            ax.annotate(
                f"{x:.1f}",
                (x, i),
                xytext=(off, 0),
                textcoords="offset points",
                va="center",
                ha="right" if off < 0 else "left",
                color=color,
                fontsize=9,
            )
    ax.set_yticks(
        range(len(flags)),
        [
            c[:-3].replace("OrderAmountHikeFromlastYear", "Order amount hike")
            for c in flags
        ],
        fontsize=10,
    )
    ax.set_ylim(len(flags) - 0.5, -0.5)
    ax.set_xlim(-4, max(36, ax.get_xlim()[1] + 4))
    ax.set_xlabel("Churn rate (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
    ax.grid(axis="x", alpha=0.2)
    cells(
        axes[1],
        summary[["recall", "precision", "f1", "pr_auc"]].set_axis(LABELS[:4], axis=1),
    )
    axes[1].set_title("Removed - kept (pp)", pad=14)
    save(fig, "missing_flag_effect")


def bars(name, title, sub, df, xlabel, lo=0):
    fig, ax = canvas(title, sub, 2 + len(df) * 0.85)
    y = np.arange(len(df))
    width = 0.75 / len(df.columns)
    for j, col in enumerate(df):
        values = df[col].to_numpy()
        chart = ax.barh(
            y + width * (j - (len(df.columns) - 1) / 2),
            values - lo,
            left=lo,
            height=width * 0.86,
            color=[TEAL, BLUE, "#96acc4"][j],
            label=col,
        )
        ax.bar_label(chart, labels=[f"{x:.2f}" for x in values], padding=4, fontsize=9)
    ax.set_yticks(y, df.index, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(lo, lo + (df.max().max() - lo) * 1.14)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    if len(df.columns) > 1:
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1),
            ncol=len(df.columns),
            frameon=False,
            fontsize=9,
            borderaxespad=0,
        )
    save(fig, name)


def markdown(frame, headers):
    def fmt(x):
        return (
            (f"{x:.4f}" if 0 < abs(x) < 0.01 else f"{x:.2f}")
            if isinstance(x, (float, np.floating))
            else str(x)
        )

    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)]
        + [
            "| " + " | ".join(map(fmt, row)) + " |"
            for row in frame.itertuples(index=False, name=None)
        ]
    )


def image(name, caption):
    return f"![{caption}](results/figures/{name}.png)"


def figures(d, pred, pfi, inputs):
    train, test = inputs["train"], inputs["test"]
    flags = train.filter(regex="_na$").columns
    if len(flags) != 7 or test[flags].sum(axis=1).max() > 1:
        raise ValueError("Check the seven missing flags")
    splits = pd.DataFrame(
        [
            [s, len(t), int(t.Churn.sum()), 100 * t.Churn.mean()]
            for s, t in inputs.items()
        ]
    )
    groups = (
        train.filter(regex="^PreferedOrderCat_")
        .idxmax(axis=1)
        .str.replace("PreferedOrderCat_", "", regex=False)
    )
    group = (
        train.groupby(groups)
        .Churn.agg(["size", "sum", "mean"])
        .sort_values("mean", ascending=False)
    )
    group["mean"] *= 100
    bars(
        "group_churn_rate",
        "Churn rate by preferred order category",
        "Train",
        group[["mean"]],
        "Churn rate (%)",
    )
    ref = d[(d.variant == "reference") & (d.method == "global")].copy()
    base = ref[~ref.removed & ~ref.weighted].sort_values("recall", ascending=False)
    base.loc[:, SCORES] = base[SCORES] * 100
    allref = ref.assign(
        condition=np.select(
            [ref.removed & ref.weighted, ref.removed, ref.weighted],
            ["34 + weight", "34 features", "41 + weight"],
            default="41 features",
        )
    )
    bars(
        "model_comparison",
        "Churn prediction across eight global models",
        "Test  |  41 features  |  No class weights",
        base.set_index("model")[SCORES[:3]].set_axis(LABELS[:3], axis=1),
        "Score (%)",
    )
    imp = pfi.pivot(index="feature", columns="group", values="importance")
    imp = imp.nlargest(8, "ALL")[["ALL"] + list(group.index)]
    imp = imp.rename(
        columns={
            "ALL": "Overall",
            "Laptop & Accessory": "Laptop &\nAccessory",
            "Mobile Phone": "Mobile\nPhone",
        },
        index={"OrderAmountHikeFromlastYear": "Order amount hike"},
    )
    heat(
        "feature_importance",
        "Feature importance overall and by customer group",
        "Test  |  Weighted XGBoost  |  Drop in AP after permutation",
        imp,
        3,
        signed=False,
    )
    effects = {}
    for name, title, key, l, r in [
        ("specialization", "Specialized vs. global", "method", "global", "group"),
        ("class_weight", "Class weights vs. no weights", "weighted", False, True),
        ("flag_removal", "Removing seven missing flags", "removed", False, True),
    ]:
        t, a, b = compare(d, key, l, r)
        effects[name] = t
        summary = t.groupby("model")[SCORES].mean()
        if name == "flag_removal":
            missing_figure(train, flags, summary, len(t))
        else:
            title, order = (
                ("Effect of group specialization", "Specialized - global")
                if name == "specialization"
                else ("Effect of class weighting", "Weighted - unweighted")
            )
            heat(
                name + "_effect",
                title,
                f"Test  |  {order}  |  {len(t)} matched pairs  |  Mean change (pp)",
                summary.set_axis(LABELS, axis=1),
            )

    def matrix(rows):
        return np.stack(
            [
                pred[r.run, r.variant, r.method].prediction.values
                for r in rows.reset_index().itertuples()
            ]
        )

    before, after = matrix(a), matrix(b)
    sub = []
    for col in list(flags) + ["None", "Any", "All"]:
        mask = test[flags].sum(axis=1)
        match = {"None": mask == 0, "Any": mask > 0, "All": mask >= 0}.get(col)
        if match is None:
            match = test[col] == 1
        use = (match & (test.Churn == 1)).values
        x, y = before[:, use], after[:, use]
        sub.append(
            [
                col.replace("_na", ""),
                int(use.sum()),
                100 * x.mean(),
                100 * y.mean(),
                100 * (y - x).mean(),
                int((x > y).sum()),
                int((x < y).sum()),
            ]
        )
    sub = pd.DataFrame(
        sub, columns=["feature", "count", "before", "after", "gap", "lost", "gain"]
    )
    view = (
        sub.iloc[:7]
        .set_index("feature")[["before", "after"]]
        .rename(index={"OrderAmountHikeFromlastYear": "Order amount hike"})
    )
    t = effects["specialization"]
    cost = t.groupby("model")[COSTS].median()
    bars(
        "missing_recall",
        "Recall by missing feature",
        "Test  |  Mean recall",
        view.set_axis(["Flags kept", "Flags removed"], axis=1),
        "Recall (%)",
    )
    heat(
        "specialization_cost",
        "Resource use after specialization",
        "Median change relative to the global model (%)",
        cost.set_axis(
            ["Complexity", "Inference latency", "Total storage", "Training time"], axis=1
        ),
        1,
        cost=True,
    )
    extra = (
        compare(d, "method", "global_extra", "group")[0]
        .groupby(["removed", "weighted"])[SCORES]
        .mean()
    )
    extra.index = [
        " / ".join(["34" if f else "41", "weighted" if w else "plain"])
        for f, w in extra.index
    ]
    heat(
        "mlp_finetuning",
        "MLP fine-tuning by customer group",
        "Test  |  Group - global fine-tuning (pp)  |  10 extra epochs",
        extra.set_axis(LABELS, axis=1),
    )
    size = d[
        d.model.isin(["XGBoost", "RandomForest"]) & ~d.weighted & ~d.removed
    ].copy()
    size["trees"] = size.hp.map(lambda s: json.loads(s)["n_estimators"])
    size["depth"] = size.hp.map(lambda s: json.loads(s)["max_depth"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    for ax, (model, batch) in zip(axes, size.groupby("model")):
        scores = batch.pivot(
            index=["trees", "depth"], columns="method", values="recall"
        ).sort_index()
        xx = np.arange(len(scores))
        for method, color in [("global", BLUE), ("group", TEAL)]:
            ax.scatter(
                xx, 100 * scores[method], color=color, label=method, s=55, zorder=2
            )
        ax.vlines(
            xx,
            100 * scores["global"],
            100 * scores["group"],
            color="#a3b5bd",
            lw=2,
            zorder=1,
        )
        ax.set_xticks(
            xx, [f"{n}/{depth}" for n, depth in scores.index], rotation=35, ha="right"
        )
        for i, (v, w) in enumerate(zip(scores["global"], scores["group"])):
            for a, offset, color in [
                (v, 7 if v >= w else -12, BLUE),
                (w, -12 if v >= w else 7, TEAL),
            ]:
                ax.annotate(
                    f"{100*a:.1f}",
                    (i, 100 * a),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=color,
                )
        ax.margins(y=0.15)
        ax.set_title(model)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel("Trees / max depth")
    axes[0].set_ylabel("Test recall (%)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Test recall by tree count and depth  |  Unweighted, 41 features", weight="bold"
    )
    fig.tight_layout()
    save(fig, "tree_capacity")
    example = "XGBoost_weighted"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    counts = []
    budgets = [153, 180, 184]
    bygroup = []
    for method, color in [("global", BLUE), ("group", TEAL)]:
        b = pred[example, "reference", method]
        y, s = b.Churn, b.probability
        pr, rc, _ = precision_recall_curve(y, s)
        fp, tp, _ = roc_curve(y, s)
        axes[0].step(
            rc,
            pr,
            where="post",
            color=color,
            label=f"{method}   AP {average_precision_score(y,s):.3f}",
        )
        axes[1].plot(
            fp, tp, color=color, label=f"{method}   AUC {roc_auc_score(y,s):.3f}"
        )
        counts.append(
            [method] + [int(b.nlargest(k, "probability").Churn.sum()) for k in budgets]
        )
        bygroup.append(b[y == 1].groupby("group").prediction.agg(["size", "sum"]))
    axes[0].axhline(y.mean(), ls=":", color="gray")
    axes[1].plot([0, 1], [0, 1], ls=":", color="gray")
    for ax, xlab, ylab in zip(
        axes, ["Recall", "False positive rate"], ["Precision", "True positive rate"]
    ):
        ax.set(xlabel=xlab, ylabel=ylab, xlim=(0, 1.015), ylim=(0, 1.025))
        ax.legend(loc="lower left" if ax == axes[0] else "lower right", frameon=False)
        ax.grid(alpha=0.16)
    fig.suptitle(
        "Weighted XGBoost  |  Test, 41 features, reference settings", weight="bold"
    )
    fig.tight_layout()
    save(fig, "xgb_curves")
    gt = bygroup[0].rename(columns={"sum": "global"}).assign(group=bygroup[1]["sum"])
    gt["delta"] = gt.group - gt["global"]
    policy = d[(d.run == example) & (d.variant == "reference")].copy()
    policy[SCORES] *= 100
    allref[SCORES] = allref[SCORES] * 100
    summary = pd.DataFrame([[k, len(v), *v[SCORES].mean()] for k, v in effects.items()])
    usage = base.assign(mib=base.checkpoint_bytes / 1048576)
    parts = []
    add = parts.append
    add("## 8. 데이터 탐색 및 전처리")
    add("### 데이터 분할과 클래스 비율")
    add(markdown(splits, ["구분", "고객 수", "이탈자 수", "이탈률 (%)"]))
    add(image("group_churn_rate", "Train 선호 주문 범주별 이탈률"))
    add(
        markdown(
            group.reset_index(), ["선호 주문 범주", "학습 고객", "이탈자", "이탈률 (%)"]
        )
    )
    add("## 9. 목표 1 — 전체 고객 이탈 요인 분석 및 예측")
    add("### 주요 이탈 관련 변수")
    add(image("feature_importance", "가중 XGBoost의 전체 및 고객군별 중요도"))
    add("### 통합 모델 성능 (Test, %)")
    add(markdown(base[["model"] + SCORES], ["모델"] + LABELS))
    add(image("model_comparison", "통합 모델별 재현율과 정밀도"))
    add(
        "<details><summary>통합 모델 전체 조건별 성능 (%)</summary>\n\n"
        + markdown(
            allref[["model", "condition"] + SCORES], ["모델", "입력 조건"] + LABELS
        )
        + "\n\n</details>"
    )
    check = verify_test_scores(d, pred)
    if check:
        add(
            "<details><summary>Test CSV vs JSON | 절대 차이</summary>\n\n"
            + check
            + "\n\n</details>"
        )
    add("### 통합 모델 자원 사용량")
    add(
        markdown(
            usage[["model", "mib", "single_ms", "train_seconds", "complexity"]],
            ["모델", "저장 (MiB)", "단건 추론 (ms)", "학습 (초)", "복잡도"],
        )
    )
    add("## 10. 목표 2 — 고객군별 모델 최적화")
    add("### Test 평균 변화")
    summary[0] = ["특화 − 통합", "가중 − 기본", "표시 제거 − 유지"]
    add(markdown(summary, ["변경 조건 (%p)", "쌍"] + LABELS))
    add("### 고객군별 특화 학습")
    add(image("specialization_effect", "특화 학습에 따른 성능 변화"))
    add("### 특화 학습의 자원 사용량")
    add(image("specialization_cost", "복잡도와 시간 및 저장 용량 변화율"))
    add("### 클래스 가중치 적용")
    add(image("class_weight_effect", "가중치에 따른 모델별 성능 변화"))
    add("### 결측 표시 변수 제거")
    add(image("missing_flag_effect", "결측 여부별 이탈률과 표시 변수 제거 효과"))
    add("## 11. 모델 선택과 운영 기준")
    add("### 가중 XGBoost 사례")
    add(
        markdown(
            policy[["method", "tp", "fn", "fp", "tn", "recall", "precision", "f1"]],
            ["방식", "TP", "FN", "FP", "TN", "Recall (%)", "Precision (%)", "F1 (%)"],
        )
    )
    add(
        markdown(
            gt.rename_axis("category").reset_index(),
            ["고객군", "실제 이탈", "통합 탐지", "특화 탐지", "탐지 증감"],
        )
    )
    add("### 같은 수의 고객에게 연락할 때")
    add(markdown(pd.DataFrame(counts), ["방식"] + [f"상위 {k}명" for k in budgets]))
    add("<details><summary>부록 · 결측 집단, MLP, 트리 설정, PR 및 ROC 곡선</summary>")
    add("### 결측 항목별 Recall")
    add(image("missing_recall", "결측 항목별 재현율 변화"))
    add(
        markdown(
            sub.replace({"None": "결측 없음", "Any": "결측 있음", "All": "전체"}),
            [
                "결측 항목",
                "이탈자",
                "유지 (%)",
                "제거 (%)",
                "차이 (%p)",
                "탐지→누락",
                "누락→탐지",
            ],
        )
    )
    add("### 추가 학습과 트리 설정의 영향")
    add(image("mlp_finetuning", "MLP 동일 추가 학습 횟수에서 특화 효과"))
    add(image("tree_capacity", "트리 수와 깊이별 재현율"))
    add(image("xgb_curves", "통합과 특화 PR 곡선 및 ROC 곡선"))
    add("</details>")
    return "\n\n".join(parts) + "\n"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    d, pred, inputs = load()
    pfi = test_importance(pred, inputs)
    block = figures(d, pred, pfi, inputs)
    (ROOT / "README_results.md").write_text(block, encoding="utf8")
    source = ROOT / "README.md"
    if not source.exists():
        return
    original = source.read_text(encoding="utf-8-sig")
    match = re.search(r"^## 8\. .*?(?=^## 12\. )", original, re.M | re.S)
    if not match:
        return
    preview = original[: match.start()] + block + "\n" + original[match.end() :]
    (ROOT / "README_preview.md").write_text(preview, encoding="utf8")


if __name__ == "__main__":
    main()
