"""Charts for the ML stage (matplotlib + seaborn), saved in outputs/ml/.

Same look as the Project 1 charts: one accent colour, quiet grid, numbers written
on the bars so nothing has to be guessed from the axis.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import ml_config as mc

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
ACCENT, LIGHT, WARN = "#2563eb", "#93b4f5", "#c2410c"

sns.set_theme(style="whitegrid", rc={
    "figure.figsize": (8, 4.5), "font.size": 10, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED,
})


def _save(fig, name):
    mc.ML_OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(mc.ML_OUT / name, dpi=150)
    plt.close(fig)


def _wrap(name, width=16):
    """Break long model names over two lines so tick labels never collide."""
    words, lines, cur = name.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return "\n".join(lines + [cur])


def class_distribution(classes: pd.DataFrame):
    fig, ax = plt.subplots()
    x = np.arange(len(classes))
    w = 0.38
    b1 = ax.bar(x - w / 2, classes["train_pct"], w, color=LIGHT, label="Training set (older hours)")
    b2 = ax.bar(x + w / 2, classes["test_pct"], w, color=ACCENT, label="Test set (newest hours)")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.0f%%", padding=2, color=MUTED, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n({r})" for n, r in zip(classes["class"], classes["pm25_range"])])
    ax.set_ylabel("Share of hours (%)")
    ax.set_title("How often each PM2.5 severity class occurs")
    ax.set_ylim(0, max(classes[["train_pct", "test_pct"]].max()) * 1.18)
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    _save(fig, "01_class_distribution.png")


def model_comparison(models_res: list):
    names = [_wrap(m["name"]) for m in models_res]
    cv = [m["cv_macro_f1"] for m in models_res]
    cv_sd = [m["cv_std"] for m in models_res]
    te = [m["test"]["macro_f1"] for m in models_res]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(names))
    w = 0.38
    b1 = ax.bar(x - w / 2, cv, w, yerr=cv_sd, capsize=3, color=LIGHT,
                error_kw={"ecolor": MUTED, "lw": 1}, label="Cross-validation (inside training data)")
    b2 = ax.bar(x + w / 2, te, w, color=ACCENT, label="Final test set (newest hours)")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.2f", padding=3, color=MUTED, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Macro F1 (higher is better)")
    ax.set_ylim(0, max(max(cv), max(te)) * 1.25 + 0.05)
    ax.set_title("Model comparison")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, "02_model_comparison.png")


def confusion(cm, model_name: str):
    cm = np.asarray(cm)
    totals = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, totals, out=np.zeros(cm.shape, dtype=float), where=totals > 0)
    labels = np.array([[f"{cm[i, j]}\n{pct[i, j] * 100:.0f}%" for j in range(cm.shape[1])]
                       for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(7, 5.2))
    sns.heatmap(pct, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                linewidths=2, linecolor="white", ax=ax, annot_kws={"fontsize": 10})
    for t, v in zip(ax.texts, pct.ravel()):          # white text on dark cells
        t.set_color("white" if v > 0.55 else INK)
    ax.set_xticklabels([_wrap(n, 12) for n in mc.CLASS_NAMES], rotation=0)
    ax.set_yticklabels([_wrap(n, 12) for n in mc.CLASS_NAMES], rotation=0)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"Confusion matrix on the test set: {model_name}")
    ax.tick_params(length=0)
    _save(fig, "03_confusion_matrix.png")


def permutation(perm: pd.DataFrame):
    perm = perm.sort_values("mean")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(perm["label"], perm["mean"], xerr=perm["std"], color=ACCENT,
            error_kw={"ecolor": MUTED, "lw": 1, "capsize": 3})
    for y, (m, s) in enumerate(zip(perm["mean"], perm["std"])):
        ax.text(max(m, 0) + s + 0.004, y, f"{m:.3f}", va="center", color=MUTED, fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("Drop in macro F1 when this feature is shuffled")
    ax.set_title("Which inputs does the model rely on?")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, perm["mean"].min() - 0.01), perm["mean"].max() + perm["std"].max() + 0.05)
    _save(fig, "04_permutation_importance.png")


def feature_sets(rows: list, baseline_f1: float):
    names = [_wrap(r["name"], 18) for r in rows]
    vals = [r["test_macro_f1"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.bar(names, vals, color=[LIGHT] * (len(vals) - 1) + [ACCENT], width=0.55)
    ax.bar_label(bars, fmt="%.2f", padding=3, color=MUTED, fontsize=9)
    ax.axhline(baseline_f1, color=WARN, lw=1.5, ls="--", label="Baseline (always the most common class)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylabel("Macro F1 on the test set")
    ax.set_ylim(0, max(max(vals), baseline_f1) * 1.35 + 0.05)
    ax.set_title("What do recent weather and time add?")
    ax.grid(axis="x", visible=False)
    _save(fig, "05_feature_sets.png")


def test_timeline(test: pd.DataFrame, pred):
    order = {c: i for i, c in enumerate(mc.CLASS_NAMES)}
    d = pd.DataFrame({"date": test["time"].dt.date.values,
                      "actual": test["severity"].map(order).values,
                      "pred": pd.Series(pred).map(order).values})
    daily = d.groupby("date").mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(daily["date"], daily["actual"], color=INK, lw=2, label="Actual (daily average class)")
    ax.plot(daily["date"], daily["pred"], color=ACCENT, lw=2, label="Predicted")
    ax.set_yticks(range(len(mc.CLASS_NAMES)))
    ax.set_yticklabels(mc.CLASS_NAMES)
    ax.set_ylim(-0.3, len(mc.CLASS_NAMES) - 0.7)
    ax.set_title("The test period: actual vs predicted severity")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.autofmt_xdate()
    _save(fig, "06_test_timeline.png")
