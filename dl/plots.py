"""Charts for Project 3, saved in outputs/dl/. Same look as the Project 2 charts
(importing ml.plots applies the same seaborn theme and gives the same colours)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from ml import ml_config as mc
from ml.plots import ACCENT, INK, LIGHT, MUTED, WARN, _wrap

from . import dl_config as dc


def _save(fig, name):
    dc.DL_OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = dc.DL_OUT / name
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def trial_history(trials: list):
    """CV macro F1 of every Optuna trial, with the best-so-far line."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    done = [t for t in trials if t["state"] == "COMPLETE"]
    pruned = [t for t in trials if t["state"] == "PRUNED"]
    ax.scatter([t["number"] for t in done], [t["value"] for t in done], color=ACCENT, s=36,
               zorder=3, label="Finished trial (mean of 4 folds)")
    if pruned:
        # A pruned trial has no 4-fold score (its partial mean covers only the early, easier
        # folds and is not comparable), so it is only marked along the bottom of the chart.
        ax.scatter([t["number"] for t in pruned], [0.03] * len(pruned), marker="x", color=MUTED, s=40,
                   transform=ax.get_xaxis_transform(), zorder=3, clip_on=False,
                   label="Pruned trial (stopped early, no 4-fold score)")
    best, xs, ys = -1.0, [], []
    for t in sorted(trials, key=lambda t: t["number"]):
        if t["state"] == "COMPLETE":
            best = max(best, t["value"])
        if best >= 0:
            xs.append(t["number"]); ys.append(best)
    ax.step(xs, ys, where="post", color=WARN, lw=1.8, label="Best so far")
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Cross-validation macro F1")
    ax.set_title("Optuna search: cross-validation score of every trial")
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, "01_optuna_trials.png")


def learning_curve(losses: list):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(range(1, len(losses) + 1), losses, color=ACCENT, lw=2, marker="o", ms=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Class-weighted cross-entropy loss")
    ax.set_title("Final model: training loss per epoch (all training data)")
    ax.set_xticks(range(1, len(losses) + 1))
    return _save(fig, "02_learning_curve.png")


def confusion(cm):
    """Same layout as the Project 2 confusion matrix: hours + share of the actual class."""
    cm = np.asarray(cm)
    totals = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, totals, out=np.zeros(cm.shape, dtype=float), where=totals > 0)
    labels = np.array([[f"{cm[i, j]}\n{pct[i, j] * 100:.0f}%" for j in range(cm.shape[1])]
                       for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(7, 5.2))
    sns.heatmap(pct, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                linewidths=2, linecolor="white", ax=ax, annot_kws={"fontsize": 10})
    for t, v in zip(ax.texts, pct.ravel()):
        t.set_color("white" if v > 0.55 else INK)
    ax.set_xticklabels([_wrap(n, 12) for n in mc.CLASS_NAMES], rotation=0)
    ax.set_yticklabels([_wrap(n, 12) for n in mc.CLASS_NAMES], rotation=0)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Confusion matrix on the test set: PyTorch MLP")
    ax.tick_params(length=0)
    return _save(fig, "03_confusion_matrix.png")


def comparison(rows: list):
    """Grouped bars: test accuracy, macro F1 and balanced accuracy for each model."""
    metrics = [("test_accuracy", "Accuracy"), ("test_macro_f1", "Macro F1"),
               ("test_balanced_accuracy", "Balanced accuracy")]
    colors = ["#d1d5db", LIGHT, ACCENT]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(metrics))
    w = 0.8 / len(rows)
    for i, (r, c) in enumerate(zip(rows, colors)):
        bars = ax.bar(x + (i - (len(rows) - 1) / 2) * w, [r[m] for m, _ in metrics], w,
                      color=c, label=r["model"])
        ax.bar_label(bars, fmt="%.2f", padding=2, color=MUTED, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score on the test set (higher is better)")
    ax.set_title("Project 2 vs Project 3 on the same test set")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    return _save(fig, "04_project2_vs_project3.png")
