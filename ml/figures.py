"""Model-result figures for the final report.

Owner: Abdulqadir (visualizations)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from ml.plotstyle import BLUE, GREY, LIGHT_BLUE, ORANGE, RED, TIER_COLORS, plt, save


def model_comparison(table: pd.DataFrame, checkpoint: str, winner: str) -> None:
    """Cross-validated AUPRC (± fold SD) of every model, best at the top."""
    table = table.sort_values("AUPRC")
    fig, ax = plt.subplots(figsize=(8.5, 6.4))
    colors = [RED if n == winner else (GREY if "Dummy" in n else BLUE) for n in table.index]
    ax.barh(table.index, table["AUPRC"], xerr=table["AUPRC_sd"], color=colors, capsize=2)
    for y, (value, sd) in enumerate(zip(table["AUPRC"], table["AUPRC_sd"])):
        ax.text(value + sd + 0.005, y, f"{value:.3f}", va="center", fontsize=8)
    ax.set_xlim(0.3, 1.04)
    ax.set_xlabel("5-fold cross-validated AUPRC (training set only)")
    ax.set_title(f"Model comparison - {checkpoint} checkpoint (red = selected)")
    save(fig, f"model_comparison_{checkpoint}")


def metric_heatmap(table: pd.DataFrame, checkpoint: str) -> None:
    cols = ["AUPRC", "ROC_AUC", "F1", "Recall", "Precision", "Accuracy"]
    data = table.sort_values("AUPRC", ascending=False)[cols]
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    image = ax.imshow(data.values, cmap="Blues", vmin=0.35, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)), [c.replace("_", "-") for c in cols])
    ax.set_yticks(range(len(data)), data.index)
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.8 else "black")
    fig.colorbar(image, ax=ax, fraction=0.035)
    ax.set_title(f"Cross-validated metrics, all models - {checkpoint} (threshold 0.5)")
    save(fig, f"metric_heatmap_{checkpoint}")


def curves(y: np.ndarray, probabilities: dict[str, np.ndarray], checkpoint: str) -> None:
    """Precision-recall and ROC curves on the test set for the top models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    palette = [RED, BLUE, ORANGE, LIGHT_BLUE, "#7B4FB5", GREY]
    for color, (name, p) in zip(palette, probabilities.items()):
        precision, recall, _ = precision_recall_curve(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        style = "--" if "Dummy" in name else "-"
        ax1.plot(recall, precision, style, color=color, lw=1.6, label=name)
        ax2.plot(fpr, tpr, style, color=color, lw=1.6, label=name)
    ax1.set_xlabel("recall (dropouts caught)")
    ax1.set_ylabel("precision (flags that are real)")
    ax1.set_title("Precision-recall curve (test set)")
    ax1.set_ylim(0.3, 1.02)
    ax2.plot([0, 1], [0, 1], color="black", lw=0.6, ls=":")
    ax2.set_xlabel("false positive rate")
    ax2.set_ylabel("true positive rate")
    ax2.set_title("ROC curve (test set)")
    ax1.legend(fontsize=8, loc="lower left")
    save(fig, f"pr_roc_{checkpoint}")


def confusion_matrix(cm: dict, checkpoint: str, threshold: float) -> None:
    grid = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(grid, cmap="Blues")
    ax.grid(False)
    labels = [["correct\nnon-dropout", "false alarm"], ["missed\ndropout", "dropout\ncaught"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{grid[i, j]}\n{labels[i][j]}", ha="center", va="center", fontsize=10,
                    color="white" if grid[i, j] > grid.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Graduate", "Dropout"])
    ax.set_yticks([0, 1], ["Graduate", "Dropout"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(f"Confusion matrix - {checkpoint} (threshold {threshold:.3f})")
    save(fig, f"confusion_{checkpoint}")


def reliability(rows_raw: list[dict], rows_cal: list[dict], checkpoint: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for rows, color, label in ((rows_raw, GREY, "uncalibrated"), (rows_cal, BLUE, "isotonic calibrated")):
        ax.plot([r["predicted"] for r in rows], [r["actual"] for r in rows], "o-", color=color, label=label)
    ax.set_xlabel("mean predicted dropout risk")
    ax.set_ylabel("observed dropout rate")
    ax.set_title(f"Calibration (reliability) - {checkpoint}")
    ax.legend(loc="upper left")
    save(fig, f"calibration_{checkpoint}")


def threshold_curve(y: np.ndarray, p: np.ndarray, threshold: float, checkpoint: str) -> None:
    """Precision / recall / F1 against the cutoff, on out-of-fold training scores."""
    precision, recall, cut = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(cut, precision[:-1], color=BLUE, label="precision")
    ax.plot(cut, recall[:-1], color=RED, label="recall")
    ax.plot(cut, f1, color="black", lw=1.2, label="F1")
    ax.axvline(threshold, color=ORANGE, ls="--", label=f"chosen threshold {threshold:.3f}")
    ax.set_xlabel("decision threshold (calibrated dropout risk)")
    ax.set_ylabel("score")
    ax.set_title(f"Threshold selection on out-of-fold predictions - {checkpoint}")
    ax.legend(loc="lower left")
    save(fig, f"threshold_{checkpoint}")


def tier_chart(test_rows: list[dict], enrolled_rows: list[dict], checkpoint: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    names = [r["tier"] for r in test_rows]
    ax1.bar(names, [r["n"] for r in test_rows], color=[TIER_COLORS[n] for n in names])
    for i, r in enumerate(test_rows):
        ax1.text(i, r["n"] + 5, f"{r['n']} students\n{100 * r['actual_dropout_rate']:.1f}% dropped out",
                 ha="center", fontsize=8.5)
    ax1.set_ylim(0, max(r["n"] for r in test_rows) * 1.3)
    ax1.set_title("Test set: tier size and real dropout rate")
    ax2.bar(names, [r["n"] for r in enrolled_rows], color=[TIER_COLORS[n] for n in names])
    for i, r in enumerate(enrolled_rows):
        ax2.text(i, r["n"] + 5, f"{r['n']} ({100 * r['share']:.0f}%)", ha="center", fontsize=8.5)
    ax2.set_ylim(0, max(r["n"] for r in enrolled_rows) * 1.3)
    ax2.set_title("Currently enrolled students (no outcome yet)")
    for ax in (ax1, ax2):
        ax.set_ylabel("students")
    fig.suptitle(f"Risk tiers - Low < 0.20 <= Review < 0.80 <= High ({checkpoint})", fontweight="bold")
    save(fig, f"tiers_{checkpoint}")


def checkpoint_comparison(results: dict) -> None:
    metrics = ["AUPRC", "ROC_AUC", "Precision", "Recall", "F1"]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.38
    x = np.arange(len(metrics))
    for offset, (checkpoint, color) in zip((-width / 2, width / 2), (("sem1", LIGHT_BLUE), ("sem2", BLUE))):
        test = results[checkpoint]["test"]
        values = [test["metrics"][m] for m in metrics]
        low = [values[i] - test["ci"][m][0] for i, m in enumerate(metrics)]
        high = [test["ci"][m][1] - values[i] for i, m in enumerate(metrics)]
        ax.bar(x + offset, values, width, yerr=[low, high], capsize=3, color=color,
               label=f"{checkpoint}: {results[checkpoint]['selected']}")
        for xi, v in zip(x + offset, values):
            ax.text(xi, 0.52, f"{v:.3f}", ha="center", rotation=90, color="white", fontsize=8)
    ax.set_xticks(x, [m.replace("_", "-") for m in metrics])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("test-set score (95% bootstrap CI)")
    ax.set_title("Early (sem1) vs later (sem2) prediction point")
    ax.legend(loc="lower right")
    save(fig, "checkpoint_comparison")
