"""Draw the workflow and system-architecture diagrams used in the report and slides.

    python reports/make_diagrams.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from ml.plotstyle import BLUE, GREEN, GREY, LIGHT_BLUE, ORANGE, plt, save  # noqa: E402

PALE = "#DEE5FA"


def box(ax, x, y, w, h, title, body="", color=BLUE, fill=PALE, title_size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=color, lw=1.6))
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=title_size,
            fontweight="bold", color=color)
    if body:
        ax.text(x + w / 2, y + h - 0.45, body, ha="center", va="top", fontsize=7.6, color="#222222",
                linespacing=1.35)


def arrow(ax, a, b, color=GREY, text="", style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=color, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.08, text, ha="center", fontsize=7, color=color)


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.grid(False)
    return fig, ax


def workflow():
    fig, ax = canvas(11, 4.4)
    steps = [
        ("1. Data", "UCI dataset\n4,424 students\n36 features\naudit: 0 missing,\n0 duplicates"),
        ("2. Framing", "Dropout=1 vs\nGraduate=0\nEnrolled held out\n2 prediction points:\nsem1 / sem2"),
        ("3. Split", "stratified 80/20\n2,904 train\n726 test\n(test locked\nuntil the end)"),
        ("4. EDA", "distributions,\ncorrelations,\ndropout rates\nby attribute"),
        ("5. Train", "16 algorithms\n+ 2 ensembles\nrandom search\n5-fold CV\n(AUPRC)"),
    ]
    steps2 = [
        ("6. Select", "best CV AUPRC\nvs Dummy\nbaseline"),
        ("7. Calibrate", "isotonic\ncalibration\nthreshold = max F1\non out-of-fold"),
        ("8. Test once", "AUPRC, ROC-AUC,\nprecision, recall,\nF1, Brier\n95% bootstrap CI"),
        ("9. Explain", "SHAP global +\nper-student\ntop-3 factors"),
        ("10. Deploy", "joblib artifact\nFastAPI + React\nLLM advisory\nreport"),
    ]
    w, h = 1.9, 1.6
    for i, (t, b) in enumerate(steps):
        x = 0.25 + i * 2.15
        box(ax, x, 2.45, w, h, t, b)
        if i < 4:
            arrow(ax, (x + w, 3.25), (x + 2.15, 3.25), BLUE)
    for i, (t, b) in enumerate(steps2):
        x = 0.25 + (4 - i) * 2.15
        box(ax, x, 0.25, w, h, t, b, color=GREEN if i == 4 else BLUE, fill="#E4F4EC" if i == 4 else PALE)
        if i < 4:
            arrow(ax, (x, 1.05), (x - 0.25, 1.05), BLUE)
    arrow(ax, (0.25 + 4 * 2.15 + w / 2, 2.45), (0.25 + 4 * 2.15 + w / 2, 1.85), BLUE)
    ax.text(5.5, 4.28, "End-to-end ML workflow (run with `python -m ml.train`)", ha="center",
            fontsize=11, fontweight="bold", color=BLUE)
    save(fig, "diagram_workflow")


def system():
    fig, ax = canvas(11, 5.6)
    box(ax, 0.3, 3.2, 2.4, 1.7, "Advisor (browser)",
        "React + Vite web app\nEnglish / Arabic (RTL)\nsingle student form\nCSV / Excel batch upload",
        color=ORANGE, fill="#FCEBDD")
    box(ax, 3.4, 1.2, 3.8, 3.7, "FastAPI backend", "", color=BLUE)
    endpoints = ["GET  /health", "POST /dropout-prediction/predict", "POST /dropout-prediction/predict-batch",
                 "POST /predict  (score + SHAP)", "POST /report   (score + SHAP + LLM)"]
    for i, e in enumerate(endpoints):
        ax.text(3.6, 4.4 - i * 0.3, e, fontsize=7.8, family="monospace")
    box(ax, 3.6, 1.35, 1.6, 1.3, "Pydantic", "36-field schema\ntype + range\nvalidation",
        color=GREY, fill="white", title_size=8.5)
    box(ax, 5.4, 1.35, 1.6, 1.3, "Predictor", "Arabic risk level\nprobability\ntop-3 factors",
        color=GREY, fill="white", title_size=8.5)
    box(ax, 8.0, 3.2, 2.7, 1.7, "LLM service",
        "Groq / OpenAI / Ollama\nprompt = score + SHAP only\napproved actions list\nrule-based fallback",
        color="#7B4FB5", fill="#EFE7F8")
    box(ax, 8.0, 1.2, 2.7, 1.6, "Model artifact (joblib)",
        "calibrated best model\ndecision threshold\nfeature list + SHAP model", color=GREEN, fill="#E4F4EC")
    box(ax, 0.3, 0.35, 2.4, 2.3, "Offline training",
        "ml/train.py\n16 models + 2 ensembles\nx 2 prediction points\nEDA + result figures\nreports/results/*.json",
        color=LIGHT_BLUE, fill="#EEF2FD")
    arrow(ax, (2.7, 4.35), (3.4, 4.35), ORANGE, "JSON / file")
    arrow(ax, (3.4, 3.6), (2.7, 3.6), ORANGE, "risk + factors\n+ report")
    arrow(ax, (7.2, 4.05), (8.0, 4.05), "#7B4FB5", "factors")
    arrow(ax, (7.2, 2.0), (8.0, 2.0), GREEN, "predict_proba\n+ SHAP")
    arrow(ax, (2.7, 0.75), (9.35, 1.2), LIGHT_BLUE)
    ax.text(5.6, 0.62, "writes models/dropout_model_sem1/sem2.joblib", ha="center", fontsize=7.5, color=LIGHT_BLUE)
    ax.text(5.5, 5.4, "System design - Early Student Dropout Prediction", ha="center", fontsize=11,
            fontweight="bold", color=BLUE)
    save(fig, "diagram_system")


if __name__ == "__main__":
    workflow()
    system()
