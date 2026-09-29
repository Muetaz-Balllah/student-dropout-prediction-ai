"""Exploratory data analysis: summary numbers and the EDA figures.

Owner: Mohammed Elkharraz (main) / Abdulqadir (visualizations)

Run on its own with ``python -m ml.eda``; ``python -m ml.train`` also calls it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.config import RESULTS_DIR, TARGET_COLUMN
from ml.data import audit, load_raw
from ml.plotstyle import BLUE, GREEN, GREY, OUTCOME_COLORS, RED, plt, save

ORDER = ["Dropout", "Enrolled", "Graduate"]
APPROVED_1 = "Curricular units 1st sem (approved)"
APPROVED_2 = "Curricular units 2nd sem (approved)"
GRADE_1 = "Curricular units 1st sem (grade)"
GRADE_2 = "Curricular units 2nd sem (grade)"


def class_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET_COLUMN].value_counts().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(counts.index, counts.values, color=[OUTCOME_COLORS[k] for k in counts.index])
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 30,
                f"{value:,}\n({100 * value / counts.sum():.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_ylabel("students")
    ax.set_title("Outcome distribution (4,424 students)")
    save(fig, "eda_class_distribution")


def approved_units(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, column, title in ((axes[0], APPROVED_1, "1st semester"), (axes[1], APPROVED_2, "2nd semester")):
        data = [df.loc[df[TARGET_COLUMN] == k, column] for k in ORDER]
        parts = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
        ax.set_xticks(range(1, 4), ORDER)
        for patch, key in zip(parts["boxes"], ORDER):
            patch.set_facecolor(OUTCOME_COLORS[key])
            patch.set_alpha(0.75)
        for median in parts["medians"]:
            median.set_color("black")
        ax.set_title(f"Units approved - {title}")
    axes[0].set_ylabel("curricular units approved")
    save(fig, "eda_approved_units")


def zero_approved(df: pd.DataFrame) -> dict:
    out = {}
    for column, key in ((APPROVED_1, "sem1"), (APPROVED_2, "sem2")):
        out[key] = {k: round(float((df.loc[df[TARGET_COLUMN] == k, column] == 0).mean()), 4) for k in ORDER}
    return out


def grades(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    bins = np.linspace(0, 20, 41)
    for ax, column, title in ((axes[0], GRADE_1, "1st semester"), (axes[1], GRADE_2, "2nd semester")):
        for key in ("Graduate", "Dropout"):
            ax.hist(df.loc[df[TARGET_COLUMN] == key, column], bins=bins, alpha=0.6,
                    color=OUTCOME_COLORS[key], label=key, density=True)
        ax.set_title(f"Average grade - {title}")
        ax.set_xlabel("grade (0-20)")
    axes[0].set_ylabel("density")
    axes[0].legend()
    save(fig, "eda_grades")


def rate_by_flag(df: pd.DataFrame) -> dict:
    flags = {"Tuition fees up to date": ("No", "Yes"), "Debtor": ("No", "Yes"),
             "Scholarship holder": ("No", "Yes"), "Gender": ("Female", "Male"),
             "Displaced": ("No", "Yes"), "Daytime/evening attendance": ("Evening", "Daytime")}
    rates = {}
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
    for ax, (column, labels) in zip(axes.ravel(), flags.items()):
        share = df.groupby(column)[TARGET_COLUMN].apply(lambda s: (s == "Dropout").mean())
        rates[column] = {labels[int(k)]: round(float(v), 4) for k, v in share.items()}
        bars = ax.bar([labels[int(k)] for k in share.index], share.values, color=[GREY, BLUE])
        for bar, value in zip(bars, share.values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{100 * value:.0f}%", ha="center", fontsize=9)
        ax.set_title(column, fontsize=10)
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("dropout rate")
    fig.suptitle("Dropout rate by student attribute", fontweight="bold")
    save(fig, "eda_dropout_rate_by_flag")
    return rates


def age(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(17, 62, 2)
    for key in ORDER:
        ax.hist(df.loc[df[TARGET_COLUMN] == key, "Age at enrollment"], bins=bins, alpha=0.55,
                color=OUTCOME_COLORS[key], label=key)
    ax.set_xlabel("age at enrollment")
    ax.set_ylabel("students")
    ax.set_title("Age at enrollment by outcome")
    ax.legend()
    save(fig, "eda_age")


def course_rates(df: pd.DataFrame) -> None:
    table = df.groupby("Course")[TARGET_COLUMN].agg(
        n="size", rate=lambda s: (s == "Dropout").mean()).sort_values("rate")
    table = table[table["n"] >= 30]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    colors = [RED if r > 0.4 else (GREY if r > 0.25 else GREEN) for r in table["rate"]]
    ax.barh([f"course {int(c)} (n={n})" for c, n in zip(table.index, table["n"])], table["rate"], color=colors)
    ax.axvline((df[TARGET_COLUMN] == "Dropout").mean(), color="black", ls="--", lw=1, label="overall rate")
    ax.set_xlabel("dropout rate")
    ax.set_title("Dropout rate by degree course (courses with 30+ students)")
    ax.legend(loc="lower right")
    save(fig, "eda_course_rates")


def correlations(df: pd.DataFrame) -> dict:
    labeled = df[df[TARGET_COLUMN] != "Enrolled"].copy()
    labeled["dropout"] = (labeled[TARGET_COLUMN] == "Dropout").astype(int)
    corr = labeled.drop(columns=TARGET_COLUMN).corr(numeric_only=True)["dropout"].drop("dropout")
    top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:15]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top.index[::-1], top.values[::-1], color=[RED if v > 0 else BLUE for v in top.values[::-1]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("correlation with dropout (Dropout=1, Graduate=0)")
    ax.set_title("Top 15 features by correlation with dropout")
    save(fig, "eda_target_correlation")

    heat_cols = list(top.index[:12])
    matrix = labeled[heat_cols + ["dropout"]].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    short = [c.replace("Curricular units ", "CU ").replace(" sem ", " ") for c in matrix.columns]
    ax.set_xticks(range(len(short)), short, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(short)), short, fontsize=8)
    ax.grid(False)
    for i in range(len(short)):
        for j in range(len(short)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(matrix.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(image, ax=ax, fraction=0.04)
    ax.set_title("Correlation heatmap - strongest dropout predictors")
    save(fig, "eda_correlation_heatmap")
    return {k: round(float(v), 4) for k, v in top.items()}


def run() -> dict:
    df = load_raw()
    class_distribution(df)
    approved_units(df)
    grades(df)
    age(df)
    course_rates(df)
    summary = audit(df)
    summary["zero_approved_share"] = zero_approved(df)
    summary["dropout_rate_by_flag"] = rate_by_flag(df)
    summary["top_correlations"] = correlations(df)
    means = df.groupby(TARGET_COLUMN)[[APPROVED_1, APPROVED_2, GRADE_1, GRADE_2, "Age at enrollment",
                                       "Admission grade"]].mean().round(2)
    summary["means_by_outcome"] = {k: means.loc[k].to_dict() for k in means.index}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"EDA figures and summary written ({summary['rows']} rows).")
    return summary


if __name__ == "__main__":
    run()
