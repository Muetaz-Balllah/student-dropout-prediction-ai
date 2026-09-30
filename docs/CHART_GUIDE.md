# Chart Guide — every figure in the final report, explained

For each chart: **what it shows**, **why we made it**, **how to read it**, **what ours says**, and
**what to say** if asked. Figure numbers match the final report. The charts are regenerated
automatically by `python -m ml.train` (files in `reports/figures/`).

To learn the ideas behind them step by step, run
[`notebooks/00_learn_ml_step_by_step.ipynb`](../notebooks/00_learn_ml_step_by_step.ipynb)
(the "Notebook Part" references below point there).

---

## Diagrams (report section 2)

### Figure 1 — End-to-end ML workflow
![](../reports/figures/diagram_workflow.png)
- **Shows:** the 10 steps from raw data to the deployed model.
- **Why:** gives the instructor the whole method in one picture before the details.
- **Read it:** top row left → right (data, framing, split, EDA, training), then bottom row right → left
  (select, calibrate, test once, explain, deploy).
- **Say:** *"Every step runs from one command, `python -m ml.train`, so the results are reproducible."*

### Figure 2 — System design
![](../reports/figures/diagram_system.png)
- **Shows:** the running system: browser → FastAPI → model file + LLM; offline training writes the model file.
- **Why:** shows how the ML model becomes a usable tool.
- **Say:** *"Training is offline; the API only loads the saved model. The LLM receives only the score and
  three SHAP factors, never the student record."* (Notebook Part 19)

---

## EDA charts (report 3.2) — you know these; here is why each one matters for the model

### Figure 3 — Outcome distribution
![](../reports/figures/eda_class_distribution.png)
- **Shows:** number of Dropout (1,421), Enrolled (794), Graduate (2,209).
- **Why:** decides the **target** and the **metric**. Enrolled has no final outcome → removed
  (Notebook Part 2). Dropout vs Graduate is 39:61 → moderate imbalance → we use AUPRC, precision and
  recall instead of accuracy (Notebook Parts 6–7).

### Figure 4 — Units approved per semester, by outcome (box plots)
![](../reports/figures/eda_approved_units.png)
- **Shows:** how many course units students passed, per semester, split by outcome. Box = middle 50%,
  line = median.
- **Why:** it is the strongest signal in the whole dataset.
- **Ours:** graduates pass ~6 units per semester, dropouts ~2; 40% of dropouts pass zero units in
  semester 1. Later SHAP (Figure 20) confirms the model relies on this most.

### Figure 5 — Average grade per semester (histograms)
![](../reports/figures/eda_grades.png)
- **Shows:** grade distribution (0–20) for graduates (green) and dropouts (red).
- **Ours:** dropouts have a big spike at **0** (no evaluated units at all); graduates cluster at 12–14.

### Figure 6 — Dropout rate by student attribute
![](../reports/figures/eda_dropout_rate_by_flag.png)
- **Shows:** % of students who dropped out, for each yes/no attribute.
- **Ours:** tuition **not** up to date → 87% dropout (vs 25%); debtors 62% (vs 28%); scholarship
  holders 12% (vs 39%); men 45% vs women 25%.
- **Why it matters:** financial columns are strong — which is why we later checked whether the model
  depends on them too much (report 3.1, "financial-field check").

### Figure 7 — Age at enrollment by outcome
![](../reports/figures/eda_age.png)
- **Ours:** most students enrol at 18–20; older entrants drop out more (mean age 26.1 for dropouts vs
  21.8 for graduates).

### Figure 8 — Dropout rate by degree course
![](../reports/figures/eda_course_rates.png)
- **Ours:** dropout varies from under 20% to over 50% depending on the course.
- **Why it matters:** course is a **code** with no order → one-hot encoded for formula-based models
  (Notebook Part 9).

### Figure 9 — Top 15 features by correlation with dropout
![](../reports/figures/eda_target_correlation.png)
- **Shows:** correlation of each feature with the target (Dropout = 1). Blue = higher value → less
  dropout; red = higher value → more dropout.
- **Ours:** units approved sem 2 (−0.65), grade sem 2 (−0.61), units approved sem 1 (−0.55),
  grade sem 1 (−0.52), tuition up to date (−0.44).
- **Limit:** correlation only sees straight-line, one-feature-at-a-time relations; the models can combine
  features.

### Figure 10 — Correlation heatmap of the strongest predictors
![](../reports/figures/eda_correlation_heatmap.png)
- **Shows:** correlations **between** the strongest features (dark red/blue = strong).
- **Why:** semester 1 and semester 2 results are strongly correlated with each other (> 0.7). This
  **collinearity** explains why a linear model's weights can look strange (Notebook Part 5) and why many
  algorithms reach similar scores — they all find the same few strong signals.

---

## Model-comparison charts (report 3.3.1)

### Figure 11 — Cross-validated AUPRC of every model (sem2) ⭐ most important
![](../reports/figures/model_comparison_sem2.png)
- **Shows:** one bar per model = mean AUPRC over 5-fold cross-validation on the training set; black
  error bar = spread across the folds; red = selected; grey = Dummy baseline.
- **Why:** the fair comparison the instructor asked for — same data, same folds, same metric, test set
  untouched (Notebook Parts 7, 8, 10).
- **Ours:** baseline 0.392; winner **Soft Voting Ensemble 0.949**; the top ~12 models lie between 0.941
  and 0.949 with overlapping error bars → **statistical tie**. Naive Bayes (0.859), Decision Tree (0.916)
  and KNN (0.919) are clearly weaker.
- **Say:** *"All real models beat the baseline by far; the best ones are tied, so the ceiling comes from
  the data. We applied our pre-agreed rule: highest CV AUPRC."*

### Figure 12 — All CV metrics for every model (heatmap, sem2)
![](../reports/figures/metric_heatmap_sem2.png)
- **Shows:** each row a model, each column a metric (AUPRC, ROC-AUC, F1, recall, precision, accuracy),
  darker = better. Metrics here use the default 0.5 threshold.
- **Why:** checks that the ranking is not an accident of one metric.
- **Ours:** the same models are strong on every column; the Dummy row shows why accuracy alone
  misleads (0.61 accuracy with 0 recall).

### Figure 13 — Cross-validated AUPRC of every model (sem1)
![](../reports/figures/model_comparison_sem1.png)
- **Same as Figure 11** for the early model (30 features). Winner **Stacking Ensemble 0.933**; every
  model is about 0.015 lower than at sem2 because it knows less (no 2nd-semester data).

---

## Threshold and calibration (report 3.3.2)

### Figure 14 — Precision, recall and F1 against the threshold (sem2)
![](../reports/figures/threshold_sem2.png)
- **Shows:** x = threshold (the probability above which we flag a student). Blue = precision, red =
  recall, black = F1. Orange dashed = our chosen threshold.
- **Why:** turning a probability into a decision needs a cut-off; this shows the trade-off
  (Notebook Part 14).
- **Read it:** moving left flags more students → recall ↑, precision ↓. We picked the top of the F1
  curve, **0.503**, using out-of-fold **training** predictions (never the test set).
- **Say:** *"If the university prefers to miss fewer dropouts, it lowers the threshold — a policy
  choice shown on this chart."*

### Figure 15 — Calibration (reliability diagram, sem2)
![](../reports/figures/calibration_sem2.png)
- **Shows:** x = predicted risk (grouped), y = real dropout rate in that group. Dashed diagonal =
  perfect. Grey = before calibration, blue = after.
- **Why:** advisors read the percentage, so "70%" should mean ~70% (Notebook Part 15).
- **Ours:** close to the diagonal. One known deviation: students predicted at 5–20% dropped out less
  than predicted (3.8% vs 10.8%) — slightly cautious at the low end. Calibration barely changed the
  Brier score (0.073 → 0.074) because the ensemble was already well calibrated.

---

## Final test results (report 3.3.3)

### Figure 16 — Confusion matrix (sem2, threshold 0.503)
![](../reports/figures/confusion_sem2.png)
- **Shows:** the 726 test students by real outcome (rows) and prediction (columns) (Notebook Part 6).
- **Ours:** **251 dropouts caught, 33 missed, 18 false alarms, 424 graduates correctly not flagged**
  → precision 0.933, recall 0.884, accuracy 0.930.

### Figure 17 — Precision-recall and ROC curves (test set)
![](../reports/figures/pr_roc_sem2.png)
- **Shows:** left: precision vs recall for every threshold; right: true-positive vs false-positive
  rate. The dashed line is the baseline (Notebook Part 7).
- **Ours:** the top models' curves lie almost on top of each other (the tie again); the final model's
  test AUPRC is **0.973**, ROC-AUC **0.974**.

### Figure 18 — Early (sem1) vs later (sem2) prediction point
![](../reports/figures/checkpoint_comparison.png)
- **Shows:** test scores of both deployed models with 95% bootstrap confidence intervals
  (Notebook Part 16).
- **Ours:** sem2 is better on every metric (AUPRC 0.973 vs 0.952; precision 0.93 vs 0.86), but sem1
  still gives a useful warning one semester earlier.
- **Say:** *"Predicting earlier costs about 0.02 AUPRC and more false alarms — a trade-off between
  time and accuracy."*

---

## Risk tiers (report 3.3.4)

### Figure 19 — Risk tiers (sem2)
![](../reports/figures/tiers_sem2.png)
- **Shows:** left: test students per tier (Low < 0.20, Review 0.20–0.80, High ≥ 0.80) and how many
  really dropped out; right: the 794 currently enrolled students (no outcome yet, so counts only)
  (Notebook Part 17).
- **Ours:** Low 367 students (2.7% dropped out), Review 128 (35%), High 231 (99%).
- **Say:** *"Review is the uncertain group that goes to a human advisor — that is our human-in-the-loop
  requirement."*

---

## Explainability — SHAP (report 3.3.5)

### Figure 20 — SHAP summary / beeswarm (LightGBM, sem2)
![](../reports/figures/shap_beeswarm_sem2.png)
- **Shows:** one row per feature (most important at the top); one dot per test student. Horizontal
  position = how much that feature pushed this student's risk (right = up, left = down). Colour = the
  feature's value (red = high, blue = low) (Notebook Part 18).
- **Read it:** "Units approved, sem 2": blue dots (few units passed) are far right → high risk; red dots
  (many passed) on the left → low risk.
- **Why:** proves the model uses sensible signals, matching the EDA.

### Figure 21 — Global SHAP importance (CatBoost, sem1)
![](../reports/figures/shap_importance_sem1.png)
- **Shows:** average size of each feature's effect (bigger bar = more important), for the early model.
- **Ours:** units approved sem 1 (1.56) far ahead, then tuition up to date (0.59), grade sem 1, course,
  scholarship.

### Figure 22 — Local explanation of one high-risk student (sem2)
![](../reports/figures/shap_local_sem2.png)
- **Shows:** for **one** student, which features pushed the risk up (red) or down (blue), and by how
  much. The API returns the top 3 of these to the web app and the LLM.
- **Say:** *"This is what the advisor sees: not just a score, but the reasons for it."*

**Caveat to know:** SHAP runs on LightGBM (sem2) / CatBoost (sem1), the strongest single tree models
and members of the ensembles, because SHAP's fast method needs one tree model.

---

## User interface (report 3.4)

### Figures 23–28 — Screenshots of the web app and API
- **23** Batch analysis: KPI cards (high / medium / low counts) and the probability histogram for a
  120-student file.
- **24** Batch view: student list sorted by risk + detail panel (gauge, 3 factors, semester chart, report).
- **25** Single student: 36-field form, gauge, top-3 factors.
- **26** Semester chart and advisory report (rule-based fallback, because no LLM key was set).
- **27** Arabic right-to-left interface.
- **28** FastAPI's automatic API documentation (`/docs`).
- **Note:** the web app colours levels at **40% / 70%** (Low / Medium / High); the report's advisor tiers
  use **20% / 80%** (Low / Review / High). Two different settings — see STUDY_GUIDE section 7.

---

## Charts produced but not in the report

`calibration_sem1`, `confusion_sem1`, `metric_heatmap_sem1`, `pr_roc_sem1`, `threshold_sem1`,
`tiers_sem1`, `shap_beeswarm_sem1`, `shap_local_sem1`, `shap_importance_sem2` — the same charts for the
other prediction point. Useful as backup slides if the instructor asks about the sem1 model.
