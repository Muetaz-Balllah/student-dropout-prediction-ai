# Research notebooks

> **Where things are now.** These notebooks are the team's research record. The production
> pipeline that the API uses is the `ml/` package (`python -m ml.train`), which re-implements the
> v2 method below (binary Dropout vs Graduate, two checkpoints, CV-only selection, isotonic
> calibration, F1 threshold, bootstrap CIs) and extends it to 16 algorithms + 2 ensembles.
> Its results are in `reports/results/training_results.json` and `reports/figures/`.
>
> | Notebook | What it is |
> |---|---|
> | **`00_learn_ml_step_by_step.ipynb`** | **Start here if you are new to ML.** Walks through the whole project from EDA to the deployed model, with runnable examples. |
> | `01_dropout_model_v1.ipynb` | First model (3-class, SMOTE). Kept to show the problems fixed in v2. |
> | `02_dropout_model_v2_combined.ipynb` | Leakage-free v2: 5 models, both checkpoints. |
> | `03_training_explanation_{en,ar}.ipynb` | Walk-through of the LightGBM / CatBoost scripts (since merged into `ml/`). |
>
> The file names in the text below refer to the notebooks' original location in `models/`.

---

## Student Dropout Risk Models (v2 notebook write-up)

Two models that estimate how likely a university student is to drop out, one usable at the **end of the 1st semester** and one at the **end of the 2nd semester**. This README is meant to be enough on its own: read it and you should understand what the models do, how they were built, how good they are, and where not to trust them.

The numbers below come from the executed notebooks (`dropout_model_v2_*.ipynb`, random seed 42).

---

## The short version

- **What they predict:** the probability that a student ends up as a **Dropout** rather than a **Graduate**, based on their enrollment data and first-year academic record.
- **How well:** on 726 held-out students, the 2nd-semester model gets an AUPRC of **0.970** and catches 258 of 284 dropouts (26 missed, 26 false alarms). The 1st-semester model gets **0.949** and catches 245 of 284 (39 missed, 38 false alarms). A model that knows nothing scores 0.391.
- **Which algorithms:** five were compared (Logistic Regression, Random Forest, XGBoost, CatBoost, SVM). They finish **within noise of each other**, so the choice of algorithm barely matters. The 2nd-semester model is XGBoost and the 1st-semester model is CatBoost, but that was decided by a lead of less than a third of a standard deviation.
- **What actually drives predictions:** how many course units the student has passed so far. Nothing else comes close.
- **What to be careful about:** the "Enrolled" students have no known outcome, so their scores can't be checked. Two financial fields may be recorded *after* trouble starts. And the split is random, not by year, so real-world performance on a future cohort may be lower than the test numbers. Details are in [Things to know before trusting it](#things-to-know-before-trusting-it).

---

## What's in the folder

| File | What it is |
|---|---|
| `dropout_model_v2_combined.ipynb` | Both checkpoints in one notebook, with a side-by-side comparison at the end. Start here. |
| `dropout_model_v2_sem2.ipynb`, `dropout_model_v2_sem1.ipynb` | The same pipeline as one notebook per checkpoint. Results match the combined notebook. |
| `dropout_risk_model_sem2.joblib` | The saved 2nd-semester model (see [Using the saved models](#using-the-saved-models)). |
| `dropout_risk_model_sem1.joblib` | The saved 1st-semester model. |

Data source: the UCI dataset *Predict Students' Dropout and Academic Success* (Realinho, Vieira Martins, Machado & Baptista, 2021), https://doi.org/10.24432/C5MC89.

---

## The data

4,424 students, 36 features, no missing values, no duplicate rows. Each student has one of three outcomes:

| Outcome | Students | Share |
|---|---|---|
| Graduate | 2,209 | 49.9% |
| Dropout | 1,421 | 32.1% |
| Enrolled | 794 | 17.9% |

The features cover demographics, how and where the student was admitted, parents' education and occupation, financial status (`Debtor`, `Tuition fees up to date`, `Scholarship holder`), six performance fields per semester (units enrolled, evaluated, approved, grade and so on), and three national economic indicators.

**"Enrolled" is treated as unlabeled.** These students were, as far as I understand the UCI documentation, still enrolled at the end of the normal course length, so their final outcome is unknown. I have not verified that wording against the source. They are never used for training or testing; the finished model is simply run on them at the end as if they were new students.

---

## How the problem is set up

- **Target:** Dropout = 1 (the at-risk class), Graduate = 0. Precision, recall and AUPRC all describe Dropout.
- **Two checkpoints, two models.** The 2nd-semester model uses all 36 features. The 1st-semester model drops the six 2nd-semester columns and uses 30. Each has its own threshold and risk tiers, so a student should be scored with the model that matches the data available for them.
- **Split:** the 3,630 students with a known outcome are split once, 80/20, stratified: 2,904 for training and 726 for testing (284 dropouts, 39.1%). Both checkpoints use the same split.
- **The test set is used once per model,** at the very end. Every choice before that (which algorithm, which settings, which threshold) is made with 5-fold cross-validation on the training 80%.

---

## How the models were built

1. **Baselines first.** A "know-nothing" Dummy model and a Logistic Regression, then Random Forest, XGBoost, CatBoost and SVM, all with default settings.
2. **Light tuning.** A random search over 12 settings per model, scored on AUPRC inside the cross-validation folds. Tuning changed cross-validated scores by 0.003 or less (usually about 0.001), so it barely mattered.
3. **Pick the best by cross-validated AUPRC.** This is the only selection rule; the test set plays no part.
4. **Check whether resampling helps.** No resampling vs class weights vs SMOTE-NC, all inside the folds. It doesn't (below).
5. **Calibrate.** Isotonic calibration so that a score of 0.7 means roughly "70% of students like this dropped out".
6. **Choose a threshold.** The score above which a student is flagged. It is set to maximise the Dropout F1 on out-of-fold predictions, which treats a missed dropout and a false alarm as equally bad. That was the team's choice.
7. **Test once.** The calibrated model is fitted on the full training set and scored on the test set. Confidence intervals come from re-sampling the test rows 1,000 times.
8. **Score the Enrolled students** with the same model and tiers.

Preprocessing sits inside each pipeline so nothing is fitted on validation data. Tree models (Random Forest, XGBoost) get the raw category codes. CatBoost gets the raw codes plus a list of which 17 columns are categorical. Logistic Regression and SVM get scaled numbers and one-hot encoded categories, with categories under 20 students grouped together.

---

## Which algorithm is best?

Cross-validated AUPRC (mean ± spread across the 5 folds), after tuning:

| Model | 2nd-semester | 1st-semester |
|---|---|---|
| Dummy (knows nothing) | 0.3915 | 0.3915 |
| Logistic Regression | 0.9443 ± 0.0036 | 0.9277 ± 0.0039 |
| Random Forest | 0.9439 ± 0.0083 | 0.9257 ± 0.0071 |
| XGBoost | **0.9470** ± 0.0071 | 0.9291 ± 0.0078 |
| CatBoost | 0.9449 ± 0.0076 | **0.9305** ± 0.0081 |
| SVM | 0.9443 ± 0.0072 | 0.9286 ± 0.0078 |

The gaps between the five real models are smaller than the fold-to-fold spread. That is a tie. The winners (XGBoost, then CatBoost) lead the runner-up by 0.30 and 0.17 standard deviations respectively, which is not evidence that they are better.

Two things follow from this:

- **A plain Logistic Regression is as good as anything else here.** The tree models are not justified by accuracy. If interpretability or simplicity matter more than following the original plan, Logistic Regression is a defensible choice.
- **The ceiling comes from the data, not the algorithm.** Adding more algorithms is unlikely to help. One student-record feature, units approved in semester 2, already gets a simple logistic regression to a ROC-AUC of about 0.89 in an earlier check.

**One thing a reader will notice:** on the held-out test set, the SVM scores highest for both checkpoints (AUPRC 0.979 and 0.953, against 0.970 and 0.949 for the chosen models). That is not a reason to switch. Those differences are inside the test-set confidence intervals (about ±0.012 to ±0.017), and choosing a model *because* it did best on the test set would use up the one honest check the project has.

**Resampling doesn't help.** Cross-validated AUPRC for the best tree model (XGBoost) with no resampling, class weights and SMOTE-NC: 0.947 / 0.946 / 0.946 (2nd semester) and 0.929 / 0.928 / 0.929 (1st semester). The imbalance is only 39:61, so this is unsurprising.

---

## The two deployed models

| | 2nd-semester model | 1st-semester model |
|---|---|---|
| Features | 36 | 30 |
| Algorithm | XGBoost + isotonic calibration | CatBoost + isotonic calibration |
| Key settings | 400 trees, depth 6, learning rate 0.03, subsample 0.85, min child weight 5, L2 = 10 | 250 iterations, depth 8, learning rate 0.05, L2 = 10 |
| Flag threshold | 0.438 | 0.424 |
| Risk tiers | Low < 0.20, Review 0.20 to 0.80, High ≥ 0.80 | same |

### Test-set performance (726 students, 284 dropouts; 95% intervals in brackets)

| | 2nd-semester | 1st-semester |
|---|---|---|
| **AUPRC** | **0.970** (0.957–0.981) | **0.949** (0.931–0.965) |
| ROC-AUC | 0.972 (0.957–0.984) | 0.955 (0.937–0.971) |
| Precision | 0.909 (0.873–0.940) | 0.866 (0.825–0.907) |
| Recall | 0.909 (0.874–0.941) | 0.863 (0.824–0.900) |
| F1 | 0.909 (0.883–0.930) | 0.864 (0.834–0.893) |
| Brier score (lower is better) | 0.054 | 0.074 |
| Dropouts caught / missed | 258 / 26 | 245 / 39 |
| False alarms | 26 | 38 |

**Use the cross-validated AUPRC (0.947 and about 0.93) as the conservative figure.** Every real model scores roughly 2 to 3 points higher on this test split than in cross-validation (the do-nothing baseline doesn't move), which suggests this particular split is favourable.

**The cost of predicting early** is about 0.017 AUPRC in cross-validation and 0.022 on the test set. Most of the practical cost shows up as extra false alarms (38 vs 26) and 13 more missed dropouts.

### Risk tiers

The tiers are the easier thing to hand to an advisor than a raw probability. On the test set:

| Tier | 2nd-semester: students | actually dropped out | 1st-semester: students | actually dropped out |
|---|---|---|---|---|
| Low | 360 (50%) | 3.1% | 351 (48%) | 4.8% |
| Review | 139 (19%) | 34.5% | 142 (20%) | 31.7% |
| High | 227 (31%) | 99.1% | 233 (32%) | 95.3% |

Low almost never drops out, High almost always does, and **Review is the genuinely uncertain group**. That is the group for a human advisor. The flag threshold (0.438 / 0.424) sits inside the Review band, so some Review students are flagged and some are not.

---

## What drives the predictions

Top features by average SHAP impact (a measure of how much each feature moves a prediction):

| Rank | 2nd-semester model | 1st-semester model |
|---|---|---|
| 1 | Units approved, 2nd semester (1.53) | Units approved, 1st semester (1.77) |
| 2 | Units approved, 1st semester (0.65) | Tuition fees up to date (0.52) |
| 3 | Tuition fees up to date (0.37) | Grade, 1st semester (0.42) |
| 4 | Grade, 2nd semester (0.33) | Units enrolled, 1st semester (0.33) |
| 5 | Scholarship holder (0.25) | Course (0.31) |

The first feature is at least twice as important as the second (2.3x and 3.4x), and passing courses dominates everything. That matches the data dictionary, and it matches the raw data: 51% of dropouts have **zero** approved units in semester 2 (vs 3% of graduates), and 40% have zero after semester 1 (vs 3.5%). On average, students who graduate pass about 6.2 units per semester; students who drop out pass 2.6 in semester 1 and 1.9 in semester 2.

**Caveat:** SHAP was computed on XGBoost, the better of Random Forest and XGBoost, not on the deployed 1st-semester CatBoost model. The rankings are almost certainly similar since the models agree so closely, but I haven't checked that.

---

## Things to know before trusting it

1. **The Enrolled scores are not predictions of an outcome.** No one knows what happened to those students, so nothing about them can be scored as right or wrong. A score means "this profile looks more like past dropouts (or past graduates)". About 43% (2nd-semester model) and 48% (1st-semester model) of them land in Review, against about 19% of the test set, which is what you would expect for an in-between group. Report them as risk tiers, not as "X% will drop out".

2. **Two financial fields have unknown timing.** `Tuition fees up to date` and `Debtor` may be updated *after* a student starts failing or leaves, in which case the model would be leaning on information it won't have in real use. Removing both costs about 0.9 AUPRC points (2nd semester, 0.947 to 0.938) and 1.5 points (1st semester, 0.929 to 0.914). It's a modest dependence, but it is the most important thing to confirm with whoever owns the data. These checks used XGBoost, not the deployed 1st-semester model.

3. **The split is random, not by year.** There is no cohort-year column, and the economic indicators probably encode the year, so the same cohorts appear in training and test. Performance on a genuinely future cohort could be worse.

4. **"Early" isn't very early.** Even after semester 1, about 40% of dropouts already have no approved units at all. The 1st-semester model is partly flagging students who are already visibly failing.

5. **Calibration is decent, not perfect.** The 2nd-semester model over-predicts risk for students it scores at 5–20% (predicted 10.5%, actual 3.8%, 183 students). The 1st-semester model over-predicts in the 40–60% band (predicted 48%, actual 32%, but only 31 students). For the 1st-semester model, isotonic calibration made the out-of-fold Brier score slightly worse (0.0863 to 0.0876), so calibration there is not clearly helping.

6. **The chosen algorithms are essentially arbitrary.** See [Which algorithm is best?](#which-algorithm-is-best). If a re-run picks a different winner, that is normal, not a bug.

7. **The confidence intervals show sampling noise, not everything.** They reflect how much the numbers would move with a different set of 726 students. They don't cover the split being favourable or the data being from a single institution.

---

## Using the saved models

Each `.joblib` file is one saved Python dictionary. It holds the calibrated model, the flag threshold, the tier cut-offs, the exact list of feature columns (in order), and the library versions it was built with. Load it once at startup:

```python
import joblib

art = joblib.load("dropout_risk_model_sem2.joblib")
p = art["model"].predict_proba(students[art["features"]])[:, 1]   # calibrated dropout risk, 0 to 1
flagged = p >= art["threshold"]
tier = ["Low" if x < art["tier_cutoffs"]["low"] else "High" if x >= art["tier_cutoffs"]["high"] else "Review" for x in p]
```

Things to know:

- **Column names must match the CSV** (`Mother's qualification`, `Curricular units 1st sem (approved)`), not the data dictionary's underscore names. The notebooks define `standardize_columns` and `predict_risk` (Section 12) that translate and check this. They live inside the notebook, so copy them into your own code if you need them.
- **Pick the model that matches the data you have.** Use the 2nd-semester model only if all six 2nd-semester fields are present; otherwise use the 1st-semester model. Nothing switches automatically.
- **You need the same libraries installed to load them:** the 2nd-semester file needs XGBoost, the 1st-semester file needs CatBoost, and both need scikit-learn. They were built with scikit-learn 1.8.0, XGBoost 3.4.1 and CatBoost 1.2.10. If versions differ, re-run the notebook to regenerate the files.

---

## Re-running the notebooks

```
pip install scikit-learn xgboost catboost shap imbalanced-learn joblib matplotlib pandas jupyter
```

- **Data path:** the combined notebook looks for `../data/raw/students_dropout_academic_success.csv` (one folder up from the notebook). The two separate notebooks look for the CSV in the same folder as the notebook. Edit `DATA_PATH` in the config cell if yours differs.
- **Time:** about 5 minutes per checkpoint notebook and roughly 10 to 15 for the combined one, on the single CPU core I ran them on. Your machine will differ. SVM is the slow part, because its probability estimates run a nested cross-validation.
- **Settings** are all in the config cell:

| Setting | What it does |
|---|---|
| `CHECKPOINTS` | Which models to build (`"sem2"`, `"sem1"`). Combined notebook only. |
| `DROP_FINANCIAL` | `True` removes `Debtor` and `Tuition fees up to date` from every model. |
| `N_ITER` | How many settings the random search tries per model (default 12). |
| `LOW_CUT`, `HIGH_CUT` | The tier boundaries (default 0.20 and 0.80). |
| `RANDOM_STATE` | Seed for the split and all randomness (42). |

Two design choices worth knowing about if you edit the code: `ALL_CATS` is a tuple on purpose (CatBoost fails scikit-learn's cloning check if it is a list), and CatBoost and SVM are left out of the resampling comparison and the SHAP section, because I didn't verify that SMOTE-NC's output is compatible with CatBoost's categorical handling, and SVM has no tree explainer.

---

## Why this is version 2

The first notebook had four problems, each checked by re-running its code:

- **SMOTE was applied before cross-validation,** so synthetic copies of rows leaked between folds. The cross-validated macro-F1 read 0.861; with SMOTE inside the folds it was 0.718, and the real test score was 0.695.
- **The tuned pipeline was no better than a plain Random Forest** (76.3% vs 76.7% accuracy on the 3-class problem), and the headline "91% accuracy" was for an easier two-class version of the task.
- **SMOTE was run on one-hot columns,** producing fractional values in yes/no fields.
- **Probabilities were overconfident,** and the "Enrolled" predictions were presented as findings although they can't be verified.

Version 2 fixes each of these, adds the baselines and calibration the Action Plan asks for, and builds both checkpoints.

---

## Quick glossary

- **AUPRC:** how well the model ranks real dropouts above non-dropouts, focused on the Dropout class. A model that knows nothing scores the dropout rate (0.39 here); 1.0 is perfect.
- **Precision / recall / F1:** of the students flagged, the share who really dropped out (precision); of the real dropouts, the share flagged (recall); and the balance between them (F1).
- **Threshold:** the risk score above which a student is flagged.
- **Calibration:** whether "70% risk" really means about 70% of such students dropped out.
- **Tiers:** Low / Review / High groups of the risk score. Review means "not sure, ask a person".
- **Cross-validation:** repeatedly training on part of the training data and checking on the rest, to choose a model without touching the test set.
- **SHAP:** a way of measuring how much each feature pushed a prediction up or down.
- **Data leakage:** information from the checking data sneaking into training, which makes scores look better than they are.
