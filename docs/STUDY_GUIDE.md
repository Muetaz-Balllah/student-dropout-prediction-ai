# Study Guide — Defending the Maven Dropout Project

A briefing for the team lead (and anyone presenting) before the instructor session.
It explains **what we built, every decision and why, what the final report claims,
and how to answer the hard questions**. No prior knowledge of the code is assumed.

## 0. Start here — learning path (if you are new to machine learning)

This guide assumes the basics. If terms like *training*, *cross-validation* or *AUPRC* are new,
**do these first**:

| Step | What | Time |
|---|---|---|
| 1 | Open [`notebooks/00_learn_ml_step_by_step.ipynb`](../notebooks/00_learn_ml_step_by_step.ipynb) and read it top to bottom. It starts from EDA and builds every concept with small runnable examples: target, sem1 vs sem2, train/test split, training a first model and reading what it learned, confusion matrix, AUPRC, cross-validation, the 16 algorithms, overfitting, ensembles, threshold, calibration, SHAP, and the real saved model. | 1.5–2 h |
| 2 | Read [`docs/CHART_GUIDE.md`](CHART_GUIDE.md): every chart in the report, what it shows, why we made it, how to read it. | 45 min |
| 3 | Come back here: memorise section 4, read section 5, practise section 8 out loud. | 1 h |

Each part of the notebook matches a section below:

| Notebook part | This guide |
|---|---|
| 1–4 (target, sem1/sem2, split) | 5.1–5.3 |
| 5 (training) | 5.7–5.8 |
| 6–7 (metrics, AUPRC) | 5.5 |
| 8 (cross-validation) | 5.4 |
| 9 (preprocessing) | 5.6 |
| 10–12 (algorithms, tuning, ensembles) | 5.7–5.9 |
| 13 (imbalance) | 5.10 |
| 14–15 (threshold, calibration) | 5.11–5.12 |
| 16–17 (final test, tiers) | 5.13–5.15 |
| 18 (SHAP) | 5.16 |
| 19 (saved model, API, LLM) | 3, 5.17 |

To run the notebook: from the project root, `pip install -r backend/requirements.txt jupyter`, then
`jupyter notebook notebooks/00_learn_ml_step_by_step.ipynb`. On GitHub it can be read without running —
all outputs and charts are saved in it.

Then read this guide in this order: sections 1–3 (the story), 4 (numbers to memorise), 5 (every
decision), 8 (likely questions). The rest is reference.

---

## 1. The project in 60 seconds (say this out loud until it is natural)

> Universities usually notice a struggling student only after they have already left.
> We built an early-warning tool for academic advisors. It takes 36 fields about a
> student — admission, background, finances and first-year grades — and estimates the
> probability that the student will **drop out** rather than graduate. It then shows
> the **three factors** that drove that score, using SHAP, and drafts a short advisory
> note with an LLM that is only allowed to use those factors and a fixed list of
> support actions. We trained and compared **16 algorithms plus 2 ensembles** at two
> points in time — after semester 1 and after semester 2 — picked the winner with
> cross-validation, and tested it once on 726 students it had never seen. The
> deployed model catches **251 of 284 dropouts** with **93% precision**. It is decision
> support: uncertain students are sent to a human.

Three things the instructor asked for in the Action Plan review, and where we did them:

| Instructor requirement | What we did |
|---|---|
| Define the prediction point; remove features not available at it | Two models: `sem1` (30 features, no 2nd-semester data) and `sem2` (all 36) |
| Stratified held-out set; handle imbalance | One stratified 80/20 split; tested re-weighting (it did not help) |
| Compare with a baseline; choose threshold with recall, precision, AUPRC, calibration — not accuracy | Dummy baseline; AUPRC for selection; threshold chosen on training folds; isotonic calibration |
| Decision support, human review, constrained LLM | Risk tiers with a "Review" band; LLM limited to SHAP factors + approved actions; banned claims; fallback |

---

## 2. The data (know these numbers)

- **Source:** UCI *Predict Students' Dropout and Academic Success* (Realinho et al., 2021),
  Polytechnic Institute of Portalegre, Portugal. Public, CC BY 4.0.
- **4,424 students, 36 features, 0 missing values, 0 duplicates.**
- **Outcome:** Graduate 2,209 (49.9%), Dropout 1,421 (32.1%), Enrolled 794 (17.9%).
- **Feature groups:** demographic (age, gender, nationality…), socio-economic (parents'
  education/job, debtor, tuition up to date, scholarship), admission (course, application
  mode, grades), academic per semester (units enrolled / evaluated / **approved** / grade),
  macro-economic (unemployment, inflation, GDP).
- All features are numbers, but many are **codes** (e.g. course 9119 = Informatics
  Engineering). Codes have no order, so for some models we one-hot encode them (see 5.6).

**What the EDA showed (report section 3.2):**
- Passing courses is the strongest signal by far. Graduates pass ~6.2 units per semester;
  dropouts 2.6 (sem 1) and 1.9 (sem 2).
- 40% of dropouts pass **zero** units in semester 1 (graduates: 3.5%); 51% in semester 2.
- Tuition not up to date → 87% dropout (vs 25%). Debtors 62% (vs 28%). Scholarship
  holders 12% (vs 39%). Men 45% vs women 25%.
- Strongest correlations with dropout: units approved sem 2 (−0.65), grade sem 2 (−0.61),
  units approved sem 1 (−0.55), grade sem 1 (−0.52), tuition up to date (−0.44).

---

## 3. How the system works (the request path)

```
Advisor (React web app, English/Arabic)
   │  36 fields as JSON, or a CSV/Excel file of many students
   ▼
FastAPI backend (backend/)
   ├─ Pydantic checks every field exists and has the right type   (schemas.py)
   ├─ loads models/dropout_model_sem2.joblib once                 (services/model.py)
   ├─ model.predict_proba → dropout probability
   ├─ SHAP on the LightGBM model → top-3 factors with direction
   └─ /report: sends ONLY score + 3 factors to the LLM            (llm/)
        └─ LLM answer must be JSON, actions from an approved list,
           no banned phrases — otherwise a rule-based report is used
   ▼
Web app shows: gauge, level (Low/Medium/High), 3 factors, semester chart, report
```

Training happens **offline** with one command, `python -m ml.train` (~80 minutes). It
writes the two model files, `reports/results/training_results.json` (every number in the
report) and all figures in `reports/figures/`.

**Where the code lives:**

| Folder | What it does | Main owner |
|---|---|---|
| `ml/data.py` | loads CSV, removes Enrolled, makes the split, defines sem1/sem2 features | Elkharraz |
| `ml/models.py` | the 16 candidate models + 2 ensembles | Elkharraz / Abdulqadir / Qambar |
| `ml/evaluate.py` | cross-validation, tuning, calibration, threshold, bootstrap | Elkharraz / Abdulqadir |
| `ml/train.py` | runs everything, picks the winner, saves the model | Abdulqadir |
| `ml/explain.py` | SHAP charts and top factors | Elkharraz |
| `ml/eda.py`, `ml/figures.py` | all charts in the report | Abdulqadir |
| `backend/` | the API | Hamzah |
| `llm/` | prompts, LLM client, validation, fallback | Qambar |
| `frontend/` | the web app | Darbouk |
| `tests/` | 19 automated tests | Abuain |
| `notebooks/` | earlier research notebooks (v1, v2) | Elkharraz, Qambar |

---

## 4. Numbers to memorise

| | **sem2 model (deployed)** | **sem1 model (early)** |
|---|---|---|
| Features | 36 | 30 |
| Winner | **Soft Voting Ensemble** of LightGBM, XGBoost, Hist Gradient Boosting, CatBoost | **Stacking Ensemble** of CatBoost, Gradient Boosting, LightGBM, XGBoost |
| CV AUPRC (training, 5 folds) | **0.949** | **0.933** |
| Baseline (Dummy) AUPRC | 0.392 | 0.392 |
| Decision threshold | 0.503 | 0.394 |
| **Test AUPRC** (95% CI) | **0.973** (0.960–0.983) | **0.952** (0.934–0.967) |
| Test ROC-AUC | 0.974 | 0.957 |
| Test precision | 0.933 | 0.859 |
| Test recall | 0.884 | 0.877 |
| Test F1 | 0.908 | 0.868 |
| Test accuracy | 0.930 | 0.895 |
| Dropouts caught / missed | **251 / 33** (of 284) | 249 / 35 |
| False alarms | **18** | 41 |
| Top SHAP factor | units approved, sem 2 | units approved, sem 1 |

Split: **2,904 training / 726 test** students; dropout rate **39.1%** in both.

Risk tiers on the test set (sem2): **Low** 367 students, 2.7% dropped out · **Review** 128
students, 35% dropped out · **High** 231 students, 99% dropped out.

Worst models: Gaussian Naive Bayes 0.859, Decision Tree 0.916, KNN 0.919. Everything else
is between 0.941 and 0.949 — **a statistical tie**.

---

## 5. Every decision, and why (the core of the defence)

### 5.1 Why predict Dropout vs Graduate (binary) and drop "Enrolled"?
"Enrolled" students were still studying when the data was collected — their final outcome
is **unknown**. Training on them as a third class teaches the model a label that is not an
outcome. So we removed them from training and testing, and only scored them at the end as
"new students" (their scores cannot be checked, so we report them as tiers, not facts).
*The first notebook (v1) did 3 classes and reached only ~76% accuracy; that was one reason
for switching.*

### 5.2 Why two models (sem1 and sem2)?
The instructor asked us to define **when** the prediction happens. A prediction at the end
of semester 1 cannot use semester-2 grades — they don't exist yet. Using them would be
**data leakage** (the model sees the future). So:
- `sem1`: 30 features, earlier warning, slightly weaker (AUPRC 0.952).
- `sem2`: 36 features, later, stronger (0.973). The web form sends all 36 fields, so the API
  serves `sem2`. `sem1` is saved for earlier screening.
Cost of predicting one semester earlier: ~0.016 CV AUPRC and more false alarms (41 vs 18).

### 5.3 Why one stratified 80/20 split, used once?
- **Stratified** = both parts keep the same dropout rate (39.1%), so the test set is
  representative.
- The **test set is locked** until every choice (model, settings, threshold) is final. If
  you choose a model *because* it did best on the test set, the test score is no longer an
  honest estimate. All choices were made with cross-validation on the training 80%.

### 5.4 What is cross-validation (CV) and why 5 folds?
Split the training data into 5 parts; train on 4, check on the 5th; repeat 5 times; average.
It gives a more stable score than one split and lets us compare models **without touching
the test set**. 5 is the standard trade-off between stability and training time.

### 5.5 Why AUPRC as the main metric, not accuracy?
- **Accuracy** can look good while ignoring the minority class: predicting "nobody drops
  out" is already 61% accurate.
- **Precision** = of the students we flag, how many really drop out (93%).
- **Recall** = of the students who really drop out, how many we flag (88%).
- **F1** = balance of the two.
- **AUPRC** (area under the precision–recall curve, also called average precision) measures
  how well the model **ranks** dropouts above graduates **across all thresholds**, focused on
  the dropout class. A useless model scores the dropout rate (**0.392**, our Dummy); a perfect
  one scores 1.0. The instructor explicitly asked for recall, precision and AUPRC.
- **ROC-AUC** is similar but less sensitive to the minority class; we report it too.
- **Brier score** = average squared error of the probabilities (lower is better); it checks
  whether the probabilities are trustworthy.

### 5.6 Preprocessing: why different handling per model?
- The data needed **no cleaning** (0 missing, 0 duplicates).
- **Tree models** (Random Forest, XGBoost, LightGBM…) split on values directly, so they use
  the raw codes.
- **Linear / distance / neural models** (Logistic Regression, SVM, KNN, MLP, Naive Bayes)
  would read "course 9119 > course 171" as meaningful, which is wrong. So for them the 9
  code columns are **one-hot encoded** (one yes/no column per category; categories with
  fewer than 20 students are grouped as "infrequent") and numbers are **standardised**.
- **CatBoost** is told which columns are categorical and handles them itself.
- All preprocessing lives **inside a scikit-learn Pipeline**, so in cross-validation it is
  fitted on the training folds only — the validation fold never leaks into it.

### 5.7 Why so many models? What are they?
The instructor asked us to train as many as possible, and comparing families shows whether
the choice of algorithm matters. One-line descriptions:

| Model | Idea in one line |
|---|---|
| Dummy | Always predicts the average dropout rate — the "know-nothing" baseline |
| Logistic Regression | Weighted sum of features → probability; simple, interpretable |
| Linear Discriminant Analysis | Finds the straight line that best separates the two groups |
| Gaussian Naive Bayes | Assumes features are independent; very fast, often weak (it was) |
| K-Nearest Neighbours | Looks at the most similar past students |
| Decision Tree | One tree of yes/no questions; easy to read, unstable |
| Random Forest | Hundreds of trees on random subsets, averaged |
| Extra Trees | Like Random Forest with more random splits |
| AdaBoost | Trees added one by one, each focusing on previous mistakes |
| Gradient Boosting | Trees added one by one to fix the remaining error |
| Hist Gradient Boosting | Faster gradient boosting on binned values |
| XGBoost, LightGBM, CatBoost | Industrial-strength gradient boosting libraries |
| SVM | Finds the widest margin between the classes (with a curved kernel) |
| Neural Network (MLP) | Small multi-layer network |
| Soft Voting Ensemble | Averages the probabilities of the 4 best models |
| Stacking Ensemble | A logistic regression learns how much to trust each of the 4 best models |

### 5.8 How was each model tuned?
**Random search**: 12 random combinations of settings per model (e.g. number of trees,
depth, learning rate), each scored with 5-fold CV on AUPRC; the best combination is kept.
The chosen settings are in report Table 7.

### 5.9 Why did the ensemble win, and is it really better?
Averaging several strong, different models smooths out their individual mistakes. **But
be honest**: the winner leads the runner-up by only **0.03 fold standard deviations** —
the top ~12 models are **statistically tied** (0.941–0.949). The ceiling comes from the
**data** (mainly "units approved"), not from the algorithm. Our rule was fixed in advance
("highest CV AUPRC wins"), so we followed it.
*If asked "why not just Logistic Regression then?"* — it is within noise (0.944) and would
be a defensible, more interpretable choice; the ensemble was chosen by the pre-agreed rule
and gives a slightly smoother probability. Saying this shows understanding, not weakness.

### 5.10 Class imbalance: why no SMOTE?
The ratio is 39:61 — only moderate. We tested **class re-weighting** on Logistic Regression
(0.9430 → 0.9424) and LightGBM (0.9477 → 0.9474): no gain. The team's v2 notebook found the
same for SMOTE. The **threshold** handles the precision/recall trade-off instead.
*The v1 notebook applied SMOTE before cross-validation — synthetic rows leaked between
folds and inflated CV macro-F1 to 0.861 while the real test was 0.695. Fixing this was a
key lesson (report Table 14).*

### 5.11 Calibration: what and why?
A model is **calibrated** if "70% risk" really means ~70% of such students drop out. We
applied **isotonic calibration** (fitted with 5-fold CV). **Honest result**: the ensemble
was already well calibrated — out-of-fold Brier 0.073 before, 0.074 after — so calibration
neither helped nor hurt; we kept it so both models share one verified probability scale.
Known deviation (report Figure 15): students scored 5–20% dropped out less than predicted
(3.8% vs 10.8%) — the model is slightly cautious at the low end.

### 5.12 Why threshold 0.503 (and 0.394)?
The probability above which a student is **flagged**. We picked the value that maximises F1
on **out-of-fold training predictions** (never the test set). F1 treats a missed dropout and
a false alarm as equally bad — a team choice. **If the university cares more about not
missing anyone**, we would lower the threshold to raise recall at the cost of more false
alarms; report Figure 14 shows this trade-off.

### 5.13 What do the confidence intervals mean?
We re-sampled the 726 test students 1,000 times (bootstrap) and recomputed each metric. The
95% interval (e.g. AUPRC 0.960–0.983) shows how much the number would move with a different
set of students. Differences smaller than that are not evidence.

### 5.14 Why is the test score (0.973) higher than CV (0.949)?
Every real model scored ~2–3 points higher on this particular test split, while the Dummy
did not move — so this split happens to be slightly easier. We quote **CV AUPRC as the
conservative figure**.

### 5.15 Risk tiers: Low / Review / High
Cut-offs 0.20 and 0.80 on the probability. Low students almost never drop out (2.7%), High
almost always (99%), **Review is the uncertain group (35%)** — that is where a human advisor
must decide. This is how we meet "human review for uncertain predictions".

### 5.16 SHAP: what is it?
SHAP splits one prediction into contributions from each feature: "units approved = 1
pushed this student's risk up by +2.3; tuition paid pushed it down by −0.4". It is based on
game theory (fairly sharing credit among features). The API returns the **top 3** with their
direction; the LLM report is built only from these.
**Caveat to know:** SHAP runs on the **LightGBM** model (sem2) / **CatBoost** (sem1) — the
strongest single tree model — not on the whole ensemble, because SHAP's fast tree method
needs a tree model. LightGBM is one of the four ensemble members and the models agree
closely, so the explanations are representative.

### 5.17 The LLM: how is it kept safe?
- It receives **only** the risk score and the 3 SHAP factors — never the student record.
- It must answer in JSON with actions copied **exactly** from 6 approved actions (meet the
  advisor, follow up on failed units, academic support hours, review course load, tuition/
  scholarship office, escalate to human review).
- Answers with **banned claims** ("certain cause", "will definitely", medical words) are
  rejected.
- On any failure (no API key, timeout, bad JSON) a **rule-based report** is used instead.
- Providers: Groq (default), OpenAI, or local Ollama. Keys come from `.env`, never the code.

---

## 6. What the final report says, section by section

| Section | Main claims | Backed by |
|---|---|---|
| 1.1 Background | dropout problem; data from UCI | dataset citation |
| 1.2 Objectives | 6 objectives + success criteria (beat 0.392, recall & precision > 0.85, calibrated, tests) | all met — sem2 precision 0.93 / recall 0.88; sem1 0.86 / 0.88 |
| 1.3 Roles | owner/assist matrix, contributions | Action Plan + file headers + git history |
| 1.4 Schedule | 3 weeks, 9 milestones | commit dates |
| 2.1 Data | numbers in section 2 above | `eda_summary.json` |
| 2.2 Method | 18 candidates, random search, CV, selection, calibration, threshold, bootstrap | `ml/` code |
| 2.3 Workflow | 10-step diagram + app flow | Figure 1 |
| 2.4 System | architecture, endpoints, safety | Figure 2, `backend/`, `llm/` |
| 3.1 Preprocessing | table of steps; financial-field check (0.948 → 0.938 without Debtor/Tuition) | `training_results.json` |
| 3.2 EDA | 8 figures + findings in section 2 above | `reports/figures/eda_*` |
| 3.3 Modeling | full model tables, comparison charts, calibration, threshold, test results, tiers, SHAP | Figures 11–22, Tables 9–13 |
| 3.4 UI | batch view, single view, Arabic, API docs | screenshots of the real app |
| 3.5 Testing | 19 automated tests; manual tests; problems fixed; limitations | `tests/` |
| 4.1 / 4.2 | achievements, benefits, future work | — |

---

## 7. Known weaknesses — say them before the instructor does

1. **Random split, not by year.** No year column exists, so performance on a future cohort
   may be lower. Future work: temporal validation.
2. **Financial fields may be "late" information.** Debtor / tuition may change *after* a
   student starts failing. Removing them costs about 1 AUPRC point (0.948 → 0.938), so the
   model does not depend on them heavily — but it should be confirmed with the data owner.
3. **"Early" is not very early.** At the end of semester 1, 40% of dropouts already pass zero
   units — the sem1 model partly flags students who are visibly failing.
4. **Enrolled scores cannot be verified** — shown as tiers only.
5. **One institution in Portugal** — must be retrained before use elsewhere.
6. **SHAP explains LightGBM, not the full ensemble** (see 5.16).
7. **Two sets of bands.** The **report's tiers** are 0.20 / 0.80 (Low / Review / High); the
   **web app's levels** are 40% / 70% (Low / Medium / High), chosen by the frontend and backend
   for display. If asked: the tiers are the evaluated advisor policy; the UI bands are a
   display setting that can be aligned to 0.20/0.80 — a one-line change in
   `frontend/src/config.js` and `backend/config.py`.
8. **The app can show "100%".** Isotonic calibration maps the most extreme students to 1.0
   (in the test set, 190 students scored ≥ 0.95 and **all** of them dropped out). It means
   "every similar past student dropped out", not certainty about this student.

---

## 8. Questions the instructor is likely to ask

**Q: Why not accuracy?** — See 5.5. Predicting "no one drops out" is already 61% accurate;
we care about catching dropouts (recall) without flooding advisors (precision).

**Q: What is your baseline?** — A Dummy model that predicts the base rate: AUPRC 0.392.
Every real model is far above it; the best is 0.949 in CV.

**Q: How do you know there is no leakage?** — (1) sem1 excludes all 2nd-semester columns;
(2) Enrolled rows are excluded; (3) preprocessing and calibration are fitted inside CV
folds; (4) the threshold is chosen on out-of-fold training predictions; (5) the test set is
used once. The v1 SMOTE leakage was found and fixed.

**Q: Which model is best and why?** — By our pre-agreed rule, the Soft Voting Ensemble
(sem2) and Stacking Ensemble (sem1). But the top models are statistically tied; the key
driver is the data (units approved).

**Q: Why these hyper-parameters?** — Random search, 12 combinations per model, 5-fold CV on
AUPRC. Listed in Table 7.

**Q: What does SHAP tell you globally?** — Units approved dominate (mean |SHAP| 1.59 for
sem 2 approved units vs 0.68 for the next), then tuition status, grades, course,
scholarship. Matches the EDA.

**Q: Explain your confusion matrix.** — Of 284 real dropouts in the test set we caught 251
and missed 33; of 442 graduates we wrongly flagged 18.

**Q: What if the university wants to miss fewer dropouts?** — Lower the threshold; recall
rises, precision falls (Figure 14). It is a policy choice, not a model change.

**Q: How do you handle a student the model is unsure about?** — Review tier (0.20–0.80) →
human advisor; the LLM can recommend "escalate to a human review".

**Q: Can the LLM hallucinate?** — It only receives 3 factors, must pick from 6 approved
actions, is validated, and banned phrases are rejected; otherwise a rule-based report is
used. Remaining risk: wording quality, which should be reviewed with advisors (future work).

**Q: Is this fair?** — We did not yet run a fairness audit. Gender and age influence the
model (men and older students drop out more in the data). Future work: check error rates by
group before real use; the tool is decision support, not an automatic decision.

**Q: How long does training take / how do you reproduce it?** — `python -m ml.train`,
~78 minutes on a 16-core laptop; all results are written to JSON and figures automatically.

**Q: Why was the stacking/voting ensemble chosen over a simpler model for deployment?** —
Pre-agreed selection rule. Honest note: Logistic Regression is within noise and would be a
valid, simpler choice.

**Q: What did each member do?** — Report section 1.3, Tables 2 and 3.

**Q: What happens with bad input?** — Pydantic rejects missing/wrong-type fields (HTTP 422);
non-numeric or empty CSV cells are rejected with the row numbers; code fields must be whole
numbers; unusual values (e.g. age 9999) are logged.

---

## 9. Demo script (5 minutes)

1. Start the API: `uvicorn main:app --app-dir backend` → open http://127.0.0.1:8000/docs
   (shows all endpoints).
2. Start the web app: `cd frontend && npm run dev` → http://localhost:5173 (top bar shows
   "Model ready").
3. **Batch analysis:** upload a CSV of students (any rows of the dataset without the
   `target` column, plus an optional `Student_ID`). Show KPI cards, histogram, sorted list,
   click the top student → gauge, 3 factors, semester chart, report.
4. **Single student:** "Load example" → "Predict risk". Explain the three factors.
5. Switch to **العربية** to show the full Arabic layout.
6. Close with the tiers and the "decision support" note.

**Backup plan:** if the LLM key is missing or the internet fails, the report card shows the
rule-based report automatically — the demo still works.

---

## 10. Before Thursday — checklist

- [ ] Team picture in report section 5; each member writes their own comment there.
- [ ] Add a Groq API key to `.env` (`GROQ_API_KEY=...`) so the demo shows a real LLM report.
- [ ] Frontend: the English screen requests the report in Arabic — fix the `lang` parameter
      (Darbouk).
- [ ] Deployment URL (Abdulqadir) → add to report 2.4 / 3.4 and the README.
- [ ] Demo video and slides (Abuain).
- [ ] Manual test pass (Abuain), because report 3.5 states these were done: backend stopped →
      banner; invalid file → error message; no LLM key → fallback report; both languages.
- [ ] Merge the `cleanup/unified-ml-pipeline` pull request.
- [ ] Every presenter reads sections 4, 5 and 8 of this guide.

---

## 11. Glossary

Key terms with Arabic translations (المصطلحات الأساسية):

| English | العربية | In one line |
|---|---|---|
| Machine learning | تعلّم الآلة | the computer learns a pattern from past examples |
| Supervised learning | التعلّم الموجَّه (الإشرافي) | learning from examples that have the right answer |
| Classification | التصنيف | predicting a category (Dropout / Graduate) |
| Feature | خاصية / متغيّر مُدخل | an input column (age, grades, …) |
| Target / label | المتغيّر الهدف / التصنيف | what we predict (Dropout = 1, Graduate = 0) |
| Training | التدريب | fitting the model's numbers to known examples |
| Training set / test set | بيانات التدريب / بيانات الاختبار | 80% to learn from / 20% hidden for the final check |
| Stratified split | تقسيم طبقي | both parts keep the same share of dropouts |
| Cross-validation | التحقق المتقاطع | 5 rounds of train-on-4 / check-on-1 inside the training data |
| Data leakage | تسرّب البيانات | the model sees information it would not have in real life |
| Prediction point | نقطة التنبؤ | the moment we predict (end of semester 1 or 2) |
| Baseline | النموذج المرجعي | the "know-nothing" model every real model must beat |
| Hyper-parameter | معامل فائق | a setting chosen before training (e.g. tree depth) |
| Overfitting / underfitting | الإفراط / القصور في التعلّم | memorising noise / missing real patterns |
| Ensemble | النماذج المجمّعة | several models combined (voting, stacking) |
| Confusion matrix | مصفوفة الالتباس | caught / missed / false alarms / correct |
| Precision | الدقة (الإيجابية) | of the students flagged, how many really dropped out |
| Recall | الاستدعاء (الحساسية) | of the real dropouts, how many we caught |
| Accuracy | نسبة الصواب | share of correct answers — misleading alone |
| AUPRC | المساحة تحت منحنى الدقة-الاستدعاء | ranking quality for dropouts; baseline 0.39 |
| Threshold | عتبة القرار | probability above which we flag a student |
| Calibration | معايرة الاحتمالات | "70%" really means about 70% |
| Class imbalance | عدم توازن الفئات | one outcome is rarer than the other |
| One-hot encoding | الترميز الأحادي | one yes/no column per category |
| SHAP | قيم SHAP لتفسير النموذج | how much each feature pushed one prediction |
| Confidence interval | فترة الثقة | the range the result would likely fall in with other students |

English definitions:

- **AUPRC / average precision** — ranking quality for the dropout class; baseline = dropout rate.
- **ROC-AUC** — probability that a random dropout is scored above a random graduate.
- **Precision / recall / F1** — see 5.5.
- **Brier score** — mean squared error of probabilities (lower = better).
- **Calibration** — probabilities match real frequencies.
- **Isotonic calibration** — a step-wise, always-increasing mapping from raw score to probability.
- **Threshold** — probability above which a student is flagged.
- **Cross-validation** — repeated train/check on parts of the training data.
- **Stratified** — keeps the class ratio equal in every part.
- **Bootstrap CI** — interval from re-sampling the test set many times.
- **Data leakage** — information the model would not have at prediction time sneaking into training.
- **One-hot encoding** — one yes/no column per category.
- **Ensemble** — several models combined (voting = average; stacking = learned combination).
- **SHAP** — per-feature contribution to one prediction.
- **Pipeline** — preprocessing + model fitted together so nothing leaks.
- **Hyper-parameter** — a setting chosen before training (e.g. tree depth).
- **Random search** — trying random combinations of hyper-parameters.
