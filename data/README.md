# Data

## Layout
- `raw/students_dropout_academic_success.csv` — the original dataset, committed (0.5 MB, public licence).
- `processed/` — optional pipeline output (gitignored).

## Dataset
- **Source:** UCI Machine Learning Repository, *Predict Students' Dropout and Academic Success*
  (Realinho, Vieira Martins, Machado & Baptista, 2021), https://doi.org/10.24432/C5MC89, licence CC BY 4.0.
- **Size:** 4,424 students, 36 features + `target`. No missing values, no duplicate rows.
- **Target:** `Dropout` (1,421), `Graduate` (2,209), `Enrolled` (794).

## How the pipeline uses it
1. `Enrolled` students have no final outcome yet, so they are **never trained or tested on**; they
   are scored at the end as unseen students. The model predicts Dropout (1) vs Graduate (0).
2. Two prediction points (instructor review): `sem1` drops the six `2nd sem` columns (30 features),
   `sem2` uses all 36.
3. One stratified 80/20 split (seed 42): 2,904 training / 726 test students, dropout rate 39.1% in both.

See `ml/data.py` for the code and `reports/results/eda_summary.json` for the audit numbers.
