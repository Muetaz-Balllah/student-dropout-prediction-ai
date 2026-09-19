# Data

## Layout
- `raw/` — original `students_dropout_academic_success.csv` (gitignored).
- `processed/` — cleaned/engineered output of the ML pipeline (gitignored).

## Dataset
- **Source:** Public Academic Dropout dataset.
- **Features:** 37 across demographic, socio-economic, enrollment, and
  academic performance (1st and 2nd semesters).
- **Target:** dropout / enrolled / graduate status.

## Rules
1. Never commit dataset files (`data/**` is gitignored).
2. Keep a `data/README.md` note of where the raw file came from + version.
3. Final feature list is decided after the prediction-point review (docs/architecture.md).