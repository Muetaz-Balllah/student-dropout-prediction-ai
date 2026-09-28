# Frontend — Maven Dropout Radar

React + Vite web app for the dropout-prediction API. Owner: **Ibraheem Darbouk**.

English by default, with an Arabic (RTL) switch in the header. The choice is remembered in the browser.
Light and dark themes follow the operating-system setting.

## Run

```bash
# 1. Backend (from the project root)
cd backend
uvicorn main:app --reload          # http://127.0.0.1:8000

# 2. Frontend
cd frontend
npm install
npm run dev                        # http://localhost:5173
```

The API address defaults to `http://127.0.0.1:8000`. To change it, copy `.env.example` to
`.env.local` and set `VITE_API_BASE`.

`npm run build` writes a static build to `dist/`.

## Screens

**Batch analysis.** Upload a CSV or Excel file (one student per row, with the 36 model columns
named exactly as in `data/raw/students_dropout_academic_success.csv`). The page shows:

- Counts per risk level, and a histogram of dropout probability. Click a bar to filter the list.
- The student list, highest risk first, with search and level filters.
- Details for the selected student: risk gauge, probability across Dropout / Enrolled / Graduate,
  the top 3 SHAP factors, semester performance and the advisory report.

**Single student.** A form with all 36 fields, grouped by topic, that shows the same detail
panel for one student.

## How the batch details are loaded

`POST /dropout-prediction/predict-batch` returns only `student`, `dropout_probability` and
`risk_level` for each row, without the top factors. So the frontend also reads the uploaded file
in the browser. When a student is selected, it sends that row again to:

| Call | Used for |
| --- | --- |
| `POST /dropout-prediction/predict` | probabilities, `top_factors` (factor, impact, direction) |
| `POST /report` | advisory report text (`llm_model: "unavailable"` until the LLM client is done) |

Batch results are matched back to file rows the same way the backend labels them. It uses the
first of `Student_ID`, `student_id`, `الاسم`, `Name`, `ID`. If none of these columns exist, the
backend returns `طالب رقم N`, and N is the row number.

Until the LLM is connected, the report card shows follow-up suggestions built from the top
factors. These are clearly labelled as not coming from the AI.

## Structure

```
src/
  App.jsx                 header, tabs, API health banner, footer
  i18n.jsx                language context (en / ar, LTR / RTL)
  api.js                  fetch wrappers for the FastAPI endpoints
  config.js               API address, risk thresholds (match backend/config.py)
  lib/dictionary.js       UI strings, feature labels, dataset code labels
  lib/parse.js            CSV/Excel reading, row -> StudentFeatures payload, batch matching
  lib/risk.js             risk levels and SHAP direction helpers
  components/
    BatchView.jsx         upload, KPIs, histogram, student list
    SingleView.jsx        36-field form
    StudentDetail.jsx     gauge, factors, semester chart, report (shared by both views)
    charts/               Histogram, Gauge, ShapChart, SemesterChart (plain SVG)
```

## Notes

- The Samsung wordmark in the header is text. Replace it with the official SIC logo file when the
  team has it.
- Risk thresholds (40% / 70%) are duplicated in `src/config.js`. Keep them in sync with
  `backend/config.py`.
- Excel parsing uses SheetJS, loaded only when an `.xlsx` or `.xls` file is uploaded.
