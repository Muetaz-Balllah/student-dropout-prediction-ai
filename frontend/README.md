# Frontend

**Status: placeholder — decision pending (Week 1).**

Options under consideration (from the action plan):

- **Web (React/Next.js):** fastest demo in-browser, shared TypeScript types, easy CORS.
- **Flutter:** cross-platform mobile + web, strong custom UI, RTL Arabic support.

Owner: **Ibraheem Darbouk**. The API contract to integrate against is defined in
[docs/architecture.md](../docs/architecture.md) — `POST /predict`, `POST /report`,
and the Pydantic schemas in [`backend/app/schemas.py`](../backend/app/schemas.py).

UI requirements noted in the action plan:
- Student data entry form with validation (fields mirroring model features).
- Results display: risk gauge + SHAP factor cards + report viewer.
- Arabic RTL support, responsive layout, loading/error states.