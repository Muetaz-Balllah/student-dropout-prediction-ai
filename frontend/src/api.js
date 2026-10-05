// Thin client for the FastAPI backend. Every call resolves to data or throws ApiError.
import { API_BASE } from "./config";

export class ApiError extends Error {
  constructor(status, detail) {
    super(detail || `HTTP ${status}`);
    this.status = status; // 0 = network error
    this.detail = detail;
  }
}

function detailText(body) {
  const d = body && body.detail;
  if (!d) return "";
  if (typeof d === "string") return d;
  // Pydantic 422: [{loc: [...], msg: "..."}]
  if (Array.isArray(d)) return d.map((e) => `${(e.loc || []).slice(1).join(".")}: ${e.msg}`).join(" · ");
  return JSON.stringify(d);
}

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(API_BASE + path, options);
  } catch (e) {
    if (e && e.name === "AbortError") throw e;
    throw new ApiError(0, "");
  }
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON body */ }
  if (!res.ok) throw new ApiError(res.status, detailText(body));
  return body;
}

const postJson = (path, payload, signal) => request(path, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload),
  signal,
});

const checkpointQuery = (checkpoint) => (checkpoint === "sem1" ? "sem1" : "sem2");

/** GET /health -> {status: "ok" | "degraded", model_id, version} */
export const getHealth = () => request("/health");

/** POST /dropout-prediction/predict-batch -> {total_students, at_risk_count, safe_count, at_risk_students, safe_students} */
export function predictBatch(file, checkpoint = "sem2") {
  const form = new FormData();
  form.append("file", file, file.name);
  return request(`/dropout-prediction/predict-batch?checkpoint=${checkpointQuery(checkpoint)}`, { method: "POST", body: form });
}

/** POST /dropout-prediction/predict -> {risk_level, dropout_probability, probabilities, top_factors, note} */
export const predictStudent = (payload, signal, checkpoint = "sem2") =>
  postJson(`/dropout-prediction/predict?checkpoint=${checkpointQuery(checkpoint)}`, payload, signal);

/** POST /report -> {risk_score, risk_class, shap_factors, report_text, report_lang, llm_model} */
export const getReport = (payload, lang, signal, checkpoint = "sem2") =>
  postJson(`/report?lang=${lang === "en" ? "en" : "ar"}&checkpoint=${checkpointQuery(checkpoint)}`, payload, signal);

/** Localized message for an ApiError. */
export function errorMessage(err, t) {
  if (err instanceof ApiError) {
    if (err.status === 0) return t("apiUnreachable", API_BASE);
    return t("apiError", err.status) + (err.detail ? " " + err.detail : "");
  }
  return String(err && err.message ? err.message : err);
}
