// Frontend settings. Override the API address with VITE_API_BASE in frontend/.env.local.
export const API_BASE = (import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000").replace(/\/$/, "");

// Must match backend/config.py (RISK_HIGH_THRESHOLD / RISK_MEDIUM_THRESHOLD).
export const RISK_HIGH = 0.7;
export const RISK_MEDIUM = 0.4;

// Students rendered per page in the batch list.
export const LIST_PAGE_SIZE = 200;
