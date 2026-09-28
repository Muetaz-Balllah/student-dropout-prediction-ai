import { RISK_HIGH, RISK_MEDIUM } from "../config";

export const levelOf = (p) => (p >= RISK_HIGH ? "high" : p >= RISK_MEDIUM ? "mid" : "low");
export const LEVEL_VAR = { high: "--crit", mid: "--warn", low: "--good" };
export const LEVEL_KEY = { high: "lvHigh", mid: "lvMid", low: "lvLow" };
export const LEVEL_ICON = { high: "▲", mid: "●", low: "▼" };
export const pct = (p) => Math.round(p * 100) + "%";

// Direction strings returned by backend/services/model.py.
export const DIRECTION_UP = "يرفع الخطر";
export const DIRECTION_DOWN = "يخفض الخطر";

/** API factor -> {name, impact, kind: "up" | "dn" | "na"} */
export function factorKind(f) {
  if (f.approximate) return "na";
  if (f.direction === DIRECTION_UP) return "up";
  if (f.direction === DIRECTION_DOWN) return "dn";
  return "na";
}
