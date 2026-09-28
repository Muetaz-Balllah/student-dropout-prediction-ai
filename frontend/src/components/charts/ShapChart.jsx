import { useI18n } from "../../i18n";
import { MONO } from "./barPath";

const W = 460, LABEL_W = 170, ROW_H = 40, TOP = 30;
const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

/**
 * Diverging bars of SHAP impact. factors: [{name, label, impact, valueText, kind: "up" | "dn" | "na"}]
 * Laid out LTR (labels left, "raises risk" to the right) and mirrored for Arabic.
 */
export default function ShapChart({ factors }) {
  const { t, rtl } = useI18n();
  const zoneL = LABEL_W + 10, zoneR = W - 10;
  const approx = factors.some((f) => f.kind === "na");
  const base = approx ? zoneL : (zoneL + zoneR) / 2;
  const span = approx ? zoneR - zoneL - 60 : (zoneR - zoneL) / 2 - 46;
  const max = Math.max(1e-6, ...factors.map((f) => Math.abs(f.impact)));

  const X = (x) => (rtl ? W - x : x);
  const rectX = (x, w) => (rtl ? W - x - w : x);
  const anchor = (a) => (!rtl ? a : a === "start" ? "end" : "start");
  const height = TOP + factors.length * ROW_H - 6;

  return (
    <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={t("factorsTitle")}>
      {!approx && (
        <>
          <text x={X(base + 8)} y="14" textAnchor={anchor("start")} fontSize="12" fill="var(--crit)" fontWeight="600">
            {t("upRisk")} {rtl ? "←" : "→"}
          </text>
          <text x={X(base - 8)} y="14" textAnchor={anchor("end")} fontSize="12" fill="var(--down)" fontWeight="600">
            {rtl ? "→" : "←"} {t("downRisk")}
          </text>
        </>
      )}
      {factors.map((f, i) => {
        const y = TOP + i * ROW_H;
        const len = Math.max((Math.abs(f.impact) / max) * span, 1);
        const toEnd = f.kind !== "dn";
        const x0 = toEnd ? base : base - len;
        const color = f.kind === "up" ? "--crit" : f.kind === "dn" ? "--down" : "--brand";
        const sign = f.kind === "na" ? "" : f.impact > 0 ? "+" : "−";
        const val = sign + Math.abs(f.impact).toFixed(3);
        return (
          <g key={f.name}>
            <rect data-tip={`${f.label}: ${val} · ${f.valueText}`} x={rectX(x0, len).toFixed(1)} y={y}
                  width={len.toFixed(1)} height="18" rx="4" fill={`var(${color})`} />
            <text x={X(toEnd ? x0 + len + 6 : x0 - 6)} y={y + 13} textAnchor={anchor(toEnd ? "start" : "end")}
                  fontSize="12" fill="var(--ink-2)" fontFamily={MONO}>{val}</text>
            <text x={X(6)} y={y + 13} textAnchor={anchor("start")} fontSize="13" fill="var(--ink)">{clip(f.label, 24)}</text>
          </g>
        );
      })}
      <line x1={X(base)} x2={X(base)} y1={TOP - 8} y2={TOP + factors.length * ROW_H - 14} stroke="var(--muted)" strokeWidth="1.5" />
    </svg>
  );
}
