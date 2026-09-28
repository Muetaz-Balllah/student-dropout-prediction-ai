import { useI18n } from "../../i18n";
import { RISK_HIGH, RISK_MEDIUM } from "../../config";
import { LEVEL_VAR, levelOf } from "../../lib/risk";
import { MONO } from "./barPath";

const cx = 130, cy = 128, r = 100;
const pt = (v) => { const a = Math.PI * (1 - v); return [cx + r * Math.cos(a), cy - r * Math.sin(a)]; };
const arc = (a, b) => {
  const [x1, y1] = pt(a), [x2, y2] = pt(b);
  return `M${x1.toFixed(1)} ${y1.toFixed(1)} A${r} ${r} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`;
};

/** Semicircle gauge 0–100% with the three risk bands behind the value arc. */
export default function Gauge({ p }) {
  const { t } = useI18n();
  const col = `var(${LEVEL_VAR[levelOf(p)]})`;
  const [nx, ny] = pt(p);
  return (
    <svg viewBox="0 0 260 150" role="img" aria-label={`${t("gaugeLabel")} ${Math.round(p * 100)}%`}>
      <path d={arc(0, RISK_MEDIUM - 0.005)} stroke="var(--good)" opacity=".22" strokeWidth="16" fill="none" />
      <path d={arc(RISK_MEDIUM + 0.005, RISK_HIGH - 0.005)} stroke="var(--warn)" opacity=".25" strokeWidth="16" fill="none" />
      <path d={arc(RISK_HIGH + 0.005, 1)} stroke="var(--crit)" opacity=".22" strokeWidth="16" fill="none" />
      <path d={arc(0, Math.max(p, 0.005))} stroke={col} strokeWidth="16" fill="none" strokeLinecap="round" />
      {[0, RISK_MEDIUM, RISK_HIGH, 1].map((v) => {
        const a = Math.PI * (1 - v);
        return (
          <text key={v} x={(cx + (r + 20) * Math.cos(a)).toFixed(1)} y={(cy - (r + 20) * Math.sin(a) + 4).toFixed(1)}
                textAnchor="middle" fontSize="11" fill="var(--muted)" fontFamily={MONO}>{Math.round(v * 100)}</text>
        );
      })}
      <circle cx={nx.toFixed(1)} cy={ny.toFixed(1)} r="6" fill="var(--surface)" stroke={col} strokeWidth="3" />
      <text x={cx} y={cy - 18} textAnchor="middle" fontSize="40" fontWeight="500" fill="var(--ink)" fontFamily={MONO}>
        {Math.round(p * 100)}<tspan fontSize="20">%</tspan>
      </text>
      <text x={cx} y={cy + 8} textAnchor="middle" fontSize="13" fill="var(--muted)">{t("gaugeLabel")}</text>
    </svg>
  );
}
