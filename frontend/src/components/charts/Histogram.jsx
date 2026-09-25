import { useI18n } from "../../i18n";
import { RISK_HIGH, RISK_MEDIUM } from "../../config";
import { LEVEL_VAR, levelOf } from "../../lib/risk";
import { barPath, MONO } from "./barPath";

const W = 800, H = 190, L = 44, R = 784, T = 16, B = 150;

/** Dropout-probability histogram, 20 bins of 5 points; clicking a bar selects that bin. */
export default function Histogram({ students, activeBin, onSelectBin }) {
  const { t } = useI18n();
  const bins = new Array(20).fill(0);
  students.forEach((s) => bins[Math.min(19, Math.floor(s.p * 20))]++);
  const max = Math.max(1, ...bins);
  const step = max <= 5 ? 1 : Math.ceil(max / 4 / 5) * 5;
  const top = Math.ceil(max / step) * step;
  const x = (p) => L + (R - L) * p;
  const y = (v) => B - (v / top) * (B - T);
  const bw = (R - L) / 20;
  const ticks = [];
  for (let v = 0; v <= top; v += step) ticks.push(v);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t("distTitle")}>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={L} x2={R} y1={y(v)} y2={y(v)} stroke="var(--line)" />
          <text x={L - 8} y={y(v) + 4} textAnchor="end" fontSize="11" fill="var(--muted)" fontFamily={MONO}>{v}</text>
        </g>
      ))}
      {[RISK_MEDIUM, RISK_HIGH].map((p) => (
        <line key={p} x1={x(p)} x2={x(p)} y1={T - 6} y2={B} stroke="var(--muted)" strokeDasharray="3 3" />
      ))}
      {bins.map((n, i) => {
        const p0 = i / 20;
        const dim = activeBin !== null && activeBin !== i;
        return (
          <g key={i} className="hbar" data-tip={t("binTip", i * 5, i * 5 + 5, n)}
             onClick={() => n && onSelectBin(activeBin === i ? null : i)}>
            <rect x={x(p0)} y={T - 6} width={bw} height={B - T + 6} fill="transparent" />
            {n > 0 && (
              <path d={barPath(x(p0) + 1, y(n), bw - 2, B - y(n))}
                    fill={`var(${LEVEL_VAR[levelOf(p0 + 0.001)]})`} opacity={dim ? 0.3 : 1} />
            )}
          </g>
        );
      })}
      <line x1={L} x2={R} y1={B} y2={B} stroke="var(--muted)" />
      {[0, 0.2, 0.4, 0.6, 0.7, 0.8, 1].map((p) => (
        <text key={p} x={x(p)} y={B + 18} textAnchor="middle" fontSize="11.5" fill="var(--muted)" fontFamily={MONO}>
          {Math.round(p * 100)}%
        </text>
      ))}
      <text x={(L + R) / 2} y={H - 4} textAnchor="middle" fontSize="12" fill="var(--muted)">{t("distAxis")}</text>
    </svg>
  );
}
