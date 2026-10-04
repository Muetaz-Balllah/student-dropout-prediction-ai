import { useI18n } from "../../i18n";
import { barPath, MONO } from "./barPath";

const BASE = 130;

/** Enrolled vs passed units per semester. s1, s2: {enrolled, approved, grade}. Omit s2 for the sem1 model. */
export default function SemesterChart({ s1, s2 }) {
  const { t, rtl } = useI18n();
  const groups = s2 ? [[t("sem1"), s1], [t("sem2"), s2]] : [[t("sem1"), s1]];
  if (rtl) groups.reverse();
  const maxU = Math.max(6, ...groups.flatMap(([, d]) => [d.enrolled, d.approved]));
  const y = (v) => BASE - (v / maxU) * 100;

  return (
    <>
      <svg viewBox="0 0 330 172" role="img" aria-label={t("semTitle")}>
        {[0, Math.round(maxU / 2), maxU].map((v) => (
          <g key={v}>
            <line x1="40" x2="320" y1={y(v)} y2={y(v)} stroke="var(--line)" />
            <text x="32" y={y(v) + 4} textAnchor="end" fontSize="11" fill="var(--muted)" fontFamily={MONO}>{v}</text>
          </g>
        ))}
        {groups.map(([label, d], gi) => {
          const cx = groups.length === 1 ? 180 : gi === 0 ? 110 : 250;
          const eH = BASE - y(d.enrolled), aH = BASE - y(d.approved);
          return (
            <g key={label}>
              {eH > 0 && <path data-tip={`${label}: ${d.enrolled} · ${t("enrolled")}`} d={barPath(cx - 33, y(d.enrolled), 30, eH)} fill="var(--neutral-bar)" />}
              {aH > 0 && <path data-tip={`${label}: ${d.approved} · ${t("approved")}`} d={barPath(cx + 3, y(d.approved), 30, aH)} fill="var(--brand)" />}
              <text x={cx - 18} y={y(d.enrolled) - 6} textAnchor="middle" fontSize="12" fill="var(--ink-2)" fontFamily={MONO}>{d.enrolled}</text>
              <text x={cx + 18} y={y(d.approved) - 6} textAnchor="middle" fontSize="12" fontWeight="600" fill="var(--ink)" fontFamily={MONO}>{d.approved}</text>
              <text x={cx} y={BASE + 18} textAnchor="middle" fontSize="12.5" fill="var(--ink)">{label}</text>
              <text x={cx} y={BASE + 34} textAnchor="middle" fontSize="11.5" fill="var(--muted)">{t("gradeOf", d.grade.toFixed(1))}</text>
            </g>
          );
        })}
        <line x1="40" x2="320" y1={BASE} y2={BASE} stroke="var(--muted)" />
      </svg>
      <div className="legend">
        <span><i className="sw" style={{ background: "var(--neutral-bar)" }} />{t("enrolled")}</span>
        <span><i className="sw" style={{ background: "var(--brand)" }} />{t("approved")}</span>
      </div>
    </>
  );
}
