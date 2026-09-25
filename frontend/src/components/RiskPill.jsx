import { useI18n } from "../i18n";
import { LEVEL_ICON, LEVEL_KEY, levelOf } from "../lib/risk";

export default function RiskPill({ p }) {
  const { t } = useI18n();
  const lv = levelOf(p);
  return <span className={`pill ${lv}`}><span aria-hidden="true">{LEVEL_ICON[lv]}</span>{t(LEVEL_KEY[lv])}</span>;
}
