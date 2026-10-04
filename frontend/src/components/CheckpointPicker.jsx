import { useI18n } from "../i18n";

const OPTIONS = [
  ["sem2", "checkpointSem2", "checkpointSem2Hint"],
  ["sem1", "checkpointSem1", "checkpointSem1Hint"],
];

/** Chooses the end-of-2nd-semester model or the end-of-1st-semester model. */
export default function CheckpointPicker({ value, onChange }) {
  const { t } = useI18n();
  return (
    <div className="checkpoint" role="radiogroup" aria-label={t("checkpointTitle")}>
      <div className="sec-h" style={{ margin: 0 }}><h2>{t("checkpointTitle")}</h2></div>
      <div className="choices">
        {OPTIONS.map(([id, label, hint]) => (
          <button
            key={id}
            type="button"
            role="radio"
            aria-checked={value === id}
            className={value === id ? "on" : ""}
            onClick={() => onChange(id)}
          >
            <b>{t(label)}</b>
            <small>{t(hint)}</small>
          </button>
        ))}
      </div>
    </div>
  );
}
