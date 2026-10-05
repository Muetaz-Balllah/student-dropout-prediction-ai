import { useState } from "react";
import { useI18n } from "../i18n";
import { BIN, CODES, FEATURES, FORM_GROUPS } from "../lib/dictionary";
import { featuresFor, isNumeric, toPayload } from "../lib/parse";
import CheckpointPicker from "./CheckpointPicker";
import StudentDetail, { Banner } from "./StudentDetail";

// An at-risk student: few passed units, unpaid fees, in debt.
const EXAMPLE = {
  "Marital Status": 1, "Application mode": 17, "Application order": 3, "Course": 9119,
  "Daytime/evening attendance": 1, "Previous qualification": 1, "Previous qualification (grade)": 121,
  "Nacionality": 1, "Mother's qualification": 19, "Father's qualification": 12,
  "Mother's occupation": 5, "Father's occupation": 9, "Admission grade": 118.4,
  "Displaced": 0, "Educational special needs": 0, "Debtor": 1, "Tuition fees up to date": 0,
  "Gender": 1, "Scholarship holder": 0, "Age at enrollment": 23, "International": 0,
  "Curricular units 1st sem (credited)": 0, "Curricular units 1st sem (enrolled)": 6,
  "Curricular units 1st sem (evaluations)": 9, "Curricular units 1st sem (approved)": 3,
  "Curricular units 1st sem (grade)": 10.8, "Curricular units 1st sem (without evaluations)": 0,
  "Curricular units 2nd sem (credited)": 0, "Curricular units 2nd sem (enrolled)": 6,
  "Curricular units 2nd sem (evaluations)": 8, "Curricular units 2nd sem (approved)": 1,
  "Curricular units 2nd sem (grade)": 9.6, "Curricular units 2nd sem (without evaluations)": 1,
  "Unemployment rate": 10.8, "Inflation rate": 1.4, "GDP": 1.74,
};
const toStrings = (obj) => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, String(v)]));
const EMPTY = Object.fromEntries(FEATURES.map((f) => [f.name, ""]));

function invalidFields(values, checkpoint) {
  return featuresFor(checkpoint).filter((f) => {
    const v = values[f.name];
    if (!isNumeric(v)) return true;
    const n = Number(v);
    if (f.type === "int" && !Number.isInteger(n)) return true;
    if (f.extra.min !== undefined && n < f.extra.min) return true;
    if (f.extra.max !== undefined && n > f.extra.max) return true;
    return false;
  }).map((f) => f.name);
}

export default function SingleView() {
  const { t, li, featureLabel } = useI18n();
  const [checkpoint, setCheckpoint] = useState("sem2");
  const [values, setValues] = useState(() => toStrings(EXAMPLE));
  const [bad, setBad] = useState([]);
  const [run, setRun] = useState(null); // {id, payload, row, checkpoint}

  const set = (name, v) => {
    setValues((prev) => ({ ...prev, [name]: v }));
    if (bad.includes(name)) setBad((b) => b.filter((x) => x !== name));
  };

  function submit(e) {
    e.preventDefault();
    const invalid = invalidFields(values, checkpoint);
    setBad(invalid);
    if (invalid.length) return;
    const active = featuresFor(checkpoint);
    const row = Object.fromEntries(active.map((f) => [f.name, Number(values[f.name])]));
    setRun({ id: Date.now(), payload: toPayload(row, checkpoint), row, checkpoint });
  }

  function control(f) {
    const id = "f-" + f.key;
    const common = { id, value: values[f.name], onChange: (e) => set(f.name, e.target.value) };
    if (f.type === "bin" || (f.type === "code" && CODES[f.extra.codes])) {
      const set_ = f.type === "bin" ? (f.name === "Tuition fees up to date" ? BIN.fees : BIN[f.extra.bin]) : CODES[f.extra.codes];
      const entries = Object.entries(set_);
      if (f.type === "bin") entries.sort((a, b) => b[0] - a[0]);
      return (
        <select {...common}>
          <option value="" disabled>—</option>
          {entries.map(([code, labels]) => (
            <option key={code} value={code}>{f.type === "code" ? `${labels[li]} (${code})` : labels[li]}</option>
          ))}
        </select>
      );
    }
    return (
      <input {...common} type="number" inputMode="decimal" step={f.type === "int" ? 1 : f.extra.step || "any"}
             min={f.extra.min} max={f.extra.max} />
    );
  }

  return (
    <section className="single">
      <form className="panel form" onSubmit={submit} noValidate>
        <CheckpointPicker value={checkpoint} onChange={(next) => { setCheckpoint(next); setBad([]); }} />
        <div className="sec-h" style={{ margin: 0 }}>
          <h2>{t("formTitle")}</h2>
          <small>{t(checkpoint === "sem1" ? "formHintSem1" : "formHint")}</small>
        </div>
        {FORM_GROUPS.filter((g) => checkpoint === "sem2" || g !== "gSem2").map((g) => (
          <fieldset key={g}>
            <legend>{t(g)}</legend>
            {FEATURES.filter((f) => f.group === g).map((f) => (
              <label key={f.key} className={`field${bad.includes(f.name) ? " bad" : ""}`} htmlFor={"f-" + f.key}>
                {featureLabel(f.name)}
                {control(f)}
                {f.extra.hint && <span className="f-hint">{t("codeHint")}</span>}
              </label>
            ))}
          </fieldset>
        ))}
        <div className="form-foot">
          <div className="actions">
            <button type="button" className="btn" onClick={() => { setValues(toStrings(EXAMPLE)); setBad([]); }}>{t("loadExample")}</button>
            <button type="button" className="btn" onClick={() => { setValues({ ...EMPTY }); setBad([]); }}>{t("clearForm")}</button>
          </div>
          <button type="submit" className="btn primary">{t("runPredict")}</button>
        </div>
      </form>

      <div className="single-result">
        {bad.length > 0 && <Banner kind="error" title={t("formInvalid")} body={bad.map(featureLabel).join(" · ")} />}
        {run ? (
          <StudentDetail
            key={run.id + run.checkpoint}
            cacheKey={"single:" + run.id + ":" + run.checkpoint}
            checkpoint={run.checkpoint}
            payload={run.payload}
            row={run.row}
            title={t("formStudent")}
            subtitle={t(run.checkpoint === "sem1" ? "checkpointSem1" : "checkpointSem2")}
          />
        ) : (
          <div className="panel placeholder"><h3>{t("singleEmptyT")}</h3><p>{t("singleEmptyB")}</p></div>
        )}
      </div>
    </section>
  );
}
