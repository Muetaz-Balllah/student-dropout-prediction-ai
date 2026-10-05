import { useEffect, useState } from "react";
import { useI18n } from "../i18n";
import { errorMessage, getReport, predictStudent } from "../api";
import { factorKind, pct } from "../lib/risk";
import RiskPill from "./RiskPill";
import Gauge from "./charts/Gauge";
import ShapChart from "./charts/ShapChart";
import SemesterChart from "./charts/SemesterChart";
import Expandable from "./Expandable";

// Results survive re-selecting the same student during a session.
// Reports are cached per language, so switching back and forth does not call the LLM again.
const cache = new Map();
const reportCache = new Map();
const reportKey = (cacheKey, lang) => `${cacheKey}|${lang}`;
const settle = (promise) => promise.then((r) => ({ ok: r }), (e) => ({ err: e }));

const CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"];
const CLASS_STYLE = {
  Dropout: ["clsDropout", "--crit"],
  Enrolled: ["clsEnrolled", "--warn"],
  Graduate: ["clsGraduate", "--good"],
};

const num = (row, name) => Number(row?.[name] ?? 0) || 0;

/** Loads /dropout-prediction/predict and /report for one student and renders the full panel. */
export default function StudentDetail({ cacheKey, payload, payloadError, row, title, subtitle, checkpoint = "sem2" }) {
  const { t, lang } = useI18n();
  const [state, setState] = useState(() => cache.get(cacheKey) || { status: "loading" });
  const [attempt, setAttempt] = useState(0);
  // {lang, report, reportError} or {lang, loading: true}
  const [rep, setRep] = useState(() => reportCache.get(reportKey(cacheKey, lang)) || null);

  useEffect(() => {
    if (payloadError) return undefined;
    const hit = cache.get(cacheKey);
    if (hit && hit.status === "ok" && attempt === 0) { setState(hit); return undefined; }
    const ctrl = new AbortController();
    setState({ status: "loading" });
    setRep({ lang, loading: true });
    (async () => {
      try {
        const [prediction, report] = await Promise.all([
          predictStudent(payload, ctrl.signal, checkpoint),
          settle(getReport(payload, lang, ctrl.signal, checkpoint)),
        ]);
        if (report.err && report.err.name === "AbortError") return;
        const next = { status: "ok", prediction };
        const r = { lang, report: report.ok || null, reportError: report.err || null };
        cache.set(cacheKey, next);
        if (report.ok) reportCache.set(reportKey(cacheKey, lang), r);
        setState(next);
        setRep(r);
      } catch (e) {
        if (e && e.name === "AbortError") return;
        setState({ status: "error", error: e });
      }
    })();
    return () => ctrl.abort();
    // payload is derived from cacheKey; re-running only on key/attempt avoids refetch loops.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cacheKey, attempt, payloadError, checkpoint]);

  // The prediction does not depend on the language, so a language switch only refetches the report.
  useEffect(() => {
    if (payloadError || state.status !== "ok" || (rep && rep.lang === lang)) return undefined;
    const hit = reportCache.get(reportKey(cacheKey, lang));
    if (hit) { setRep(hit); return undefined; }
    const ctrl = new AbortController();
    setRep({ lang, loading: true });
    settle(getReport(payload, lang, ctrl.signal, checkpoint)).then((report) => {
      if (report.err && report.err.name === "AbortError") return;
      const r = { lang, report: report.ok || null, reportError: report.err || null };
      if (report.ok) reportCache.set(reportKey(cacheKey, lang), r);
      setRep(r);
    });
    return () => ctrl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lang, state.status, cacheKey, payloadError, checkpoint]);

  const p = state.status === "ok" ? state.prediction.dropout_probability : null;
  const head = (
    <div className="panel d-head">
      <div>
        <h2>{title}</h2>
        <div className="sub">{p !== null && <RiskPill p={p} />}{subtitle}</div>
      </div>
      {row && <Facts row={row} checkpoint={checkpoint} />}
    </div>
  );

  if (payloadError) {
    return <div className="detail">{head}<Banner kind="error" title={t("detailError")} body={payloadError} /></div>;
  }
  if (state.status === "loading") {
    return (
      <div className="detail" aria-busy="true">
        {head}
        <div className="d-grid">
          <div className="skeleton" style={{ height: 300 }} />
          <div className="skeleton" style={{ height: 300 }} />
        </div>
        <div className="skeleton" style={{ height: 180 }} />
      </div>
    );
  }
  if (state.status === "error") {
    return (
      <div className="detail">
        {head}
        <Banner kind="error" title={t("detailError")} body={errorMessage(state.error, t)}
                action={<button className="btn" onClick={() => setAttempt((a) => a + 1)}>{t("retry")}</button>} />
      </div>
    );
  }

  const { prediction } = state;
  const reportLoading = !rep || rep.loading || rep.lang !== lang;
  return (
    <div className="detail">
      {head}
      <div className="d-grid">
        <RiskCard prediction={prediction} />
        <FactorsCard factors={prediction.top_factors || []} row={row} />
      </div>
      <div className="d-grid">
        <Expandable className="panel card" title={t("semTitle")}>
          <h3>{t("semTitle")}</h3>
          <div className="hint">{t("semHint")}</div>
          <SemesterChart
            s1={{ enrolled: num(row, "Curricular units 1st sem (enrolled)"), approved: num(row, "Curricular units 1st sem (approved)"), grade: num(row, "Curricular units 1st sem (grade)") }}
            s2={checkpoint === "sem1" ? null : { enrolled: num(row, "Curricular units 2nd sem (enrolled)"), approved: num(row, "Curricular units 2nd sem (approved)"), grade: num(row, "Curricular units 2nd sem (grade)") }}
          />
        </Expandable>
        <ReportCard prediction={prediction} loading={reportLoading}
                    report={reportLoading ? null : rep.report} reportError={reportLoading ? null : rep.reportError} row={row} />
      </div>
    </div>
  );
}

function Facts({ row, checkpoint }) {
  const { t, featureValue } = useI18n();
  const passed = checkpoint === "sem1" ? "Curricular units 1st sem (approved)" : "Curricular units 2nd sem (approved)";
  const enrolled = checkpoint === "sem1" ? "Curricular units 1st sem (enrolled)" : "Curricular units 2nd sem (enrolled)";
  return (
    <div className="facts">
      <span className="fact">{t("fAge")}<b className="num">{featureValue("Age at enrollment", row["Age at enrollment"])}</b></span>
      <span className="fact">{t("fCourse")}<b>{featureValue("Course", row.Course)}</b></span>
      <span className="fact">{t("fFees")}<b>{featureValue("Tuition fees up to date", row["Tuition fees up to date"])}</b></span>
      <span className="fact">{t("fSch")}<b>{featureValue("Scholarship holder", row["Scholarship holder"])}</b></span>
      <span className="fact">{t(checkpoint === "sem1" ? "fPass1" : "fPass2")}
        <b className="num">{num(row, passed)}/{num(row, enrolled)}</b>
      </span>
    </div>
  );
}

function RiskCard({ prediction }) {
  const { t } = useI18n();
  const probs = prediction.probabilities || {};
  const classes = [...CLASS_ORDER.filter((c) => c in probs), ...Object.keys(probs).filter((c) => !CLASS_ORDER.includes(c))];
  const style = (c) => CLASS_STYLE[c] || [null, "--neutral-bar"];
  const label = (c) => (style(c)[0] ? t(style(c)[0]) : c);
  return (
    <Expandable className="panel card" title={t("gaugeTitle")}>
      <h3>{t("gaugeTitle")}</h3>
      <div className="hint">{t("gaugeHint")}</div>
      <Gauge p={prediction.dropout_probability} />
      {classes.length > 0 && (
        <div className="probs">
          <div className="hint" style={{ marginBottom: 6 }}>{t("probsHint")}</div>
          <div className="probbar">
            {classes.map((c) => (
              <i key={c} data-tip={`${label(c)} ${pct(probs[c])}`} style={{ flex: Math.max(probs[c], 0.001), background: `var(${style(c)[1]})` }} />
            ))}
          </div>
          <div className="legend">
            {classes.map((c) => (
              <span key={c}><i className="sw" style={{ background: `var(${style(c)[1]})` }} />{label(c)} <b className="num">{pct(probs[c])}</b></span>
            ))}
          </div>
        </div>
      )}
    </Expandable>
  );
}

function useFactorRows(factors, row) {
  const { featureLabel, featureValue } = useI18n();
  return factors.map((f) => ({
    name: f.factor,
    label: featureLabel(f.factor),
    impact: Number(f.impact) || 0,
    kind: factorKind(f),
    valueText: row ? featureValue(f.factor, row[f.factor]) : "—",
  }));
}

function FactorsCard({ factors, row }) {
  const { t } = useI18n();
  const items = useFactorRows(factors, row);
  const approx = items.some((f) => f.kind === "na");
  return (
    <Expandable className="panel card" title={t("factorsTitle")}>
      <h3>{t("factorsTitle")}</h3>
      <div className="hint">{approx ? t("factorsApprox") : t("factorsHint")}</div>
      {items.length === 0 ? (
        <p className="empty">{t("noFactors")}</p>
      ) : (
        <>
          <ShapChart factors={items} />
          <div className="factors">
            {items.map((f, i) => (
              <div className="fc" key={f.name}>
                <span className={`rk ${f.kind}`}>{i + 1}</span>
                <span>
                  <div className="fn">{f.label}</div>
                  <div className="fv">{t("studentValue", f.valueText)}</div>
                </span>
                <span>
                  <div className="imp num" style={{ color: `var(${f.kind === "up" ? "--crit" : f.kind === "dn" ? "--down" : "--brand"})` }}>
                    {f.kind === "na" ? "" : f.impact > 0 ? "+" : "−"}{Math.abs(f.impact).toFixed(3)}
                  </div>
                  <div className="dir">{f.kind === "up" ? t("upRisk") : f.kind === "dn" ? t("downRisk") : t("unknownDir")}</div>
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </Expandable>
  );
}

const ACADEMIC = /Curricular|Admission|Previous qualification/;
const FINANCE = /Tuition|Debtor|Scholarship/;

function ReportCard({ prediction, loading, report, reportError, row }) {
  const { t, rtl } = useI18n();
  const items = useFactorRows(prediction.top_factors || [], row);
  const llmReady = report && report.llm_model && report.llm_model !== "unavailable";

  // One suggestion per kind of action; factors of the same kind are listed together.
  const groups = { actAcademic: [], actFinance: [], actOther: [], actStrength: [] };
  items.forEach((f) => {
    if (f.kind === "up") {
      groups[ACADEMIC.test(f.name) ? "actAcademic" : FINANCE.test(f.name) ? "actFinance" : "actOther"].push(f);
    } else if (f.kind === "dn") {
      groups.actStrength.push(f);
    }
  });
  const actions = [];
  Object.entries(groups).forEach(([key, list]) => {
    if (!list.length) return;
    if (key === "actOther" || key === "actStrength") {
      list.forEach((f) => actions.push(t(key, f.label, f.valueText)));
    } else {
      const [first, ...rest] = list;
      const detail = [first.valueText, ...rest.map((f) => `${f.label}: ${f.valueText}`)].join(rtl ? "، " : "; ");
      actions.push(t(key, first.label, detail));
    }
  });

  return (
    <Expandable className="panel report" title={t("reportTitle")}>
      <div className="sec-h" style={{ margin: 0 }}>
        <h3 style={{ fontSize: 16 }}>{t("reportTitle")}</h3>
        {llmReady && <span className="meta-chip">LLM · {report.llm_model} · {report.report_lang}</span>}
      </div>
      {loading ? (
        <div aria-busy="true" style={{ marginTop: 12 }}>
          <div className="hint">{t("reportLoading")}</div>
          <div className="skeleton" style={{ height: 120, marginTop: 8 }} />
        </div>
      ) : llmReady ? (
        <div className="body">{report.report_text}</div>
      ) : (
        <>
          {/* Without the LLM, /report returns the model's fixed note, which the disclaimer below already shows in both languages. */}
          <div className="off">{reportError ? `${t("reportFailed")} ${errorMessage(reportError, t)}` : t("llmOff")}</div>
          {actions.length > 0 && (
            <>
              <div className="sub-h">{t("followTitle")}</div>
              <div className="body" style={{ marginTop: 0 }}>
                <ul>{actions.map((a) => <li key={a}>{a}</li>)}</ul>
              </div>
            </>
          )}
        </>
      )}
      <div className="disc"><span aria-hidden="true">ⓘ</span><span>{t("disclaimer")}</span></div>
    </Expandable>
  );
}

export function Banner({ kind, title, body, action }) {
  return (
    <div className={`banner ${kind}`} role={kind === "error" ? "alert" : "status"}>
      <span className="b-ico" aria-hidden="true">{kind === "error" ? "✕" : "!"}</span>
      <div style={{ flex: 1 }}><b>{title}</b>{body && <div>{body}</div>}</div>
      {action}
    </div>
  );
}
