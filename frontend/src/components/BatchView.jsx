import { useMemo, useRef, useState } from "react";
import { useI18n } from "../i18n";
import { errorMessage, predictBatch } from "../api";
import { LIST_PAGE_SIZE } from "../config";
import { buildAtRiskTable, downloadAtRiskExcel, downloadAtRiskPdf } from "../lib/exportAtRisk";
import { buildStudents, missingColumns, readFile, toPayload } from "../lib/parse";
import { LEVEL_VAR, levelOf, pct } from "../lib/risk";
import Histogram from "./charts/Histogram";
import CheckpointPicker from "./CheckpointPicker";
import RiskPill from "./RiskPill";
import StudentDetail, { Banner } from "./StudentDetail";

const ACCEPT = [".csv", ".xlsx", ".xls"];
// Built by `npm run template` from the feature dictionary; served from public/.
const TEMPLATE_URL = `${import.meta.env.BASE_URL}student_template.xlsx`;

function TemplateLink({ compact }) {
  const { t } = useI18n();
  return (
    <a className={`tpl-link${compact ? " compact" : ""}`} href={TEMPLATE_URL} download="student_template.xlsx">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M12 3v12M7 10l5 5 5-5" /><path d="M5 21h14" />
      </svg>
      <span>
        <b>{t("tplBtn")}</b>
        {!compact && <small>{t("tplHint")}</small>}
      </span>
    </a>
  );
}

const FileIcon = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" /><path d="M14 3v5h5" /><path d="M12 18v-6M9 15l3-3 3 3" />
  </svg>
);

export default function BatchView() {
  const { t, lang, featureLabel, featureValue } = useI18n();
  const inputRef = useRef(null);
  const detailRef = useRef(null);
  const tokenRef = useRef(0);
  const fileRef = useRef(null);

  const [checkpoint, setCheckpoint] = useState("sem2");
  const [phase, setPhase] = useState("idle"); // idle | loading | done | error
  const [fileName, setFileName] = useState("");
  const [error, setError] = useState(null); // (t) => string
  const [data, setData] = useState(null); // {students, localFailed, token}
  const [drag, setDrag] = useState(false);

  const [filter, setFilter] = useState("all");
  const [bin, setBin] = useState(null);
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState(null);
  const [visible, setVisible] = useState(LIST_PAGE_SIZE);
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState(false);

  async function handleFile(file, cp = checkpoint) {
    if (!file) return;
    const token = ++tokenRef.current;
    fileRef.current = file;
    setFileName(file.name);
    if (!ACCEPT.some((ext) => file.name.toLowerCase().endsWith(ext))) {
      setError(() => (tt) => tt("badType"));
      setPhase("error");
      return;
    }
    setPhase("loading");
    setError(null);

    let table = null;
    try { table = await readFile(file); } catch { table = null; }
    if (table) {
      const missing = missingColumns(table.headers, cp);
      const problem = missing.length ? (tt) => tt("missingCols", missing.join(", "))
        : table.rows.length === 0 ? (tt) => tt("noRows") : null;
      if (problem) {
        if (token !== tokenRef.current) return;
        setError(() => problem);
        setPhase("error");
        return;
      }
    }
    try {
      const batch = await predictBatch(file, cp);
      if (token !== tokenRef.current) return;
      const students = buildStudents(batch, table);
      setData({ students, localFailed: !table, token });
      setFilter("all"); setBin(null); setQuery(""); setVisible(LIST_PAGE_SIZE);
      setSelected(students.length ? students[0].uid : null);
      setPhase("done");
    } catch (e) {
      if (token !== tokenRef.current) return;
      setError(() => (tt) => errorMessage(e, tt));
      setPhase("error");
    }
  }

  const dropProps = {
    onDragOver: (e) => { e.preventDefault(); setDrag(true); },
    onDragLeave: () => setDrag(false),
    onDrop: (e) => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files[0]); },
  };
  const fileInput = (
    <input ref={inputRef} id="batch-file" type="file" accept={ACCEPT.join(",")} hidden
           onChange={(e) => { handleFile(e.target.files[0]); e.target.value = ""; }} />
  );

  const students = data ? data.students : [];
  const counts = useMemo(() => {
    const c = { high: 0, mid: 0, low: 0 };
    students.forEach((s) => c[levelOf(s.p)]++);
    return c;
  }, [students]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return students.filter((s) =>
      (filter === "all" || levelOf(s.p) === filter) &&
      (bin === null || Math.min(19, Math.floor(s.p * 20)) === bin) &&
      (!q || s.search.includes(q)));
  }, [students, filter, bin, query]);

  const current = students.find((s) => s.uid === selected) || null;
  const displayName = (s) => s.name || t("studentN", s.unnamedN ?? (s.rowIndex !== null ? s.rowIndex + 1 : "?"));

  const detailProps = useMemo(() => {
    if (!current) return null;
    if (!current.row) return { payloadError: data.localFailed ? t("localParseFail") : t("rowUnmatched") };
    try {
      return { payload: toPayload(current.row, checkpoint) };
    } catch (e) {
      return { payloadError: t("badCells", e.columns.map(featureLabel).join(", ")) };
    }
  }, [current, data, t, featureLabel, checkpoint]);

  function select(uid) {
    setSelected(uid);
    if (window.matchMedia("(max-width: 1040px)").matches && detailRef.current) {
      detailRef.current.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function changeCheckpoint(next) {
    setCheckpoint(next);
    if (fileRef.current) handleFile(fileRef.current, next);
  }

  // ---------- Before the first successful upload ----------
  if (phase !== "done") {
    return (
      <section>
        <div className="panel checkpoint-panel"><CheckpointPicker value={checkpoint} onChange={changeCheckpoint} /></div>
        {phase === "error" && error && <Banner kind="error" title={fileName} body={error(t)} />}
        <button type="button" className={`dropzone${drag ? " drag" : ""}`} {...dropProps}
                onClick={() => inputRef.current.click()} disabled={phase === "loading"}>
          <span className="up-ico"><FileIcon /></span>
          <h2>{phase === "loading" ? t("analysing", fileName) : t("dropTitle")}</h2>
          <p>{t(checkpoint === "sem1" ? "dropTextSem1" : "dropText")}</p>
          <span className="btn primary">{t("dropBtn")}</span>
        </button>
        <TemplateLink />
        {fileInput}
      </section>
    );
  }

  const atRisk = buildAtRiskTable(students, { t, featureValue, checkpoint, nameOf: displayName });
  const metaLine = `${fileName} · ${t(checkpoint === "sem1" ? "checkpointSem1" : "checkpointSem2")} · ${new Date().toLocaleString(lang === "ar" ? "ar" : "en")}`;

  async function exportFile(kind) {
    setExporting(true);
    setExportError(false);
    try {
      if (kind === "pdf") {
        await downloadAtRiskPdf(atRisk, {
          title: t("exportTitle"),
          line: metaLine,
          disclaimer: t("disclaimer"),
          rtl: lang === "ar",
        });
      } else {
        await downloadAtRiskExcel(atRisk, {
          title: t("exportTitle"),
          meta: `${metaLine} · ${t("exportHint", atRisk.rows.length, atRisk.high, atRisk.mid)}`,
        });
      }
    } catch {
      setExportError(true);
    } finally {
      setExporting(false);
    }
  }

  const share = (n) => pct(n / Math.max(1, students.length));
  const kpis = [
    [t("kTotal"), students.length, t("kTotalSub"), null],
    [t("kHigh"), counts.high, t("kSubHigh", share(counts.high)), "--crit"],
    [t("kMid"), counts.mid, t("kSubMid", share(counts.mid)), "--warn"],
    [t("kLow"), counts.low, t("kSubLow", share(counts.low)), "--good"],
  ];

  return (
    <section>
      <div className="panel checkpoint-panel"><CheckpointPicker value={checkpoint} onChange={changeCheckpoint} /></div>
      {data.localFailed && <Banner kind="warn" title={t("localParseFail")} />}
      <div className={`upload${drag ? " drag" : ""}`} {...dropProps}>
        <span className="up-ico"><FileIcon /></span>
        <div>
          <div className="up-file"><span className="num">{fileName}</span></div>
          <div className="up-meta">{t("analysed", students.length)}</div>
        </div>
        <div className="up-actions">
          <TemplateLink compact />
          <button type="button" className="btn" onClick={() => inputRef.current.click()}>{t("uploadAnother")}</button>
        </div>
        {fileInput}
      </div>

      <div className="kpis">
        {kpis.map(([label, value, sub, color]) => (
          <div className="kpi" key={label}>
            <span className="k-l">{color && <i className="dot" style={{ background: `var(${color})` }} />}{label}</span>
            <span className="k-v num">{value}</span>
            <span className="k-s">{sub}</span>
          </div>
        ))}
      </div>

      <div className="panel export-bar">
        <div>
          <h2>{t("exportTitle")}</h2>
          <small>{t("exportHint", atRisk.rows.length, atRisk.high, atRisk.mid)}</small>
        </div>
        <div className="actions">
          <button type="button" className="btn" disabled={!atRisk.rows.length || exporting} onClick={() => exportFile("xlsx")}>{t("exportExcel")}</button>
          <button type="button" className="btn primary" disabled={!atRisk.rows.length || exporting} onClick={() => exportFile("pdf")}>{t("exportPdf")}</button>
        </div>
      </div>
      {exportError && <Banner kind="error" title={t("exportFail")} />}

      <div className="panel dist">
        <div className="sec-h"><h2>{t("distTitle")}</h2><small>{t("distHint")}</small></div>
        <Histogram students={students} activeBin={bin} onSelectBin={(b) => { setBin(b); setVisible(LIST_PAGE_SIZE); }} />
      </div>

      <div className="grid2">
        <aside className="panel list">
          <div className="sec-h"><h2>{t("listTitle")}</h2><small>{t("listHint")}</small></div>
          <input id="batch-search" className="search" type="search" placeholder={t("search")} value={query}
                 onChange={(e) => { setQuery(e.target.value); setVisible(LIST_PAGE_SIZE); }} />
          <div className="filters">
            {[["all", "fAll", students.length], ["high", "fHigh", counts.high], ["mid", "fMid", counts.mid], ["low", "fLow", counts.low]].map(([k, key, n]) => (
              <button key={k} type="button" className="chip" aria-pressed={filter === k}
                      onClick={() => { setFilter(k); setVisible(LIST_PAGE_SIZE); }}>
                {k !== "all" && <i className="dot" style={{ background: `var(${LEVEL_VAR[k]})` }} />}
                {t(key)} <span className="num">{n}</span>
              </button>
            ))}
            {bin !== null && (
              <button type="button" className="chip range" onClick={() => setBin(null)}>
                <span className="num">{t("rangeChip", bin * 5, bin * 5 + 5)}</span> ×
              </button>
            )}
          </div>
          <div className="rows">
            {filtered.length === 0 && <p className="empty">{t("noMatch")}</p>}
            {filtered.slice(0, visible).map((s) => {
              const lv = levelOf(s.p);
              return (
                <button key={s.uid} type="button" className="row" aria-current={s.uid === selected} onClick={() => select(s.uid)}>
                  <span className="stripe" style={{ background: `var(${LEVEL_VAR[lv]})` }} />
                  <span>
                    <span className="nm">{displayName(s)}</span>{" "}
                    {s.id && <span className="id num">{s.id}</span>}
                    <span className="bar"><i style={{ width: `${s.p * 100}%`, background: `var(${LEVEL_VAR[lv]})` }} /></span>
                  </span>
                  <span className="end"><span className="pct num">{pct(s.p)}</span><RiskPill p={s.p} /></span>
                </button>
              );
            })}
          </div>
          {filtered.length > visible && (
            <button type="button" className="btn more" onClick={() => setVisible((v) => v + LIST_PAGE_SIZE)}>
              {t("showMore", Math.min(LIST_PAGE_SIZE, filtered.length - visible))}
            </button>
          )}
        </aside>

        <div ref={detailRef} aria-live="polite">
          {current ? (
            <StudentDetail
              key={`${data.token}:${current.uid}:${checkpoint}`}
              cacheKey={`${data.token}:${current.uid}:${checkpoint}`}
              checkpoint={checkpoint}
              {...detailProps}
              row={current.row}
              title={displayName(current)}
              subtitle={
                <>
                  {current.id && <span>{t("idLabel")} <span className="num">{current.id}</span></span>}
                  {current.rowIndex !== null && <span>· {t("rowLabel")} <span className="num">{current.rowIndex + 1}</span></span>}
                </>
              }
            />
          ) : (
            <div className="panel placeholder"><h3>{t("pickStudent")}</h3><p>{t("pickStudentB")}</p></div>
          )}
        </div>
      </div>
    </section>
  );
}
