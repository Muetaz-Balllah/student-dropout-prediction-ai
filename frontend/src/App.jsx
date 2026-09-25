import { useEffect, useState } from "react";
import { useI18n } from "./i18n";
import { ApiError, getHealth } from "./api";
import { API_BASE } from "./config";
import BatchView from "./components/BatchView";
import SingleView from "./components/SingleView";
import Tooltip from "./components/Tooltip";
import { Banner } from "./components/StudentDetail";

const STATUS_KEY = { checking: "statusChecking", ok: "statusOk", degraded: "statusDegraded", offline: "statusOffline" };

function readTab() {
  try { return localStorage.getItem("maven.tab") === "single" ? "single" : "batch"; } catch { return "batch"; }
}

export default function App() {
  const { t, toggle } = useI18n();
  const [tab, setTab] = useState(readTab);
  const [health, setHealth] = useState("checking");

  useEffect(() => {
    getHealth()
      .then((h) => setHealth(h && h.status === "ok" ? "ok" : "degraded"))
      .catch((e) => setHealth(e instanceof ApiError && e.status === 0 ? "offline" : "degraded"));
  }, []);

  const openTab = (next) => {
    setTab(next);
    try { localStorage.setItem("maven.tab", next); } catch { /* storage unavailable */ }
  };

  return (
    <>
      <header className="mast">
        <div className="wrap">
          <div className="mast-top">
            <div className="brandlock" aria-label="Samsung Innovation Campus">
              <span className="wordmark">SAMSUNG</span>
              <span className="lockdiv" />
              <span className="sic"><b>Innovation Campus</b><span>SIC · AI Course</span></span>
            </div>
            <div className="mast-tools">
              <span className="status" data-state={health}><i />{t(STATUS_KEY[health])}</span>
              <span>{t("finalProject")}</span>
              <span className="team-badge">TEAM MAVEN</span>
              <button type="button" className="lang-btn" onClick={toggle}>{t("langSwitch")}</button>
            </div>
          </div>
          <div className="mast-main">
            <div>
              <div className="eyebrow">{t("eyebrow")}</div>
              <h1>{t("heroTitle")}</h1>
              <p>{t("heroText")}</p>
            </div>
            <div className="legend-bands" aria-label={t("bandsTitle")}>
              <span className="lb-title">{t("bandsTitle")}</span>
              <div className="lb-row">
                <i style={{ flex: 40, background: "#2FB47A" }} />
                <i style={{ flex: 30, background: "#E3A21A" }} />
                <i style={{ flex: 30, background: "#E0485A" }} />
              </div>
              <div className="lb-labels"><span>0%</span><span>{t("bandMid")}</span><span>{t("bandHigh")}</span><span>100%</span></div>
            </div>
          </div>
          <nav className="tabs" role="tablist">
            {[["batch", "tabBatch"], ["single", "tabSingle"]].map(([id, key]) => (
              <button key={id} id={"tab-" + id} type="button" role="tab" className="tab"
                      aria-selected={tab === id} aria-controls={"view-" + id} onClick={() => openTab(id)}>
                {t(key)}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="wrap">
        {health === "offline" && (
          <Banner kind="error" title={t("bannerOfflineT")}
                  body={<>{t("bannerOfflineB")} <span className="code">cd backend &amp;&amp; uvicorn main:app --reload</span> · <span className="code">{API_BASE}</span></>} />
        )}
        {health === "degraded" && (
          <Banner kind="warn" title={t("bannerDegradedT")}
                  body={<>{t("bannerDegradedB")} <span className="code">models/dropout_model.pkl</span> · <span className="code">models/label_encoder.pkl</span></>} />
        )}
        {/* Both views stay mounted so switching tabs keeps the uploaded batch and the form. */}
        <div id="view-batch" role="tabpanel" aria-labelledby="tab-batch" hidden={tab !== "batch"}><BatchView /></div>
        <div id="view-single" role="tabpanel" aria-labelledby="tab-single" hidden={tab !== "single"}><SingleView /></div>
      </main>

      <footer>
        <div className="wrap"><span>{t("footerL")}</span><span>{t("footerR")}</span></div>
      </footer>
      <Tooltip />
    </>
  );
}
