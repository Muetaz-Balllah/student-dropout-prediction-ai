import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { BIN, BY_NAME, CODES, STR } from "./lib/dictionary";

const LangContext = createContext(null);

function readSaved() {
  try {
    const v = localStorage.getItem("maven.lang");
    return v === "ar" || v === "en" ? v : "en";
  } catch {
    return "en";
  }
}

export function LangProvider({ children }) {
  const [lang, setLangState] = useState(readSaved);

  useEffect(() => {
    document.documentElement.lang = lang;
    document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
    document.title = STR[lang].docTitle;
    try { localStorage.setItem("maven.lang", lang); } catch { /* storage unavailable */ }
  }, [lang]);

  const t = useCallback((key, ...args) => {
    const s = STR[lang][key] ?? STR.en[key] ?? key;
    return s.replace(/\{(\d+)\}/g, (_, i) => String(args[i] ?? ""));
  }, [lang]);

  const value = useMemo(() => {
    const li = lang === "ar" ? 1 : 0;
    const featureLabel = (name) => (BY_NAME[name] ? BY_NAME[name][lang] : name);
    const codeLabel = (set, code) => (CODES[set][code] ? CODES[set][code][li] : null);

    /** Human-readable value of a feature in the current language. */
    const featureValue = (name, raw) => {
      if (raw === null || raw === undefined || raw === "" || Number.isNaN(Number(raw))) return "—";
      const v = Number(raw);
      const f = BY_NAME[name];
      if (!f) return String(raw);
      if (f.type === "bin") {
        const set = name === "Tuition fees up to date" ? BIN.fees : BIN[f.extra.bin];
        return set[v] ? set[v][li] : String(v);
      }
      if (f.type === "code") return codeLabel(f.extra.codes, v) ?? (lang === "ar" ? "رمز " : "code ") + v;
      if (name.startsWith("Curricular") && name.endsWith("(grade)")) return v.toFixed(1) + " / 20";
      if (f.type === "float") return String(Math.round(v * 100) / 100);
      return String(v);
    };

    return {
      lang, li, rtl: lang === "ar", t,
      toggle: () => setLangState((l) => (l === "en" ? "ar" : "en")),
      featureLabel, featureValue, codeLabel,
    };
  }, [lang, t]);

  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

export const useI18n = () => useContext(LangContext);
