import { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";
import Tooltip from "./Tooltip";

/**
 * A detail card that opens in a large reading dialog when clicked.
 * The same children render in both places; the dialog copy is only mounted while open.
 */
export default function Expandable({ className, title, children }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const ref = useRef(null);

  useEffect(() => {
    const dlg = ref.current;
    if (!open || !dlg) return undefined;
    if (!dlg.open) dlg.showModal();
    document.documentElement.classList.add("no-scroll");
    return () => document.documentElement.classList.remove("no-scroll");
  }, [open]);

  const close = () => ref.current?.close();

  const onCardClick = (e) => {
    // Let people select text in the card (e.g. to copy the report) without opening the dialog.
    if (window.getSelection()?.toString()) return;
    if (e.target instanceof Element && e.target.closest("a, input, select, textarea")) return;
    setOpen(true);
  };

  return (
    <>
      <div className={`${className} expandable`} onClick={onCardClick}>
        <button type="button" className="expand-btn" aria-label={t("expand", title)} title={t("expand", title)}
                onClick={(e) => { e.stopPropagation(); setOpen(true); }}>
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            <path d="M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5 9 7M2.5 13.5 7 9" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </button>
        {children}
      </div>
      {open && (
        <dialog ref={ref} className="sheet" aria-label={title} onClose={() => setOpen(false)}
                onClick={(e) => { if (e.target === e.currentTarget) close(); }}>
          <div className="sheet-inner">
            <button type="button" className="sheet-close" onClick={close} aria-label={t("close")} title={t("close")}>✕</button>
            <div className={`${className} sheet-body`}>{children}</div>
          </div>
          {/* The page tooltip sits under the modal's top layer, so the dialog carries its own. */}
          <Tooltip />
        </dialog>
      )}
    </>
  );
}
