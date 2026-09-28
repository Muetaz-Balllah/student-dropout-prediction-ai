import { useEffect, useRef, useState } from "react";

/** One shared tooltip for every element carrying a data-tip attribute (chart marks). */
export default function Tooltip() {
  const [tip, setTip] = useState(null);
  const ref = useRef(null);

  useEffect(() => {
    const move = (e) => {
      const el = e.target instanceof Element ? e.target.closest("[data-tip]") : null;
      setTip(el ? { text: el.getAttribute("data-tip"), x: e.clientX, y: e.clientY } : null);
    };
    const hide = () => setTip(null);
    document.addEventListener("mousemove", move);
    window.addEventListener("scroll", hide, true);
    return () => {
      document.removeEventListener("mousemove", move);
      window.removeEventListener("scroll", hide, true);
    };
  }, []);

  if (!tip) return null;
  const w = ref.current ? ref.current.offsetWidth : 200;
  const left = Math.max(8, Math.min(tip.x + 14, window.innerWidth - w - 8));
  return <div ref={ref} className="tip" style={{ left, top: tip.y + 16 }}>{tip.text}</div>;
}
