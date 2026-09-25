// Bar with a rounded data end (top) and a square base.
export function barPath(x, y, w, h, r = 4) {
  r = Math.min(r, h, w / 2);
  return `M${x} ${y + h}V${y + r}Q${x} ${y} ${x + r} ${y}H${x + w - r}Q${x + w} ${y} ${x + w} ${y + r}V${y + h}Z`;
}

export const MONO = "IBM Plex Mono, monospace";
