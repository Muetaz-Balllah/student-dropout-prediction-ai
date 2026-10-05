// Download the medium- and high-risk students from a batch as Excel or PDF.
import { LEVEL_KEY, levelOf, pct } from "./risk";

const num = (row, name) => {
  const n = Number(row?.[name]);
  return Number.isFinite(n) ? n : 0;
};

const passed = (row, sem) => {
  if (!row) return "—";
  const which = sem === 1 ? "1st" : "2nd";
  return `${num(row, `Curricular units ${which} sem (approved)`)}/${num(row, `Curricular units ${which} sem (enrolled)`)}`;
};

/** Students at medium or high risk, highest probability first. */
export function buildAtRiskTable(students, { t, featureValue, checkpoint, nameOf }) {
  const atRisk = students.filter((s) => levelOf(s.p) !== "low");
  const sem2 = checkpoint !== "sem1";
  const columns = sem2
    ? [
      { key: "n", label: "#", width: 28, num: true },
      { key: "name", label: t("colName"), width: 130 },
      { key: "id", label: t("colId"), width: 70, num: true },
      { key: "row", label: t("colRow"), width: 40, num: true },
      { key: "prob", label: t("colProb"), width: 56, num: true },
      { key: "level", label: t("colLevel"), width: 70 },
      { key: "course", label: t("colCourse"), width: 120 },
      { key: "fees", label: t("colFees"), width: 72 },
      { key: "pass1", label: t("colPass1"), width: 100, num: true },
      { key: "pass2", label: t("colPass2"), width: 100, num: true },
    ]
    : [
      { key: "n", label: "#", width: 32, num: true },
      { key: "name", label: t("colName"), width: 170 },
      { key: "id", label: t("colId"), width: 80, num: true },
      { key: "row", label: t("colRow"), width: 46, num: true },
      { key: "prob", label: t("colProb"), width: 64, num: true },
      { key: "level", label: t("colLevel"), width: 80 },
      { key: "course", label: t("colCourse"), width: 160 },
      { key: "fees", label: t("colFees"), width: 80 },
      { key: "pass1", label: t("colPass1"), width: 74, num: true },
    ];

  const rows = atRisk.map((s, i) => {
    const level = levelOf(s.p);
    return {
      n: String(i + 1),
      name: nameOf(s),
      id: s.id || "—",
      row: s.rowIndex !== null ? String(s.rowIndex + 1) : "—",
      prob: pct(s.p),
      probNum: Math.round(s.p * 1000) / 10,
      level: t(LEVEL_KEY[level]),
      levelKey: level,
      course: s.row ? featureValue("Course", s.row.Course) : "—",
      fees: s.row ? featureValue("Tuition fees up to date", s.row["Tuition fees up to date"]) : "—",
      pass1: passed(s.row, 1),
      pass2: passed(s.row, 2),
    };
  });
  return {
    columns,
    rows,
    high: rows.filter((r) => r.levelKey === "high").length,
    mid: rows.filter((r) => r.levelKey === "mid").length,
  };
}

function saveBlob(bytes, filename, type) {
  const blob = bytes instanceof Blob ? bytes : new Blob([bytes], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export async function downloadAtRiskExcel(table, { title, meta }) {
  const XLSX = await import("xlsx");
  const header = table.columns.map((c) => c.label);
  const body = table.rows.map((r) => table.columns.map((c) => (c.key === "prob" ? r.probNum : r[c.key])));
  const sheet = XLSX.utils.aoa_to_sheet([[title], [meta], [], header, ...body]);
  sheet["!cols"] = table.columns.map((c) => ({ wch: Math.max(12, Math.round(c.width / 7)) }));
  const book = XLSX.utils.book_new();
  XLSX.utils.book_append_sheet(book, sheet, "At risk");
  const out = XLSX.write(book, { bookType: "xlsx", type: "array" });
  saveBlob(out, "dropout-at-risk.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
}

// Landscape A4, drawn on a canvas so Arabic shaping uses the page font, then wrapped in a PDF.
const PAGE_W = 842;
const PAGE_H = 595;
const MARGIN = 28;
const SCALE = 2;
const LEVEL_COLOR = { high: "#C62839", mid: "#B47A00" };

function fitText(ctx, text, maxWidth) {
  const value = String(text ?? "");
  if (ctx.measureText(value).width <= maxWidth) return value;
  let lo = 0;
  let hi = value.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (ctx.measureText(value.slice(0, mid) + "…").width <= maxWidth) lo = mid;
    else hi = mid - 1;
  }
  return (lo ? value.slice(0, lo) : "") + "…";
}

function wrapText(ctx, text, maxWidth) {
  const words = String(text).split(/\s+/);
  const lines = [];
  let line = "";
  for (const word of words) {
    const next = line ? `${line} ${word}` : word;
    if (line && ctx.measureText(next).width > maxWidth) {
      lines.push(line);
      line = word;
    } else line = next;
  }
  if (line) lines.push(line);
  return lines.slice(0, 2);
}

function cellX(columns, index, rtl) {
  if (!rtl) {
    let x = MARGIN;
    for (let i = 0; i < index; i++) x += columns[i].width;
    return x;
  }
  let x = PAGE_W - MARGIN;
  for (let i = 0; i <= index; i++) x -= columns[i].width;
  return x;
}

function drawPage(table, meta, pageRows, page, pages, rtl) {
  const canvas = document.createElement("canvas");
  canvas.width = PAGE_W * SCALE;
  canvas.height = PAGE_H * SCALE;
  const ctx = canvas.getContext("2d");
  ctx.scale(SCALE, SCALE);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, PAGE_W, PAGE_H);

  ctx.fillStyle = "#0A1440";
  ctx.fillRect(0, 0, PAGE_W, 74);
  ctx.fillStyle = "#ffffff";
  ctx.font = '600 18px "Readex Pro", "IBM Plex Sans Arabic", sans-serif';
  ctx.direction = rtl ? "rtl" : "ltr";
  ctx.textAlign = rtl ? "right" : "left";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(meta.title, rtl ? PAGE_W - MARGIN : MARGIN, 32);
  ctx.font = '400 12px "IBM Plex Sans Arabic", "IBM Plex Sans", sans-serif';
  ctx.fillStyle = "#C9D1F2";
  ctx.fillText(meta.line, rtl ? PAGE_W - MARGIN : MARGIN, 54);

  const headY = 90;
  ctx.font = '600 11px "IBM Plex Sans Arabic", "IBM Plex Sans", sans-serif';
  table.columns.forEach((col, i) => {
    const x = cellX(table.columns, i, rtl);
    ctx.fillStyle = "#E6EAF8";
    ctx.fillRect(x, headY, col.width, 28);
    ctx.fillStyle = "#1428A0";
    ctx.textAlign = "center";
    ctx.direction = "ltr";
    ctx.fillText(fitText(ctx, col.label, col.width - 8), x + col.width / 2, headY + 18);
  });

  ctx.font = '400 12px "IBM Plex Sans Arabic", "IBM Plex Sans", sans-serif';
  pageRows.forEach((row, ri) => {
    const y = headY + 28 + ri * 26;
    if (ri % 2 === 0) {
      ctx.fillStyle = "#F7F8FC";
      ctx.fillRect(MARGIN, y, PAGE_W - MARGIN * 2, 26);
    }
    table.columns.forEach((col, i) => {
      const x = cellX(table.columns, i, rtl);
      ctx.fillStyle = col.key === "level" ? LEVEL_COLOR[row.levelKey] : "#0E1733";
      ctx.font = col.key === "level" ? '600 12px "IBM Plex Sans Arabic", "IBM Plex Sans", sans-serif' : '400 12px "IBM Plex Sans Arabic", "IBM Plex Sans", sans-serif';
      if (col.num) {
        ctx.direction = "ltr";
        ctx.textAlign = "center";
        ctx.fillText(fitText(ctx, row[col.key], col.width - 8), x + col.width / 2, y + 17);
      } else {
        ctx.direction = rtl ? "rtl" : "ltr";
        ctx.textAlign = rtl ? "right" : "left";
        const pad = rtl ? x + col.width - 6 : x + 6;
        ctx.fillText(fitText(ctx, row[col.key], col.width - 12), pad, y + 17);
      }
    });
  });

  ctx.strokeStyle = "#DDE2EE";
  ctx.strokeRect(MARGIN, headY, PAGE_W - MARGIN * 2, 28 + pageRows.length * 26);

  ctx.font = '400 10px "IBM Plex Sans Arabic", "IBM Plex Sans", sans-serif';
  ctx.fillStyle = "#6A7391";
  ctx.direction = rtl ? "rtl" : "ltr";
  ctx.textAlign = rtl ? "right" : "left";
  const noteX = rtl ? PAGE_W - MARGIN : MARGIN;
  wrapText(ctx, meta.disclaimer, PAGE_W - MARGIN * 2 - 70).forEach((line, i) => {
    ctx.fillText(line, noteX, PAGE_H - 28 + i * 13);
  });
  ctx.direction = "ltr";
  ctx.textAlign = "right";
  ctx.fillText(`${page} / ${pages}`, PAGE_W - MARGIN, PAGE_H - 16);
  return canvas;
}

/** Wrap JPEG page images in a one-image-per-page PDF. */
export function pdfFromJpegs(pages) {
  const chunks = [];
  let length = 0;
  const add = (data) => {
    const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
    chunks.push(bytes);
    length += bytes.length;
  };
  const offsets = [0];
  const obj = () => offsets.push(length);

  add("%PDF-1.3\n");
  obj();
  add("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
  const kids = pages.map((_, i) => `${3 + i * 3} 0 R`).join(" ");
  obj();
  add(`2 0 obj\n<< /Type /Pages /Count ${pages.length} /Kids [${kids}] >>\nendobj\n`);

  pages.forEach((page, i) => {
    const pageId = 3 + i * 3;
    const content = `q ${PAGE_W} 0 0 ${PAGE_H} 0 0 cm /Im${i} Do Q\n`;
    obj();
    add(
      `${pageId} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${PAGE_W} ${PAGE_H}] ` +
      `/Resources << /XObject << /Im${i} ${pageId + 2} 0 R >> >> /Contents ${pageId + 1} 0 R >>\nendobj\n`
    );
    obj();
    add(`${pageId + 1} 0 obj\n<< /Length ${content.length} >>\nstream\n${content}endstream\nendobj\n`);
    obj();
    add(
      `${pageId + 2} 0 obj\n<< /Type /XObject /Subtype /Image /Width ${page.pxWidth} /Height ${page.pxHeight} ` +
      `/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${page.jpeg.length} >>\nstream\n`
    );
    add(page.jpeg);
    add("\nendstream\nendobj\n");
  });

  const xrefAt = length;
  let xref = `xref\n0 ${offsets.length}\n0000000000 65535 f \n`;
  for (let i = 1; i < offsets.length; i++) xref += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  add(xref);
  add(`trailer\n<< /Size ${offsets.length} /Root 1 0 R >>\nstartxref\n${xrefAt}\n%%EOF`);

  const out = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

async function canvasJpeg(canvas) {
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
  return new Uint8Array(await blob.arrayBuffer());
}

export async function downloadAtRiskPdf(table, meta) {
  await document.fonts.load('600 18px "IBM Plex Sans Arabic"');
  await document.fonts.load('400 12px "IBM Plex Sans Arabic"');
  await document.fonts.ready;
  const perPage = 16;
  const pages = Math.max(1, Math.ceil(table.rows.length / perPage));
  const jpegs = [];
  for (let p = 0; p < pages; p++) {
    const slice = table.rows.slice(p * perPage, (p + 1) * perPage);
    const canvas = drawPage(table, meta, slice, p + 1, pages, meta.rtl);
    jpegs.push({ jpeg: await canvasJpeg(canvas), pxWidth: canvas.width, pxHeight: canvas.height });
  }
  saveBlob(pdfFromJpegs(jpegs), "dropout-at-risk.pdf", "application/pdf");
}
