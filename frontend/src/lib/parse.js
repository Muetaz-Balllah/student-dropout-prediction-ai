// Reads uploaded files in the browser and lines batch results back up with their rows.
// The batch endpoint returns only {student, dropout_probability, risk_level}, so the row
// kept here is what gets re-sent to /dropout-prediction/predict for the top factors.
import { FEATURES } from "./dictionary";

// Same order the backend uses (services/predictor.py) to pick the label column.
const BACKEND_ID_COLUMNS = ["Student_ID", "student_id", "الاسم", "Name", "ID"];
const NAME_COLUMNS = ["Name", "name", "الاسم", "Student_Name", "student_name"];
const ID_COLUMNS = ["Student_ID", "student_id", "ID", "id"];
const UNNAMED_RE = /^طالب رقم (\d+)$/;

/** CSV parser: quotes, escaped quotes, CRLF, BOM. */
export function parseCsv(text) {
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  const out = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; } else quoted = false;
      } else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(field); field = "";
      if (row.length > 1 || row[0] !== "") out.push(row);
      row = [];
    } else field += c;
  }
  if (field !== "" || row.length) { row.push(field); out.push(row); }
  const [headers = [], ...body] = out;
  const rows = body.map((cells) => Object.fromEntries(headers.map((h, i) => [h, cells[i] ?? ""])));
  return { headers, rows };
}

/** -> {headers, rows[]}, rows keyed by column name. Excel reads the first sheet, like pandas. */
export async function readFile(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".csv")) return parseCsv(await file.text());
  const XLSX = await import("xlsx");
  const wb = XLSX.read(await file.arrayBuffer(), { type: "array" });
  const ws = wb.Sheets[wb.SheetNames[0]];
  const headers = (XLSX.utils.sheet_to_json(ws, { header: 1 })[0] || []).map(String);
  const rows = XLSX.utils.sheet_to_json(ws, { defval: "" });
  return { headers, rows };
}

export const isNumeric = (v) => v !== "" && v !== null && v !== undefined && Number.isFinite(Number(v));

/** Columns the chosen model actually reads. sem1 drops every 2nd-semester field. */
export function featuresFor(checkpoint) {
  return checkpoint === "sem1" ? FEATURES.filter((f) => f.group !== "gSem2") : FEATURES;
}

/** Row keyed by dataset column -> StudentFeatures JSON. Throws with .columns listing bad cells. */
export function toPayload(row, checkpoint = "sem2") {
  const payload = {};
  const bad = [];
  for (const f of featuresFor(checkpoint)) {
    const v = row[f.name];
    if (!isNumeric(v)) bad.push(f.name);
    else payload[f.key] = Number(v);
  }
  if (bad.length) {
    const err = new Error(bad.join(", "));
    err.columns = bad;
    throw err;
  }
  return payload;
}

export const missingColumns = (headers, checkpoint = "sem2") =>
  featuresFor(checkpoint).map((f) => f.name).filter((n) => !headers.includes(n));

const norm = (v) => String(v ?? "").trim().replace(/\.0+$/, "");
const firstIn = (headers, list) => list.find((c) => headers.includes(c)) || null;

/** Merge the batch response with local rows -> one list, highest risk first. */
export function buildStudents(batch, table) {
  const headers = table ? table.headers : [];
  const rows = table ? table.rows : [];
  const backendIdCol = firstIn(headers, BACKEND_ID_COLUMNS);
  const nameCol = firstIn(headers, NAME_COLUMNS);
  const idCol = firstIn(headers, ID_COLUMNS);

  // Rows grouped by the label the backend will return, consumed in file order.
  const queue = new Map();
  if (backendIdCol) {
    rows.forEach((r, i) => {
      const k = norm(r[backendIdCol]);
      if (!queue.has(k)) queue.set(k, []);
      queue.get(k).push(i);
    });
  }

  const all = [...(batch.at_risk_students || []), ...(batch.safe_students || [])];
  const students = all.map((item, n) => {
    const m = UNNAMED_RE.exec(item.student);
    let rowIndex = null;
    if (m && !backendIdCol) rowIndex = Number(m[1]) - 1;
    else if (backendIdCol) {
      const q = queue.get(norm(item.student));
      if (q && q.length) rowIndex = q.shift();
    }
    const row = rowIndex !== null && rows[rowIndex] ? rows[rowIndex] : null;
    const name = row && nameCol && row[nameCol] !== "" ? String(row[nameCol]) : m ? null : String(item.student);
    const id = row && idCol && row[idCol] !== "" ? norm(row[idCol]) : null;
    return {
      uid: rowIndex !== null ? "r" + rowIndex : "x" + n,
      rowIndex,
      row,
      unnamedN: m ? Number(m[1]) : null,
      name,
      id: id && id !== name ? id : null,
      search: [name, id, rowIndex !== null ? rowIndex + 1 : ""].join(" ").toLowerCase(),
      p: Number(item.dropout_probability),
    };
  });
  students.sort((a, b) => b.p - a.p);
  return students;
}
