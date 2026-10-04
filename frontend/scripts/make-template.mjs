// Builds public/student_template.xlsx, the blank file users download, fill in and upload.
// Columns, ranges and codes come from src/lib/dictionary.js, so the template always matches
// what the upload checks. Run after changing the dictionary:  npm run template
import { readFileSync } from "node:fs";
import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import ExcelJS from "exceljs";
import { BIN, CODES, FEATURES, STR } from "../src/lib/dictionary.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(HERE, "../public/student_template.xlsx");
const DATASET = resolve(HERE, "../../data/raw/students_dropout_academic_success.csv");
const DATA_ROWS = 1000; // rows that get validation + input hints in the Students sheet
const EXAMPLE_ROWS = [0, 1, 2]; // dataset rows copied to the Example sheet

const GROUP_COLOR = {
  gPersonal: "FFE6EAF8", gAcademic: "FFDDF1F2", gFamily: "FFFBF1D9",
  gFinance: "FFFBE7E9", gSem1: "FFE1F3EA", gSem2: "FFD3EEDF", gEcon: "FFEDEFF5",
};
const ID_COLOR = "FFF2F4F9";
const HEAD_FONT = { bold: true, color: { argb: "FF0E1733" } };
const BORDER = { bottom: { style: "thin", color: { argb: "FFA9B1C8" } } };

const binSet = (f) => (f.name === "Tuition fees up to date" ? BIN.fees : BIN[f.extra.bin]);
const codeSet = (f) => CODES[f.extra.codes];

/** Allowed values in both languages, e.g. "Whole number 0–30" / "عدد صحيح 0–30". */
function allowed(f) {
  const { min, max } = f.extra;
  switch (f.type) {
    case "bin": {
      const s = binSet(f);
      return [`1 = ${s[1][0]}, 0 = ${s[0][0]}`, `1 = ${s[1][1]}، 0 = ${s[0][1]}`];
    }
    case "code":
      return [`Code from the "Codes" sheet (${Object.keys(codeSet(f)).length} options)`,
        `رمز من ورقة "Codes" (عدد الخيارات: ${Object.keys(codeSet(f)).length})`];
    case "int":
      return f.extra.hint
        ? [`Whole number ${min}–${max} (dataset code, see UCI documentation)`, `عدد صحيح ${min}–${max} (رمز حسب توثيق مجموعة البيانات UCI)`]
        : [`Whole number ${min}–${max}`, `عدد صحيح ${min}–${max}`];
    default:
      return [`Number ${min} to ${max} (decimals allowed)`, `رقم من ${min} إلى ${max} (يقبل الكسور)`];
  }
}

function validation(f, codeRange) {
  const base = {
    allowBlank: false, showInputMessage: true, showErrorMessage: true, errorStyle: "stop",
    promptTitle: f.en.slice(0, 32), prompt: `${f.ar}\n${allowed(f)[0]}`.slice(0, 255),
    errorTitle: "Invalid value", error: `${allowed(f)[0]}\n${allowed(f)[1]}`.slice(0, 255),
  };
  if (f.type === "bin") return { ...base, type: "list", formulae: ['"0,1"'] };
  if (f.type === "code") return { ...base, type: "list", formulae: [codeRange] };
  const kind = f.type === "int" ? "whole" : "decimal";
  return { ...base, type: kind, operator: "between", formulae: [f.extra.min, f.extra.max] };
}

function datasetRows() {
  const [head, ...lines] = readFileSync(DATASET, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return EXAMPLE_ROWS.map((i) => Object.fromEntries(lines[i].split(",").map((v, j) => [cols[j], Number(v)])));
}

const wb = new ExcelJS.Workbook();
wb.creator = "Team Maven";
wb.created = new Date();

// The upload reads the FIRST sheet, so Students must stay first.
const students = wb.addWorksheet("Students", { views: [{ state: "frozen", xSplit: 2, ySplit: 1 }] });
const guide = wb.addWorksheet("Guide", { views: [{ state: "frozen", ySplit: 11 }] });
const codes = wb.addWorksheet("Codes", { views: [{ state: "frozen", ySplit: 1 }] });
const example = wb.addWorksheet("Example", { views: [{ state: "frozen", xSplit: 2, ySplit: 1 }] });

// ---------- Codes: one block per coded column; the list ranges feed the dropdowns ----------
codes.columns = [
  { header: "Column", key: "col", width: 26 }, { header: "Code", key: "code", width: 8 },
  { header: "English", key: "en", width: 44 }, { header: "العربية", key: "ar", width: 40 },
];
codes.getRow(1).font = HEAD_FONT;
const codeRanges = {};
for (const f of FEATURES.filter((x) => x.type === "code")) {
  const first = codes.rowCount + 1;
  for (const [code, [en, ar]] of Object.entries(codeSet(f))) codes.addRow({ col: f.name, code: Number(code), en, ar });
  codeRanges[f.name] = `Codes!$B$${first}:$B$${codes.rowCount}`;
  codes.getRow(first).border = { top: { style: "thin", color: { argb: "FFA9B1C8" } } };
}

// ---------- Students + Example: same header ----------
const header = [
  { name: "Student_ID", width: 14, fill: ID_COLOR },
  { name: "Name", width: 22, fill: ID_COLOR },
  ...FEATURES.map((f) => ({ name: f.name, width: Math.max(14, Math.min(30, f.name.length + 2)), fill: GROUP_COLOR[f.group], f })),
];
for (const ws of [students, example]) {
  ws.columns = header.map((h) => ({ header: h.name, width: h.width }));
  const row = ws.getRow(1);
  row.height = 48;
  header.forEach((h, i) => {
    const c = row.getCell(i + 1);
    c.font = HEAD_FONT;
    c.fill = { type: "pattern", pattern: "solid", fgColor: { argb: h.fill } };
    c.alignment = { wrapText: true, vertical: "middle" };
    c.border = BORDER;
    if (ws === students) {
      c.note = h.f
        ? `${h.f.en} — ${h.f.ar}\n${allowed(h.f)[0]}\n${allowed(h.f)[1]}`
        : `Optional / اختياري — ${h.name === "Name" ? "student name / اسم الطالب" : "your ID / رقم الطالب"}`;
    }
  });
}
// Validation is stored per range, so blank rows stay blank and are not read as students.
header.forEach((h, i) => {
  if (!h.f) return;
  const col = students.getColumn(i + 1).letter;
  students.dataValidations.add(`${col}2:${col}${DATA_ROWS + 1}`, validation(h.f, codeRanges[h.f.name]));
});
datasetRows().forEach((r, n) => {
  example.addRow([`S${String(n + 1).padStart(3, "0")}`, `Example student ${n + 1}`, ...FEATURES.map((f) => r[f.name])]);
});

// ---------- Guide ----------
guide.columns = [
  { width: 5 }, { width: 44 }, { width: 32 }, { width: 30 }, { width: 22 }, { width: 46 }, { width: 46 }, { width: 10 },
];
const intro = [
  ["How to fill this file", "طريقة تعبئة الملف"],
  ["1. Enter one student per row in the \"Students\" sheet, starting at row 2.", "1. أدخل طالباً واحداً في كل صف في ورقة \"Students\" ابتداءً من الصف 2."],
  ["2. Do not rename the header row. Keep \"Students\" as the first sheet.", "2. لا تغيّر أسماء الأعمدة في الصف الأول، وأبقِ ورقة \"Students\" هي الأولى."],
  ["3. Student_ID and Name are optional. All other 36 columns are required, numbers only.", "3. عمودا Student_ID و Name اختياريان، وباقي الأعمدة الـ 36 إلزامية وأرقام فقط."],
  ["4. Coded columns use the numbers in the \"Codes\" sheet; yes/no columns use 1 and 0.", "4. الأعمدة المرمّزة تأخذ الأرقام من ورقة \"Codes\"، وأعمدة نعم/لا تأخذ 1 أو 0."],
  ["5. Click a header or cell to see its allowed range. The \"Example\" sheet shows 3 filled rows.", "5. اضغط على أي خلية لترى النطاق المسموح، وورقة \"Example\" فيها 3 صفوف معبأة كمثال."],
  ["6. Save as .xlsx (or .csv) and upload it on the Batch analysis tab.", "6. احفظ الملف بصيغة xlsx أو csv وارفعه في تبويب التحليل الجماعي."],
];
intro.forEach(([en, ar], i) => {
  const r = guide.addRow(["", en, "", "", "", ar]);
  guide.mergeCells(r.number, 2, r.number, 5);
  guide.mergeCells(r.number, 6, r.number, 8);
  r.getCell(6).alignment = { horizontal: "right", readingOrder: "rtl" };
  if (i === 0) r.font = { bold: true, size: 14, color: { argb: "FF1428A0" } };
});
guide.addRow([]);
guide.addRow([]);
guide.addRow([]);
const gh = guide.addRow(["#", "Column name (exact)", "Field", "الحقل", "Group / المجموعة", "Allowed values", "القيم المسموحة", "Example"]);
gh.font = HEAD_FONT;
gh.eachCell((c) => { c.fill = { type: "pattern", pattern: "solid", fgColor: { argb: ID_COLOR } }; c.border = BORDER; });
const ex = datasetRows()[0];
guide.addRow(["", "Student_ID", "Student ID (optional)", "رقم الطالب (اختياري)", "", "Any text", "أي نص", "S001"]);
guide.addRow(["", "Name", "Student name (optional)", "اسم الطالب (اختياري)", "", "Any text", "أي نص", "Example student 1"]);
FEATURES.forEach((f, i) => {
  const [en, ar] = allowed(f);
  const r = guide.addRow([i + 1, f.name, f.en, f.ar, `${STR.en[f.group]} / ${STR.ar[f.group]}`, en, ar, ex[f.name]]);
  r.getCell(2).fill = { type: "pattern", pattern: "solid", fgColor: { argb: GROUP_COLOR[f.group] } };
  r.getCell(4).alignment = { horizontal: "right", readingOrder: "rtl" };
  r.getCell(7).alignment = { horizontal: "right", readingOrder: "rtl", wrapText: true };
  r.getCell(6).alignment = { wrapText: true };
});

await mkdir(dirname(OUT), { recursive: true });
await wb.xlsx.writeFile(OUT);
console.log(`Wrote ${OUT}`);
