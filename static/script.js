const GRADES = [
  { label: "No diabetic retinopathy", color: "#1fae66",
    description: "No signs of diabetic retinopathy were detected. Continue regular yearly eye checks." },
  { label: "Mild NPDR", color: "#c99700",
    description: "Mild non-proliferative retinopathy, typically microaneurysms. Keep blood sugar and blood pressure controlled and re-check within a year." },
  { label: "Moderate NPDR", color: "#e8740c",
    description: "Moderate non-proliferative retinopathy, with signs of damaged or blocked vessels. See an ophthalmologist." },
  { label: "Severe NPDR", color: "#e5484d",
    description: "Severe non-proliferative retinopathy with widespread vessel damage. Urgent ophthalmologist referral is advised." },
  { label: "Proliferative DR", color: "#9b51e0",
    description: "The most advanced stage, with abnormal new blood vessels. Seek specialist care immediately." },
];
const HISTORY_KEY = "retinaai-history";
const THEME_KEY = "retinaai-theme";
const MAX_HISTORY = 30;

const $ = (id) => document.getElementById(id);
const percent = (x) => `${(x * 100).toFixed(1)}%`;

let selectedFile = null;
let requestId = 0; // lets a late response for a removed image be ignored

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, attrs);
  node.append(...children);
  return node;
}

function store(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Storage full or blocked: the app still works without it.
  }
}

function load(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

/* ---------- navigation and theme ---------- */

function showView() {
  const views = [...document.querySelectorAll(".view")];
  const name = views.some((v) => v.dataset.view === location.hash.slice(1))
    ? location.hash.slice(1) : "screen";
  views.forEach((v) => { v.hidden = v.dataset.view !== name; });
  document.querySelectorAll("nav a").forEach((a) =>
    a.classList.toggle("active", a.hash === `#${name}`));
  window.scrollTo(0, 0);
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  store(THEME_KEY, theme);
}

/* ---------- upload and analysis ---------- */

function showError(message) {
  $("errorBox").textContent = message || "";
  $("errorBox").hidden = !message;
}

function showPanel(name) {
  ["placeholder", "loading", "result"].forEach((id) => { $(id).hidden = id !== name; });
}

function selectFile(file) {
  if (!file) return;
  if (!/\.(jpe?g|png)$/i.test(file.name)) return showError("Please choose a JPG or PNG image.");
  if (file.size > 15 * 1024 * 1024) return showError("Image is larger than 15 MB.");
  clearUpload();
  selectedFile = file;
  $("previewImg").src = URL.createObjectURL(file);
  $("fileName").textContent = file.name;
  $("preview").hidden = false;
  $("dropZone").hidden = true;
  $("analyzeBtn").disabled = false;
}

function clearUpload() {
  requestId += 1;
  selectedFile = null;
  URL.revokeObjectURL($("previewImg").src);
  $("previewImg").removeAttribute("src");
  $("fileInput").value = "";
  $("preview").hidden = true;
  $("dropZone").hidden = false;
  $("analyzeBtn").disabled = true;
  $("analyzeBtn").textContent = "Analyze image";
  showError("");
  showPanel("placeholder");
}

async function analyze() {
  if (!selectedFile) return;
  const id = ++requestId;
  const button = $("analyzeBtn");
  button.disabled = true;
  button.textContent = "Analyzing…";
  showError("");
  showPanel("loading");

  const body = new FormData();
  body.append("file", selectedFile);
  try {
    const response = await fetch("predict", { method: "POST", body });
    const data = await response.json();
    if (id !== requestId) return;
    if (!response.ok) throw new Error(data.error || "The server could not analyze this image.");
    showResult(data);
    saveHistory(data);
  } catch (error) {
    if (id !== requestId) return;
    showPanel("placeholder");
    // fetch raises TypeError when the server cannot be reached
    showError(error instanceof TypeError || error instanceof SyntaxError
      ? "Could not reach the server. Make sure app.py is running."
      : error.message);
  }
  button.disabled = false;
  button.textContent = "Analyze image";
}

function referralAdvice(data) {
  if (!data.is_fundus) return "No advice: please upload a fundus photograph.";
  if (data.grade >= 2) return "Referral to an eye specialist is recommended.";
  if (data.referable_probability >= 0.3) {
    return `Borderline: ${percent(data.referable_probability)} chance of grade 2 or higher. Have a specialist check.`;
  }
  return "No urgent referral suggested by this scan.";
}

function probabilityBars(target, values) {
  target.replaceChildren(...values.map((value, i) => {
    const fill = el("i");
    fill.style.width = percent(value);
    fill.style.background = GRADES[i].color;
    return el("div", { className: "bar" },
      el("span", { textContent: `${i} · ${GRADES[i].label}` }),
      el("div", {}, fill),
      el("b", { textContent: percent(value) }));
  }));
}

function showResult(data) {
  const info = GRADES[data.grade];
  const parts = [$("reference").value.trim() || "No reference", $("eye").value, new Date().toLocaleString()];
  $("reportMeta").textContent = parts.filter(Boolean).join(" · ");
  $("warnings").replaceChildren(...data.warnings.map((w) => el("li", { textContent: w })));
  $("warnings").hidden = data.warnings.length === 0;
  $("verdict").style.setProperty("--grade", info.color);
  $("gradeNumber").textContent = data.grade;
  $("gradeLabel").textContent = info.label;
  $("referral").textContent = referralAdvice(data);
  $("confidence").textContent = percent(data.confidence);
  $("description").textContent = info.description;
  $("scale").replaceChildren(...GRADES.map((g, i) => {
    const step = el("span", { textContent: i, className: i === data.grade ? "on" : "" });
    step.style.setProperty("--grade", g.color);
    return step;
  }));
  $("originalImg").src = data.processed_image;
  $("baseImg").src = data.processed_image;
  $("heatmapImg").src = data.heatmap;
  $("opacity").value = 100;
  $("heatmapImg").style.opacity = 1;
  probabilityBars($("bars"), data.all_probabilities);
  showPanel("result");
}

/* ---------- history ---------- */

function readHistory() {
  try {
    const entries = JSON.parse(load(HISTORY_KEY));
    return Array.isArray(entries) ? entries.filter((e) => GRADES[e?.grade]) : [];
  } catch {
    return [];
  }
}

function saveHistory(data) {
  const entry = {
    grade: data.grade,
    confidence: data.confidence,
    reference: $("reference").value.trim(),
    eye: $("eye").value,
    time: new Date().toLocaleString(),
    image: data.processed_image,
  };
  store(HISTORY_KEY, JSON.stringify([entry, ...readHistory()].slice(0, MAX_HISTORY)));
  renderHistory();
}

function statCard(name, value, hint) {
  return el("div", { className: "stat" },
    el("span", { textContent: name }),
    el("strong", { textContent: value }),
    el("small", { textContent: hint }));
}

function table(target, rows) {
  target.replaceChildren(...rows.map((row, r) =>
    el("tr", {}, ...row.map((cell) => {
      const node = el(r === 0 ? "th" : "td");
      node.append(cell instanceof Node ? cell : String(cell));
      return node;
    }))));
}

function renderHistory() {
  const all = readHistory();
  const query = $("search").value.trim().toLowerCase();
  const entries = all.filter((e) => (e.reference || "").toLowerCase().includes(query));
  $("historyCount").textContent = all.length;
  $("historyStats").replaceChildren(
    statCard("Scans", all.length, "Stored in this browser"),
    statCard("Referrals advised", all.filter((e) => e.grade >= 2).length, "Grade 2 or higher"),
    statCard("No disease found", all.filter((e) => e.grade === 0).length, "Grade 0"));
  $("historyEmpty").hidden = entries.length > 0;
  $("historyTable").hidden = entries.length === 0;
  table($("historyTable"), [["Image", "Reference", "Eye", "Result", "Confidence", "Date"],
    ...entries.map((e) => {
      const badge = el("span", { className: "badge", textContent: `${e.grade} · ${GRADES[e.grade].label}` });
      badge.style.setProperty("--grade", GRADES[e.grade].color);
      return [el("img", { src: e.image, alt: "" }), e.reference || "—", e.eye || "—",
        badge, percent(e.confidence), e.time];
    })]);
}

function exportCsv() {
  const entries = readHistory();
  if (!entries.length) return;
  // A leading =, +, - or @ would be run as a formula by spreadsheet programs
  const quote = (v) => `"${String(v ?? "").replace(/^[=+\-@]/, "'$&").replace(/"/g, '""')}"`;
  const rows = [["Reference", "Eye", "Grade", "Label", "Confidence", "Date"],
    ...entries.map((e) => [e.reference, e.eye, e.grade, GRADES[e.grade].label, percent(e.confidence), e.time])];
  const url = URL.createObjectURL(new Blob(["\ufeff" + rows.map((r) => r.map(quote).join(",")).join("\r\n")],
    { type: "text/csv" }));
  el("a", { href: url, download: "retinaai-history.csv" }).click();
  URL.revokeObjectURL(url);
}

/* ---------- model performance and server ---------- */

async function loadMetrics() {
  try {
    const response = await fetch("metrics");
    if (!response.ok) throw new Error();
    const m = await response.json();
    $("perfNote").textContent =
      `Measured on ${m.test_images} test images the model never trained on (trained ${m.trained_on}).`;
    $("stats").replaceChildren(
      statCard("Accuracy", percent(m.accuracy), `Always guessing the commonest grade: ${percent(m.majority_baseline)}`),
      statCard("Quadratic kappa", m.quadratic_kappa.toFixed(3), "Agreement with the labels; 1.0 is perfect"),
      statCard("Sensitivity", percent(m.referable_sensitivity), "Grade 2+ cases caught"),
      statCard("Specificity", percent(m.referable_specificity), "Grade 0–1 cases cleared"));
    probabilityBars($("recallBars"), m.per_grade.map((g) => g.recall));
    table($("gradeTable"), [["Grade", "Precision", "Recall", "F1", "Test images"],
      ...m.per_grade.map((g) => [g.grade, percent(g.precision), percent(g.recall), percent(g.f1), g.support])]);
    table($("matrixTable"), [["", 0, 1, 2, 3, 4],
      ...m.confusion_matrix.map((row, i) => [i, ...row])]);
    // Shade each cell by its share of the actual grade
    m.confusion_matrix.forEach((row, i) => {
      const total = row.reduce((a, b) => a + b, 0) || 1;
      row.forEach((n, j) => {
        $("matrixTable").rows[i + 1].cells[j + 1].style.background =
          `rgba(14, 140, 190, ${(0.7 * n) / total})`;
      });
    });
    $("perfBody").hidden = false;
  } catch {
    $("perfNote").textContent = "No evaluation results yet. Run train.py to create them.";
  }
}

async function checkServer() {
  const status = $("status");
  try {
    const data = await (await fetch("health")).json();
    status.textContent = data.model_loaded ? "Model ready" : "Model not loaded";
    status.className = data.model_loaded ? "status ok" : "status bad";
  } catch {
    status.textContent = "Server offline";
    status.className = "status bad";
  }
}

/* ---------- wiring ---------- */

const dropZone = $("dropZone");
["dragenter", "dragover", "dragleave", "drop"].forEach((type) => dropZone.addEventListener(type, (e) => {
  e.preventDefault();
  dropZone.classList.toggle("dragover", type === "dragenter" || type === "dragover");
}));
dropZone.addEventListener("drop", (e) => selectFile(e.dataTransfer.files[0]));
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("fileInput").click();
  }
});
// Stop the browser from opening a file dropped outside the drop zone
["dragover", "drop"].forEach((type) => window.addEventListener(type, (e) => e.preventDefault()));
$("fileInput").addEventListener("change", () => selectFile($("fileInput").files[0]));
$("removeBtn").addEventListener("click", clearUpload);
$("resetBtn").addEventListener("click", () => {
  clearUpload();
  $("reference").value = "";
  $("eye").value = "";
});
$("analyzeBtn").addEventListener("click", analyze);
$("printBtn").addEventListener("click", () => window.print());
$("opacity").addEventListener("input", (e) => { $("heatmapImg").style.opacity = e.target.value / 100; });
$("search").addEventListener("input", renderHistory);
$("exportBtn").addEventListener("click", exportCsv);
$("clearHistory").addEventListener("click", () => {
  if (confirm("Delete all saved scans from this browser?")) {
    store(HISTORY_KEY, "[]");
    renderHistory();
  }
});
$("themeBtn").addEventListener("click", () =>
  setTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light"));
window.addEventListener("hashchange", showView);

$("gradeGuide").replaceChildren(...GRADES.map((g, i) => {
  const card = el("div", {},
    el("strong", { textContent: `${i} · ${g.label}` }),
    el("p", { textContent: g.description }));
  card.style.setProperty("--grade", g.color);
  return card;
}));

setTheme(load(THEME_KEY) === "light" ? "light" : "dark");
showView();
renderHistory();
checkServer();
loadMetrics();
