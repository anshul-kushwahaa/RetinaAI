const GRADES = [
  { label: "No diabetic retinopathy", color: "#2fd27a",
    description: "No signs of diabetic retinopathy were detected. Continue regular yearly eye checks." },
  { label: "Mild NPDR", color: "#f2c230",
    description: "Mild non-proliferative retinopathy, typically microaneurysms. Keep blood sugar and blood pressure controlled and re-check within a year." },
  { label: "Moderate NPDR", color: "#ff9a3c",
    description: "Moderate non-proliferative retinopathy, with signs of damaged or blocked vessels. See an ophthalmologist." },
  { label: "Severe NPDR", color: "#ff5c5c",
    description: "Severe non-proliferative retinopathy with widespread vessel damage. Urgent ophthalmologist referral is advised." },
  { label: "Proliferative DR", color: "#c56bff",
    description: "The most advanced stage, with abnormal new blood vessels. Seek specialist care immediately." },
];
const HISTORY_KEY = "retinaai-history";
const MAX_HISTORY = 12;

const $ = (id) => document.getElementById(id);
const percent = (x) => `${(x * 100).toFixed(1)}%`;

let selectedFile = null;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, attrs);
  node.append(...children);
  return node;
}

function showError(message) {
  $("errorBox").textContent = message || "";
  $("errorBox").hidden = !message;
}

function selectFile(file) {
  if (!file) return;
  if (!/\.(jpe?g|png)$/i.test(file.name)) return showError("Please choose a JPG or PNG image.");
  if (file.size > 15 * 1024 * 1024) return showError("Image is larger than 15 MB.");
  showError("");
  clearResult();
  selectedFile = file;
  URL.revokeObjectURL($("previewImg").src);
  $("previewImg").src = URL.createObjectURL(file);
  $("fileName").textContent = file.name;
  $("preview").hidden = false;
  $("dropZone").hidden = true;
  $("analyzeBtn").disabled = false;
}

function clearUpload() {
  selectedFile = null;
  $("fileInput").value = "";
  $("preview").hidden = true;
  $("dropZone").hidden = false;
  $("analyzeBtn").disabled = true;
}

function clearResult() {
  $("result").hidden = true;
  $("placeholder").hidden = false;
}

async function analyze() {
  if (!selectedFile) return;
  const button = $("analyzeBtn");
  button.disabled = true;
  button.textContent = "Analyzing…";
  showError("");
  clearResult();

  const body = new FormData();
  body.append("file", selectedFile);
  try {
    const response = await fetch("predict", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The server could not analyze this image.");
    showResult(data);
    saveHistory(data);
  } catch (error) {
    // fetch raises TypeError when the server cannot be reached
    showError(error instanceof TypeError || error instanceof SyntaxError
      ? "Could not reach the server. Make sure app.py is running."
      : error.message);
  } finally {
    button.disabled = !selectedFile;
    button.textContent = "Analyze";
  }
}

function showResult(data) {
  const info = GRADES[data.grade];
  const reference = $("reference").value.trim() || "Not given";
  $("reportMeta").textContent = `Reference: ${reference} · ${new Date().toLocaleString()}`;
  $("warnings").replaceChildren(...data.warnings.map((w) => el("li", { textContent: w })));
  $("warnings").hidden = data.warnings.length === 0;
  $("verdict").style.setProperty("--grade", info.color);
  $("gradeNumber").textContent = data.grade;
  $("gradeLabel").textContent = `${info.label} (${percent(data.confidence)})`;
  $("referral").textContent = data.grade >= 2
    ? "Referral to an eye specialist is recommended."
    : "No urgent referral suggested by this scan.";
  $("description").textContent = info.description;
  $("processedImg").src = data.processed_image;
  $("heatmapImg").src = data.heatmap;

  $("bars").replaceChildren(...data.all_probabilities.map((p, i) => {
    const fill = el("i");
    fill.style.width = percent(p);
    fill.style.background = GRADES[i].color;
    return el("div", { className: "bar" },
      el("span", { textContent: `${i} · ${GRADES[i].label}` }),
      el("div", {}, fill),
      el("b", { textContent: percent(p) }));
  }));

  $("placeholder").hidden = true;
  $("result").hidden = false;
}

function readHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
  } catch {
    return [];
  }
}

function saveHistory(data) {
  const entry = {
    grade: data.grade,
    confidence: data.confidence,
    reference: $("reference").value.trim(),
    time: new Date().toLocaleString(),
    image: data.processed_image,
  };
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify([entry, ...readHistory()].slice(0, MAX_HISTORY)));
  } catch {
    // Storage full or blocked: the result on screen is still valid.
  }
  renderHistory();
}

function renderHistory() {
  const entries = readHistory();
  $("historySection").hidden = entries.length === 0;
  $("historyGrid").replaceChildren(...entries.map((entry) => {
    const grade = el("strong", { textContent: `Grade ${entry.grade} · ${percent(entry.confidence)}` });
    grade.style.color = GRADES[entry.grade].color;
    return el("div", { className: "history-card" },
      el("img", { src: entry.image, alt: "Past scan" }),
      grade,
      el("span", { textContent: entry.reference || GRADES[entry.grade].label }),
      el("small", { textContent: entry.time }));
  }));
}

function table(target, rows) {
  target.replaceChildren(...rows.map((row, r) =>
    el("tr", {}, ...row.map((cell, c) => el(r === 0 || c === 0 ? "th" : "td", { textContent: cell })))));
}

async function loadMetrics() {
  try {
    const response = await fetch("metrics");
    if (!response.ok) throw new Error();
    const m = await response.json();
    $("perfNote").textContent =
      `Measured on ${m.test_images} test images the model never trained on (trained ${m.trained_on}).`;
    $("stats").replaceChildren(...[
      ["Accuracy", percent(m.accuracy), `Always guessing the commonest grade: ${percent(m.majority_baseline)}`],
      ["Quadratic kappa", m.quadratic_kappa.toFixed(3), "Agreement with the labels; 1.0 is perfect"],
      ["Sensitivity", percent(m.referable_sensitivity), "Grade 2+ cases caught"],
      ["Specificity", percent(m.referable_specificity), "Grade 0–1 cases cleared"],
    ].map(([name, value, hint]) => el("div", { className: "stat" },
      el("span", { textContent: name }),
      el("strong", { textContent: value }),
      el("small", { textContent: hint }))));
    table($("gradeTable"), [["Grade", "Precision", "Recall", "F1", "Images"],
      ...m.per_grade.map((g) => [g.grade, percent(g.precision), percent(g.recall), percent(g.f1), g.support])]);
    table($("matrixTable"), [["", 0, 1, 2, 3, 4],
      ...m.confusion_matrix.map((row, i) => [i, ...row])]);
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

const dropZone = $("dropZone");
["dragenter", "dragover"].forEach((type) => dropZone.addEventListener(type, (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
}));
["dragleave", "drop"].forEach((type) => dropZone.addEventListener(type, (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
}));
dropZone.addEventListener("drop", (e) => selectFile(e.dataTransfer.files[0]));
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("fileInput").click();
  }
});
$("fileInput").addEventListener("change", () => selectFile($("fileInput").files[0]));
$("removeBtn").addEventListener("click", () => { clearUpload(); clearResult(); });
$("resetBtn").addEventListener("click", () => {
  clearUpload();
  clearResult();
  $("reference").value = "";
});
$("analyzeBtn").addEventListener("click", analyze);
$("printBtn").addEventListener("click", () => window.print());
$("clearHistory").addEventListener("click", () => {
  if (confirm("Delete all recent scans from this browser?")) {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  }
});

$("gradeGuide").replaceChildren(...GRADES.map((g, i) => {
  const card = el("div", {}, el("strong", { textContent: i }), el("span", { textContent: g.label }));
  card.style.setProperty("--grade", g.color);
  return card;
}));

renderHistory();
checkServer();
loadMetrics();
