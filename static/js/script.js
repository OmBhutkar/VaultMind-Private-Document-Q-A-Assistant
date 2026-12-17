/* ---------------------------------------------------------------
   OCR Playground — templates/index.html. Three steps, top to bottom:
     1 choose an image (drop / browse) and the options
     2 see the document (and, after reading it, the detected text boxes)
     3 read the extracted text — as text, or line by line with confidence
   POST /ocr (fetch + FormData). Text from the server only ever goes in
   through textContent / value, never as HTML.
----------------------------------------------------------------*/

const $ = (id) => document.getElementById(id);

const dropzone     = $("dropzone");
const imageInput   = $("imageInput");
const fileChip     = $("fileChip");
const fileThumb    = $("fileThumb");
const fileName     = $("fileName");
const fileSize     = $("fileSize");
const changeBtn    = $("changeBtn");
const resetBtn     = $("resetBtn");
const engineField  = $("engineField");
const engineSelect = $("engineSelect");
const langSelect   = $("langSelect");
const optPreprocess= $("optPreprocess");
const optVisualize = $("optVisualize");
const extractBtn   = $("extractBtn");
const statusBox    = $("status");
const statusText   = $("statusText");
const errorBox     = $("errorBox");
const docStep      = $("docStep");
const docHint      = $("docHint");
const preview      = $("preview");
const overlay      = $("overlay");
const overlayTog   = $("overlayToggle");
const openFull     = $("openFull");
const results      = $("results");
const resultArea   = $("result");
const metrics      = $("metrics");
const lineList     = $("lineList");
const lineCount    = $("lineCount");
const optWrap      = $("optWrap");

const MAX_BYTES = 16 * 1024 * 1024;
let selectedFile = null;
let lastPayload  = null;
let previewUrl   = null;

/* ---------------- Engine and language menus ---------------- */
// From the server, so the page never offers what the app can't do. With a single
// engine there is nothing to choose, so the menu stays hidden.

fetch("/engines")
  .then((r) => r.json())
  .then((data) => {
    const engines = data.engines || [];
    engineSelect.replaceChildren(...engines.map((e) => new Option(e.label, e.code)));
    engineSelect.value = data.default || "paddleocr";
    engineField.hidden = engines.length < 2;
  })
  .catch(() => {/* the PaddleOCR option in the markup stays */});

fetch("/languages")
  .then((r) => r.json())
  .then((data) => {
    const options = [new Option("Auto-detect", "auto")];
    for (const lang of data.languages || []) {
      const code = lang.code || lang.value;
      if (code && code !== "auto") options.push(new Option(lang.label || lang.name || code, code));
    }
    if (options.length > 1) langSelect.replaceChildren(...options);
    langSelect.value = "auto";
  })
  .catch(() => {/* Auto-detect stays */});

/* ---------------- 1 · choosing the image ---------------- */

dropzone.addEventListener("click", () => imageInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    imageInput.click();
  }
});
changeBtn.addEventListener("click", () => imageInput.click());

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
});
imageInput.addEventListener("change", function () {
  if (this.files.length) setFile(this.files[0]);
});

function sizeText(bytes) {
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function setFile(file) {
  hideError();
  if (!file.type.startsWith("image/")) {
    showError("That file isn't an image. Choose a JPG, PNG, WEBP, BMP or TIFF.");
    return;
  }
  if (file.size > MAX_BYTES) {
    showError(`That image is ${sizeText(file.size)} — images can be up to 16 MB.`);
    return;
  }
  selectedFile = file;
  lastPayload = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);

  // step 1: the file, in place of the drop area
  dropzone.hidden = true;
  fileChip.hidden = false;
  fileThumb.src = previewUrl;
  fileName.textContent = file.name;
  fileSize.textContent = sizeText(file.size);
  extractBtn.disabled = false;

  // step 2: the document, as chosen
  preview.src = previewUrl;
  openFull.href = previewUrl;
  docHint.innerHTML = "Check it's the right one, then press <b>Extract text</b>.";
  overlayTog.hidden = true;
  setView("original");
  docStep.hidden = false;

  // step 3 waits for the extraction
  results.hidden = true;
  resultArea.value = "";
  metrics.replaceChildren();
  lineList.replaceChildren();
  lineCount.textContent = "";
}

/* ---------------- reading it ---------------- */

extractBtn.addEventListener("click", performOCR);

async function performOCR() {
  if (!selectedFile) return;
  hideError();
  extractBtn.disabled = true;
  extractBtn.textContent = "Extracting…";
  statusBox.hidden = false;
  statusText.textContent = "Reading the text… the first image after starting can take up to a minute.";

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("engine", engineSelect.value);
  formData.append("lang", langSelect.value);
  formData.append("preprocess", optPreprocess.checked ? "true" : "false");
  formData.append("visualize",  optVisualize.checked  ? "true" : "false");

  try {
    const response = await fetch("/ocr", { method: "POST", body: formData });
    let payload = {};
    try { payload = await response.json(); } catch { /* an HTML error page */ }
    if (!response.ok || !payload.success) {
      throw new Error(payload.error || `The text couldn't be read (error ${response.status}).`);
    }
    render(payload);
  } catch (err) {
    showError(err instanceof TypeError ? "Can't reach the app. Is it still running?" : err.message);
  } finally {
    statusBox.hidden = true;
    extractBtn.disabled = !selectedFile;
    extractBtn.textContent = lastPayload ? "Extract again" : "Extract text";
  }
}

/* ---------------- 3 · the result ---------------- */

function stat(label, value, tone) {
  const box = document.createElement("div");
  box.className = `ocr-stat${tone ? " " + tone : ""}`;
  const small = document.createElement("small");
  small.textContent = label;
  const b = document.createElement("b");
  b.textContent = value;
  box.append(small, b);
  return box;
}

function render(payload) {
  lastPayload = payload;
  const text = payload.text || "";
  resultArea.value = text || "(no text was found in this image)";

  const stats = [];
  if (typeof payload.confidence === "number") {
    const pct = Math.round(payload.confidence * 100);
    stats.push(stat("Confidence", `${pct}%`, pct >= 80 ? "good" : "warn"));
  }
  if (payload.detected_language) stats.push(stat("Language", payload.detected_language));
  stats.push(stat("Lines", String(payload.line_count ?? (text ? text.split("\n").length : 0))));
  stats.push(stat("Words", String(text.split(/\s+/).filter(Boolean).length)));
  stats.push(stat("Characters", String(text.length)));
  if (payload.processing_time != null) stats.push(stat("Time", `${payload.processing_time}s`));
  metrics.replaceChildren(...stats);

  // the line-by-line view: each line with how sure the reader was
  const lines = payload.lines || [];
  lineList.replaceChildren(...lines.map((line, i) => {
    const pct = Math.round((line.confidence || 0) * 100);
    const low = pct < 80;
    const tr = document.createElement("tr");
    if (low) tr.className = "is-low";
    const n = document.createElement("td");
    n.textContent = String(i + 1);
    const t = document.createElement("td");
    t.textContent = line.text;
    t.dir = "auto";
    const c = document.createElement("td");
    const conf = document.createElement("div");
    conf.className = `ocr-conf${low ? " warn" : ""}`;
    const bar = document.createElement("span");
    bar.className = "ocr-bar";
    const fill = document.createElement("i");
    fill.style.width = `${pct}%`;
    bar.append(fill);
    const b = document.createElement("b");
    b.textContent = `${pct}%`;
    conf.append(bar, b);
    c.append(conf);
    tr.append(n, t, c);
    return tr;
  }));
  lineCount.textContent = lines.length ? String(lines.length) : "";
  $("linesTab").hidden = !lines.length;
  selectPane("textPane");

  // step 2: the detected text boxes, when asked for
  if (payload.overlay_url) {
    overlay.src = payload.overlay_url;
    overlayTog.hidden = false;
  } else {
    overlayTog.hidden = true;
  }
  setView("original");
  docHint.textContent = payload.overlay_url
    ? "Switch to “Text boxes” to see where the text was found."
    : "The document you uploaded.";

  results.hidden = false;
  fitText();                     // measured once shown: a hidden box has no height
  results.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
                           block: "start" });
}

function setView(view) {
  const showOverlay = view === "overlay";
  overlay.hidden = !showOverlay;
  preview.hidden = showOverlay;
  openFull.href = showOverlay ? overlay.src : preview.src;
  for (const tab of overlayTog.querySelectorAll(".tab")) {
    const active = tab.dataset.view === view;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  }
}
overlayTog.addEventListener("click", (e) => {
  const tab = e.target.closest(".tab");
  if (tab) setView(tab.dataset.view);
});

function selectPane(id) {
  for (const tab of document.querySelectorAll(".ocr-tab")) {
    tab.setAttribute("aria-selected", String(tab.dataset.pane === id));
  }
  for (const pane of document.querySelectorAll(".ocr-pane")) pane.hidden = pane.id !== id;
}
document.querySelector(".ocr-tabs").addEventListener("click", (e) => {
  const tab = e.target.closest(".ocr-tab");
  if (tab) selectPane(tab.dataset.pane);
});

// The text box grows to show the whole text (up to most of the screen; it scrolls after that).
function fitText() {
  resultArea.style.height = "auto";
  const most = Math.round(window.innerHeight * 0.7);
  resultArea.style.height = `${Math.min(Math.max(resultArea.scrollHeight + 4, 200), most)}px`;
}

optWrap.addEventListener("change", () => {
  resultArea.classList.toggle("nowrap", !optWrap.checked);
  fitText();
});

/* ---------------- copy / download ---------------- */

$("copyBtn").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(resultArea.value);
  } catch {
    resultArea.select();
    document.execCommand("copy");
  }
  flash($("copyBtn"), "Copied");
});

$("downloadBtn").addEventListener("click", () => {
  download(resultArea.value, "text/plain", baseName() + ".txt");
});

$("jsonBtn").addEventListener("click", () => {
  if (!lastPayload) return;
  const data = { ...lastPayload, text: resultArea.value };
  download(JSON.stringify(data, null, 2), "application/json", baseName() + ".json");
});

function download(content, mime, name) {
  const url = URL.createObjectURL(new Blob([content], { type: mime + ";charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function baseName() {
  return selectedFile ? selectedFile.name.replace(/\.[^.]+$/, "") + "_ocr" : "ocr_result";
}

/* ---------------- starting over / helpers ---------------- */

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  lastPayload = null;
  imageInput.value = "";
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  fileChip.hidden = true;
  dropzone.hidden = false;
  docStep.hidden = true;
  results.hidden = true;
  resultArea.value = "";
  metrics.replaceChildren();
  lineList.replaceChildren();
  extractBtn.disabled = true;
  extractBtn.textContent = "Extract text";
  hideError();
  dropzone.focus();
});

function flash(btn, label) {
  const original = btn.textContent;
  btn.textContent = label;
  setTimeout(() => (btn.textContent = original), 1200);
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}
function hideError() {
  errorBox.hidden = true;
}
