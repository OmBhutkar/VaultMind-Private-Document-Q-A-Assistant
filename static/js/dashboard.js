/* ---------------------------------------------------------------
   Dashboard — the greeting and stat counters, the upload card (choose or
   drop a file -> POST /upload, with staged progress; or several files at
   once, sent one after another with a row each) and custom categories.
   After an upload or a category change the numbers and tiles are refreshed in
   place from the server's own /dashboard markup, so nothing reloads.
----------------------------------------------------------------*/

(() => {
  const $ = (id) => document.getElementById(id);
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // window.UI is loaded deferred; it is only touched inside handlers, and the
  // native dialog stands in if it is missing.
  function toast(message, type) {
    if (window.UI?.toast) window.UI.toast(message, { type });
    else if (type === "error") window.alert(message);
  }
  function confirmDialog(options) {
    return window.UI?.confirm?.(options) ?? Promise.resolve(window.confirm(options.message));
  }

  async function requestJSON(url, method, payload) {
    let response;
    try {
      response = await fetch(url, {
        method,
        headers: { "Content-Type": "application/json" },
        body: payload === undefined ? undefined : JSON.stringify(payload),
      });
    } catch {
      throw new Error("Can't reach the server. Check your connection and try again.");
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data.success) throw new Error(data.error || "Something went wrong. Please try again.");
    return data;
  }

  /* ---------------- Greeting and counters ---------------- */

  const hour = new Date().getHours();
  const greeting = hour >= 5 && hour < 12 ? "Good morning"
    : hour >= 12 && hour < 17 ? "Good afternoon"
    : hour >= 17 && hour < 22 ? "Good evening"
    : null;
  if (greeting) $("greeting").textContent = greeting;

  // The numbers are in the markup; counting up is decoration, so it is skipped
  // for reduced motion and starts once the cards have faded in.
  function countUp(node) {
    const target = Number(node.dataset.count);
    if (!(target > 0)) return;
    node.textContent = "0";
    setTimeout(() => {
      const start = performance.now();
      const frame = (now) => {
        const t = Math.min(1, (now - start) / 800);
        node.textContent = String(Math.round(target * (1 - (1 - t) ** 3)));
        if (t < 1) requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    }, 300);
  }
  if (!reducedMotion.matches) document.querySelectorAll("#dashStats [data-count]").forEach(countUp);

  /* ---------------- Alerts ---------------- */

  // The alerts themselves are listed on the Alerts page; the dashboard only has the
  // Alerts button (#heroAlerts), which also carries how many are critical.
  const criticalCount = () => Number($("heroAlerts")?.dataset.critical || 0);

  // A toast when something needs action now, so it is not missed below the
  // fold: once per browser session (per day), or whenever an upload brings a
  // new one (force).
  function announceAlerts({ force = false } = {}) {
    const button = $("heroAlerts");
    const urgent = criticalCount();
    if (!button || !urgent || !window.UI?.toast) return;
    const today = new Date().toDateString();
    try {
      if (!force && sessionStorage.getItem("alertsToast") === today) return;
      sessionStorage.setItem("alertsToast", today);
    } catch { /* storage blocked: the toast just shows every visit */ }
    window.UI.toast(
      urgent === 1 ? button.dataset.first : `${button.dataset.first} (and ${urgent - 1} more)`,
      { type: "error", title: urgent === 1 ? "Needs your attention" : `${urgent} alerts need your attention`, duration: 9000 });
  }

  // After the cards have faded in.
  setTimeout(() => announceAlerts(), 700);

  /* ---------------- Upload ---------------- */

  const dropzone = $("dropzone");
  const fileInput = $("fileInput");
  const uploadBtn = $("uploadBtn");
  const uploadLabel = $("uploadLabel");
  const categorySelect = $("categorySelect");
  const errorBox = $("errorBox");
  const panels = { idle: $("dzIdle"), selected: $("dzFile") };
  const progress = $("upProgress");
  const success = $("successBox");

  const maxMb = Number(dropzone.dataset.maxMb);
  // The server's own list of uploadable formats (config.UPLOAD_FORMATS), and
  // what to tell someone who picks an old Office format it can't read.
  const ALLOWED = new Set((dropzone.dataset.extensions || "").split(",").filter(Boolean));
  let LEGACY = {};
  try { LEGACY = JSON.parse(dropzone.dataset.legacy || "{}"); } catch { /* the server says it again on upload */ }
  const extensionOf = (name) => (name.includes(".") ? name.split(".").pop().toLowerCase() : "");
  // The badge in the file chip is four letters wide.
  const BADGE = { markdown: "MD", mhtml: "MHT", xhtml: "HTML", jpeg: "JPG", tiff: "TIFF", yaml: "YAML" };
  const STAGES = ["Uploading…", "Reading the document…", "Indexing it for chat…", "All done"];

  const batchBox = $("batchBox");
  const batchList = $("batchList");
  const MAX_BATCH = 20;          // files in one go

  let selected = null;
  let batch = [];        // several files: [{file, status, row, doc}] (see "Bulk upload" below)
  let stopRequested = false;
  // The run in progress: which file of how many, and the category chosen when it
  // started (the category list can change on this page meanwhile).
  let run = { position: 0, total: 0, category: "" };
  // One file:      idle -> selected -> uploading -> success (or back to selected on an error)
  // Several files: idle -> batch -> batch-running -> batch-done
  let state = "idle";

  function render() {
    const busy = state === "uploading";
    const inBatch = state.startsWith("batch");
    dropzone.hidden = busy || state === "success" || inBatch;
    progress.hidden = !busy;
    success.hidden = state !== "success";
    batchBox.hidden = !inBatch;
    panels.idle.hidden = state === "selected";
    panels.selected.hidden = state !== "selected";
    const ready = batch.filter((item) => item.status === "ready").length;
    uploadBtn.disabled = !(state === "selected" || (state === "batch" && ready > 0));
    uploadBtn.classList.toggle("is-busy", busy || state === "batch-running");
    uploadLabel.textContent = busy ? "Uploading…"
      : state === "batch-running" ? `Uploading ${run.position} of ${run.total}…`
      : state === "batch" ? `Upload ${ready} document${ready === 1 ? "" : "s"}`
      : "Upload Document";
    categorySelect.disabled = busy || state === "batch-running";
    if (inBatch) renderBatch();
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function sizeLabel(bytes) {
    return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }

  // Why a file can't be uploaded, or "" when it can.
  function problemWith(file) {
    const extension = extensionOf(file.name);
    if (!ALLOWED.has(extension)) {
      return LEGACY[extension]
        || "That file type can't be uploaded. Choose an image, PDF, Word, Excel, PowerPoint, web page, e-mail or text file.";
    }
    if (file.size > maxMb * 1024 * 1024) return `That file is larger than ${maxMb} MB.`;
    return "";
  }

  // Files chosen or dropped: one goes the single-file way; more than one (or more
  // added to a file already chosen, or to a list not yet sent) makes a list.
  function choose(fileList) {
    errorBox.hidden = true;
    const files = Array.from(fileList || []);
    fileInput.value = "";           // so the same file can be chosen again later
    if (!files.length) return;
    if (state === "batch-running") {
      toast("Wait for the current uploads to finish, then add more.", "info");
      return;
    }
    if (state === "batch") {
      addToBatch(files);
      return;
    }
    // One file replaces the one already chosen (as the hint says); several make a
    // list — together with the one already chosen.
    if (files.length === 1) {
      chooseOne(files[0]);
      return;
    }
    startBatch(state === "selected" && selected ? [selected, ...files] : files);
  }

  function chooseOne(file) {
    const problem = problemWith(file);
    if (problem) {
      showError(problem);
      return;
    }
    const extension = extensionOf(file.name);
    selected = file;
    $("fileExt").textContent = (BADGE[extension] || extension.slice(0, 4)).toUpperCase();
    $("fileName").textContent = file.name;
    $("fileMeta").textContent = sizeLabel(file.size);
    state = "selected";
    render();
  }

  function reset() {
    selected = null;
    batch = [];
    batchList.replaceChildren();
    fileInput.value = "";
    errorBox.hidden = true;
    state = "idle";
    render();
  }

  dropzone.addEventListener("click", (e) => {
    if (e.target === fileInput || e.target.closest("#fileRemove")) return;
    fileInput.click();
  });
  fileInput.addEventListener("change", () => choose(fileInput.files));
  $("fileRemove").addEventListener("click", reset);
  $("uploadAnother").addEventListener("click", reset);

  const carriesFiles = (e) => Array.from(e.dataTransfer?.types ?? []).includes("Files");
  dropzone.addEventListener("dragover", (e) => {
    if (!carriesFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", (e) => {
    if (!dropzone.contains(e.relatedTarget)) dropzone.classList.remove("dragover");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    choose(e.dataTransfer.files);
  });
  // More files can be dropped onto the list too, until it is sent. While anything is
  // uploading, a file dropped ANYWHERE on the page is refused instead of the browser
  // opening it — which would leave the page and abandon the rest of the queue.
  const uploadingNow = () => state === "uploading" || state === "batch-running";
  batchBox.addEventListener("dragover", (e) => {
    if (!carriesFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = state === "batch" ? "copy" : "none";
    if (state === "batch") batchBox.classList.add("dragover");
  });
  batchBox.addEventListener("dragleave", (e) => {
    if (!batchBox.contains(e.relatedTarget)) batchBox.classList.remove("dragover");
  });
  batchBox.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    batchBox.classList.remove("dragover");
    if (state === "batch-done") {
      startBatch(Array.from(e.dataTransfer.files));    // a fresh list
      return;
    }
    choose(e.dataTransfer.files);
  });
  document.addEventListener("dragover", (e) => {
    if (carriesFiles(e) && uploadingNow()) {
      e.preventDefault();
      e.dataTransfer.dropEffect = "none";
    }
  });
  document.addEventListener("drop", (e) => {
    if (!carriesFiles(e) || !uploadingNow()) return;
    e.preventDefault();
    toast("Wait for the current uploads to finish, then add more.", "info");
  });
  // Leaving the page mid-upload abandons the files not sent yet: ask first.
  window.addEventListener("beforeunload", (e) => {
    if (!uploadingNow()) return;
    e.preventDefault();
    e.returnValue = "";
  });

  // The steps follow what the server is REALLY doing: it runs the upload as a
  // background job and reports its stage (reading -> indexing) and, for a PDF,
  // how many pages are read; waitForJob() below polls it. The browser measures
  // only the file transfer itself. Between two reports the bar eases toward
  // the end of the current stage (reading one scanned page reports nothing for
  // a few seconds), but it never passes it and a step only changes when the
  // server says so.
  const BAR = [[3, 25], [25, 70], [70, 95]];     // where the bar starts and ends in each stage

  function trackProgress() {
    const steps = progress.querySelectorAll(".up-step");
    const bar = $("upBar");
    let percent = 3;
    let stage = 0;
    let stageSince = 0;
    let done = 0;          // 0..1, how far the server says it is within the stage
    let detail = "";

    function paint() {
      steps.forEach((step, i) => {
        step.classList.toggle("is-done", i < stage);
        step.classList.toggle("is-active", i === stage);
      });
      $("upBarFill").style.width = `${percent}%`;
      bar.setAttribute("aria-valuenow", String(Math.round(percent)));
      $("upNote").textContent = detail && stage > 0 && stage < 3 ? `${STAGES[stage]} (${detail})` : STAGES[stage];
    }

    const timer = setInterval(() => {
      if (stage === 0 || stage > 2) return;
      const [from, to] = BAR[stage];
      const eased = from + (to - from) * 0.9 * (1 - Math.exp(-(performance.now() - stageSince) / 12000));
      const reported = from + (to - from) * done;
      percent = Math.min(to, Math.max(percent, eased, reported));
      paint();
    }, 250);
    paint();

    return {
      uploading(fraction) {
        if (stage !== 0) return;
        percent = 3 + 22 * fraction;
        paint();
      },
      sent() {
        stage = 1;
        percent = 25;
        stageSince = performance.now();
        paint();
      },
      // A report from the server: its stage, the fraction of it done, a detail like "page 2 of 5".
      server(status, fraction, note) {
        const next = status === "indexing" ? 2 : 1;
        if (next !== stage) {
          stage = next;
          stageSince = performance.now();
          percent = Math.max(percent, BAR[stage][0]);
        }
        done = fraction || 0;
        detail = note || "";
        paint();
      },
      finish() {
        clearInterval(timer);
        stage = 3;
        percent = 100;
        paint();
        return new Promise((resolve) => setTimeout(resolve, reducedMotion.matches ? 0 : 500));
      },
      stop: () => clearInterval(timer),
    };
  }

  // XMLHttpRequest rather than fetch: only it reports how much was uploaded.
  function sendUpload(form, tracker) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/upload");
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) tracker.uploading(e.loaded / e.total); };
      xhr.upload.onload = () => tracker.sent();
      xhr.onload = () => {
        let data = null;
        try { data = JSON.parse(xhr.responseText); } catch { /* an error page, not JSON */ }
        resolve({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, data });
      };
      xhr.onerror = () => reject(new Error("Can't reach the server. Check your connection and try again."));
      xhr.send(form);
    });
  }

  // Polls the background upload until it finishes; resolves with the document.
  async function waitForJob(jobId, tracker) {
    let failures = 0;
    for (;;) {
      await new Promise((resolve) => setTimeout(resolve, 500));
      let response;
      try {
        response = await fetch(`/api/upload/${encodeURIComponent(jobId)}`);
      } catch {
        // A blip is fine; the job keeps running on the server. Not a dead connection.
        if (++failures >= 20) throw new Error("Can't reach the server. Check your connection and try again.");
        continue;
      }
      failures = 0;
      if (response.status === 404) throw new Error("The upload was lost. Please try again.");
      const data = await response.json().catch(() => null);
      if (!data?.success) continue;
      if (data.status === "error") throw new Error(data.error || "Upload failed. Please try again.");
      if (data.status === "done") return data.document;
      tracker.server(data.status, data.fraction, data.detail);
    }
  }

  // What the OCR found, for the success message: "Detected languages: English, Tamil", and a
  // plain warning when part of the text could not be read reliably.
  function ocrNote(doc) {
    const ocr = doc.ocr;
    if (!ocr) return "";
    let note = ocr.language_labels?.length ? ` Detected languages: ${ocr.language_labels.join(", ")}.` : "";
    if (ocr.status === "unreliable") {
      note += " Part of it could not be read reliably (possibly a script the local OCR does not cover), so it was not added to chat search — open the document to see which parts.";
    } else if (ocr.low_confidence_regions) {
      note += ` ${ocr.low_confidence_regions} region${ocr.low_confidence_regions === 1 ? " is" : "s are"} low confidence.`;
    }
    return note;
  }

  function showSuccess(doc) {
    $("successText").textContent =
      `"${doc.filename}" was classified as ${doc.category}.${ocrNote(doc)} ` +
      "It's Public — switch it to Private from My Documents to protect it with a password.";
    $("successView").href = `/documents/${doc.document_id}`;
    $("successChat").href = `/shared/${doc.document_id}/chat`;
    selected = null;
    fileInput.value = "";
    state = "success";
    render();
    $("uploadAnother").focus({ preventScroll: true });
  }

  uploadBtn.addEventListener("click", async () => {
    if (state === "batch") {
      runBatch();
      return;
    }
    if (!selected || state !== "selected") return;
    errorBox.hidden = true;
    state = "uploading";
    render();

    const send = (allowDuplicate) => {
      const form = new FormData();
      form.append("file", selected);
      if (categorySelect.value) form.append("category", categorySelect.value);
      form.append("async", "1");       // run in the background and report real progress
      if (allowDuplicate) form.append("allow_duplicate", "1");
      return sendUpload(form, tracker);
    };
    let tracker = trackProgress();

    try {
      let { ok, status, data } = await send(false);
      // The exact same file is already in the vault (modules/duplicate_detect):
      // say when it was uploaded, and send it again only if the user wants a copy.
      if (status === 409 && data?.duplicate) {
        tracker.stop();
        const again = await (window.UI?.confirm?.({
          title: "You already have this file",
          message: `${data.duplicate.message} Upload it again anyway?`,
          confirmLabel: "Upload anyway",
          cancelLabel: "Cancel",
        }) ?? Promise.resolve(window.confirm(`${data.duplicate.message} Upload it again anyway?`)));
        if (!again) {
          state = "selected";
          render();
          window.UI?.toast?.(`Not uploaded — “${data.duplicate.filename}” is already in your documents.`, { type: "info" });
          return;
        }
        tracker = trackProgress();
        ({ ok, status, data } = await send(true));
      }
      if (!ok || !data?.success) throw new Error(data?.error || `Upload failed (${status})`);
      // An older server answers with the finished document straight away.
      const doc = data.job_id ? await waitForJob(data.job_id, tracker) : data.document;
      await tracker.finish();
      showSuccess(doc);
      refreshDashboard();
    } catch (err) {
      tracker.stop();
      state = "selected";
      render();
      showError(err.message);
    }
  });

  /* ---------------- Bulk upload: several files at once ---------------- */

  // Each file is sent like a single upload (the same /upload, background job and
  // duplicate check), ONE AFTER ANOTHER: reading a document keeps the CPU busy, so
  // several at the same time would only make every one of them slower.

  const sameFile = (a, b) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;

  function makeItem(file) {
    const row = $("batchRowTemplate").content.firstElementChild.cloneNode(true);
    const extension = extensionOf(file.name);
    row.querySelector(".batch-ext").textContent = (BADGE[extension] || extension.slice(0, 4) || "?").toUpperCase();
    row.querySelector(".batch-name").textContent = file.name;
    row.querySelector(".batch-remove").setAttribute("aria-label", `Remove ${file.name}`);
    const item = { file, row, status: "ready", doc: null };
    row.batchItem = item;
    const problem = problemWith(file);
    setRow(item, problem ? "skipped" : "ready", problem || `${sizeLabel(file.size)} · Ready`);
    return item;
  }

  function addToBatch(files) {
    let ignored = 0;
    for (const file of files) {
      if (batch.some((item) => sameFile(item.file, file))) continue;   // chosen twice
      // The limit is on files that will be sent: unusable ones are listed, not counted.
      if (!problemWith(file) && batch.filter((item) => item.status !== "skipped").length >= MAX_BATCH) {
        ignored += 1;
        continue;
      }
      const item = makeItem(file);
      batch.push(item);
      batchList.appendChild(item.row);
    }
    if (ignored) toast(`Up to ${MAX_BATCH} files at a time — ${ignored} more ${ignored === 1 ? "was" : "were"} left out.`, "info");
    render();
  }

  function startBatch(files) {
    selected = null;
    batch = [];
    batchList.replaceChildren();
    state = "batch";
    addToBatch(files);
    uploadBtn.focus({ preventScroll: true });
  }

  function setRow(item, status, text) {
    item.status = status;
    item.row.dataset.state = status;
    if (text !== undefined) item.row.querySelector(".batch-status").textContent = text;
    if (status !== "active") {
      item.row.querySelector(".batch-bar-fill").style.width = status === "done" ? "100%" : "0%";
    }
  }

  function count(status) {
    return batch.filter((item) => item.status === status).length;
  }

  function renderBatch() {
    const editing = state === "batch";
    const finished = state === "batch-done";
    $("batchTitle").textContent = `${batch.length} file${batch.length === 1 ? "" : "s"}`;
    const parts = [];
    if (finished) {
      if (count("done")) parts.push(`${count("done")} uploaded`);
      if (count("duplicate")) parts.push(`${count("duplicate")} already in your documents`);
      if (count("error")) parts.push(`${count("error")} failed`);
      if (count("stopped")) parts.push(`${count("stopped")} not sent`);
    } else if (editing) {
      parts.push(`${count("ready")} ready`);
    } else {
      parts.push(`uploading one at a time — file ${run.position} of ${run.total}`);
    }
    if (count("skipped")) parts.push(`${count("skipped")} can't be uploaded`);
    $("batchSub").textContent = parts.join(" · ");

    $("batchAdd").hidden = !editing;
    $("batchClear").hidden = !editing;
    $("batchStop").hidden = state !== "batch-running";
    $("batchMore").hidden = !finished;
    for (const item of batch) {
      item.row.querySelector(".batch-remove").hidden = !editing;
      const again = item.row.querySelector(".batch-again");
      again.hidden = !(finished && ["duplicate", "error", "stopped"].includes(item.status));
      again.textContent = item.status === "duplicate" ? "Upload anyway" : "Try again";
      const view = item.row.querySelector(".batch-view");
      view.hidden = !(item.status === "done" && item.doc);
      if (item.doc) view.href = `/documents/${item.doc.document_id}`;
    }
  }

  // The same interface as trackProgress(), drawn in the file's own row.
  function rowTracker(item) {
    const fill = item.row.querySelector(".batch-bar-fill");
    const show = (percent, text) => {
      fill.style.width = `${percent}%`;
      setRow(item, "active", text);
    };
    return {
      uploading: (fraction) => show(2 + 23 * fraction, `Uploading ${Math.round(fraction * 100)}%`),
      sent: () => show(25, "Reading the document…"),
      server(status, fraction, detail) {
        if (status === "indexing") show(70 + 25 * (fraction || 0), "Indexing it for chat…");
        else show(25 + 45 * (fraction || 0), detail ? `Reading the document (${detail})…` : "Reading the document…");
      },
      finish: () => Promise.resolve(),
      stop: () => {},
    };
  }

  async function uploadItem(item, allowDuplicate) {
    setRow(item, "active", "Uploading…");
    render();
    const form = new FormData();
    form.append("file", item.file);
    if (run.category) form.append("category", run.category);    // as chosen when the run started
    form.append("async", "1");
    if (allowDuplicate) form.append("allow_duplicate", "1");
    const tracker = rowTracker(item);
    try {
      const { ok, status, data } = await sendUpload(form, tracker);
      if (status === 409 && data?.duplicate) {       // the exact same file is already there
        setRow(item, "duplicate", data.duplicate.message);
        return;
      }
      if (!ok || !data?.success) throw new Error(data?.error || `Upload failed (${status})`);
      const doc = data.job_id ? await waitForJob(data.job_id, tracker) : data.document;
      item.doc = doc;
      const languages = doc.ocr?.language_labels?.length ? ` · ${doc.ocr.language_labels.join(", ")}` : "";
      setRow(item, "done", `Uploaded · ${doc.category}${languages}`);
    } catch (err) {
      setRow(item, "error", err.message);
    }
  }

  async function runBatch() {
    const queue = batch.filter((item) => item.status === "ready");
    if (!queue.length || state !== "batch") return;          // never two runs at once
    errorBox.hidden = true;
    stopRequested = false;
    run = { position: 0, total: queue.length, category: categorySelect.value };
    state = "batch-running";
    queue.forEach((item) => setRow(item, "waiting", "Waiting…"));
    render();
    for (const item of queue) {
      if (stopRequested) {
        setRow(item, "stopped", "Not sent — stopped");
        continue;
      }
      run.position += 1;
      await uploadItem(item, false);
      render();
    }
    finishBatch();
  }

  async function sendAgain(item) {
    if (state !== "batch-done") return;                       // one at a time, after the run
    run = { position: 1, total: 1, category: run.category };
    state = "batch-running";
    await uploadItem(item, item.status === "duplicate");
    finishBatch();
  }

  function finishBatch() {
    state = "batch-done";
    render();
    const done = count("done");
    const failed = count("error");
    if (done) refreshDashboard();
    toast(done ? `${done} document${done === 1 ? "" : "s"} uploaded${failed ? `, ${failed} failed` : ""}.`
               : "Nothing was uploaded.", done && !failed ? "success" : failed ? "error" : "info");
    $("batchMore").focus({ preventScroll: true });
  }

  batchList.addEventListener("click", (e) => {
    const row = e.target.closest(".batch-row");
    if (!row?.batchItem) return;
    if (e.target.closest(".batch-remove") && state === "batch") {
      const next = row.nextElementSibling || row.previousElementSibling;
      batch = batch.filter((item) => item !== row.batchItem);
      row.remove();
      if (!batch.length) {
        reset();
        $("browseBtn")?.focus({ preventScroll: true });
      } else {
        render();
        (next?.querySelector(".batch-remove") ?? uploadBtn).focus({ preventScroll: true });   // focus stays in the list
      }
    } else if (e.target.closest(".batch-again")) {
      sendAgain(row.batchItem);
    }
  });
  $("batchAdd").addEventListener("click", () => fileInput.click());
  $("batchClear").addEventListener("click", reset);
  $("batchStop").addEventListener("click", () => {
    stopRequested = true;
    $("batchStop").hidden = true;
    toast("Stopping after the file being read now.", "info");
  });
  $("batchMore").addEventListener("click", reset);

  /* ---------------- Refreshing the numbers in place ---------------- */

  async function refreshDashboard() {
    try {
      const response = await fetch(window.location.pathname);
      if (!response.ok) return;
      const page = new DOMParser().parseFromString(await response.text(), "text/html");
      const criticalBefore = criticalCount();
      for (const id of ["dashStats", "categoryGrid", "navAlerts", "heroAlerts"]) {
        const fresh = page.getElementById(id);
        const current = $(id);
        if (!fresh || !current) continue;
        fresh.removeAttribute("data-reveal");   // the entrance is for first paint only
        current.replaceWith(fresh);
      }
      // A document that was just uploaded can bring a new urgent date with it.
      if (criticalCount() > criticalBefore) announceAlerts({ force: true });
      const options = page.getElementById("categorySelect");
      if (options) {
        const keep = categorySelect.value;
        categorySelect.replaceChildren(...options.children);
        categorySelect.value = Array.from(categorySelect.options).some((o) => o.value === keep) ? keep : "";
      }
    } catch { /* the numbers catch up on the next visit */ }
  }

  /* ---------------- Custom categories ---------------- */

  const addForm = $("addCategoryForm");
  const categoryError = $("categoryError");
  const newCategory = $("newCategoryInput");

  addForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    categoryError.hidden = true;
    const label = newCategory.value.trim();
    if (!label) {
      categoryError.textContent = "Category name is required.";
      categoryError.hidden = false;
      newCategory.focus();
      return;
    }
    const submit = addForm.querySelector("[type=submit]");
    submit.disabled = true;
    try {
      await requestJSON("/categories", "POST", { label });
      newCategory.value = "";
      await refreshDashboard();
      toast(`Added the ${label} category.`, "success");
    } catch (err) {
      categoryError.textContent = err.message;
      categoryError.hidden = false;
    } finally {
      submit.disabled = false;
    }
  });

  // The tiles are swapped on every refresh, so the delete buttons are handled
  // from the card that holds them.
  $("categoriesCard").addEventListener("click", async (e) => {
    const button = e.target.closest(".dash-cat-delete");
    if (!button) return;
    const label = button.dataset.label;
    const confirmed = await confirmDialog({
      title: `Delete the "${label}" category?`,
      message: 'Its documents will move to "Other". The documents themselves are kept.',
      confirmLabel: "Delete category",
      danger: true,
    });
    if (!confirmed) return;
    button.disabled = true;
    try {
      await requestJSON(`/categories/${encodeURIComponent(label)}`, "DELETE");
      await refreshDashboard();
      $("categoryGrid").querySelector(".dash-cat-link")?.focus();
      toast(`Deleted the ${label} category.`, "success");
    } catch (err) {
      toast(err.message, "error");
      button.disabled = false;
    }
  });

  render();
})();
