/* ---------------------------------------------------------------
   "Add info" (templates/chat.html, shared_chat.html; knowledge/routes.py):
   teach the bot something — a TITLE and the DETAILS, typed or said (the same
   offline Whisper mic as the chat, static/js/voice_input.js), or a file with
   an optional title and note. Saved privately; the chat answers from it from
   then on. In a document's chat it is linked to that document, so that chat
   reads it too. In the main chat, both sections first ask WHERE it belongs:
   a category, then one of its documents (or "General"). Choosing a locked
   document asks for its PIN right there (/shared/<id>/unlock, the same unlock
   as everywhere else) and carries on once it's right.

   Dates that need action ("PUC expires on 12 Dec 2026", "dentist appointment
   tomorrow") become alerts; each is shown with Add to Calendar and an .ics file.
   Everything added can be edited (title and details) or deleted here.

   Everything from the server goes in as text nodes, never as HTML.
----------------------------------------------------------------*/

(() => {
  const openBtn = document.getElementById("addInfoBtn");
  if (!openBtn) return;
  const documentId = openBtn.dataset.document || "";
  const documentName = openBtn.dataset.documentName || "";
  const accept = openBtn.dataset.accept || "";
  const maxMb = Number(openBtn.dataset.maxMb) || 25;
  const chatMic = document.getElementById("micBtn");
  const OFFLINE = "Can't reach the server. Check your connection and try again.";

  const svg = (paths, cls = "icon") => `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
  const ICON = {
    note: svg('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M12 18v-6M9 15h6"/>'),
    x: svg('<path d="M18 6 6 18M6 6l12 12"/>'),
    mic: svg('<rect x="9" y="2.5" width="6" height="12" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M8.5 21h7"/>', "icon mic-glyph")
      + svg('<rect x="7" y="7" width="10" height="10" rx="2.5"/>', "icon mic-stop"),
    upload: svg('<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>'),
    cloud: svg('<path d="M7 18a4.5 4.5 0 0 1-.6-8.96A6 6 0 0 1 18 8a4 4 0 0 1 .5 7.97"/><path d="m9 15 3-3 3 3M12 12v9"/>'),
    calendar: svg('<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>'),
    download: svg('<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5M12 15V3"/>'),
    file: svg('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>'),
    image: svg('<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>'),
    lock: svg('<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>'),
  };

  function h(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (name === "class") node.className = value;
      else if (name === "html") node.innerHTML = value;          // only ever the fixed icons above
      else node.setAttribute(name, value === true ? "" : value);
    }
    node.append(...children.flat().filter((c) => c !== undefined && c !== null && c !== false));
    return node;
  }

  async function api(url, { method = "GET", json, form } = {}) {
    let response;
    try {
      response = await fetch(url, {
        method,
        headers: json ? { "Content-Type": "application/json", Accept: "application/json" } : { Accept: "application/json" },
        body: json ? JSON.stringify(json) : form,
      });
    } catch {
      throw new Error(OFFLINE);
    }
    let data = {};
    try { data = await response.json(); } catch { /* an HTML error page */ }
    if (!response.ok || !data.success) {
      const error = new Error(data.error || (response.status === 401
        ? "Your session has ended. Sign in again." : "That didn't work. Please try again."));
      error.status = response.status;
      throw error;
    }
    return data;
  }

  const sizeText = (bytes) => (bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`);
  const stem = (name) => name.replace(/\.[^.]+$/, "");
  let fieldId = 0;
  function field(label, control, hint) {
    control.id = control.id || `infoField${(fieldId += 1)}`;
    return h("div", { class: "info-field" }, h("label", { class: "info-label", for: control.id }, label), control,
      hint ? h("p", { class: "info-hint" }, hint) : null);
  }
  const titleBox = (placeholder) => h("input", { type: "text", class: "info-input", maxlength: "80", dir: "auto",
    autocomplete: "off", placeholder });
  const detailsBox = (placeholder, rows = "4") => h("textarea", { class: "info-text", rows, maxlength: "5000", dir: "auto", placeholder });

  // -------------------------------------------------------------------
  // The panel
  // -------------------------------------------------------------------

  const closeBtn = h("button", { type: "button", class: "srcp-close", "aria-label": "Close", html: ICON.x }, h("span", {}, "Close"));
  const tabWrite = h("button", { type: "button", role: "tab", class: "info-tab", "aria-selected": "true", id: "infoTabWrite" }, "Type or speak");
  const tabFile = h("button", { type: "button", role: "tab", class: "info-tab", "aria-selected": "false", id: "infoTabFile" }, "Add a file");

  // -- type or speak --------------------------------------------------
  const noteTitle = titleBox("e.g. Insurance agent");
  const noteDetails = detailsBox("e.g. My insurance agent is Mr. Dinesh Kumar, phone 98xxxxxx210. The next payment is due on 8 October 2026.");
  noteDetails.id = "infoText";
  const voiceHint = h("p", { class: "info-hint info-voice-hint" }, "Press the mic and say the details — any language.");
  const saveBtn = h("button", { type: "button", class: "btn primary" }, "Save");
  let mic = null;
  if (chatMic) {
    mic = h("button", { type: "button", class: "mic-btn info-mic", "data-local": chatMic.dataset.local || "0",
      "data-max-seconds": chatMic.dataset.maxSeconds || "60", "aria-label": "Say the details",
      title: "Say the details — turned into text on this computer", html: ICON.mic });
  }
  const writePanel = h("div", { class: "info-panel", role: "tabpanel", "aria-labelledby": "infoTabWrite" },
    field("Title", noteTitle, "A short name for it. Leave it empty and I'll make one from the details."),
    field("Details", noteDetails),
    h("div", { class: "info-row" }, mic, voiceHint, saveBtn));

  // -- a file -----------------------------------------------------------
  const fileInput = h("input", { type: "file", class: "info-file-input", accept: accept || null, tabindex: "-1", "aria-hidden": "true" });
  const dropzone = h("div", { class: "info-drop", role: "button", tabindex: "0", "aria-label": "Choose a file to add" },
    h("span", { class: "info-drop-icon", html: ICON.cloud }),
    h("p", { class: "info-drop-title" }, "Drop a file here, or ", h("span", { class: "info-drop-link" }, "browse")),
    h("p", { class: "info-drop-hint" }, `PDF, photos, Word, Excel, text and more · up to ${maxMb} MB`), fileInput);
  const chip = h("div", { class: "info-chip", hidden: true });
  const fileTitle = titleBox("e.g. Bike PUC certificate");
  const fileDetails = detailsBox("Anything to remember about it (optional), e.g. Renew it at Sharma Auto Care.", "3");
  const progress = h("div", { class: "info-progress", hidden: true, role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100" },
    h("div", { class: "info-progress-bar" }));
  const progressText = h("p", { class: "info-hint info-progress-text", hidden: true });
  const uploadBtn = h("button", { type: "button", class: "btn primary", disabled: true, html: ICON.upload }, h("span", {}, "Add file"));
  const fileFields = h("div", { class: "info-file-fields", hidden: true },
    field("Title", fileTitle, "Becomes the document's name."), field("Note about it", fileDetails));
  const filePanel = h("div", { class: "info-panel", role: "tabpanel", "aria-labelledby": "infoTabFile", hidden: true },
    dropzone, chip, fileFields, progress, progressText,
    h("div", { class: "info-row info-row-end" }, h("p", { class: "info-hint" },
      "It's read on this computer — the chat can answer from it as soon as it's added."), uploadBtn));

  // -- where it belongs (main chat only): a category, then one of its documents ---------
  const GLOBAL = !documentId;
  const GENERAL = "__general__";
  const categorySelect = h("select", { class: "info-select", "aria-describedby": "infoTargetHint" },
    h("option", { value: "" }, "Choose a category…"));
  const documentSelect = h("select", { class: "info-select", disabled: true }, h("option", { value: "" }, "Choose a document…"));
  const documentField = field("Document", documentSelect);
  const targetHint = h("p", { class: "info-hint", id: "infoTargetHint" },
    "Its document's own chat will use it too. Choose “General” for something not about one document.");
  // A locked document can be chosen: its PIN is asked for right here.
  const pinInput = h("input", { type: "password", class: "info-input info-pin-input", inputmode: "numeric",
    maxlength: "4", autocomplete: "off", placeholder: "4-digit PIN", "aria-label": "PIN" });
  const pinBtn = h("button", { type: "button", class: "btn sm primary" }, "Unlock");
  const pinCancel = h("button", { type: "button", class: "btn sm ghost" }, "Cancel");
  const pinText = h("p", { class: "info-pin-text" });
  const pinError = h("p", { class: "info-pin-error", role: "alert" });
  const pinBox = h("div", { class: "info-pin", hidden: true },
    pinText, h("div", { class: "info-pin-row" }, pinInput, pinBtn, pinCancel), pinError);
  const picker = h("div", { class: "info-target" },
    h("div", { class: "info-target-row" }, field("Category", categorySelect), documentField), pinBox, targetHint);
  let targetGroups = [];

  const chosenDoc = () => targetGroups.find((g) => g.label === categorySelect.value)
    ?.documents.find((d) => d.document_id === documentSelect.value);

  function fillDocuments() {
    const label = categorySelect.value;
    const group = targetGroups.find((g) => g.label === label);
    documentField.hidden = label === GENERAL;
    const keep = documentSelect.value;
    documentSelect.replaceChildren(h("option", { value: "" }, label ? "Choose a document…" : "Choose a category first"));
    for (const doc of group?.documents || []) {
      documentSelect.append(h("option", { value: doc.document_id },
        doc.locked ? `${doc.filename} — locked, needs PIN` : doc.filename));
    }
    documentSelect.disabled = !group;
    const docs = group?.documents || [];
    const open = docs.filter((d) => !d.locked);
    if (docs.some((d) => d.document_id === keep)) documentSelect.value = keep;
    else if (open.length === 1) documentSelect.value = open[0].document_id;   // the only one
    askPin(false);
  }
  categorySelect.addEventListener("change", fillDocuments);
  documentSelect.addEventListener("change", () => askPin(true));

  // Shows the PIN box while the chosen document is locked.
  function askPin(focus) {
    const doc = chosenDoc();
    if (!doc?.locked) {
      pinBox.hidden = true;
      return;
    }
    pinText.replaceChildren(h("span", { class: "info-pin-icon", html: ICON.lock }),
      h("span", {}, `“${doc.filename}” is locked. Enter its 4-digit PIN to add information to it.`));
    pinInput.value = "";
    pinError.textContent = "";
    pinBox.hidden = false;
    if (focus) pinInput.focus();
  }

  async function unlock() {
    const doc = chosenDoc();
    if (!doc?.locked) return;
    const pin = pinInput.value.trim();
    if (!/^\d{4}$/.test(pin)) {
      pinError.textContent = "Enter the 4-digit PIN.";
      pinInput.focus();
      return;
    }
    pinBtn.disabled = true;
    try {
      await api(`/shared/${encodeURIComponent(doc.document_id)}/unlock`, { method: "POST", json: { password: pin } });
      doc.locked = false;
      fillDocuments();
      say(`Unlocked “${doc.filename}”. Now add the information.`);
      (writePanel.hidden ? dropzone : noteTitle).focus();
    } catch (err) {
      pinError.textContent = err.message === "Incorrect password" ? "Incorrect PIN. Try again." : err.message;
      pinInput.value = "";
      pinInput.focus();
    } finally {
      pinBtn.disabled = false;
    }
  }
  pinBtn.addEventListener("click", unlock);
  pinInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      unlock();
    }
  });
  pinCancel.addEventListener("click", () => {
    documentSelect.value = "";
    pinBox.hidden = true;
    documentSelect.focus();
  });

  async function loadTargets() {
    if (!GLOBAL) return;
    try {
      const data = await api("/api/info/targets");
      targetGroups = data.categories;
      const keep = categorySelect.value;
      categorySelect.replaceChildren(h("option", { value: "" }, "Choose a category…"),
        h("option", { value: GENERAL }, "General — not about one document"),
        ...targetGroups.map((g) => h("option", { value: g.label },
          `${g.label} (${g.documents.length} document${g.documents.length === 1 ? "" : "s"})`)));
      if (keep && (keep === GENERAL || targetGroups.some((g) => g.label === keep))) categorySelect.value = keep;
      fillDocuments();
    } catch (err) {
      say(err.message, "error");
    }
  }

  // The document the information goes to: { id } (null: General), or { error }.
  function target() {
    if (!GLOBAL) return { id: documentId };
    if (!categorySelect.value) return { error: "First choose the category it belongs to.", focus: categorySelect };
    if (categorySelect.value === GENERAL) return { id: null };
    if (!documentSelect.value) return { error: "Now choose the document it belongs to.", focus: documentSelect };
    const doc = chosenDoc();
    if (doc?.locked) return { error: `“${doc.filename}” is locked — enter its PIN first.`, focus: pinInput };
    return { id: documentSelect.value };
  }
  const targetName = () => (GLOBAL && categorySelect.value !== GENERAL ? chosenDoc()?.filename || "" : "");

  const voiceHelp = h("div", { class: "info-voice" });
  const result = h("div", { class: "info-result", role: "status" });
  const list = h("ul", { class: "info-list" });
  const emptyNote = h("p", { class: "info-empty" }, "Nothing added yet.");
  const saved = h("section", { class: "info-saved" },
    h("h3", {}, documentId ? "Added to this document" : "Your saved information"), emptyNote, list);

  const dialog = h("dialog", { class: "srcp info-dialog", "aria-labelledby": "infoTitle" },
    h("div", { class: "srcp-card" },
      h("header", { class: "srcp-head" }, h("span", { class: "srcp-icon", html: ICON.note }),
        h("div", { class: "srcp-titles" }, h("h2", { class: "srcp-title", id: "infoTitle" }, "Add information"),
          h("p", { class: "srcp-meta" }, documentId
            ? `For “${documentName}” — this document's chat will use it`
            : "Choose where it belongs, then add it — saved privately, and the chat will use it to answer")),
        closeBtn),
      h("div", { class: "srcp-body info-body" },
        h("div", { class: "info-tabs", role: "tablist", "aria-label": "How to add it" }, tabWrite, tabFile),
        voiceHelp, writePanel, filePanel, result, saved),
      h("footer", { class: "srcp-foot" }, h("span", { class: "srcp-legend" },
        "Only you can see this. Dates like expiry, renewal or an appointment become alerts."))));
  document.body.append(dialog);

  let source = "typed";
  if (mic && window.VoiceInput) {
    window.VoiceInput.setup(mic, {
      container: voiceHelp, hint: voiceHint, what: "the details",
      onText(words) {
        noteDetails.value = noteDetails.value.trim() ? `${noteDetails.value.trim()} ${words}` : words;
        source = "voice";
        noteDetails.focus();
      },
    });
  }
  noteDetails.addEventListener("input", () => { if (!noteDetails.value.trim()) source = "typed"; });

  function selectTab(which) {
    const write = which === "write";
    tabWrite.setAttribute("aria-selected", String(write));
    tabFile.setAttribute("aria-selected", String(!write));
    writePanel.hidden = !write;
    filePanel.hidden = write;
    if (GLOBAL) (write ? writePanel : filePanel).prepend(picker);   // the same choice in both sections
    (GLOBAL && !categorySelect.value ? categorySelect : GLOBAL && !pinBox.hidden ? pinInput
      : write ? noteTitle : dropzone).focus();
  }
  tabWrite.addEventListener("click", () => selectTab("write"));
  tabFile.addEventListener("click", () => selectTab("file"));

  openBtn.addEventListener("click", () => {
    result.replaceChildren();
    if (!dialog.open) dialog.showModal();
    selectTab("write");
    loadTargets();
    refresh();
  });
  closeBtn.addEventListener("click", () => dialog.close());
  let downOnBackdrop = false;
  dialog.addEventListener("pointerdown", (e) => { downOnBackdrop = e.target === dialog; });
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog && downOnBackdrop) dialog.close();
    downOnBackdrop = false;
  });
  dialog.addEventListener("close", () => openBtn.focus({ preventScroll: true }));

  // -------------------------------------------------------------------
  // Results: what was saved, and the dates it found
  // -------------------------------------------------------------------

  function say(message, kind = "done") {
    result.replaceChildren(h("p", { class: `info-message is-${kind}` }, message));
  }

  function showSaved(message, events) {
    say(message);
    if (!events?.length) {
      result.append(h("p", { class: "info-hint" }, "No dates that need action were found in it."));
      return;
    }
    result.append(h("p", { class: "info-hint" }, events.length === 1 ? "I found a date and added an alert:" : `I found ${events.length} dates and added alerts:`));
    result.append(h("ul", { class: "info-events" }, events.map((event) => h("li", { class: "info-event" },
      h("span", { class: "info-event-text" }, h("b", {}, event.date_display), ` — ${event.label}: ${event.title}`),
      h("span", { class: "info-event-actions" },
        h("a", { class: "btn sm", href: event.google_url, target: "_blank", rel: "noopener", html: ICON.calendar }, h("span", {}, "Add to Calendar")),
        h("a", { class: "btn sm ghost", href: event.ics_url, download: "", html: ICON.download }, h("span", {}, ".ics")))))));
  }

  saveBtn.addEventListener("click", async () => {
    const title = noteTitle.value.trim();
    const details = noteDetails.value.trim();
    const where = target();
    if (where.error) {
      say(where.error, "error");
      where.focus.focus();
      return;
    }
    if (!details && !title) {
      say("Type a title and the details (or say them with the mic).", "error");
      noteTitle.focus();
      return;
    }
    saveBtn.disabled = true;
    say("Saving and indexing…", "working");
    try {
      const data = await api("/api/info", { method: "POST", json: { title, text: details, document_id: where.id, source } });
      noteTitle.value = "";
      noteDetails.value = "";
      source = "typed";
      const to = targetName() ? ` to “${targetName()}”` : "";
      showSaved(`Saved “${data.item.title}”${to}. Ask me about it any time.`, data.events);
      refresh();
    } catch (err) {
      say(err.message, "error");
    } finally {
      saveBtn.disabled = false;
    }
  });

  // -- the file ----------------------------------------------------------
  let chosen = null;

  function choose(file) {
    if (!file) return;
    if (file.size > maxMb * 1048576) {
      say(`“${file.name}” is ${sizeText(file.size)} — files can be up to ${maxMb} MB.`, "error");
      return;
    }
    chosen = file;
    const isImage = /^image\//.test(file.type);
    const remove = h("button", { type: "button", class: "info-chip-remove", "aria-label": `Remove ${file.name}`, html: ICON.x });
    remove.addEventListener("click", clearFile);
    chip.replaceChildren(h("span", { class: "info-chip-icon", html: isImage ? ICON.image : ICON.file }),
      h("span", { class: "info-chip-text" }, h("b", { dir: "auto" }, file.name), h("small", {}, sizeText(file.size))), remove);
    chip.hidden = false;
    dropzone.hidden = true;
    fileFields.hidden = false;
    fileTitle.value = stem(file.name).replace(/[_]+/g, " ").trim();
    uploadBtn.disabled = false;
    result.replaceChildren();
  }

  function clearFile() {
    chosen = null;
    fileInput.value = "";
    chip.hidden = true;
    dropzone.hidden = false;
    fileFields.hidden = true;
    fileTitle.value = "";
    fileDetails.value = "";
    uploadBtn.disabled = true;
    dropzone.focus();
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("click", (e) => e.stopPropagation());
  fileInput.addEventListener("change", () => choose(fileInput.files?.[0]));
  ["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.add("is-over");
  }));
  ["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-over");
  }));
  dropzone.addEventListener("drop", (e) => choose(e.dataTransfer?.files?.[0]));

  function setProgress(fraction, label) {
    progress.hidden = progressText.hidden = false;
    const pct = Math.max(3, Math.min(100, Math.round(fraction * 100)));
    progress.firstElementChild.style.width = `${pct}%`;
    progress.setAttribute("aria-valuenow", String(pct));
    progressText.textContent = label;
  }
  const hideProgress = () => { progress.hidden = progressText.hidden = true; };

  async function waitForJob(jobId) {
    for (;;) {
      await new Promise((resolve) => setTimeout(resolve, 700));
      const data = await api(`/api/upload/${encodeURIComponent(jobId)}`);
      if (data.status === "done") return data.document;
      if (data.status === "error") throw new Error(data.error || "That file couldn't be read.");
      if (data.status === "reading") setProgress(0.1 + 0.7 * (data.fraction || 0), `Reading the file… ${data.detail || ""}`.trim());
      else setProgress(0.85 + 0.15 * (data.fraction || 0), "Indexing it so the chat can answer from it…");
    }
  }

  async function sendFile(allowDuplicate = false) {
    if (!chosen) {
      say("Choose a file first.", "error");
      return;
    }
    const where = target();
    if (where.error) {
      say(where.error, "error");
      where.focus.focus();
      return;
    }
    const form = new FormData();
    form.append("file", chosen);
    form.append("title", fileTitle.value.trim());
    form.append("details", fileDetails.value.trim());
    if (where.id) form.append("document_id", where.id);
    if (allowDuplicate) form.append("allow_duplicate", "1");
    uploadBtn.disabled = true;
    result.replaceChildren();
    setProgress(0.05, "Uploading…");
    try {
      const data = await api("/api/info/upload", { method: "POST", form });
      const record = await waitForJob(data.job_id);
      setProgress(1, "Done");
      const found = await api(`/api/info/${encodeURIComponent(record.document_id)}/events`);
      clearFile();
      const to = targetName() ? ` to “${targetName()}”` : "";
      showSaved(`Added “${found.item.title}”${to}. Ask me about it any time.`, found.events);
      refresh();
    } catch (err) {
      say(err.message, "error");
      if (err.status === 409) {
        const again = h("button", { type: "button", class: "btn sm" }, "Add it anyway");
        again.addEventListener("click", () => sendFile(true));
        result.append(again);
      }
    } finally {
      hideProgress();
      uploadBtn.disabled = !chosen;
    }
  }
  uploadBtn.addEventListener("click", () => sendFile(false));

  // -------------------------------------------------------------------
  // What's been added: edit, open, delete
  // -------------------------------------------------------------------

  async function refresh() {
    try {
      const data = await api(`/api/info${documentId ? `?document_id=${encodeURIComponent(documentId)}` : ""}`);
      list.replaceChildren(...data.items.map(row));
      emptyNote.hidden = data.items.length > 0;
      emptyNote.textContent = "Nothing added yet.";
    } catch (err) {
      list.replaceChildren();
      emptyNote.hidden = false;
      emptyNote.textContent = err.message;
    }
  }

  function row(item) {
    const what = item.kind === "note"
      ? (item.source === "voice" ? "Spoken note" : "Note")
      : `File · ${item.filename}${item.category ? ` · ${item.category}` : ""}`;
    const belongs = GLOBAL ? ` · ${item.linked_name ? `for ${item.linked_name}` : "general"}` : "";
    const body = h("div", { class: "info-item-body" },
      h("p", { class: "info-item-title", dir: "auto" }, item.title),
      h("p", { class: "info-item-meta" }, `${what}${belongs} · ${item.added_on}${item.locked ? " · locked" : ""}`),
      item.details ? h("p", { class: "info-item-text", dir: "auto" }, item.details) : null);
    const actions = h("div", { class: "info-item-actions" });
    const li = h("li", { class: `info-item is-${item.kind}` },
      h("span", { class: "info-item-icon", html: item.kind === "note" ? ICON.note : ICON.file }), body, actions);
    if (!item.locked) {
      const edit = h("button", { type: "button", class: "btn sm ghost" }, "Edit");
      edit.addEventListener("click", () => startEdit(li, item));
      actions.append(edit);
    }
    actions.append(h("a", { class: "btn sm ghost", href: item.view_url }, "Open"));
    if (!item.locked) {
      const del = h("button", { type: "button", class: "btn sm ghost danger" }, "Delete");
      del.addEventListener("click", () => remove(li, item));
      actions.append(del);
    }
    return li;
  }

  function startEdit(li, item) {
    const title = titleBox("Title");
    title.value = item.title;
    const details = detailsBox(item.kind === "note" ? "Details" : "Anything to remember about it (optional)", "3");
    details.value = item.details || "";
    const saveEdit = h("button", { type: "button", class: "btn sm primary" }, "Save");
    const cancelEdit = h("button", { type: "button", class: "btn sm ghost" }, "Cancel");
    li.replaceChildren(h("div", { class: "info-editor" },
      field("Title", title), field(item.kind === "note" ? "Details" : "Note about it", details),
      h("div", { class: "info-row" }, saveEdit, cancelEdit)));
    title.focus();
    cancelEdit.addEventListener("click", refresh);
    saveEdit.addEventListener("click", async () => {
      saveEdit.disabled = true;
      try {
        const data = await api(`/api/info/${encodeURIComponent(item.document_id)}`, { method: "PUT",
          json: { title: title.value.trim(), text: details.value.trim() } });
        showSaved(`Updated “${data.item.title}”.`, data.events);
        refresh();
      } catch (err) {
        say(err.message, "error");
        saveEdit.disabled = false;
      }
    });
  }

  // Asked inside the row: the panel is a modal dialog, so a separate confirmation box
  // would open behind it.
  function remove(li, item) {
    const yes = h("button", { type: "button", class: "btn sm primary is-danger" }, "Delete");
    const no = h("button", { type: "button", class: "btn sm ghost" }, "Cancel");
    li.replaceChildren(h("div", { class: "info-editor" },
      h("p", { class: "info-item-text" }, `Delete “${item.title}”? It moves to the Recycle bin and the chat stops using it. `
        + "You can restore it for 30 days."),
      h("div", { class: "info-row" }, yes, no)));
    no.focus();
    no.addEventListener("click", refresh);
    yes.addEventListener("click", async () => {
      yes.disabled = no.disabled = true;
      try {
        await api(`/api/info/${encodeURIComponent(item.document_id)}`, { method: "DELETE", json: {} });
        say(`Deleted “${item.title}”.`);
      } catch (err) {
        say(err.message, "error");
      }
      refresh();
    });
  }
})();
