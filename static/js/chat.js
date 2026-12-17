/* ---------------------------------------------------------------
   Chat UI — shared by "Chat with My Documents" (templates/chat.html) and
   the single-document chat (templates/shared_chat.html).

   #chatCard's data-mode picks the behaviour:
     workspace  scope-aware. POST /api/chat carries the current scope and
                answers with the scope after the turn plus an optional event
                (switched / choices / locked / not_found). What "switch to
                ..." means is decided by the server; this file only renders
                the outcome and keeps the sidebar, the header chip and the
                empty state in step with the scope.
     document   one fixed document (POST /api/shared/<id>/chat): no scope UI.

   The scope lives only in the browser. Every request re-sends it and the
   server re-validates it against the session user's own documents, so a
   tampered scope can never reach another user's documents.
----------------------------------------------------------------*/

(() => {
  const $ = (id) => document.getElementById(id);

  const chatCard = $("chatCard");
  if (!chatCard) return;
  const chatlog  = $("chatlog");
  const input    = $("questionInput");
  const sendBtn  = $("sendBtn");
  const errorBox = $("errorBox");
  const clearBtn = $("clearBtn");
  const toLatest = $("toLatest");
  const endpoint = chatCard.dataset.endpoint;
  const workspace = chatCard.dataset.mode === "workspace";

  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  // A soft keyboard pops up when a field is focused: only do that unprompted
  // where there is a physical keyboard.
  const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)");

  const OFFLINE = "Can't reach the server. Check your connection and try again.";

  let busy = false;       // a question is waiting for its answer
  let pinned = true;      // the log is scrolled to the bottom, so new messages follow
  let empty = $("chatEmpty");
  let nextId = 0;
  let lastQuestion = "";  // what the next answer's source chips highlight against

  // Workspace only ---------------------------------------------------------
  const boot = workspace ? JSON.parse($("chatBoot").textContent) : null;
  let scope = boot?.scope;
  let catalog = boot?.catalog;
  let scopeVersion = 0;   // bumped on every real scope change (see reconcileScope)
  let scopeBusy = false;
  let drawerOpen = false;
  const rawByKey = new Map();
  const panel = $("scopePanel");
  const list = $("scopeList");
  const search = $("scopeSearch");
  const searchClear = $("scopeSearchClear");
  const chip = $("scopeChip");
  const toggle = $("scopeToggle");
  const backdrop = $("scopeBackdrop");
  const closeBtn = $("scopeClose");
  const drawerQuery = window.matchMedia("(max-width: 959.98px)");

  // The single-document page ships its empty state in the markup; this copy
  // brings it back after "Clear chat".
  const emptyTemplate = workspace ? null : empty.cloneNode(true);

  // ---------------------------------------------------------------------
  // Small helpers
  // ---------------------------------------------------------------------

  const ICONS = {
    spark: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M19 16l.7 1.8 1.8.7-1.8.7L19 21l-.7-1.8-1.8-.7 1.8-.7z"/>',
    doc: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8M16 17H8M10 9H8"/>',
    lock: '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    layers: '<path d="m12 2 10 5-10 5L2 7l10-5z"/><path d="m2 17 10 5 10-5M2 12l10 5 10-5"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    copy: '<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    x: '<path d="M18 6 6 18M6 6l12 12"/>',
    "chevron-right": '<path d="m9 6 6 6-6 6"/>',
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>',
    stop: '<rect x="6" y="6" width="12" height="12" rx="2.5"/>',
    edit: '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z"/>',
  };

  function ic(name) {
    const holder = document.createElement("template");
    holder.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`;
    return holder.content.firstElementChild;
  }

  // Builds elements from text nodes, never from HTML strings: file names and
  // category labels are user-supplied.
  function h(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (name === "class") node.className = value;
      else node.setAttribute(name, value === true ? "" : value);
    }
    node.append(...children.flat().filter((child) => child !== undefined && child !== null && child !== false));
    return node;
  }

  const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const fold = (text) => text.normalize("NFC").toLocaleLowerCase();
  const toast = (message, options) => window.UI?.toast?.(message, options);
  const friendly = (err) => (err instanceof TypeError ? OFFLINE : err.message);

  async function postJson(url, body, signal) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    let data = {};
    try {
      data = await response.json();
    } catch {
      // an HTML error page or an empty body: callers fall back to the status
    }
    return { response, data };
  }

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }
  const hideError = () => { errorBox.hidden = true; };

  // Restarts a one-shot highlight animation even if the previous one is running.
  function pulse(el) {
    el.classList.remove("pulse");
    void el.offsetWidth;
    el.classList.add("pulse");
    el.addEventListener("animationend", () => el.classList.remove("pulse"), { once: true });
  }

  // ---------------------------------------------------------------------
  // Scope model (workspace)
  // ---------------------------------------------------------------------

  // The same key for a raw scope ({type, label | document_id}) and a
  // described one, so the two can be compared directly.
  function scopeKey(s) {
    if (s.type === "category") return `cat:${s.label}`;
    if (s.type === "document") return `doc:${s.document_id}`;
    return "all";
  }

  function scopeIcon(s) {
    if (s.type === "category") return "folder";
    if (s.type === "document") return s.locked ? "lock" : "doc";
    return "layers";
  }

  function scopeMeta(s) {
    if (s.type === "document") {
      return [s.category, s.locked ? "Locked" : "1 document"].filter(Boolean).join(" · ");
    }
    const parts = [plural(s.count, "document")];
    if (s.locked_count) parts.push(`${s.locked_count} locked`);
    return parts.join(" · ");
  }

  function placeholderFor(s) {
    if (s.locked) return `Unlock ${s.name} to ask about it…`;
    if (s.type === "document") return `Ask about ${s.name}…`;
    if (s.type === "category") return `Ask about your ${s.name} documents…`;
    return "Ask about any of your documents…";
  }

  // The scope the whole UI follows. Anything that shows it is refreshed here.
  function applyScope(next, { flash = false } = {}) {
    const changed = scopeKey(next) !== scopeKey(scope);
    if (changed) scopeVersion += 1;
    scope = next;
    renderChip(flash);
    markActive({ flash, reveal: changed });
    input.placeholder = placeholderFor(scope);
    if (empty) replaceEmpty();
  }

  // A reply's scope is authoritative: the server re-validated it. A scope that
  // differs from ours means the one we sent is gone (a document was deleted),
  // unless the user picked another scope while the question was in flight.
  function reconcileScope(returned, sentVersion) {
    if (!returned || sentVersion !== scopeVersion) return;
    if (scopeKey(returned) === scopeKey(scope)) {
      applyScope(returned);
      return;
    }
    applyScope(returned, { flash: true });
    addPill(`Scope is now ${returned.name} — the previous document or category is no longer available.`,
            { icon: "info", kind: "notice" });
    refreshCatalog();
  }

  async function refreshCatalog() {
    try {
      const response = await fetch(chatCard.dataset.scopesUrl);
      const data = await response.json();
      if (!data.success) return;
      catalog = data.catalog;
      renderSidebar();
      if (empty) replaceEmpty();
    } catch {
      // keep the list on screen: the next pick re-validates against the server
    }
  }

  // Picking a scope (sidebar, choice button, header x, unlock card). Resolves
  // true when the scope changed.
  async function pickScope(raw) {
    if (scopeBusy) return false;
    if (scopeKey(raw) === scopeKey(scope) && !scope.locked) {
      closeDrawer();
      return false;
    }
    scopeBusy = true;
    panel.classList.add("is-busy");
    closeDrawer();
    try {
      const { data } = await postJson(chatCard.dataset.scopeUrl, { scope: raw });
      if (data.success) {
        applyScope(data.scope, { flash: true });
        addPill(data.message, { icon: scopeIcon(data.scope) });
        if (finePointer.matches) input.focus();
        return true;
      }
      if (data.locked) {
        addUnlockMessage(data.document_id, data.name, data.error);
      } else {
        addPill(data.error || "That document or category is no longer available.", { icon: "info", kind: "notice" });
        refreshCatalog();
      }
    } catch (err) {
      showError(friendly(err));
    } finally {
      scopeBusy = false;
      panel.classList.remove("is-busy");
    }
    return false;
  }

  // ---------------------------------------------------------------------
  // Scope sidebar (workspace)
  // ---------------------------------------------------------------------

  // `also` is extra text the search box matches (a document's category).
  function scopeRow({ key, raw, icon, name, sub, count, locked = false, also = "" }) {
    rawByKey.set(key, raw);
    const row = h("button", {
      type: "button", class: "scope-item", title: name, "data-key": key, "data-search": fold(`${name} ${also}`),
    },
      h("span", { class: locked ? "scope-item-icon is-locked" : "scope-item-icon" }, ic(icon)),
      h("span", { class: "scope-item-text" },
        h("span", { class: "scope-item-name" }, name),
        sub ? h("span", { class: "scope-item-sub" }, sub) : null),
      locked ? h("span", { class: "sr-only" }, "locked") : null,
      count === undefined ? null : h("span", { class: count ? "scope-count" : "scope-count is-zero" }, String(count)));
    row.addEventListener("click", () => pickScope(raw));
    return row;
  }

  function scopeGroup(title, count, rows) {
    return h("section", { class: "scope-group", role: "group", "aria-label": title },
      h("div", { class: "scope-group-title", "aria-hidden": "true" }, title,
        h("span", { class: "scope-group-count" }, String(count))),
      rows);
  }

  function renderSidebar() {
    const scrollTop = list.scrollTop;
    const focusedKey = document.activeElement?.closest?.(".scope-item")?.dataset.key;
    rawByKey.clear();

    const { categories, documents } = catalog;
    const lockedIn = (label) => documents.filter((d) => d.category === label && d.locked).length;
    const lockedTotal = catalog.total - catalog.accessible;
    const noMatch = h("p", { class: "scope-empty", role: "status", id: "scopeNoMatch", hidden: true });

    list.replaceChildren(
      scopeRow({ key: "all", raw: { type: "all" }, icon: "layers", name: "All documents",
                 count: catalog.accessible, sub: lockedTotal ? `${lockedTotal} locked` : null }),
      scopeGroup("Categories", categories.length, categories.map((c) => scopeRow({
        key: `cat:${c.label}`, raw: { type: "category", label: c.label }, icon: "folder", name: c.label,
        count: c.count - lockedIn(c.label), sub: lockedIn(c.label) ? `${lockedIn(c.label)} locked` : null,
      }))),
      scopeGroup("Documents", documents.length,
        documents.length
          ? documents.map((d) => scopeRow({
            key: `doc:${d.id}`, raw: { type: "document", document_id: d.id }, icon: d.locked ? "lock" : "doc",
            name: d.name, sub: d.category, locked: d.locked, also: d.category,
          }))
          : h("p", { class: "scope-empty" }, "No documents yet.")),
      noMatch);

    list.scrollTop = scrollTop;
    markActive();
    applyFilter();
    if (focusedKey) visibleRows().find((row) => row.dataset.key === focusedKey)?.focus();
  }

  const visibleRows = () =>
    [...list.querySelectorAll(".scope-item")].filter((row) => !row.hidden && !row.closest("[hidden]"));

  function applyFilter() {
    const query = fold(search.value.trim());
    searchClear.hidden = !query;
    let hits = 0;
    list.querySelectorAll(".scope-group").forEach((group) => {
      let shown = 0;
      group.querySelectorAll(".scope-item").forEach((row) => {
        row.hidden = Boolean(query) && !row.dataset.search.includes(query);
        if (!row.hidden) shown += 1;
      });
      group.hidden = Boolean(query) && shown === 0;
      hits += shown;
    });
    const noMatch = $("scopeNoMatch");
    noMatch.hidden = !query || hits > 0;
    noMatch.textContent = `No document or category matches “${search.value.trim()}”.`;
  }

  // `reveal` scrolls the active row into view: only when the scope really
  // changed, so a reader browsing the list is not snapped back by every answer.
  function markActive({ flash = false, reveal: scrollTo = false } = {}) {
    const key = scopeKey(scope);
    let active = null;
    list.querySelectorAll(".scope-item").forEach((row) => {
      const on = row.dataset.key === key;
      row.classList.toggle("is-active", on);
      if (on) {
        row.setAttribute("aria-current", "true");
        active = row;
      } else {
        row.removeAttribute("aria-current");
      }
    });
    if (!active) return;
    if (scrollTo) reveal(active);
    if (flash) pulse(active);
  }

  // Scrolls the list (and only the list) so the row is visible below the
  // sticky group title.
  function reveal(row) {
    const cover = 40;
    const top = row.offsetTop;
    const bottom = top + row.offsetHeight;
    const behavior = reducedMotion.matches ? "auto" : "smooth";
    if (top - cover < list.scrollTop) {
      list.scrollTo({ top: Math.max(0, top - cover), behavior });
    } else if (bottom + 8 > list.scrollTop + list.clientHeight) {
      list.scrollTo({ top: bottom + 8 - list.clientHeight, behavior });
    }
  }

  function renderChip(flash) {
    chip.dataset.type = scope.type;
    chip.replaceChildren(
      h("span", { class: "scope-chip-icon" }, ic(scopeIcon(scope))),
      h("span", { class: "scope-chip-name", title: scope.name }, scope.name),
      h("span", { class: "scope-chip-meta" }, scopeMeta(scope)));
    if (scope.type !== "all") {
      const back = h("button", { type: "button", class: "scope-chip-x",
        "aria-label": "Back to all documents", title: "Back to all documents" }, ic("x"));
      back.addEventListener("click", () => pickScope({ type: "all" }));
      chip.append(back);
    }
    if (flash) pulse(chip);
  }

  // ---- drawer (below 960px the sidebar slides over the chat) -------------

  function openDrawer() {
    if (!drawerQuery.matches || drawerOpen) return;
    drawerOpen = true;
    panel.classList.add("is-open");
    backdrop.classList.add("is-open");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-modal", "true");
    toggle.setAttribute("aria-expanded", "true");
    chatCard.inert = true;
    markActive({ reveal: true });
    closeBtn.focus();
  }

  function closeDrawer() {
    if (!drawerOpen) return;
    drawerOpen = false;
    panel.classList.remove("is-open");
    backdrop.classList.remove("is-open");
    panel.removeAttribute("role");
    panel.removeAttribute("aria-modal");
    toggle.setAttribute("aria-expanded", "false");
    chatCard.inert = false;
    toggle.focus();
  }

  // Keeps Tab inside the open drawer.
  function trapTab(event) {
    const stops = [closeBtn, search, ...(searchClear.hidden ? [] : [searchClear]), ...visibleRows()];
    const first = stops[0];
    const last = stops[stops.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  function onPanelKey(event) {
    const rows = visibleRows();
    const at = rows.indexOf(document.activeElement);
    let target = null;
    if (event.key === "ArrowDown") {
      if (document.activeElement === search) target = rows[0];
      else if (at !== -1) target = rows[Math.min(at + 1, rows.length - 1)];
    } else if (event.key === "ArrowUp") {
      if (at > 0) target = rows[at - 1];
      else if (at === 0) target = search;
    } else if (event.key === "Home" && at !== -1) {
      target = rows[0];
    } else if (event.key === "End" && at !== -1) {
      target = rows[rows.length - 1];
    }
    if (target) {
      event.preventDefault();
      target.focus();
    } else if (event.key === "Tab" && drawerOpen) {
      trapTab(event);
    }
  }

  function bindScopeUi() {
    $("skipLink").addEventListener("click", (event) => {
      event.preventDefault();
      input.focus();
    });
    search.addEventListener("input", applyFilter);
    search.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && search.value) {
        event.stopPropagation();
        search.value = "";
        applyFilter();
      }
    });
    searchClear.addEventListener("click", () => {
      search.value = "";
      applyFilter();
      search.focus();
    });
    panel.addEventListener("keydown", onPanelKey);
    toggle.addEventListener("click", () => (drawerOpen ? closeDrawer() : openDrawer()));
    closeBtn.addEventListener("click", closeDrawer);
    backdrop.addEventListener("click", closeDrawer);
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && drawerOpen) closeDrawer();
    });
    drawerQuery.addEventListener("change", () => {
      if (!drawerQuery.matches && drawerOpen) closeDrawer();
    });
  }

  // ---------------------------------------------------------------------
  // The conversation
  // ---------------------------------------------------------------------

  const nearBottom = () => chatlog.scrollHeight - chatlog.scrollTop - chatlog.clientHeight < 72;

  function scrollToBottom(smooth = false) {
    chatlog.scrollTo({ top: chatlog.scrollHeight, behavior: smooth && !reducedMotion.matches ? "smooth" : "auto" });
  }

  // A reader at the bottom stays there while content grows: a new message, an
  // error line appearing in a card, the details panel opening, the composer
  // resizing the log.
  const follow = new ResizeObserver(() => { if (pinned) scrollToBottom(); });
  follow.observe(chatlog);

  // New content follows the conversation only while the reader is at the
  // bottom; otherwise it stays put and "Latest" appears.
  function append(node, { force = false } = {}) {
    chatlog.append(node);
    follow.observe(node);
    if (force || pinned) scrollToBottom();
    else toLatest.classList.add("is-visible");
    updateClear();
  }

  function clearEmpty() {
    empty?.remove();
    empty = null;
  }

  function updateClear() {
    clearBtn.disabled = busy || !chatlog.querySelector(".msg, .scope-pill");
  }

  // While a reply is pending the Send button becomes Stop: it stays enabled,
  // and pressing it (or Esc) cancels the request (see stop()).
  const sendIcon = sendBtn.querySelector(".icon");
  const sendLabel = sendBtn.querySelector(".send-label");
  const stopIcon = ic("stop");
  // An <svg> has no .hidden property (only HTML elements do): use the attribute.
  stopIcon.setAttribute("hidden", "");
  sendBtn.prepend(stopIcon);

  function setBusy(value) {
    busy = value;
    sendBtn.classList.toggle("is-stop", value);
    sendBtn.setAttribute("aria-label", value ? "Stop" : "Send");
    sendIcon.toggleAttribute("hidden", value);
    stopIcon.toggleAttribute("hidden", !value);
    sendLabel.textContent = value ? "Stop" : "Send";
    chatCard.setAttribute("aria-busy", String(value));
    updateClear();
  }

  let controller = null;  // aborts the request in flight

  function stop() {
    controller?.abort();
  }

  const avatar = () => h("div", { class: "msg-avatar", "aria-hidden": "true" }, ic("spark"));

  function addUserMessage(text) {
    clearEmpty();
    rememberQuestion(text);
    lastQuestion = text;
    const node = h("div", { class: "msg user" }, h("div", { class: "msg-body" }));
    renderUserContent(node, text);
    append(node, { force: true });
    return node;
  }

  // A question's bubble and its tools (edit, copy) — built again after an edit.
  function renderUserContent(node, text) {
    node.dataset.question = text;
    node.querySelector(".msg-body").replaceChildren(
      h("div", { class: "bubble", dir: "auto" }, text),
      h("div", { class: "msg-tools" }, editButton(node), copyButton(text, "question")));
  }

  // ---- Editing a question that was already sent -------------------------------
  // The question becomes an editable box (Enter or Send sends it, Esc or Cancel puts it
  // back). Sending replaces it in place, removes everything after it — its answer and any
  // later turns, which were based on the old question — and asks the edited question.
  // The server cuts the saved chat back the same way (edit: {turn, original}), so the
  // follow-up context and the history on the next visit both see only the edited one.

  function editButton(node) {
    const button = h("button", { type: "button", class: "tool-btn edit-btn", "aria-label": "Edit question",
      title: "Edit question" }, ic("edit"));
    button.addEventListener("click", () => startEdit(node));
    return button;
  }

  const laterNodes = (node) => {
    const later = [];
    for (let next = node.nextElementSibling; next; next = next.nextElementSibling) later.push(next);
    return later;
  };

  function startEdit(node) {
    if (busy || node.classList.contains("is-editing")) return;
    chatlog.querySelector(".msg.user.is-editing")?.cancelEdit?.();     // one edit at a time
    const original = node.dataset.question;
    const field = h("textarea", { class: "edit-input", rows: "1", dir: "auto", "aria-label": "Edit your question" });
    field.value = original;
    const cancel = h("button", { type: "button", class: "feedback-btn" }, "Cancel");
    const save = h("button", { type: "button", class: "feedback-btn is-primary" }, "Send");
    const note = laterNodes(node).some((n) => n.matches(".msg, .scope-pill"))
      ? h("span", { class: "edit-note" }, "The answer below will be replaced.") : null;
    node.querySelector(".msg-body").replaceChildren(field, h("div", { class: "edit-actions" }, note, cancel, save));
    node.classList.add("is-editing");

    const close = () => {
      node.classList.remove("is-editing");
      node.cancelEdit = null;
      renderUserContent(node, original);
    };
    node.cancelEdit = close;
    const fit = () => {
      field.style.height = "auto";
      field.style.height = `${Math.min(field.scrollHeight, 240)}px`;
    };
    field.addEventListener("input", () => { fit(); save.disabled = !field.value.trim(); });
    field.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        close();
      } else if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        save.click();
      }
    });
    cancel.addEventListener("click", close);
    save.addEventListener("click", () => {
      const question = field.value.trim();
      if (!question || busy) return;
      const turn = [...chatlog.querySelectorAll(".msg.user")].indexOf(node);
      node.classList.remove("is-editing");
      node.cancelEdit = null;
      laterNodes(node).forEach((later) => later.remove());
      renderUserContent(node, question);
      rememberQuestion(question);
      lastQuestion = question;
      send(question, { edit: { turn, original } });
    });
    fit();
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  }

  // ---- ↑ / ↓ in the message box: the questions asked before -------------------
  // With the box empty, ↑ brings back the last question (again: the one before it,
  // and so on) and ↓ goes forward again, back to what was being typed. The question
  // comes back as editable text — Enter sends it. Typing in it, or any key while
  // writing your own text, behaves as normal.

  const asked = [];          // every question in this chat, oldest first (saved history included)
  let recall = null;         // index into `asked` while stepping through it
  let draft = "";            // what was in the box before ↑

  function rememberQuestion(text) {
    if (text && asked[asked.length - 1] !== text) asked.push(text);
  }

  function showRecalled(text) {
    input.value = text;
    autosize();
    input.setSelectionRange(text.length, text.length);
  }

  function onFirstLine() {
    return !input.value.slice(0, input.selectionStart).includes("\n");
  }

  function onLastLine() {
    return !input.value.slice(input.selectionEnd).includes("\n");
  }

  function stepThroughQuestions(event) {
    if (event.shiftKey || event.altKey || event.ctrlKey || event.metaKey || event.isComposing || !asked.length) return;
    const browsing = recall !== null && input.value === asked[recall];
    if (event.key === "ArrowUp") {
      if (!(input.value === "" || browsing) || !onFirstLine()) return;
      event.preventDefault();
      if (!browsing) {
        draft = input.value;
        recall = asked.length;
      }
      recall = Math.max(0, recall - 1);
      showRecalled(asked[recall]);
    } else if (event.key === "ArrowDown") {
      if (!browsing || !onLastLine()) return;
      event.preventDefault();
      recall += 1;
      if (recall >= asked.length) {
        recall = null;
        showRecalled(draft);
      } else {
        showRecalled(asked[recall]);
      }
    }
  }

  // An answer's text as paragraphs and real lists: "1." lines become a numbered
  // list, "•" lines a bulleted one, nested by their indentation (the server lays the
  // answer out this way — modules/answer_format). Text only ever goes in through
  // textContent, so nothing in a document can become markup.
  const LIST_LINE = /^([ \t]*)(•|\d{1,3}\.)[ \t]+(.*)$/;
  // "| Date | Match |" lines (a plan's table, modules/plan): a real table, first row the header.
  const TABLE_LINE = /^\s*\|.*\|\s*$/;
  const TABLE_RULE = /^\s*\|?[\s:|-]*-{2,}[\s:|-]*\|?\s*$/;
  const MISSING = "Not specified in the document.";

  // "**bold**" spans as real <strong> elements; everything else stays plain text,
  // exactly as written. Only bold is interpreted inline — modules/rag._strip_markdown
  // already turns headings, "*"/"•" bullets and italics into plain text server-side.
  // Built from text nodes, never innerHTML: the answer quotes the user's documents.
  const BOLD_SPAN = /\*\*([^*\n][^\n]*?)\*\*/g;
  function inlineNodes(text) {
    const value = String(text ?? "");
    const nodes = [];
    let last = 0;
    for (const match of value.matchAll(BOLD_SPAN)) {
      if (match.index > last) nodes.push(value.slice(last, match.index));
      nodes.push(h("strong", {}, match[1]));
      last = match.index + match[0].length;
    }
    if (last < value.length) nodes.push(value.slice(last));
    return nodes;
  }

  function tableNode(lines) {
    const cells = (line) => line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
    const [head, ...all] = lines.filter((line) => !TABLE_RULE.test(line)).map(cells);
    // every row has the header's columns (a short row is padded, a long one joined), and a
    // row repeated word for word is shown once (the server drops these too: answer_format)
    const seen = new Set();
    const rows = all.map((row) => row.length > head.length
      ? [...row.slice(0, head.length - 1), row.slice(head.length - 1).join(" | ")]
      : [...row, ...Array(head.length - row.length).fill("")])
      .filter((row) => { const key = row.join("\u0001").toLowerCase(); return !seen.has(key) && seen.add(key); });
    // a short first column (dates, labels) is a key column and stays on one line; a table
    // whose columns all hold sentences is a comparison: its columns share the width evenly
    const longest = (i) => Math.max(0, ...rows.map((row) => (row[i] || "").length));
    const keyColumn = head.length > 1 && longest(0) <= 24;
    const kind = keyColumn ? "has-key-column" : head.length <= 4 ? "is-comparison" : "";
    const cell = (tag, value, i) => h(tag, { class: value === MISSING ? "is-missing" : null,
      scope: tag === "th" ? "col" : null, "data-label": tag === "td" ? head[i] || null : null }, inlineNodes(value));
    return h("div", { class: "ans-table-wrap", role: "region", tabindex: "0", "aria-label": head.join(", ") },
      h("table", { class: `ans-table ${kind}`.trim() },
        h("thead", {}, h("tr", {}, head.map((value, i) => cell("th", value, i)))),
        h("tbody", {}, rows.map((row) => h("tr", {}, row.map((value, i) => cell("td", value, i)))))));
  }

  function answerNodes(text) {
    const nodes = [];
    let paragraph = [];
    let table = [];
    let stack = [];      // open lists, outermost first: {indent, ordered, list}
    const flush = () => {
      if (paragraph.length) nodes.push(h("p", { class: "ans-p" }, inlineNodes(paragraph.join("\n"))));
      paragraph = [];
    };
    const flushTable = () => {
      if (table.some((line) => !TABLE_RULE.test(line))) nodes.push(tableNode(table));
      table = [];
    };
    for (const line of String(text ?? "").split("\n")) {
      if (TABLE_LINE.test(line)) {
        flush();
        stack = [];
        table.push(line);
        continue;
      }
      flushTable();
      const match = line.match(LIST_LINE);
      if (!match) {
        stack = [];
        if (line.trim()) paragraph.push(line);
        else flush();
        continue;
      }
      flush();
      const indent = match[1].replace(/\t/g, "    ").length;
      const ordered = match[2] !== "•";
      while (stack.length && indent < stack[stack.length - 1].indent) stack.pop();
      let top = stack[stack.length - 1];
      if (top && indent === top.indent && top.ordered !== ordered) {
        stack.pop();
        top = stack[stack.length - 1];
      }
      if (!top || indent > top.indent) {
        const list = h(ordered ? "ol" : "ul", { class: "ans-list" });
        if (ordered) list.start = parseInt(match[2], 10) || 1;
        const holder = top?.list.lastElementChild;
        if (holder) holder.append(list);
        else nodes.push(list);
        stack.push({ indent, ordered, list });
        top = stack[stack.length - 1];
      }
      top.list.append(h("li", {}, inlineNodes(match[3])));
    }
    flush();
    flushTable();
    return nodes;
  }

  // Builds (or, called again on the same `body`, REPLACES) an assistant message's
  // content: bubble, sources, `extra` (choice buttons, unlock card), and the tools
  // row (How this was answered + copy). Shared by the first render and by a "not
  // helpful" regenerate updating a message in place (see feedbackRow).
  function renderAssistantContent(body, text, { sources, pipeline, extra, copyable = true } = {}) {
    body.replaceChildren(h("div", { class: "bubble", dir: "auto" }, answerNodes(text)));
    // copied text and source highlighting use the words without the "**" markers
    const plain = String(text ?? "").replace(/\*\*/g, "");
    if (sources?.length) {
      body.append(sourcesRow(sources, { answer: plain, english: pipeline?.translation?.answer, question: lastQuestion }));
    }
    if (extra) body.append(extra);
    const how = pipeline ? howBlock(pipelineRows(pipeline)) : null;
    if (how || copyable) {
      body.append(h("div", { class: "msg-tools" }, how?.toggle, copyable ? copyButton(plain) : null));
      if (how) body.append(how.panel);
    }
  }

  // "Was this helpful?" under a genuine answer. "No" re-asks the SAME question with
  // regenerate:true and every source shown so far (across retries, so a second "not
  // helpful" explores further instead of looping back to the first answer), shows a
  // spinner right in place of the buttons while it works, and replaces the message's
  // own content with the new answer — never a second copy of the question.
  function feedbackRow(body, question, opts) {
    const sources = [...(opts.sources || [])];
    const sourceKey = (s) => `${s.document_id || s.filename}#${s.page_number}`;

    const label = h("span", { class: "feedback-label" }, "Was this helpful?");
    const yes = h("button", { type: "button", class: "feedback-btn" }, "Yes");
    const no = h("button", { type: "button", class: "feedback-btn" }, "No");
    const row = h("div", { class: "feedback-row" }, label, yes, no);

    yes.addEventListener("click", () => {
      row.replaceChildren(h("span", { class: "feedback-label" }, "Thanks for the feedback."));
    });

    no.addEventListener("click", async () => {
      if (no.disabled) return;
      yes.disabled = no.disabled = true;
      row.replaceChildren(
        h("span", { class: "spinner", "aria-hidden": "true" }),
        h("span", { class: "feedback-label" }, "Regenerating a better answer…"));

      const payload = { question, regenerate: true, previous_sources: sources };
      if (workspace) payload.scope = rawScope();

      try {
        const { response, data } = await postJson(endpoint, payload);
        if (!response.ok || !data.success) throw new Error(data.error || `Request failed (${response.status})`);
        const seen = new Set(sources.map(sourceKey));
        for (const s of data.sources || []) {
          if (!seen.has(sourceKey(s))) { seen.add(sourceKey(s)); sources.push(s); }
        }
        renderAssistantContent(body, data.answer, { sources: data.sources, pipeline: data.pipeline });
        body.append(row);
        row.replaceChildren(label, yes, no);
        yes.disabled = no.disabled = false;
        if (workspace) reconcileScope(data.scope, scopeVersion);
      } catch (err) {
        const retry = h("button", { type: "button", class: "feedback-btn" }, "Try again");
        retry.addEventListener("click", () => no.dispatchEvent(new Event("click")));
        row.replaceChildren(h("span", { class: "feedback-label is-error" }, `Couldn't regenerate: ${friendly(err)}`), retry);
      }
    });

    body.append(row);
  }

  // `extra` is a node shown under the bubble (choice buttons, unlock card).
  // `feedback: { question }`: adds "Was this helpful?" under a genuine answer only
  // (never under a scope switch, a clarifying question, a locked prompt or an action
  // card — those already have their own buttons and aren't a document answer to rate).
  function addAssistantMessage(text, opts = {}) {
    clearEmpty();
    const body = h("div", { class: "msg-body" });
    renderAssistantContent(body, text, opts);
    if (opts.feedback) feedbackRow(body, opts.feedback.question, opts);
    const node = h("div", { class: "msg assistant" }, avatar(), body);
    append(node);
    return node;
  }

  function addTyping() {
    clearEmpty();
    const label = h("span", { class: "typing-label" }, "Thinking");
    const node = h("div", { class: "msg assistant is-typing" }, avatar(),
      h("div", { class: "msg-body" },
        h("div", { class: "bubble" },
          h("span", { class: "typing-dots", "aria-hidden": "true" }, h("i"), h("i"), h("i")), label)));
    append(node);
    return { node, label };
  }

  // A centred note in the conversation: a scope change or a notice.
  function addPill(text, { icon = "info", kind = "switch" } = {}) {
    clearEmpty();
    append(h("div", { class: `scope-pill is-${kind}` }, ic(icon), h("span", {}, text)));
  }

  // A chip with a page opens that page, the answer's lines highlighted
  // (static/js/source_preview.js). `context` is what the highlighting matches:
  // the answer, its English original when it was translated, and the question.
  function sourcesRow(sources, context) {
    const seen = new Set();
    const chips = [];
    const row = h("div", { class: "sources" });
    for (const { filename, page_number: page, document_id: documentId } of sources) {
      const key = `${documentId || filename}#${page}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const parts = [ic("doc"), h("span", { class: "source-name" }, filename),
        page == null ? null : h("span", { class: "source-page" }, `p.${page}`)];
      if (page == null || !window.SourcePreview) {
        chips.push(h("span", { class: "source-chip", title: page == null ? filename : `${filename} — page ${page}` }, parts));
        continue;
      }
      const chipButton = h("button", { type: "button", class: "source-chip is-link",
        title: `Open page ${page} of ${filename}`, "aria-label": `Open ${filename}, page ${page}` }, parts);
      chipButton.addEventListener("click", () => window.SourcePreview.open({
        documentId, filename, page, ...row.sourceContext, from: chipButton }));
      chips.push(chipButton);
    }
    row.sourceContext = { ...context };
    row.append(...chips);
    return row;
  }

  // How the answer was produced, stage by stage: the question's language
  // (IndicBERT stage), the retrieval signals that ran, where it searched, and
  // what produced the answer.
  function pipelineRows(pipeline) {
    const rows = [];
    if (pipeline.follow_up) rows.push(["Follow-up, read as", pipeline.follow_up]);
    if (pipeline.understood) rows.push(["Understood as", pipeline.understood]);
    if (pipeline.language) rows.push(["Language", pipeline.language]);
    if (pipeline.translation?.question) rows.push(["Question in English", pipeline.translation.question]);
    if (pipeline.retrieval?.length) rows.push(["Searched with", pipeline.retrieval.join(" + ")]);
    const where = typeof pipeline.scope === "string" ? pipeline.scope : pipeline.scope?.name;
    if (where) rows.push(["Searched in", where === "all" ? "All documents" : where]);
    if (pipeline.answered_by) rows.push(["Answer", pipeline.answered_by]);
    if (pipeline.translation?.answer) rows.push(["English original", pipeline.translation.answer]);
    return rows;
  }

  function howBlock(rows) {
    if (!rows.length) return null;
    const id = `how-${++nextId}`;
    const button = h("button", { type: "button", class: "how-toggle", "aria-expanded": "false", "aria-controls": id },
      ic("chevron-right"), "How this was answered");
    const panelEl = h("div", { class: "how-panel", id },
      h("div", { class: "how-inner" },
        h("dl", { class: "how-list" }, rows.flatMap(([term, detail]) => [h("dt", {}, term), h("dd", {}, detail)]))));
    button.addEventListener("click", () => {
      const open = button.getAttribute("aria-expanded") !== "true";
      button.setAttribute("aria-expanded", String(open));
      panelEl.classList.toggle("is-open", open);
    });
    return { toggle: button, panel: panelEl };
  }

  async function copyText(text) {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return;
    }
    // Plain-http pages (opened by IP address) have no async clipboard.
    const scratch = h("textarea", { class: "sr-only", readonly: true });
    scratch.value = text;
    document.body.append(scratch);
    scratch.select();
    const copied = document.execCommand("copy");
    scratch.remove();
    if (!copied) throw new Error("copy failed");
  }

  function copyButton(text, what = "answer") {
    const button = h("button", { type: "button", class: "tool-btn", "aria-label": `Copy ${what}`, title: `Copy ${what}` },
      ic("copy"));
    button.addEventListener("click", async () => {
      try {
        await copyText(text);
      } catch {
        toast("Couldn't copy. Select the text instead.", { type: "error" });
        return;
      }
      toast("Copied", { type: "success" });
      button.classList.add("is-done");
      button.replaceChildren(ic("check"));
      setTimeout(() => {
        button.classList.remove("is-done");
        button.replaceChildren(ic("copy"));
      }, 1600);
    });
    return button;
  }

  // ---- event messages: choices, suggestions, unlock ----------------------

  // Links an action hands back: open the document, download it, the Recycle bin...
  function linkButtons(links) {
    return h("div", { class: "action-links" },
      links.map((link) => h("a", { class: "btn sm", href: link.href, download: link.download ? "" : null }, link.label)));
  }

  // The confirmation card of a command from chat (chat_actions/service.py): Confirm or
  // Cancel, with a PIN box when the document is password-protected. Wrong PIN: it says
  // so and stays open; the server applies the usual lockout.
  function actionCard(action) {
    const card = h("div", { class: `action-card${action.danger ? " is-danger" : ""}`, role: "group", "aria-label": "Confirm this action" });
    const pin = action.needs_pin
      ? h("input", { type: "password", inputmode: "numeric", maxlength: "4", autocomplete: "off",
          class: "pin-input action-pin", placeholder: action.new_pin ? "Choose a 4-digit PIN" : "4-digit PIN",
          "aria-label": action.new_pin ? "Choose a 4-digit document PIN" : "4-digit document PIN" })
      : null;
    const confirmBtn = h("button", { type: "button", class: `btn sm primary${action.danger ? " is-danger" : ""}` },
      action.confirm_label || "Confirm");
    const cancelBtn = h("button", { type: "button", class: "btn sm ghost" }, "Cancel");
    const row = h("div", { class: "action-row" }, pin, confirmBtn, cancelBtn);
    const status = h("p", { class: "action-status", role: "status" });
    card.append(row, status);

    const say = (text, kind) => {
      status.textContent = text;
      status.className = `action-status is-${kind}`;
    };
    const settle = (text, kind, links) => {
      row.remove();
      say(text, kind);
      if (links?.length) card.append(linkButtons(links));
    };
    async function send(path, body) {
      confirmBtn.disabled = cancelBtn.disabled = true;
      try {
        const { response, data } = await postJson(`/api/chat/actions/${encodeURIComponent(action.token)}/${path}`, body);
        return { ok: response.ok && data.success, status: response.status, data };
      } catch (err) {
        return { ok: false, status: 0, data: { error: friendly(err) } };
      } finally {
        confirmBtn.disabled = cancelBtn.disabled = false;
      }
    }
    confirmBtn.addEventListener("click", async () => {
      if (pin && !/^\d{4}$/.test(pin.value)) {
        say("Enter the 4 digits of your PIN.", "error");
        pin.focus();
        return;
      }
      const result = await send("confirm", pin ? { password: pin.value } : {});
      if (result.ok) {
        settle(result.data.message, "done", result.data.links);
        if (result.data.changed && workspace) refreshCatalog();
        return;
      }
      if (result.status === 404) {
        settle(result.data.error || "This request has expired. Please ask again.", "error");
        return;
      }
      say(result.data.error || "That didn't work. Please try again.", "error");
      if (pin) {
        pin.select();
        pin.focus();
      }
    });
    cancelBtn.addEventListener("click", async () => {
      await send("cancel", {});
      settle("Cancelled — nothing was changed.", "cancelled");
    });
    pin?.addEventListener("input", () => { pin.value = pin.value.replace(/\D/g, "").slice(0, 4); });
    pin?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        confirmBtn.click();
      }
    });
    setTimeout(() => (pin || confirmBtn).focus({ preventScroll: true }), 60);
    return card;
  }

  // Buttons that ask a suggested question (the log's .suggestion click handler sends it).
  function clarifyButtons(questions) {
    return h("div", { class: "suggestions clarify-options", role: "group", "aria-label": "Did you mean" },
      questions.map((q) => h("button", { type: "button", class: "suggestion", "data-q": q }, q)));
  }

  function choiceList(choices, label) {
    if (!choices?.length) return null;
    const group = h("div", { class: "choice-list", role: "group", "aria-label": label });
    for (const choice of choices) group.append(choiceButton(choice, group));
    return group;
  }

  function choiceButton(choice, group) {
    const isCategory = choice.kind === "category";
    const button = h("button", { type: "button", class: "choice" },
      h("span", { class: "choice-icon" }, ic(isCategory ? "folder" : "doc")),
      h("span", { class: "choice-text" },
        h("span", { class: "choice-name" }, choice.name),
        h("span", { class: "choice-sub" }, isCategory ? "Category" : choice.category || "Document")),
      choice.locked
        ? h("span", { class: "choice-lock" }, ic("lock"), "Locked")
        : h("span", { class: "choice-go", "aria-hidden": "true" }, ic("chevron-right")));
    button.addEventListener("click", async () => {
      if (!(await pickScope(choice.scope))) return;
      // The question is settled: keep the list as a record of what was chosen.
      group.querySelectorAll(".choice").forEach((other) => { other.disabled = true; });
      button.classList.add("is-picked");
      button.querySelector(".choice-go")?.replaceChildren(ic("check"));
    });
    return button;
  }

  function unlockUrl(documentId) {
    return chatCard.dataset.unlockUrl.replace("DOC_ID", encodeURIComponent(documentId));
  }

  function markUnlocked(documentId) {
    chatlog.querySelectorAll(".unlock-card").forEach((card) => {
      if (card.dataset.doc !== documentId) return;
      card.classList.add("is-done");
      card.querySelector(".unlock-icon").replaceChildren(ic("check"));
      card.querySelector(".unlock-sub").textContent = "Unlocked until you leave this page.";
    });
  }

  function unlockCard(documentId, name) {
    const pin = h("input", { type: "password", class: "pin-input", inputmode: "numeric", maxlength: "4",
      pattern: "\\d{4}", autocomplete: "off", placeholder: "4-digit PIN", "aria-label": `Document password for ${name}` });
    const button = h("button", { type: "button", class: "btn primary" }, "Unlock");
    const error = h("p", { class: "unlock-error", role: "alert", hidden: true });
    const card = h("div", { class: "unlock-card", role: "group", "aria-label": `Unlock ${name}`, "data-doc": documentId },
      h("div", { class: "unlock-head" },
        h("span", { class: "unlock-icon" }, ic("lock")),
        h("div", { class: "unlock-text" },
          h("strong", {}, name),
          h("span", { class: "unlock-sub" }, "Enter your 4-digit document password."))),
      h("div", { class: "unlock-row" }, pin, button),
      error);

    const fail = (message) => {
      error.textContent = message;
      error.hidden = false;
      pin.value = "";
      pin.focus();
    };

    async function submit() {
      const password = pin.value.trim();
      error.hidden = true;
      if (!/^\d{4}$/.test(password)) {
        fail("Enter the 4-digit document password.");
        return;
      }
      button.disabled = true;
      button.textContent = "Unlocking…";
      try {
        const { response, data } = await postJson(unlockUrl(documentId), { password });
        if (!response.ok || !data.success) throw new Error(data.error || "Incorrect password");
      } catch (err) {
        button.disabled = false;
        button.textContent = "Unlock";
        fail(friendly(err));
        return;
      }
      markUnlocked(documentId);
      // Unlocking changed what can be searched: open the document, and
      // refresh the sidebar so its lock icon and counts are right — and show
      // the saved answers it was holding back.
      await Promise.all([pickScope({ type: "document", document_id: documentId }), refreshCatalog(),
                         revealUnlocked()]);
    }

    button.addEventListener("click", submit);
    pin.addEventListener("keydown", (event) => {
      if (event.key === "Enter") submit();
    });
    pin.addEventListener("input", () => { pin.value = pin.value.replace(/\D/g, "").slice(0, 4); });
    return card;
  }

  function addUnlockMessage(documentId, name, text) {
    const open = [...chatlog.querySelectorAll(".unlock-card:not(.is-done)")]
      .find((card) => card.dataset.doc === documentId);
    if (open) {
      open.scrollIntoView({ block: "nearest" });
      open.querySelector("input").focus({ preventScroll: true });
      return;
    }
    const card = unlockCard(documentId, name);
    addAssistantMessage(text || `${name} is password-protected. Enter its 4-digit password to chat with it.`,
                        { extra: card, copyable: false });
    card.querySelector("input").focus({ preventScroll: true });
  }

  // ---------------------------------------------------------------------
  // Empty state
  // ---------------------------------------------------------------------

  const searchableIn = (category) =>
    category.count - catalog.documents.filter((d) => d.category === category.label && d.locked).length;

  function tipExample() {
    return catalog.categories.find((c) => searchableIn(c) > 0 && c.label !== scope.name)?.label
      ?? catalog.documents.find((d) => !d.locked && d.name !== scope.name)?.name
      ?? "Insurance";
  }

  // What the empty state says for the current scope.
  function emptyCopy() {
    const back = [{ key: "all", name: "All documents", icon: "layers" }];
    if (scope.type === "document") {
      return {
        icon: "doc",
        title: `Ask about “${scope.name}”`,
        text: `Every answer is taken from this document only${scope.category ? ` (${scope.category})` : ""}.`,
        questions: ["Summarize this document", "What is this document about?", "List the key points"],
        jumps: back,
      };
    }
    if (scope.type === "category") {
      return scope.count
        ? {
          icon: "folder",
          title: `Ask about your ${scope.name} documents`,
          text: `Searching ${plural(scope.count, "document")} in ${scope.name}.`,
          questions: ["Summarize these documents", "What are the key dates?", "List the key details"],
          jumps: back,
        }
        : {
          icon: "folder",
          title: `Nothing to search in ${scope.name}`,
          text: scope.locked_count
            ? "Everything in this category is locked. Unlock a document from the scope list first."
            : "There are no documents in this category yet.",
          questions: [],
          jumps: back,
        };
    }
    if (!catalog.total) {
      return {
        icon: "folder",
        title: "No documents yet",
        text: "Upload a document in My Documents and I can answer questions about it.",
        questions: [],
        jumps: [],
        action: { href: chatCard.dataset.documentsUrl, label: "Go to My Documents" },
      };
    }
    if (!catalog.accessible) {
      return {
        icon: "lock",
        title: "Your documents are locked",
        text: "Pick a locked document in the scope list to unlock it, then ask about it.",
        questions: [],
        jumps: [],
      };
    }
    const docs = catalog.documents.filter((d) => !d.locked);
    const jumps = [
      ...catalog.categories.filter((c) => searchableIn(c) > 0).slice(0, 2)
        .map((c) => ({ key: `cat:${c.label}`, name: c.label, icon: "folder" })),
      ...docs.slice(0, 1).map((d) => ({ key: `doc:${d.id}`, name: d.name, icon: "doc" })),
    ];
    const locked = catalog.total - catalog.accessible;
    return {
      icon: "spark",
      title: "Ask anything about your documents",
      text: `I can answer from all ${plural(catalog.accessible, "document")}` +
            `${locked ? ` (${locked} locked and skipped)` : ""}, so ask about any of them by name, or across all of them.`,
      questions: ["Summarize my documents", "What documents do I have?", "What is my policy number?"],
      jumps,
    };
  }

  function buildEmpty() {
    const copy = emptyCopy();
    const pieces = [
      h("div", { class: "chat-empty-icon" }, ic(copy.icon)),
      h("h2", {}, copy.title),
      h("p", {}, copy.text),
    ];
    if (copy.questions.length) {
      pieces.push(h("div", { class: "suggestions" },
        copy.questions.map((q) => h("button", { type: "button", class: "suggestion", "data-q": q }, q))));
    }
    if (copy.jumps.length) {
      pieces.push(h("div", { class: "chat-jump" },
        h("span", { class: "chat-jump-label" }, "Jump to"),
        copy.jumps.map((jump) => h("button", { type: "button", class: "suggestion", "data-jump": jump.key },
          ic(jump.icon), h("span", {}, jump.name)))));
    }
    if (copy.action) pieces.push(h("a", { class: "btn primary", href: copy.action.href }, copy.action.label));
    if (catalog.total) {
      pieces.push(h("p", { class: "chat-tip" }, ic("info"), "Tip: say",
        h("code", {}, `switch to ${tipExample()}`), "any time, and", h("code", {}, "all documents"), "to go back."));
    }
    pieces.forEach((piece, i) => piece.style.setProperty("--i", i));
    return h("div", { class: "chat-empty", id: "chatEmpty" }, pieces);
  }

  function replaceEmpty() {
    const fresh = buildEmpty();
    empty.replaceWith(fresh);
    empty = fresh;
  }

  // ---------------------------------------------------------------------
  // Saved history: the main chat (chat.html) and each document's own chat
  // (shared_chat.html) set data-history-url / data-clear-url. Kept until
  // "Clear chat"; a password-protected document's history is only served
  // while it is unlocked.
  // ---------------------------------------------------------------------

  async function loadHistory() {
    if (!chatCard.dataset.historyUrl) return [];
    try {
      const response = await fetch(chatCard.dataset.historyUrl, { headers: { Accept: "application/json" } });
      const data = await response.json();
      return response.ok && data.success ? data.messages : [];
    } catch {
      return [];  // no saved history is never a reason not to chat
    }
  }

  function renderHistory(messages) {
    messages.forEach((message, index) => {
      if (message.role === "user") {
        addUserMessage(message.text);
      } else if (message.kind === "switch") {
        addPill(message.text, { icon: "layers" });
      } else if (message.locked) {
        // An answer from a document that is locked right now (main chat): a
        // placeholder until it is unlocked — see revealUnlocked().
        const node = addAssistantMessage(message.text, { sources: message.sources, copyable: false });
        node.classList.add("is-locked");
        node.dataset.historyIndex = String(index);
      } else {
        addAssistantMessage(message.text, { sources: message.sources, feedback: { question: lastQuestion } });
      }
    });
  }

  // After an unlock in this chat: the saved answers that document was holding
  // back are shown in place of their "Locked" placeholders.
  async function revealUnlocked() {
    const waiting = chatlog.querySelectorAll(".msg.is-locked[data-history-index]");
    if (!waiting.length) return;
    const messages = await loadHistory();
    for (const node of waiting) {
      const message = messages[Number(node.dataset.historyIndex)];
      if (!message || message.locked) continue;
      node.querySelector(".bubble").replaceChildren(...answerNodes(message.text));
      const sources = node.querySelector(".sources");
      if (sources?.sourceContext) sources.sourceContext.answer = message.text;  // not the placeholder
      let tools = node.querySelector(".msg-tools");
      if (!tools) {
        tools = h("div", { class: "msg-tools" });
        node.querySelector(".msg-body").append(tools);
      }
      tools.append(copyButton(message.text));
      node.classList.remove("is-locked");
    }
  }

  // The saved conversation comes back before the composer appears, so a new
  // question can't land above the old ones.
  async function startWithHistory() {
    const composer = chatCard.querySelector(".composer");
    const locked = workspace && scope.locked;
    composer.style.visibility = "hidden";
    try {
      const messages = await loadHistory();
      if (messages.length) {
        renderHistory(messages);  // replaces the empty state
        if (locked) addUnlockMessage(scope.document_id, scope.name);
        scrollToBottom();
      } else if (workspace) {
        showStart();              // the document chat's empty state is already on the page
      }
    } finally {
      composer.style.visibility = "";
      updateClear();
      if (finePointer.matches && !locked) input.focus();
    }
  }

  // The log as it starts, and again after "Clear chat".
  function showStart() {
    if (workspace && scope.locked) {
      addUnlockMessage(scope.document_id, scope.name);
      return;
    }
    empty = workspace ? buildEmpty() : emptyTemplate.cloneNode(true);
    chatlog.prepend(empty);
  }

  // ---------------------------------------------------------------------
  // Asking
  // ---------------------------------------------------------------------

  function showReply(data, sentVersion) {
    const event = workspace ? data.event : null;
    if (event?.type === "switched") {
      applyScope(data.scope, { flash: true });
      addPill(data.answer || `Switched to ${data.scope.name}.`, { icon: scopeIcon(data.scope) });
      return;
    }
    if (event?.type === "choices") {
      addAssistantMessage(data.answer, { extra: choiceList(event.choices, `Matches for ${event.phrase}`), copyable: false });
    } else if (event?.type === "locked") {
      addUnlockMessage(event.document_id, event.name, data.answer);
    } else if (event?.type === "not_found") {
      addAssistantMessage(data.answer, { extra: choiceList(event.suggestions, "Did you mean"), copyable: false });
    } else if (data.action) {
      // A command from chat (chat_actions/): nothing changes until it is confirmed.
      addAssistantMessage(data.answer, { extra: actionCard(data.action), copyable: false });
    } else if (data.clarify?.length) {
      // An unclear question: what it might have meant, one click to ask it.
      addAssistantMessage(data.answer, { extra: clarifyButtons(data.clarify), pipeline: data.pipeline, copyable: false });
    } else if (data.links?.length) {
      addAssistantMessage(data.answer, { extra: linkButtons(data.links), copyable: false });
    } else {
      addAssistantMessage(data.answer, { sources: data.sources, pipeline: data.pipeline,
        feedback: { question: lastQuestion } });
    }
    if (workspace) reconcileScope(data.scope, sentVersion);
  }

  // `edit` ({turn, original}): an edited question — its bubble is already updated in
  // place (startEdit), so no new one is added and the composer is left as it is.
  async function send(text, { edit = null } = {}) {
    const question = (text ?? input.value).trim();
    if (!question || busy) return;

    hideError();
    if (!edit) {
      addUserMessage(question);
      input.value = "";
      autosize();
    }
    setBusy(true);

    const typing = addTyping();
    const sentVersion = scopeVersion;
    // Everything runs locally on this machine's CPU: a reply can take from
    // under a second (an exact field lookup) to about a minute (a summary),
    // so a slow answer should read as "still working", not "stuck".
    const progressTimers = [
      setTimeout(() => { typing.label.textContent = "Still thinking"; }, 8000),
      setTimeout(() => {
        const what = workspace && scope.type !== "document" ? "your documents" : "the document";
        typing.label.textContent = `Reading through ${what} — summaries and plans can take a minute or two on this device`;
      }, 20000),
    ];

    controller = new AbortController();
    const payload = workspace ? { question, scope: rawScope() } : { question };
    if (edit) payload.edit = edit;
    try {
      const { response, data } = await postJson(endpoint, payload, controller.signal);
      typing.node.remove();
      if (!response.ok || !data.success) throw new Error(data.error || `Request failed (${response.status})`);
      showReply(data, sentVersion);
    } catch (err) {
      typing.node.remove();
      // Put the question back so a retry (or an edit) is one keypress. An edited one
      // stays in its bubble, where its Edit button sends it again.
      if (!input.value && !edit) {
        input.value = question;
        autosize();
      }
      if (err.name === "AbortError") addPill("Stopped. Edit your question or send it again.", { icon: "x", kind: "stopped" });
      else showError(friendly(err));
    } finally {
      controller = null;
      progressTimers.forEach(clearTimeout);
      setBusy(false);
      // Not when the reply put focus on an unlock card's PIN field.
      if (finePointer.matches && !chatlog.contains(document.activeElement)) input.focus();
    }
  }

  function rawScope() {
    if (scope.type === "category") return { type: "category", label: scope.label };
    if (scope.type === "document") return { type: "document", document_id: scope.document_id };
    return { type: "all" };
  }

  // ---------------------------------------------------------------------
  // Composer and log behaviour
  // ---------------------------------------------------------------------

  // The field grows with its text up to about five lines, then scrolls.
  function autosize() {
    const style = getComputedStyle(input);
    const limit = parseFloat(style.lineHeight) * 5 + parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, limit)}px`;
    input.style.overflowY = input.scrollHeight > limit ? "auto" : "hidden";
  }

  sendBtn.addEventListener("click", () => (busy ? stop() : send()));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && busy) stop();
  });
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (event) => {
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      stepThroughQuestions(event);
      return;
    }
    // isComposing: Enter confirms an IME candidate (Hindi, Tamil, ...), it is not a send.
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    recall = null;
    send();
  });
  // Typing into a recalled question makes it the user's own text: ↑ / ↓ move the caret again.
  input.addEventListener("input", () => {
    if (recall !== null && input.value !== asked[recall]) recall = null;
  });

  chatlog.addEventListener("click", (event) => {
    const chipEl = event.target.closest(".suggestion");
    if (!chipEl) return;
    if (chipEl.dataset.jump) pickScope(rawByKey.get(chipEl.dataset.jump));
    else send(chipEl.dataset.q ?? chipEl.textContent.trim());
  });

  clearBtn.addEventListener("click", async () => {
    if (busy) return;
    // The main chat forgets its saved history first; only then is the panel emptied,
    // so what is on screen never disagrees with what comes back on the next visit.
    if (chatCard.dataset.clearUrl) {
      clearBtn.disabled = true;
      try {
        const { response, data } = await postJson(chatCard.dataset.clearUrl, {});
        if (!response.ok || !data.success) throw new Error(data.error || `Could not clear the chat (${response.status})`);
      } catch (err) {
        showError(friendly(err));
        updateClear();
        return;
      }
    }
    chatlog.replaceChildren();
    asked.length = 0;          // a cleared chat has no questions to bring back with ↑
    recall = null;
    empty = null;
    hideError();
    pinned = true;
    toLatest.classList.remove("is-visible");
    showStart();
    updateClear();
  });

  // "Delete all chats" in the profile menu (static/js/user_menu.js): this chat shows
  // what is left of it — nothing, or a password-protected document's kept answers.
  document.addEventListener("chats:deleted", async () => {
    if (busy) return;
    const messages = await loadHistory();
    chatlog.replaceChildren();
    asked.length = 0;
    recall = null;
    empty = null;
    hideError();
    if (messages.length) renderHistory(messages);
    else showStart();
    scrollToBottom();
    updateClear();
  });

  chatlog.addEventListener("scroll", () => {
    pinned = nearBottom();
    toLatest.classList.toggle("is-visible", !pinned);
  }, { passive: true });
  toLatest.addEventListener("click", () => scrollToBottom(true));

  if (workspace) {
    chatlog.replaceChildren();
    empty = null;
    renderChip(false);
    renderSidebar();
    markActive({ reveal: true });
    input.placeholder = placeholderFor(scope);
    bindScopeUi();
  }
  startWithHistory();

  // For the mic (static/js/voice_input.js): a spoken question is sent like a typed
  // one, or left in the box when an answer is still on its way.
  window.ChatComposer = {
    get busy() { return busy; },
    ask(text) {
      if (busy) {
        input.value = text;
        autosize();
        input.focus();
        return false;
      }
      send(text);
      return true;
    },
  };
})();
