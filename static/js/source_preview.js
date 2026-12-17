/* ---------------------------------------------------------------
   The source popup of the chat: a click on a source chip under an answer
   ("Health_Policy.pdf · p.2") opens that page in a dialog, with the lines
   the answer came from highlighted (POST /api/chat/source, source_preview/).

     window.SourcePreview.open({ documentId, filename, page, answer, english, question })

   chat.js makes the chips and calls this. The page text arrives as plain text
   and is put in with text nodes only — never as HTML.
----------------------------------------------------------------*/

(() => {
  const ENDPOINT = "/api/chat/source";
  const OFFLINE = "Can't reach the server. Check your connection and try again.";
  const svg = (paths) => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
  const ICON = {
    doc: svg('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8M16 17H8M10 9H8"/>'),
    x: svg('<path d="M18 6 6 18M6 6l12 12"/>'),
    up: svg('<path d="m18 15-6-6-6 6"/>'),
    down: svg('<path d="m6 9 6 6 6-6"/>'),
    open: svg('<path d="M15 3h6v6M10 14 21 3M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'),
    lock: svg('<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>'),
  };

  let dialog = null;   // built on first use
  let parts = null;
  let request = null;  // the fetch in flight, aborted by a newer click or by closing
  let opener = null;   // the chip to give focus back to
  let marks = [];
  let current = 0;

  function el(tag, cls, html) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html) node.innerHTML = html;  // only ever the fixed icons above
    return node;
  }

  function build() {
    dialog = el("dialog", "srcp");
    dialog.setAttribute("aria-labelledby", "srcpTitle");
    const card = el("div", "srcp-card");
    const head = el("header", "srcp-head");
    const icon = el("span", "srcp-icon", ICON.doc);
    const titles = el("div", "srcp-titles");
    const title = el("h2", "srcp-title");
    title.id = "srcpTitle";
    title.dir = "auto";
    const meta = el("p", "srcp-meta");
    titles.append(title, meta);
    const close = el("button", "srcp-close", `${ICON.x}<span>Close</span>`);
    close.type = "button";
    close.setAttribute("aria-label", "Close");
    head.append(icon, titles, close);

    const body = el("div", "srcp-body");
    body.tabIndex = 0;
    body.setAttribute("aria-label", "Page text");
    const status = el("div", "srcp-status");   // loading / locked / error, in the UI font
    status.setAttribute("role", "status");
    const text = el("div", "srcp-text");
    text.dir = "auto";
    body.append(status, text);

    const foot = el("footer", "srcp-foot");
    const legend = el("span", "srcp-legend");
    const nav = el("div", "srcp-nav");
    const prev = el("button", "srcp-step", ICON.up);
    prev.type = "button";
    prev.setAttribute("aria-label", "Previous highlight");
    const count = el("span", "srcp-count");
    const next = el("button", "srcp-step", ICON.down);
    next.type = "button";
    next.setAttribute("aria-label", "Next highlight");
    nav.append(prev, count, next);
    const open = el("a", "btn sm ghost srcp-full", `${ICON.open}<span>Open full document</span>`);
    foot.append(legend, nav, open);

    card.append(head, body, foot);
    dialog.append(card);
    document.body.append(dialog);
    parts = { title, meta, body, status, text, legend, nav, prev, next, count, open, close, icon };

    close.addEventListener("click", hide);
    prev.addEventListener("click", () => step(-1));
    next.addEventListener("click", () => step(1));
    // A click on the dimmed backdrop closes, but not the end of a drag (e.g. a
    // text selection) that began inside the card.
    let downOnBackdrop = false;
    dialog.addEventListener("pointerdown", (e) => { downOnBackdrop = e.target === dialog; });
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog && downOnBackdrop) hide();
      downOnBackdrop = false;
    });
    dialog.addEventListener("close", () => {
      request?.abort();
      request = null;
      document.documentElement.classList.remove("srcp-lock");
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    });
  }

  function hide() {
    if (dialog?.open) dialog.close();
  }

  function setState(kind, { filename, page, message, viewUrl } = {}) {
    dialog.dataset.state = kind;
    parts.title.textContent = filename || "Source";
    parts.icon.innerHTML = kind === "locked" ? ICON.lock : ICON.doc;
    parts.text.replaceChildren();
    parts.status.replaceChildren();
    parts.nav.hidden = true;
    parts.count.textContent = "";
    parts.legend.replaceChildren();
    parts.open.hidden = !viewUrl;
    if (viewUrl) parts.open.href = viewUrl;
    if (kind === "loading") {
      parts.meta.textContent = page ? `Opening page ${page}…` : "Opening…";
      const loading = el("div", "srcp-loading");
      for (let i = 0; i < 6; i += 1) loading.append(el("span", "srcp-skel"));
      parts.status.append(loading);
    } else if (kind !== "ready") {
      parts.meta.textContent = page ? `Page ${page}` : "";
      const note = el("p", "srcp-note");
      note.textContent = message;
      parts.status.append(note);
    }
  }

  function render(data) {
    const { text, highlights } = data;
    const pieces = [];
    let at = 0;
    marks = [];
    for (const [start, end] of highlights || []) {
      if (start < at || end <= start || end > text.length) continue;
      if (start > at) pieces.push(document.createTextNode(text.slice(at, start)));
      const mark = document.createElement("mark");
      mark.className = "srcp-mark";
      mark.textContent = text.slice(start, end);
      pieces.push(mark);
      marks.push(mark);
      at = end;
    }
    if (at < text.length) pieces.push(document.createTextNode(text.slice(at)));
    setState("ready", { filename: data.filename, viewUrl: data.view_url });
    parts.meta.textContent = `Page ${data.page_number} of ${data.page_count}`;
    if (!text.trim()) {
      const note = el("p", "srcp-note");
      note.textContent = "No text was read from this page.";
      parts.status.append(note);
      return;
    }
    parts.text.append(...pieces);
    if (marks.length) {
      const swatch = el("mark", "srcp-mark srcp-swatch");
      swatch.textContent = "Highlighted";
      parts.legend.append(swatch, document.createTextNode(" where this answer comes from"));
    } else {
      parts.legend.textContent = "The exact lines couldn't be pinpointed — this is the whole page.";
    }
    parts.nav.hidden = marks.length < 2;
    current = 0;
    focusMark(0, { smooth: false });
  }

  function focusMark(index, { smooth = true } = {}) {
    if (!marks.length) {
      parts.body.scrollTop = 0;
      return;
    }
    current = (index + marks.length) % marks.length;
    marks.forEach((mark, i) => mark.classList.toggle("is-current", i === current));
    parts.count.textContent = `${current + 1} of ${marks.length}`;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const mark = marks[current];
    // Centre the highlight inside the scrolling body (not the whole page).
    const body = parts.body;
    const top = mark.offsetTop - body.clientHeight / 2 + mark.offsetHeight / 2;
    body.scrollTo({ top: Math.max(0, top), behavior: smooth && !reduce ? "smooth" : "auto" });
  }

  function step(direction) {
    focusMark(current + direction);
  }

  async function open({ documentId, filename, page, answer, english, question, from } = {}) {
    if (!dialog) build();
    opener = from || document.activeElement;
    request?.abort();
    request = new AbortController();
    const { signal } = request;
    setState("loading", { filename, page });
    if (!dialog.open) {
      dialog.showModal();
      document.documentElement.classList.add("srcp-lock");
    }
    parts.close.focus({ preventScroll: true });
    try {
      const response = await fetch(ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ document_id: documentId || null, filename, page_number: page,
                               answer: answer || "", english: english || "", question: question || "" }),
        signal,
      });
      let data = {};
      try { data = await response.json(); } catch { /* an HTML error page */ }
      if (signal.aborted) return;
      if (response.ok && data.success) {
        render(data);
      } else if (data.locked) {
        setState("locked", { filename, page, viewUrl: data.view_url, message: data.error });
      } else if (response.status === 401) {
        setState("error", { filename, page, message: "Your session has ended. Sign in again to see this page." });
      } else {
        setState("error", { filename, page, message: data.error || "This page couldn't be opened." });
      }
    } catch (err) {
      if (signal.aborted) return;
      setState("error", { filename, page, message: OFFLINE });
    } finally {
      if (request?.signal === signal) request = null;
    }
  }

  window.SourcePreview = { open, close: hide };
})();
