/* ---------------------------------------------------------------
   The Recycle bin page (templates/recycle_bin.html, recycle_bin/routes.py).

   View / Open    the document's text in a popup; a locked (Private) document
                  asks for the 4-digit document password first
   Restore        back to My Documents
   Delete forever after a confirmation, or the password for a locked one
   Empty          everything at once (the password if any is locked)

   All text from the server goes in as text nodes, never as HTML.
----------------------------------------------------------------*/

(() => {
  const $ = (id) => document.getElementById(id);
  const list = $("rbList");
  if (!list) return;

  const dialog = $("rbDialog");
  const ui = {
    icon: $("rbDialogIcon"), title: $("rbDialogTitle"), meta: $("rbDialogMeta"), close: $("rbDialogClose"),
    body: $("rbDialogBody"), pin: $("rbPin"), pinHint: $("rbPinHint"), pinInput: $("rbPinInput"),
    pinSubmit: $("rbPinSubmit"), pinError: $("rbPinError"), status: $("rbDialogStatus"), pages: $("rbPages"),
    foot: $("rbDialogFoot"), legend: $("rbDialogLegend"), restore: $("rbDialogRestore"),
  };
  const ICON = {
    doc: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/><path d="M16 13H8M16 17H8M10 9H8"/>',
    lock: '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    trash: '<path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>',
  };
  const OFFLINE = "Can't reach the server. Check your connection and try again.";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const toast = (message, type = "success") => window.UI?.toast?.(message, { type });
  const confirmDialog = (options) =>
    window.UI?.confirm?.(options) ?? Promise.resolve(window.confirm(options.message));

  let current = null;   // {item, purpose: "view" | "erase" | "empty"} while the popup is open
  let opener = null;

  async function post(url, body = {}) {
    let response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(body),
      });
    } catch {
      throw new Error(OFFLINE);
    }
    let data = {};
    try { data = await response.json(); } catch { /* an HTML error page */ }
    if (!response.ok || !data.success) {
      const error = new Error(data.error || (response.status === 401
        ? "Your session has ended. Sign in again." : "Something went wrong. Please try again."));
      error.needsPassword = Boolean(data.needs_password);
      error.status = response.status;
      throw error;
    }
    return data;
  }

  const items = () => [...list.querySelectorAll(".rb-item")];
  const nameOf = (item) => item.dataset.name;
  const api = (item, action) => `/api/recycle-bin/${encodeURIComponent(item.dataset.id)}/${action}`;

  // -------------------------------------------------------------------
  // The list
  // -------------------------------------------------------------------

  function refreshCounts() {
    const rows = items();
    const n = rows.length;
    $("rbCount").textContent = String(n);
    $("rbCountWord").textContent = n === 1 ? "document" : "documents";
    $("rbEmpty").dataset.locked = String(rows.some((row) => row.dataset.locked === "true"));
    document.querySelector(".rb-bar").hidden = n === 0;
    list.hidden = n === 0;
    $("rbEmptyState").hidden = n !== 0;
    window.UserMenu?.setRecycleCount?.(n);
  }

  async function removeRow(item) {
    const neighbour = item.nextElementSibling || item.previousElementSibling;
    if (!reducedMotion.matches && item.animate) {
      const { height } = item.getBoundingClientRect();
      item.style.overflow = "hidden";
      await item.animate(
        [{ height: `${height}px`, opacity: 1 }, { height: "0px", opacity: 0, marginBottom: "-12px",
          paddingTop: "0px", paddingBottom: "0px" }],
        { duration: 240, easing: "cubic-bezier(.2, .8, .2, 1)", fill: "forwards" },
      ).finished.catch(() => {});
    }
    item.remove();
    refreshCounts();
    (neighbour?.querySelector(".rb-view") ?? $("rbEmptyState").querySelector("a"))?.focus();
  }

  function busy(item, on) {
    item.querySelectorAll("button").forEach((button) => { button.disabled = on; });
    item.classList.toggle("is-busy", on);
  }

  async function restore(item) {
    busy(item, true);
    ui.restore.disabled = true;
    try {
      const data = await post(api(item, "restore"));
      if (current?.item === item) hide();
      toast(`Restored “${data.filename}” to My Documents${data.category ? ` (${data.category})` : ""}.`);
      await removeRow(item);
    } catch (err) {
      busy(item, false);
      toast(err.message, "error");
    } finally {
      ui.restore.disabled = false;
    }
  }

  async function erase(item, password) {
    const data = await post(api(item, "erase"), password ? { password } : {});
    hide();
    toast(`“${nameOf(item)}” was deleted forever.`);
    await removeRow(item);
    return data;
  }

  async function emptyAll(password) {
    const data = await post("/api/recycle-bin/empty", password ? { password } : {});
    hide();
    items().forEach((row) => row.remove());
    refreshCounts();
    toast(`Recycle bin emptied (${data.erased} document${data.erased === 1 ? "" : "s"} deleted forever).`);
  }

  // -------------------------------------------------------------------
  // The popup
  // -------------------------------------------------------------------

  function svg(paths) {
    return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${paths}</svg>`;
  }

  function show({ item, purpose, title, meta, icon }) {
    opener = document.activeElement;
    current = { item, purpose };
    dialog.dataset.purpose = purpose;
    ui.icon.innerHTML = svg(ICON[icon]);
    ui.title.textContent = title;
    ui.meta.textContent = meta;
    ui.status.replaceChildren();
    ui.pages.replaceChildren();
    ui.pin.hidden = true;
    ui.pinError.hidden = true;
    ui.pinInput.value = "";
    ui.legend.textContent = "";
    ui.restore.hidden = purpose !== "view";
    if (!dialog.open) {
      dialog.showModal();
      document.documentElement.classList.add("srcp-lock");
    }
  }

  function hide() {
    if (dialog.open) dialog.close();
  }

  function askPin({ hint, submit, danger }) {
    ui.pin.hidden = false;
    ui.pinHint.textContent = hint;
    ui.pinSubmit.textContent = submit;
    ui.pinSubmit.classList.toggle("is-danger", Boolean(danger));
    ui.pinSubmit.disabled = false;
    ui.pinInput.focus();
  }

  function pinError(message) {
    ui.pinError.textContent = message;
    ui.pinError.hidden = false;
    ui.pinInput.select();
    ui.pinInput.focus();
  }

  function note(text) {
    const p = document.createElement("p");
    p.className = "srcp-note";
    p.textContent = text;
    ui.status.replaceChildren(p);
  }

  function renderPages(data) {
    ui.pin.hidden = true;
    ui.status.replaceChildren();
    ui.meta.textContent = `In the Recycle bin · ${data.days_label} · erased on ${data.expires_on}`;
    ui.icon.innerHTML = svg(ICON.doc);
    const pages = data.pages.filter((page) => page.text.trim());
    if (!pages.length) {
      note("No text was extracted from this document.");
    }
    for (const page of pages) {
      const section = document.createElement("section");
      section.className = "rb-page";
      const heading = document.createElement("h3");
      heading.textContent = `Page ${page.page_number}`;
      const text = document.createElement("div");
      text.className = "srcp-text";
      text.dir = "auto";
      text.textContent = page.text;
      section.append(heading, text);
      ui.pages.append(section);
    }
    ui.legend.textContent = "Read-only. Restore it to search it in chat again.";
    ui.body.scrollTop = 0;
    ui.restore.focus();
  }

  async function loadText(item, password) {
    if (!password) {
      const loading = document.createElement("div");
      loading.className = "srcp-loading";
      for (let i = 0; i < 6; i += 1) loading.append(Object.assign(document.createElement("span"), { className: "srcp-skel" }));
      ui.status.replaceChildren(loading);
    }
    const data = await post(api(item, "text"), password ? { password } : {});
    if (current?.item !== item) return;
    renderPages(data);
  }

  async function openView(item) {
    const locked = item.dataset.locked === "true";
    show({ item, purpose: "view", title: nameOf(item), icon: locked ? "lock" : "doc",
      meta: locked ? "Private — locked" : "Opening…" });
    if (locked) {
      askPin({ hint: "This document was Private when you deleted it. Enter your 4-digit document password to open it.",
        submit: "Open" });
      return;
    }
    ui.close.focus();
    try {
      await loadText(item);
    } catch (err) {
      note(err.message);
    }
  }

  function askToErase(item) {
    show({ item, purpose: "erase", title: nameOf(item), icon: "trash", meta: "Delete forever" });
    askPin({ hint: "This document is Private. Enter your document password to delete it forever — this cannot be undone.",
      submit: "Delete forever", danger: true });
  }

  function askToEmpty() {
    show({ item: null, purpose: "empty", title: "Empty recycle bin", icon: "trash",
      meta: `${items().length} document${items().length === 1 ? "" : "s"} will be deleted forever` });
    askPin({ hint: "Some of these documents are Private. Enter your document password to delete everything forever — this cannot be undone.",
      submit: "Empty recycle bin", danger: true });
  }

  ui.pin.addEventListener("submit", async (e) => {
    e.preventDefault();
    const password = ui.pinInput.value.trim();
    if (!/^\d{4}$/.test(password)) {
      pinError("Enter the 4 digits of your document password.");
      return;
    }
    ui.pinSubmit.disabled = true;
    ui.pinError.hidden = true;
    const { item, purpose } = current;
    try {
      if (purpose === "view") await loadText(item, password);
      else if (purpose === "erase") await erase(item, password);
      else if (purpose === "empty") await emptyAll(password);
    } catch (err) {
      pinError(err.message);
    } finally {
      ui.pinSubmit.disabled = false;
    }
  });
  ui.pinInput.addEventListener("input", () => {
    ui.pinInput.value = ui.pinInput.value.replace(/\D/g, "").slice(0, 4);
    ui.pinError.hidden = true;
  });

  ui.close.addEventListener("click", hide);
  ui.restore.addEventListener("click", () => { if (current?.item) restore(current.item); });
  let downOnBackdrop = false;
  dialog.addEventListener("pointerdown", (e) => { downOnBackdrop = e.target === dialog; });
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog && downOnBackdrop) hide();
    downOnBackdrop = false;
  });
  dialog.addEventListener("close", () => {
    current = null;
    document.documentElement.classList.remove("srcp-lock");
    if (opener?.isConnected) opener.focus({ preventScroll: true });
  });

  // -------------------------------------------------------------------
  // The buttons
  // -------------------------------------------------------------------

  list.addEventListener("click", async (e) => {
    const button = e.target.closest("button");
    const item = button?.closest(".rb-item");
    if (!item || button.disabled) return;
    if (button.classList.contains("rb-view")) {
      openView(item);
    } else if (button.classList.contains("rb-restore")) {
      restore(item);
    } else if (button.classList.contains("rb-erase")) {
      if (item.dataset.locked === "true") {
        askToErase(item);
        return;
      }
      const ok = await confirmDialog({
        title: "Delete forever?",
        message: `“${nameOf(item)}” will be erased for good. This cannot be undone.`,
        confirmLabel: "Delete forever",
        danger: true,
      });
      if (!ok) return;
      busy(item, true);
      try {
        await erase(item);
      } catch (err) {
        busy(item, false);
        toast(err.message, "error");
      }
    }
  });

  $("rbEmpty").addEventListener("click", async () => {
    if ($("rbEmpty").dataset.locked === "true") {
      askToEmpty();
      return;
    }
    const n = items().length;
    const ok = await confirmDialog({
      title: "Empty the Recycle bin?",
      message: `${n} document${n === 1 ? "" : "s"} will be erased for good. This cannot be undone.`,
      confirmLabel: "Empty recycle bin",
      danger: true,
    });
    if (!ok) return;
    try {
      await emptyAll();
    } catch (err) {
      toast(err.message, "error");
    }
  });
})();
