/* ---------------------------------------------------------------
   My Documents — filter chips and live search (both client-side, over the
   documents already on the page), the row menu, delete (a Private document
   asks for its password first), change category, and the Private switch. Every
   change is applied in place once the server has accepted it, so the list
   never reloads.
----------------------------------------------------------------*/

(() => {
  const $ = (id) => document.getElementById(id);
  const list = $("docList");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const binDays = list?.dataset.binDays || "30";   // how long a deleted document can be restored

  // window.UI is loaded deferred; it is only touched inside handlers, and the
  // native dialog stands in if it is missing.
  function toast(message, type) {
    if (window.UI?.toast) window.UI.toast(message, { type });
    else if (type === "error") window.alert(message);
  }
  function confirmDialog(options) {
    return window.UI?.confirm?.(options) ?? Promise.resolve(window.confirm(options.message));
  }

  async function sendJSON(method, url, payload) {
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
  const postJSON = (url, payload) => sendJSON("POST", url, payload);

  const nameOf = (item) => item.querySelector(".dl-name").textContent;
  const groups = () => Array.from(list.querySelectorAll(".dl-group"));
  const noun = (n) => `${n} document${n === 1 ? "" : "s"}`;
  const normalize = (text) => text.normalize("NFC").toLocaleLowerCase();

  /* -------------------------------------------------------------
     Filtering. A ?category= link is filtered by the server, so the page
     holds only that category and the chips are plain links; otherwise the
     chips and the search box filter what is on the page.
  --------------------------------------------------------------*/

  const serverFiltered = list.dataset.mode === "server";
  const filter = { category: serverFiltered ? list.dataset.active : "", query: "" };
  let hasPassword = list.dataset.hasPassword === "true";

  const searchInput = $("docSearch");
  const searchClear = $("docSearchClear");
  const chips = Array.from(document.querySelectorAll(".dl-chip"));
  const empty = $("docEmpty");

  function render() {
    const query = normalize(filter.query.trim());
    const counts = {};
    let total = 0;
    let visible = 0;

    groups().forEach((group) => {
      const rows = Array.from(group.querySelectorAll(".dl-item"));
      const inCategory = !filter.category || group.dataset.label === filter.category;
      let shown = 0;
      rows.forEach((row) => {
        const match = inCategory && (!query || normalize(nameOf(row)).includes(query));
        row.hidden = !match;
        if (match) shown += 1;
      });
      group.hidden = shown === 0;
      group.querySelector(".dl-group-count").textContent = rows.length;
      counts[group.dataset.label] = rows.length;
      total += rows.length;
      visible += shown;
    });

    chips.forEach((chip) => {
      const label = chip.dataset.filter;
      const number = chip.querySelector(".dl-chip-n");
      if (number) number.textContent = label ? counts[label] ?? 0 : total;
      chip.classList.toggle("is-active", label === filter.category);
      chip.classList.toggle("is-zero", Boolean(label) && !counts[label] && !serverFiltered);
      if (label === filter.category) chip.setAttribute("aria-current", "true");
      else chip.removeAttribute("aria-current");
    });

    const raw = filter.query.trim();
    $("docSummary").textContent = raw
      ? (visible ? `${noun(visible)} match “${raw}”` : `No documents match “${raw}”`) + (filter.category ? ` in ${filter.category}` : "")
      : filter.category ? `${noun(visible)} in ${filter.category}` : noun(total);

    // An empty vault has nothing to filter; everything else with no rows
    // on show gets the message that explains why.
    $("docToolbar").hidden = total === 0 && !serverFiltered;
    empty.hidden = visible > 0;
    const variant = total === 0 && !filter.category ? "vault" : query ? "search" : "category";
    empty.querySelectorAll("[data-empty]").forEach((node) => { node.hidden = node.dataset.empty !== variant; });
    empty.querySelector(".dl-empty-name").textContent = filter.category;
  }

  function categoryFromHash() {
    let wanted = "";
    try { wanted = decodeURIComponent(window.location.hash.slice(1)); } catch { /* a malformed hash shows everything */ }
    return chips.some((chip) => wanted && chip.dataset.filter === wanted) ? wanted : "";
  }

  if (!serverFiltered) {
    filter.category = categoryFromHash();
    window.addEventListener("hashchange", () => { filter.category = categoryFromHash(); render(); });

    $("docChips").addEventListener("click", (e) => {
      const chip = e.target.closest(".dl-chip");
      // Modified clicks keep their browser meaning (open in a new tab).
      if (!chip || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault();
      filter.category = chip.dataset.filter;
      window.history.replaceState(null, "", filter.category ? `#${encodeURIComponent(filter.category)}` : window.location.pathname + window.location.search);
      render();
    });
  }

  searchInput.addEventListener("input", () => {
    filter.query = searchInput.value;
    searchClear.hidden = !searchInput.value;
    render();
  });
  searchClear.addEventListener("click", () => {
    searchInput.value = "";
    filter.query = "";
    searchClear.hidden = true;
    render();
    searchInput.focus();
  });
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && searchInput.value) {
      e.preventDefault();
      searchClear.click();
    }
  });
  $("docClear").addEventListener("click", () => {
    searchInput.value = "";
    filter.query = "";
    if (!serverFiltered) {
      filter.category = "";
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
    }
    searchClear.hidden = true;
    render();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey || e.target.closest("input, textarea, select, [contenteditable]")) return;
    e.preventDefault();
    searchInput.focus();
    searchInput.select();
  });

  /* -------------------------------------------------------------
     The "more" menu on each row
  --------------------------------------------------------------*/

  function closeMenu(button) {
    button.setAttribute("aria-expanded", "false");
    $(button.getAttribute("aria-controls")).hidden = true;
  }
  function closeMenus(except) {
    list.querySelectorAll(".dl-more-btn[aria-expanded='true']").forEach((button) => {
      if (button !== except) closeMenu(button);
    });
  }

  list.addEventListener("click", (e) => {
    const button = e.target.closest(".dl-more-btn");
    if (!button) return;
    const menu = $(button.getAttribute("aria-controls"));
    const opening = menu.hidden;
    closeMenus(opening ? button : null);
    button.setAttribute("aria-expanded", String(opening));
    menu.hidden = !opening;
    if (!opening) return;
    // Open below the button, or above it when the page ends too soon.
    menu.classList.remove("is-up");
    const below = menu.getBoundingClientRect();
    if (below.bottom > window.innerHeight - 8 && button.getBoundingClientRect().top > below.height + 16) {
      menu.classList.add("is-up");
    }
  });
  document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".dl-more")) closeMenus(null); });
  list.addEventListener("keydown", (e) => {
    const more = e.target.closest(".dl-more");
    if (e.key !== "Escape" || !more) return;
    const button = more.querySelector(".dl-more-btn");
    if (button.getAttribute("aria-expanded") !== "true") return;
    closeMenu(button);
    button.focus();
  });
  list.addEventListener("focusout", (e) => {
    const more = e.target.closest(".dl-more");
    if (more && e.relatedTarget && !more.contains(e.relatedTarget)) closeMenu(more.querySelector(".dl-more-btn"));
  });

  /* -------------------------------------------------------------
     Delete. A Public document is deleted after a confirmation; a Private
     one asks for its 4-digit document password instead, in the same panel
     the Private switch uses (see wirePrivacy) — the server refuses to
     delete it without that password either way.
  --------------------------------------------------------------*/

  function collapse(item) {
    const row = item.firstElementChild;
    if (reducedMotion.matches || !row.animate) return Promise.resolve();
    const { height } = item.getBoundingClientRect();
    item.style.overflow = "hidden";
    return item.animate(
      [{ height: `${height}px`, opacity: 1 }, { height: "0px", opacity: 0 }],
      { duration: 220, easing: "cubic-bezier(.2, .8, .2, 1)", fill: "forwards" },
    ).finished.catch(() => {});
  }

  // The row leaves the list once the server has deleted the document.
  async function removeRow(item) {
    const name = nameOf(item);
    const neighbour = item.nextElementSibling || item.previousElementSibling;
    await collapse(item);
    item.remove();
    render();
    (neighbour?.querySelector(".dl-name") ?? searchInput).focus();
    toast(`Moved ${name} to the Recycle bin. You can restore it for ${binDays} days.`, "success");
    window.UserMenu?.setRecycleCount?.((Number(document.getElementById("recycleBinCount")?.textContent) || 0) + 1);
  }

  async function deleteDocument(item, button, askPassword) {
    const menuButton = item.querySelector(".dl-more-btn");
    closeMenu(menuButton);
    menuButton.focus();
    if (item.dataset.private === "true") {
      askPassword();
      return;
    }
    const name = nameOf(item);
    const confirmed = await confirmDialog({
      title: "Delete this document?",
      message: `"${name}" will move to the Recycle bin (open it from your username). You can restore it for ${binDays} days.`,
      confirmLabel: "Move to Recycle bin",
      danger: true,
    });
    if (!confirmed) return;

    button.disabled = true;
    try {
      await sendJSON("DELETE", `/documents/${item.dataset.id}`);
    } catch (err) {
      toast(err.message, "error");
      button.disabled = false;
      return;
    }
    await removeRow(item);
  }

  /* -------------------------------------------------------------
     Change category: the row moves into its new section
  --------------------------------------------------------------*/

  function moveItem(item, label) {
    const section = groups().find((group) => group.dataset.label === label);
    if (!section) return;
    const rows = section.querySelector(".dl-list");
    // Sections list the newest upload first, like the server does.
    const after = Array.from(rows.children).find((row) => row !== item && row.dataset.uploaded < item.dataset.uploaded);
    rows.insertBefore(item, after ?? null);
    item.dataset.category = label;
    closeMenus(null);
    render();
    const row = item.firstElementChild;
    row.addEventListener("animationend", () => item.classList.remove("is-flash"), { once: true });
    item.classList.add("is-flash");
    item.scrollIntoView({ block: "nearest", behavior: reducedMotion.matches ? "auto" : "smooth" });
  }

  /* -------------------------------------------------------------
     Private switch. Every document starts Public. Flipping the switch
     EITHER way opens the password panel below the row — the change only
     happens once the 4-digit document password is entered:
       on  (-> Private): the first time ever, the PIN typed here becomes the
                         account's document password; after that it must
                         match it
       off (-> Public):  must match the document password
     Cancel puts the switch back where it was.
  --------------------------------------------------------------*/

  function wirePrivacy(item) {
    const toggle = item.querySelector(".private-toggle");
    const panel = item.querySelector(".lock-panel:not(.rename-panel):not(.download-panel):not(.reminder-panel)");
    const hint = item.querySelector(".lock-hint");
    const pin = item.querySelector(".private-password-input");
    const confirmBtn = item.querySelector(".private-confirm-btn");
    const confirmLabel = item.querySelector(".confirm-label");
    const cancelBtn = item.querySelector(".private-cancel-btn");
    const errorBox = item.querySelector(".private-error");
    const id = item.dataset.id;

    let savedPrivate = toggle.checked;   // what the server has

    function openPanel() {
      const makingPrivate = toggle.checked;
      panel.dataset.mode = makingPrivate ? "private" : "public";
      hint.textContent = !makingPrivate ? panel.dataset.hintPublic
        : hasPassword ? panel.dataset.hintPrivateSet : panel.dataset.hintPrivateNew;
      confirmLabel.textContent = makingPrivate ? "Make Private" : "Make Public";
      errorBox.hidden = true;
      pin.value = "";
      panel.hidden = false;
      pin.focus();
    }

    function closePanel() {
      panel.hidden = true;
      errorBox.hidden = true;
      pin.value = "";
    }

    // Deleting a Private document asks for the same password, in this panel.
    function openDeletePanel() {
      toggle.checked = savedPrivate;       // a switch flipped but not confirmed is dropped
      panel.dataset.mode = "delete";
      hint.textContent = panel.dataset.hintDelete;
      confirmLabel.textContent = "Delete";
      errorBox.hidden = true;
      pin.value = "";
      panel.hidden = false;
      pin.focus();
    }

    toggle.addEventListener("change", () => {
      if (toggle.checked === savedPrivate) {
        closePanel();            // flipped back before confirming: nothing to change
      } else {
        openPanel();
      }
    });

    cancelBtn.addEventListener("click", () => {
      const deleting = panel.dataset.mode === "delete";
      toggle.checked = savedPrivate;
      closePanel();
      (deleting ? item.querySelector(".dl-more-btn") : toggle).focus();
    });

    async function confirmDelete(password) {
      confirmBtn.disabled = true;
      try {
        await sendJSON("DELETE", `/documents/${id}`, { password });
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.hidden = false;
        pin.value = "";
        pin.focus();
        confirmBtn.disabled = false;
        return;
      }
      await removeRow(item);
    }

    async function confirmChange() {
      if (confirmBtn.disabled) return;     // Enter pressed again while the request is out
      errorBox.hidden = true;
      const password = pin.value.trim();
      if (!/^\d{4}$/.test(password)) {
        errorBox.textContent = "The document password must be exactly 4 digits.";
        errorBox.hidden = false;
        pin.focus();
        return;
      }
      if (panel.dataset.mode === "delete") {
        await confirmDelete(password);
        return;
      }
      const makingPrivate = toggle.checked;
      confirmBtn.disabled = true;
      try {
        await postJSON(`/documents/${id}/${makingPrivate ? "make-private" : "make-public"}`, { password });
        savedPrivate = makingPrivate;
        item.dataset.private = String(makingPrivate);
        if (makingPrivate) hasPassword = true;
        closePanel();
        toggle.focus();
        toast(makingPrivate ? `${nameOf(item)} is now Private.` : `${nameOf(item)} is now Public.`, "success");
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.hidden = false;
        pin.value = "";
        pin.focus();
      } finally {
        confirmBtn.disabled = false;
      }
    }

    confirmBtn.addEventListener("click", confirmChange);
    pin.addEventListener("keydown", (e) => {
      if (e.key === "Enter") confirmChange();
      if (e.key === "Escape") cancelBtn.click();
    });

    // Another panel (rename) is opening: drop a flip that was not confirmed.
    function dismiss() {
      toggle.checked = savedPrivate;
      closePanel();
    }

    return { openDeletePanel, dismiss };
  }

  /* -------------------------------------------------------------
     Rename (modules/rename.py): the new name replaces the old one in
     place. The file type stays the same; a Private document also needs
     its 4-digit document password, exactly like deleting it.
  --------------------------------------------------------------*/

  function splitName(name) {
    const dot = name.lastIndexOf(".");
    return dot > 0 ? [name.slice(0, dot), name.slice(dot)] : [name, ""];
  }

  function wireRename(item, privacy) {
    const panel = item.querySelector(".rename-panel");
    const hint = panel.querySelector(".rename-hint");
    const input = panel.querySelector(".rename-input");
    const pin = panel.querySelector(".rename-pin");
    const saveBtn = panel.querySelector(".rename-save-btn");
    const cancelBtn = panel.querySelector(".rename-cancel-btn");
    const errorBox = panel.querySelector(".rename-error");
    const menuButton = item.querySelector(".dl-more-btn");
    const isPrivate = () => item.dataset.private === "true";

    function fail(message, field) {
      errorBox.textContent = message;
      errorBox.hidden = false;
      field.focus();
    }

    function open() {
      closeMenu(menuButton);
      privacy.dismiss();
      const [stem, extension] = splitName(nameOf(item));
      hint.textContent = (extension ? `Enter the new name. The file type stays ${extension}.` : "Enter the new name.")
        + (isPrivate() ? " This document is Private, so enter your document password too." : "");
      input.value = stem;
      pin.value = "";
      pin.hidden = !isPrivate();
      errorBox.hidden = true;
      panel.hidden = false;
      input.focus();
      input.select();
    }

    function close(focusMenu = true) {
      if (panel.hidden) return;
      panel.hidden = true;
      errorBox.hidden = true;
      pin.value = "";
      if (focusMenu) menuButton.focus();
    }

    function showName(name) {
      item.querySelector(".dl-name").textContent = name;
      menuButton.setAttribute("aria-label", `More actions for ${name}`);
      input.setAttribute("aria-label", `New name for ${name}`);
    }

    async function save() {
      if (saveBtn.disabled) return;   // Enter pressed again while the request is out
      errorBox.hidden = true;
      const name = input.value.trim();
      if (!name) {
        fail("Enter a name for the document.", input);
        return;
      }
      const password = pin.value.trim();
      if (isPrivate() && !/^\d{4}$/.test(password)) {
        fail("Enter your 4-digit document password.", pin);
        return;
      }
      saveBtn.disabled = true;
      try {
        const data = await postJSON(`/documents/${item.dataset.id}/rename`, isPrivate() ? { name, password } : { name });
        showName(data.document.filename);
        close();
        render();   // the search box matches by name
        toast(`Renamed to “${data.document.filename}”.`, "success");
      } catch (err) {
        const aboutPassword = isPrivate() && /password|attempts/i.test(err.message);
        if (aboutPassword) pin.value = "";
        fail(err.message, aboutPassword ? pin : input);
      } finally {
        saveBtn.disabled = false;
      }
    }

    saveBtn.addEventListener("click", save);
    cancelBtn.addEventListener("click", () => close());
    [input, pin].forEach((field) => field.addEventListener("keydown", (e) => {
      if (e.key === "Enter") save();
      if (e.key === "Escape") close();
    }));
    pin.addEventListener("input", () => { pin.value = pin.value.replace(/\D/g, "").slice(0, 4); });

    return { open, close };
  }

  /* -------------------------------------------------------------
     Download original (modules/download.py): the file exactly as it
     was uploaded, under its current name. A Public document downloads
     at once; a locked (Private) one asks for its 4-digit document
     password first, in a panel under the row.
  --------------------------------------------------------------*/

  async function fetchOriginal(url, password) {
    let response;
    try {
      response = await fetch(url, password === undefined ? {} : {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
    } catch {
      throw new Error("Can't reach the server. Check your connection and try again.");
    }
    if (response.ok) return response.blob();
    const data = await response.json().catch(() => ({}));
    const error = new Error(data.error || "The download failed. Please try again.");
    error.locked = Boolean(data.locked);
    throw error;
  }

  function saveFile(blob, name) {
    const url = URL.createObjectURL(blob);
    const link = Object.assign(document.createElement("a"), { href: url, download: name });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  function wireDownload(item, closeOthers) {
    const panel = item.querySelector(".download-panel");
    const pin = panel.querySelector(".download-pin");
    const confirmBtn = panel.querySelector(".download-confirm-btn");
    const cancelBtn = panel.querySelector(".download-cancel-btn");
    const errorBox = panel.querySelector(".download-error");
    const menuButton = item.querySelector(".dl-more-btn");
    const url = `/documents/${item.dataset.id}/download`;

    function openPanel() {
      closeOthers();
      errorBox.hidden = true;
      pin.value = "";
      panel.hidden = false;
      pin.focus();
    }

    function close(focusMenu = true) {
      if (panel.hidden) return;
      panel.hidden = true;
      errorBox.hidden = true;
      pin.value = "";
      if (focusMenu) menuButton.focus();
    }

    function done() {
      toast(`Downloading ${nameOf(item)}.`, "success");
    }

    async function start() {
      closeMenu(menuButton);
      if (item.dataset.private === "true") {
        openPanel();
        return;
      }
      try {
        saveFile(await fetchOriginal(url), nameOf(item));
        done();
      } catch (err) {
        if (err.locked) openPanel();   // locked since the page was drawn
        else toast(err.message, "error");
      }
    }

    async function confirm() {
      if (confirmBtn.disabled) return;   // Enter pressed again while the request is out
      errorBox.hidden = true;
      const password = pin.value.trim();
      if (!/^\d{4}$/.test(password)) {
        errorBox.textContent = "Enter your 4-digit document password.";
        errorBox.hidden = false;
        pin.focus();
        return;
      }
      confirmBtn.disabled = true;
      try {
        saveFile(await fetchOriginal(url, password), nameOf(item));
        close();
        done();
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.hidden = false;
        pin.value = "";
        pin.focus();
      } finally {
        confirmBtn.disabled = false;
      }
    }

    confirmBtn.addEventListener("click", confirm);
    cancelBtn.addEventListener("click", () => close());
    pin.addEventListener("keydown", (e) => {
      if (e.key === "Enter") confirm();
      if (e.key === "Escape") close();
    });
    pin.addEventListener("input", () => { pin.value = pin.value.replace(/\D/g, "").slice(0, 4); });

    return { start, close };
  }

  /* -------------------------------------------------------------
     Add reminder (alerts/custom_reminders.py): the user's own alert on
     this document — what to remember and when. It joins the document's
     own dates in Alerts and the bell. A locked (Private) document asks for
     its 4-digit document password too.
  --------------------------------------------------------------*/

  function localToday() {
    const now = new Date();
    return new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
  }

  function wireReminder(item, closeOthers) {
    const panel = item.querySelector(".reminder-panel");
    const titleInput = panel.querySelector(".reminder-title");
    const dateInput = panel.querySelector(".reminder-date");
    const pin = panel.querySelector(".reminder-pin");
    const saveBtn = panel.querySelector(".reminder-save-btn");
    const cancelBtn = panel.querySelector(".reminder-cancel-btn");
    const errorBox = panel.querySelector(".reminder-error");
    const menuButton = item.querySelector(".dl-more-btn");
    const isPrivate = () => item.dataset.private === "true";

    function fail(message, field) {
      errorBox.textContent = message;
      errorBox.hidden = false;
      field.focus();
    }

    function open() {
      closeMenu(menuButton);
      closeOthers();
      errorBox.hidden = true;
      titleInput.value = "";
      dateInput.min = localToday();
      dateInput.value = "";
      pin.value = "";
      pin.hidden = !isPrivate();
      panel.hidden = false;
      titleInput.focus();
    }

    function close(focusMenu = true) {
      if (panel.hidden) return;
      panel.hidden = true;
      errorBox.hidden = true;
      pin.value = "";
      if (focusMenu) menuButton.focus();
    }

    async function save() {
      if (saveBtn.disabled) return;   // Enter pressed again while the request is out
      errorBox.hidden = true;
      const title = titleInput.value.trim();
      if (!title) {
        fail("Say what the reminder is for, e.g. “Renew passport”.", titleInput);
        return;
      }
      if (!dateInput.value) {
        fail("Choose the date for the reminder.", dateInput);
        return;
      }
      if (dateInput.value < localToday()) {
        fail("Choose today or a later date.", dateInput);
        return;
      }
      const password = pin.value.trim();
      if (!pin.hidden && !/^\d{4}$/.test(password)) {
        fail("Enter your 4-digit document password.", pin);
        return;
      }
      saveBtn.disabled = true;
      try {
        const payload = { document_id: item.dataset.id, title, date: dateInput.value };
        if (!pin.hidden) payload.password = password;
        const response = await fetch("/api/alerts/reminders", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }).catch(() => { throw new Error("Can't reach the server. Check your connection and try again."); });
        const data = await response.json().catch(() => ({}));
        if (data.locked) {               // locked since the page was drawn: ask for the PIN
          pin.hidden = false;
          fail(data.error, pin);
          return;
        }
        if (!response.ok || !data.success) throw new Error(data.error || "Something went wrong. Please try again.");
        close();
        toast(`${data.message} You'll see it in Alerts.`, "success");
      } catch (err) {
        if (!pin.hidden && /password|attempts/i.test(err.message)) {
          pin.value = "";
          fail(err.message, pin);
        } else {
          fail(err.message, titleInput);
        }
      } finally {
        saveBtn.disabled = false;
      }
    }

    saveBtn.addEventListener("click", save);
    cancelBtn.addEventListener("click", () => close());
    [titleInput, dateInput, pin].forEach((field) => field.addEventListener("keydown", (e) => {
      if (e.key === "Enter") save();
      if (e.key === "Escape") close();
    }));
    pin.addEventListener("input", () => { pin.value = pin.value.replace(/\D/g, "").slice(0, 4); });

    return { open, close };
  }

  list.querySelectorAll(".dl-item").forEach((item) => {
    const privacy = wirePrivacy(item);
    // The privacy, rename, download and reminder panels never show together.
    const panels = [];
    const closeAllBut = (keep) => {
      privacy.dismiss();
      panels.forEach((other) => { if (other !== keep) other.close(false); });
    };
    const renamer = wireRename(item, { dismiss: () => closeAllBut(renamer) });
    const downloader = wireDownload(item, () => closeAllBut(downloader));
    const reminder = wireReminder(item, () => closeAllBut(reminder));
    panels.push(renamer, downloader, reminder);
    const closeExtras = () => panels.forEach((other) => other.close(false));

    item.querySelector(".rename-btn").addEventListener("click", renamer.open);
    item.querySelector(".download-btn").addEventListener("click", downloader.start);
    item.querySelector(".reminder-btn").addEventListener("click", reminder.open);
    item.querySelector(".private-toggle").addEventListener("change", closeExtras);
    item.querySelector(".delete-btn").addEventListener("click", (e) => {
      closeExtras();
      deleteDocument(item, e.currentTarget, privacy.openDeletePanel);
    });

    const select = item.querySelector(".category-change");
    select.dataset.current = select.value;
    select.addEventListener("change", async () => {
      const target = select.value;
      select.disabled = true;
      try {
        await postJSON(`/documents/${item.dataset.id}/category`, { category: target });
        select.dataset.current = target;
        moveItem(item, target);
        toast(`Moved ${nameOf(item)} to ${target}.`, "success");
      } catch (err) {
        select.value = select.dataset.current;
        toast(err.message, "error");
      } finally {
        select.disabled = false;
      }
    });
  });

  render();
})();
