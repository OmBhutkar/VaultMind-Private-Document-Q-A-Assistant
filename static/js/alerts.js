/* ---------------------------------------------------------------
   Alerts page (templates/alerts.html, _alerts_panel.html).

     Alerts | Completed events     two tabs over one server-rendered panel
     Mark as read                  an alert moves to Completed events
     Move back                     a completed event returns to the alerts
     Unlock (private documents)    the document's password is checked by the
                                   server, then its alerts appear in place

   Nothing here works out what the lists contain: every action is answered with
   the page body (and the bell) freshly rendered by the server, and that is
   swapped in. Unlocking deliberately does NOT reload the page — the server
   relocks every document when an ordinary page is opened (app.py), so the
   alerts are fetched from /api/alerts/panel instead.
----------------------------------------------------------------*/

(() => {
  const root = document.getElementById("alertsRoot");
  if (!root) return;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // window.UI is loaded deferred; it is only touched inside handlers.
  function toast(message, type) {
    if (window.UI?.toast) window.UI.toast(message, { type });
    else if (type === "error") window.alert(message);
  }

  async function request(method, url, payload) {
    let response;
    try {
      response = await fetch(url, {
        method,
        headers: payload === undefined ? undefined : { "Content-Type": "application/json" },
        body: payload === undefined ? undefined : JSON.stringify(payload),
      });
    } catch {
      throw new Error("Can't reach the server. Check your connection and try again.");
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data.success) {
      const error = new Error(data.error || "Something went wrong. Please try again.");
      error.status = response.status;
      throw error;
    }
    return data;
  }

  /* ---------------- Tabs ---------------- */

  // tab name -> its panel, and the address hash that opens it
  const PANELS = { open: "#alTabOpen", snoozed: "#alTabSnoozed", done: "#alTabDone" };
  const HASHES = { snoozed: "#snoozed", done: "#completed" };
  let tab = Object.keys(HASHES).find((name) => HASHES[name] === window.location.hash) ?? "open";

  function selectTab(name) {
    tab = name;
    root.querySelectorAll("[role=tab]").forEach((button) => {
      const on = button.dataset.tab === name;
      button.classList.toggle("is-active", on);
      button.setAttribute("aria-selected", String(on));
      button.tabIndex = on ? 0 : -1;
    });
    for (const [panelTab, selector] of Object.entries(PANELS)) {
      const panel = root.querySelector(selector);
      if (panel) panel.hidden = panelTab !== name;
    }
    try {
      window.history.replaceState(null, "", HASHES[name] ?? window.location.pathname + window.location.search);
    } catch { /* a hash is only a convenience */ }
  }

  root.addEventListener("click", (e) => {
    const button = e.target.closest("[role=tab]");
    if (button) selectTab(button.dataset.tab);
  });
  root.addEventListener("keydown", (e) => {
    const button = e.target.closest("[role=tab]");
    if (!button || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
    e.preventDefault();
    const tabs = Array.from(root.querySelectorAll("[role=tab]"));
    const next = tabs[(tabs.indexOf(button) + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
    selectTab(next.dataset.tab);
    next.focus();
  });

  /* ---------------- Swapping in the server's markup ---------------- */

  // The bell is updated in place rather than replaced, so a critical bell
  // does not ring again every time something is marked as read.
  function updateBell(html) {
    const bell = document.getElementById("navAlerts");
    if (!bell || !html) return;
    const holder = document.createElement("template");
    holder.innerHTML = html.trim();
    const fresh = holder.content.firstElementChild;
    if (!fresh) return;
    for (const name of ["data-severity", "aria-label", "title"]) bell.setAttribute(name, fresh.getAttribute(name) ?? "");
    bell.querySelector(".nav-bell-badge")?.remove();
    const badge = fresh.querySelector(".nav-bell-badge");
    if (badge) bell.appendChild(badge);
  }

  function swap(data) {
    root.innerHTML = data.panel;     // the server's own, escaped markup
    selectTab(tab);
    updateBell(data.bell);
  }

  async function refresh() {
    swap(await request("GET", "/api/alerts/panel"));
  }

  function collapse(item) {
    if (reducedMotion.matches || !item.animate) return Promise.resolve();
    const { height } = item.getBoundingClientRect();
    item.style.overflow = "hidden";
    return item.animate(
      [{ height: `${height}px`, opacity: 1 }, { height: "0px", opacity: 0 }],
      { duration: 220, easing: "cubic-bezier(.2, .8, .2, 1)", fill: "forwards" },
    ).finished.catch(() => {});
  }

  // After a row leaves, keyboard focus goes to the row that took its place.
  function focusRow(selector, index) {
    const buttons = root.querySelectorAll(selector);
    const target = buttons[Math.min(index, buttons.length - 1)] ?? root.querySelector(`[role=tab][data-tab=${tab}]`);
    target?.focus({ preventScroll: true });
  }

  /* ---------------- Snooze for N days ---------------- */

  // Snooze (alerts/snooze_store.py): for the number of days in the row's box (7 to
  // start with, 1 to 365) — hidden until then, never later than the alert's own date.
  function snoozeRow(button) {
    const box = button.closest(".al-snooze").querySelector(".al-snooze-days");
    const days = Number(box.value);
    if (!Number.isInteger(days) || days < 1 || days > 365) {
      toast("Enter a number of days from 1 to 365.", "error");
      box.focus();
      box.select();
      return;
    }
    moveRow(button, {
      url: `/api/alerts/${encodeURIComponent(button.dataset.id)}/snooze`,
      payload: { days },
      itemSelector: ".al-item", buttonSelector: ".al-done-btn",
      message: (data) => `Snoozed until ${data.snooze_until_display}. You'll find it under Snoozed.`,
    });
  }

  // Enter in the days box snoozes; only whole numbers can be typed.
  root.addEventListener("keydown", (e) => {
    const box = e.target.closest(".al-snooze-days");
    if (box && e.key === "Enter") {
      e.preventDefault();
      snoozeRow(box.closest(".al-snooze").querySelector(".al-snooze-btn"));
    }
  });
  root.addEventListener("input", (e) => {
    const box = e.target.closest(".al-snooze-days");
    if (box) box.value = box.value.replace(/\D/g, "").slice(0, 3);
  });

  /* ---------------- The user's own reminders ---------------- */

  // Delete a reminder the user set themselves (alerts/custom_reminders.py), after a
  // confirmation; a document's own alerts have no such button.
  async function deleteReminder(button) {
    const confirmed = await (window.UI?.confirm?.({
      title: "Delete this reminder?",
      message: `“${button.dataset.name}” will be removed. This cannot be undone.`,
      confirmLabel: "Delete",
      danger: true,
    }) ?? Promise.resolve(window.confirm(`Delete the reminder “${button.dataset.name}”?`)));
    if (!confirmed) return;
    const item = button.closest(".al-item, .al-snoozed-item, .al-done-item");
    item.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    try {
      const data = await request("DELETE", `/api/alerts/reminders/${encodeURIComponent(button.dataset.id)}`);
      await collapse(item);
      swap(data);
      toast("Reminder deleted.", "success");
    } catch (err) {
      toast(err.message, "error");
      if (err.status === 404) refresh().catch(() => {});
      else item.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    }
  }

  /* ---------------- Mark as read / move back ---------------- */

  async function moveRow(button, { url, itemSelector, buttonSelector, message, payload }) {
    const item = button.closest(itemSelector);
    const index = Array.from(root.querySelectorAll(itemSelector)).indexOf(item);
    item.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    try {
      const data = await request("POST", url, payload);
      await collapse(item);
      swap(data);
      focusRow(buttonSelector, index);
      toast(typeof message === "function" ? message(data) : message, "success");
    } catch (err) {
      toast(err.message, "error");
      if (err.status === 404) refresh().catch(() => {});    // the list was out of date
      else item.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    }
  }

  root.addEventListener("click", (e) => {
    const done = e.target.closest(".al-done-btn");
    if (done) {
      moveRow(done, {
        url: `/api/alerts/${encodeURIComponent(done.dataset.id)}/complete`,
        itemSelector: ".al-item", buttonSelector: ".al-done-btn",
        message: "Marked as read. You'll find it under Completed events.",
      });
      return;
    }
    const back = e.target.closest(".al-reopen-btn");
    if (back) {
      moveRow(back, {
        url: `/api/alerts/${encodeURIComponent(back.dataset.id)}/reopen`,
        itemSelector: ".al-done-item", buttonSelector: ".al-reopen-btn",
        message: "Moved back to your alerts.",
      });
      return;
    }
    const snooze = e.target.closest(".al-snooze-btn");
    if (snooze) {
      snoozeRow(snooze);
      return;
    }
    const remove = e.target.closest(".al-delete-reminder-btn");
    if (remove) {
      deleteReminder(remove);
      return;
    }
    const wake = e.target.closest(".al-unsnooze-btn");
    if (wake) {
      moveRow(wake, {
        url: `/api/alerts/${encodeURIComponent(wake.dataset.id)}/unsnooze`,
        itemSelector: ".al-snoozed-item", buttonSelector: ".al-unsnooze-btn",
        message: "Back in your alerts.",
      });
    }
  });

  /* ---------------- Private documents ---------------- */

  async function unlock(entry) {
    const pin = entry.querySelector(".al-pin");
    const button = entry.querySelector(".al-unlock-btn");
    const errorBox = entry.querySelector(".al-unlock-error");
    const row = entry.querySelector(".al-unlock");

    function fail(message, clear) {
      errorBox.textContent = message;
      errorBox.hidden = false;
      button.disabled = false;
      button.classList.remove("is-busy");
      if (clear) pin.value = "";
      pin.focus();
      // Restarting the shake needs a reflow between removing and re-adding the class.
      row.classList.remove("is-shake");
      void row.offsetWidth;
      row.classList.add("is-shake");
    }

    errorBox.hidden = true;
    const password = pin.value.trim();
    if (!/^\d{4}$/.test(password)) {
      fail("Enter the 4-digit document password.", false);
      return;
    }

    button.disabled = true;
    button.classList.add("is-busy");
    try {
      await request("POST", `/shared/${encodeURIComponent(entry.dataset.id)}/unlock`, { password });
    } catch (err) {
      fail(err.message, true);
      return;
    }

    try {
      // Show what turned up where it is: its alerts, or only completed events.
      if (tab === "open" && !Number(entry.dataset.open) && Number(entry.dataset.completed)) tab = "done";
      await refresh();
      toast(`Unlocked ${entry.dataset.name}.`, "success");
      root.querySelector(`[role=tab][data-tab=${tab}]`)?.focus({ preventScroll: true });
    } catch (err) {
      // The document is unlocked on the server; only the list failed to load.
      toast(err.message, "error");
      button.disabled = false;
      button.classList.remove("is-busy");
    }
  }

  root.addEventListener("click", (e) => {
    const button = e.target.closest(".al-unlock-btn");
    if (button) unlock(button.closest(".al-locked-item"));
  });
  root.addEventListener("keydown", (e) => {
    const pin = e.target.closest(".al-pin");
    if (!pin) return;
    if (e.key === "Enter") {
      e.preventDefault();
      unlock(pin.closest(".al-locked-item"));
    } else if (e.key === "Escape") {
      pin.value = "";
      pin.closest(".al-locked-item").querySelector(".al-unlock-error").hidden = true;
    }
  });
  // Digits only, so a stray letter never reaches the check.
  root.addEventListener("input", (e) => {
    if (e.target.matches(".al-pin")) e.target.value = e.target.value.replace(/\D/g, "").slice(0, 4);
  });

  selectTab(tab);
})();
