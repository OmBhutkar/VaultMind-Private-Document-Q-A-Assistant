/* window.UI — shared interface helpers, loaded (deferred) on every page:

     UI.toast(message, { type: "info" | "success" | "error", duration, title })
     UI.confirm({ title, message, confirmLabel, cancelLabel, danger })  -> Promise<boolean>

   plus the wiring for the app bar (theme toggle, mobile menu, active-link pill)
   and the page-enter animation. Every lookup tolerates a missing element, so it
   is safe on pages without a nav (login, register), and a second load returns
   before touching the page. Callers tolerate UI being absent:
       window.UI?.toast?.("Saved", { type: "success" });
       const ok = await (window.UI?.confirm?.({ title, message }) ?? Promise.resolve(window.confirm(message)));
*/
(() => {
  if (window.UI && window.UI.loaded) return;

  const doc = document;
  const root = doc.documentElement;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const EASE = "cubic-bezier(.2, .8, .2, 1)";

  function el(tag, className, text) {
    const node = doc.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  // Inner SVG of each icon; same stroke style as templates/_icons.html.
  const ICONS = {
    info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>',
    success: '<circle cx="12" cy="12" r="9"/><path d="m8.5 12.5 2.5 2.5 4.5-5"/>',
    error: '<circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/>',
    warning: '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><path d="M12 9v4M12 17h.01"/>',
    question: '<circle cx="12" cy="12" r="9"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 2.5-3 4.5M12 17.5h.01"/>',
    close: '<path d="M18 6 6 18M6 6l12 12"/>',
  };

  function icon(name) {
    const holder = el("span");
    holder.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name]}</svg>`;
    return holder.firstChild;
  }

  /* ---------------- Toasts ---------------- */

  const MAX_TOASTS = 4;
  const live = [];
  let stack = null;

  function toastStack() {
    if (stack && stack.isConnected) return stack;
    stack = el("div", "ui-toasts");
    stack.setAttribute("role", "status");
    stack.setAttribute("aria-live", "polite");
    stack.setAttribute("aria-atomic", "false");
    stack.setAttribute("aria-relevant", "additions text");
    doc.body.appendChild(stack);
    return stack;
  }

  // Runs a DOM change, then slides the toasts it pushed around into place.
  function glide(change) {
    if (!stack || reducedMotion.matches) {
      change();
      return;
    }
    const toasts = Array.from(stack.children);
    const before = toasts.map((t) => t.getBoundingClientRect().top);
    change();
    toasts.forEach((t, i) => {
      const dy = before[i] - t.getBoundingClientRect().top;
      if (t.isConnected && dy) {
        t.animate([{ transform: `translateY(${dy}px)` }, { transform: "none" }], { duration: 220, easing: EASE });
      }
    });
  }

  function toast(message, options) {
    const opts = options || {};
    const type = opts.type === "success" || opts.type === "error" ? opts.type : "info";
    const text = message == null ? "" : String(message);
    const title = opts.title ? String(opts.title) : "";
    const handle = { dismiss: () => {} };
    if ((!text && !title) || !doc.body) return handle;

    const duration = typeof opts.duration === "number" ? opts.duration : type === "error" ? 7000 : 4500;
    const timed = duration > 0 && Number.isFinite(duration);

    const node = el("div", `ui-toast ui-toast--${type}`);
    const chip = el("span", "ui-toast__icon");
    chip.appendChild(icon(type));
    const body = el("div", "ui-toast__body");
    if (title) body.appendChild(el("div", "ui-toast__title", title));
    if (text) body.appendChild(el("div", "ui-toast__text", text));
    const close = el("button", "ui-toast__close");
    close.type = "button";
    close.setAttribute("aria-label", "Dismiss notification");
    close.appendChild(icon("close"));
    node.append(chip, body, close);
    if (timed) {
      const bar = el("span", "ui-toast__bar");
      bar.style.animationDuration = `${duration}ms`;
      node.appendChild(bar);
    }

    let remaining = duration;
    let startedAt = 0;
    let timer = 0;
    let closed = false;
    let hovering = false;
    let focused = false;

    const dismiss = () => {
      if (closed) return;
      closed = true;
      clearTimeout(timer);
      live.splice(live.indexOf(handle), 1);
      const remove = () => {
        if (node.isConnected) glide(() => node.remove());
      };
      if (reducedMotion.matches) {
        remove();
        return;
      }
      node.classList.add("is-leaving");
      node.addEventListener("animationend", (e) => { if (e.target === node) remove(); });
      setTimeout(remove, 400);   // animationend never comes if the tab is in the background
    };

    const arm = () => {
      startedAt = Date.now();
      timer = setTimeout(dismiss, remaining);
    };

    // Hovering or focusing the toast stops its clock; leaving restarts it with what was left.
    const sync = () => {
      if (!timed || closed) return;
      const hold = hovering || focused;
      const paused = node.classList.contains("is-paused");
      if (hold && !paused) {
        clearTimeout(timer);
        remaining -= Date.now() - startedAt;
        node.classList.add("is-paused");
      } else if (!hold && paused) {
        node.classList.remove("is-paused");
        remaining = Math.max(remaining, 800);
        arm();
      }
    };

    node.addEventListener("pointerenter", () => { hovering = true; sync(); });
    node.addEventListener("pointerleave", () => { hovering = false; sync(); });
    node.addEventListener("focusin", () => { focused = true; sync(); });
    node.addEventListener("focusout", () => { focused = false; sync(); });
    close.addEventListener("click", dismiss);

    handle.dismiss = dismiss;
    live.push(handle);
    glide(() => toastStack().appendChild(node));
    if (live.length > MAX_TOASTS) live[0].dismiss();
    if (timed) arm();
    return handle;
  }

  /* ---------------- Confirm dialog ---------------- */

  let dialogCount = 0;
  let pending = Promise.resolve();

  // Keeps the page behind a modal from scrolling (without the page jumping
  // sideways when its scrollbar goes) or taking focus; returns the undo.
  function lockPage(modal) {
    const frozen = Array.from(doc.body.children).filter((node) => node !== modal && !node.inert);
    frozen.forEach((node) => { node.inert = true; });
    const hadScrollbar = window.innerWidth > root.clientWidth;
    const { overflow, scrollbarGutter } = root.style;
    root.style.overflow = "hidden";
    if (hadScrollbar) root.style.scrollbarGutter = "stable";
    return () => {
      frozen.forEach((node) => { node.inert = false; });
      root.style.overflow = overflow;
      root.style.scrollbarGutter = scrollbarGutter;
    };
  }

  function openConfirm(o) {
    return new Promise((resolve) => {
      const id = ++dialogCount;
      const opener = doc.activeElement;
      const danger = Boolean(o.danger);

      const backdrop = el("div", "ui-modal");
      const dialog = el("div", `ui-dialog${danger ? " ui-dialog--danger" : ""}`);
      dialog.setAttribute("role", "alertdialog");
      dialog.setAttribute("aria-modal", "true");
      dialog.setAttribute("aria-labelledby", `ui-dialog-title-${id}`);
      dialog.tabIndex = -1;

      const chip = el("span", "ui-dialog__icon");
      chip.appendChild(icon(danger ? "warning" : "question"));
      const title = el("h2", "ui-dialog__title", o.title || "Are you sure?");
      title.id = `ui-dialog-title-${id}`;
      dialog.append(chip, title);
      if (o.message) {
        const message = el("p", "ui-dialog__message", String(o.message));
        message.id = `ui-dialog-message-${id}`;
        dialog.setAttribute("aria-describedby", message.id);
        dialog.appendChild(message);
      }
      const cancelBtn = el("button", "btn", o.cancelLabel || "Cancel");
      const confirmBtn = el("button", `btn primary${danger ? " is-danger" : ""}`, o.confirmLabel || "Confirm");
      cancelBtn.type = "button";
      confirmBtn.type = "button";
      const actions = el("div", "ui-dialog__actions");
      actions.append(cancelBtn, confirmBtn);
      dialog.appendChild(actions);
      backdrop.appendChild(dialog);

      let closed = false;
      let unlock = () => {};

      function finish(value) {
        unlock();
        backdrop.remove();
        if (opener && opener.isConnected && typeof opener.focus === "function") {
          opener.focus({ preventScroll: true });
        }
        resolve(value);
      }

      function close(value) {
        if (closed) return;
        closed = true;
        doc.removeEventListener("keydown", onKey, true);
        backdrop.classList.remove("is-open");
        if (reducedMotion.matches) finish(value);
        else setTimeout(() => finish(value), 220);
      }

      // Escape cancels; Enter confirms unless focus is on a button (Cancel keeps
      // its own Enter). Tab cycles between the two buttons. Held-down Enter is
      // ignored so a key that opened the dialog cannot also answer it.
      function onKey(e) {
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          close(false);
        } else if (e.key === "Enter") {
          if (e.repeat) e.preventDefault();
          else if (!e.target.closest("button")) {
            e.preventDefault();
            close(true);
          }
        } else if (e.key === "Tab") {
          const active = doc.activeElement;
          if (!dialog.contains(active) || (e.shiftKey && (active === cancelBtn || active === dialog))) {
            e.preventDefault();
            confirmBtn.focus();
          } else if (!e.shiftKey && active === confirmBtn) {
            e.preventDefault();
            cancelBtn.focus();
          }
        }
      }

      // A click outside cancels, but not the end of a drag that began inside the dialog.
      let pressedOutside = false;
      backdrop.addEventListener("pointerdown", (e) => { pressedOutside = e.target === backdrop; });
      backdrop.addEventListener("click", (e) => { if (pressedOutside && e.target === backdrop) close(false); });
      cancelBtn.addEventListener("click", () => close(false));
      confirmBtn.addEventListener("click", () => close(true));

      doc.body.appendChild(backdrop);
      unlock = lockPage(backdrop);
      doc.addEventListener("keydown", onKey, true);
      void backdrop.offsetWidth;   // commit the closed state so the open transition runs
      backdrop.classList.add("is-open");
      confirmBtn.focus({ preventScroll: true });
    });
  }

  // One dialog at a time: a second call waits for the first to be answered.
  function confirmDialog(options) {
    const run = () => openConfirm(options || {});
    pending = pending.then(run, run);
    return pending;
  }

  /* ---------------- Theme toggle ---------------- */

  function initTheme() {
    const toggle = doc.getElementById("themeToggle");
    const theme = window.DocAITheme;
    if (!toggle || !theme) return;

    let settle = 0;
    const paint = () => {
      const dark = theme.current() === "dark";
      toggle.setAttribute("aria-pressed", String(dark));
      toggle.title = dark ? "Switch to light theme" : "Switch to dark theme";
    };

    toggle.addEventListener("click", () => {
      // ui.css cross-fades colours while this class is on.
      root.classList.add("theme-switching");
      clearTimeout(settle);
      settle = setTimeout(() => root.classList.remove("theme-switching"), 450);
      theme.choose(theme.current() === "dark" ? "light" : "dark");
    });
    doc.addEventListener("docai:theme", paint);
    paint();
  }

  /* ---------------- App bar: mobile menu and the active-link pill ---------------- */

  function initNav() {
    const bar = doc.getElementById("appnav");
    const menu = doc.getElementById("navMenu");
    if (!bar || !menu) return;
    const burger = doc.getElementById("navToggle");
    const pill = menu.querySelector(".nav-indicator");
    const active = menu.querySelector("a.active");
    // The burger only shows below the nav breakpoint in style.css, so asking it
    // whether it is displayed avoids repeating that number here.
    const compact = () => Boolean(burger) && getComputedStyle(burger).display !== "none";

    function setOpen(open) {
      if (!burger || bar.hasAttribute("data-open") === open) return;
      bar.toggleAttribute("data-open", open);
      burger.setAttribute("aria-expanded", String(open));
    }

    if (burger) {
      burger.addEventListener("click", () => setOpen(!bar.hasAttribute("data-open")));
      menu.addEventListener("click", (e) => { if (e.target.closest("a")) setOpen(false); });
      doc.addEventListener("pointerdown", (e) => { if (!bar.contains(e.target)) setOpen(false); });
      doc.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && bar.hasAttribute("data-open")) {
          setOpen(false);
          burger.focus();
        }
      });
      bar.addEventListener("focusout", (e) => {
        if (e.relatedTarget && !bar.contains(e.relatedTarget)) setOpen(false);
      });
    }

    if (!pill || !active) return;

    // The pill remembers where it was on the previous page, so moving between
    // pages reads as one pill sliding from link to link.
    const MEMORY = "docai-nav";
    const SIDES = ["x", "y", "w", "h"];
    let shown = null;

    const paint = (r) => {
      shown = r;
      pill.style.setProperty("--ind-x", `${r.x}px`);
      pill.style.setProperty("--ind-y", `${r.y}px`);
      pill.style.setProperty("--ind-w", `${r.w}px`);
      pill.style.setProperty("--ind-h", `${r.h}px`);
    };

    function place(entering) {
      if (compact()) {
        bar.classList.remove("has-indicator");
        return;
      }
      const to = { x: active.offsetLeft, y: active.offsetTop, w: active.offsetWidth, h: active.offsetHeight };
      // Already there: leave a slide that is still running alone.
      if (shown && bar.classList.contains("has-indicator") && SIDES.every((k) => shown[k] === to[k])) return;
      if (entering && !reducedMotion.matches) {
        let from = null;
        try { from = JSON.parse(sessionStorage.getItem(MEMORY)); } catch (e) { /* no memory: it fades in */ }
        pill.classList.remove("is-animating");
        paint(from && SIDES.every((k) => Number.isFinite(from[k])) ? from : to);
        void pill.offsetWidth;   // commit the start before the pill is allowed to move
        pill.classList.add("is-animating");
      } else {
        pill.classList.remove("is-animating");
      }
      paint(to);
      bar.classList.add("has-indicator");
      try { sessionStorage.setItem(MEMORY, JSON.stringify(to)); } catch (e) { /* the next page just fades it in */ }
    }

    place(true);
    if (window.ResizeObserver) {
      new ResizeObserver(() => {
        if (!compact()) setOpen(false);
        place(false);
      }).observe(bar);
    }
  }

  /* ---------------- Page-enter animation ---------------- */

  // ui.css does the animating (see "Entrance motion"); this numbers the blocks
  // marked data-reveal in document order and flips the classes it keys off.
  // 900ms covers the longest stagger (8 x 40ms) plus one 400ms rise.
  function enterPage() {
    doc.querySelectorAll("[data-reveal]").forEach((block, i) => {
      block.style.setProperty("--i", Math.min(i, 8));
    });
    doc.body.classList.add("ui-enter");
    setTimeout(() => doc.body.classList.add("ui-done"), 900);
  }

  window.UI = { toast, confirm: confirmDialog, loaded: true };

  function init() {
    enterPage();
    initTheme();
    initNav();
  }
  if (doc.readyState === "loading") doc.addEventListener("DOMContentLoaded", init, { once: true });
  else init();
})();
