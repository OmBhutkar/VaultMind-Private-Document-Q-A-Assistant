/* The username in the app bar opens a small menu (templates/_nav.html): the
   Recycle bin, and "Delete all chats" (asks for the login password first). Other
   pages update the bin's count with
       window.UserMenu.setRecycleCount(n)
   and a chat page hears "chats:deleted" on document when the chats are gone.  */
(() => {
  const button = document.getElementById("userMenuBtn");
  const menu = document.getElementById("userMenu");
  if (!button || !menu) return;
  const box = button.parentElement;

  function setOpen(open) {
    button.setAttribute("aria-expanded", String(open));
    menu.hidden = !open;
  }

  button.addEventListener("click", (e) => {
    e.stopPropagation();
    setOpen(menu.hidden);
  });
  document.addEventListener("pointerdown", (e) => { if (!box.contains(e.target)) setOpen(false); });
  box.addEventListener("focusout", (e) => {
    if (e.relatedTarget && !box.contains(e.relatedTarget)) setOpen(false);
  });
  box.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !menu.hidden) {
      e.stopPropagation();
      setOpen(false);
      button.focus();
    } else if (e.key === "ArrowDown" && !menu.hidden) {
      e.preventDefault();
      const items = [...menu.querySelectorAll(".user-menu-item")];
      items[(items.indexOf(document.activeElement) + 1) % items.length]?.focus();
    } else if (e.key === "ArrowUp" && !menu.hidden) {
      e.preventDefault();
      const items = [...menu.querySelectorAll(".user-menu-item")];
      items[(items.indexOf(document.activeElement) - 1 + items.length) % items.length]?.focus();
    }
  });

  // -- "Delete all chats": every chat at once, after the login password ------------
  // (chat_history/routes.py). The chats of password-protected documents are kept.
  const deleteBtn = document.getElementById("deleteAllChatsBtn");
  if (deleteBtn) deleteBtn.addEventListener("click", () => {
    setOpen(false);
    askPassword();
  });

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function askPassword() {
    const opener = button;
    const backdrop = el("div", "ui-modal");
    const dialog = el("div", "ui-dialog ui-dialog--danger delete-chats-dialog");
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-labelledby", "deleteChatsTitle");
    dialog.setAttribute("aria-describedby", "deleteChatsText");
    const chip = el("span", "ui-dialog__icon");
    chip.innerHTML = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.4A8 8 0 1 1 21 12z"/><path d="m10 10 4 4M14 10l-4 4"/></svg>';
    const title = el("h2", "ui-dialog__title", "Delete all chats?");
    title.id = "deleteChatsTitle";
    const text = el("p", "ui-dialog__message",
      "This deletes the main chat and every document's chat, and can't be undone. Chats of password-protected "
      + "documents are kept — open the document to delete its chat.");
    text.id = "deleteChatsText";
    const label = el("label", "ui-dialog__label", "Your login password");
    const input = el("input", "ui-dialog__input");
    input.type = "password";
    input.id = "deleteChatsPassword";
    input.autocomplete = "current-password";
    input.required = true;
    label.htmlFor = input.id;
    const error = el("p", "ui-dialog__error");
    error.setAttribute("role", "alert");
    const field = el("div", "ui-dialog__field");
    field.append(label, input, error);
    const cancel = el("button", "btn", "Cancel");
    const confirm = el("button", "btn primary is-danger", "Delete all chats");
    cancel.type = confirm.type = "button";
    const actions = el("div", "ui-dialog__actions");
    actions.append(cancel, confirm);
    dialog.append(chip, title, text, field, actions);
    backdrop.append(dialog);

    const frozen = [...document.body.children].filter((node) => !node.inert);
    frozen.forEach((node) => { node.inert = true; });
    document.body.append(backdrop);
    void backdrop.offsetWidth;            // let the opening transition run
    backdrop.classList.add("is-open");
    input.focus();

    let busy = false;
    function close() {
      document.removeEventListener("keydown", onKey, true);
      frozen.forEach((node) => { node.inert = false; });
      backdrop.remove();
      opener.focus({ preventScroll: true });
    }
    function onKey(e) {
      if (e.key === "Escape" && !busy) {
        e.preventDefault();
        e.stopPropagation();
        close();
      } else if (e.key === "Enter" && e.target === input) {
        e.preventDefault();
        submit();
      } else if (e.key === "Tab") {             // stay inside the dialog
        const stops = [input, cancel, confirm];
        const at = stops.indexOf(document.activeElement);
        e.preventDefault();
        stops[(at + (e.shiftKey ? stops.length - 1 : 1)) % stops.length].focus();
      }
    }
    document.addEventListener("keydown", onKey, true);
    cancel.addEventListener("click", () => { if (!busy) close(); });
    backdrop.addEventListener("click", (e) => { if (e.target === backdrop && !busy) close(); });
    confirm.addEventListener("click", submit);

    async function submit() {
      if (busy) return;
      if (!input.value) {
        error.textContent = "Enter your login password.";
        input.focus();
        return;
      }
      busy = true;
      confirm.disabled = cancel.disabled = true;
      confirm.textContent = "Deleting…";
      error.textContent = "";
      let data = {};
      let ok = false;
      try {
        const response = await fetch(deleteBtn.dataset.url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json" },
          body: JSON.stringify({ password: input.value }),
        });
        try { data = await response.json(); } catch { /* an HTML error page */ }
        ok = response.ok && data.success;
        if (!ok) error.textContent = data.error || (response.status === 401
          ? "Your session has ended. Sign in again." : "That didn't work. Please try again.");
      } catch {
        error.textContent = "Can't reach the server. Check your connection and try again.";
      }
      busy = false;
      confirm.disabled = cancel.disabled = false;
      confirm.textContent = "Delete all chats";
      if (!ok) {
        input.value = "";
        input.focus();
        return;
      }
      close();
      window.UI?.toast?.(data.message, { type: "success", duration: data.kept?.length ? 9000 : 4500 });
      // an open chat shows what is left of it (chat.js)
      document.dispatchEvent(new CustomEvent("chats:deleted", { detail: data }));
    }
  }

  window.UserMenu = {
    setRecycleCount(n) {
      const badge = document.getElementById("recycleBinCount");
      if (badge) {
        badge.textContent = String(n);
        badge.hidden = !n;
      }
      const dot = button.querySelector(".navuser-dot");
      if (!n) dot?.remove();
      else if (!dot) {
        const span = document.createElement("span");
        span.className = "navuser-dot";
        span.setAttribute("aria-hidden", "true");
        button.querySelector(".navuser-caret").before(span);
      }
    },
  };
})();
