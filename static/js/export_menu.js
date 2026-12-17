/* The "Export text" menu on a document page (templates/_export_text_menu.html).
   Opens and closes the little list of formats; the links themselves download. */
(() => {
  "use strict";

  const button = document.getElementById("exportTextBtn");
  const menu = document.getElementById("exportTextMenu");
  if (!button || !menu) return;
  const box = button.parentElement;

  function setOpen(open) {
    button.setAttribute("aria-expanded", String(open));
    menu.hidden = !open;
  }

  button.addEventListener("click", () => {
    const opening = menu.hidden;
    setOpen(opening);
    if (opening) menu.querySelector("a").focus();
  });
  // Choosing a format starts the download and closes the menu.
  menu.addEventListener("click", (e) => { if (e.target.closest("a")) setOpen(false); });
  document.addEventListener("pointerdown", (e) => { if (!box.contains(e.target)) setOpen(false); });
  box.addEventListener("focusout", (e) => {
    if (e.relatedTarget && !box.contains(e.relatedTarget)) setOpen(false);
  });
  box.addEventListener("keydown", (e) => {
    if (menu.hidden) return;
    const items = [...menu.querySelectorAll("a")];
    const at = items.indexOf(document.activeElement);
    if (e.key === "Escape") {
      setOpen(false);
      button.focus();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const step = e.key === "ArrowDown" ? 1 : -1;
      items[(at + step + items.length) % items.length].focus();
    }
  });
})();
