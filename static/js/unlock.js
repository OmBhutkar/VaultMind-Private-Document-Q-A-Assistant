/* ---------------------------------------------------------------
   Unlock a password-protected document (templates/_lock_form.html).
   Used by the document view, shared view and document chat pages. The
   unlock only lasts while you stay on this document's own pages — the
   server relocks it as soon as you open any other page (see app.py).
----------------------------------------------------------------*/

(() => {
  const unlockBtn = document.getElementById("unlockBtn");
  const unlockInput = document.getElementById("unlockInput");
  const unlockError = document.getElementById("unlockError");
  if (!unlockBtn) return;

  const card = unlockBtn.closest(".lock-card");
  const idleLabel = unlockBtn.innerHTML;

  function fail(message, { clear }) {
    unlockError.textContent = message;
    unlockError.hidden = false;
    unlockBtn.disabled = false;
    unlockBtn.classList.remove("is-busy");
    unlockBtn.innerHTML = idleLabel;
    if (clear) unlockInput.value = "";
    unlockInput.focus();
    // Restarting the shake needs a reflow between removing and re-adding the class.
    card.classList.remove("is-shake");
    void card.offsetWidth;
    card.classList.add("is-shake");
  }

  async function unlock() {
    const password = unlockInput.value.trim();
    unlockError.hidden = true;
    if (!/^\d{4}$/.test(password)) {
      fail("Enter the 4-digit document password.", { clear: false });
      return;
    }

    unlockBtn.disabled = true;
    unlockBtn.classList.add("is-busy");
    unlockBtn.textContent = "Unlocking…";
    try {
      const response = await fetch(`/shared/${unlockBtn.dataset.id}/unlock`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok || !data.success) throw new Error(data.error || "Incorrect password");
      window.location.reload();
    } catch (err) {
      fail(err instanceof TypeError ? "Can't reach the server. Try again." : err.message, { clear: true });
    }
  }

  unlockBtn.addEventListener("click", unlock);
  unlockInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") unlock();
  });
})();
