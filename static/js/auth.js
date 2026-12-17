/* ---------------------------------------------------------------
   Login / register forms -> POST JSON -> redirect to /dashboard
----------------------------------------------------------------*/

(() => {
  const $ = (id) => document.getElementById(id);
  const errorBox = $("errorBox");
  const errorText = $("errorText");
  const card = document.querySelector(".au-card");

  function showError(message) {
    errorText.textContent = message;
    errorBox.hidden = false;
    // Restarting the shake needs a reflow between removing and re-adding the class.
    card.classList.remove("is-shake");
    void card.offsetWidth;
    card.classList.add("is-shake");
  }

  async function submitJSON(url, payload) {
    let response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch {
      throw new Error("Can't reach the server. Check your connection and try again.");
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !data.success) {
      throw new Error(data.error || "Something went wrong. Please try again.");
    }
    return data;
  }

  /* Show / hide password: each eye button flips its own field. */
  document.querySelectorAll("[data-peek]").forEach((button) => {
    const field = $(button.dataset.peek);
    button.addEventListener("click", () => {
      const reveal = field.type === "password";
      field.type = reveal ? "text" : "password";
      button.setAttribute("aria-pressed", String(reveal));
      button.setAttribute("aria-label", reveal ? "Hide password" : "Show password");
      field.focus();
    });
  });

  function handleForm(form, url, busyLabel, payload) {
    if (!form) return;
    const button = form.querySelector(".au-submit");
    const label = button.querySelector(".au-submit-label");
    const idleLabel = label.textContent;
    let busy = false;

    function setBusy(value) {
      busy = value;
      label.textContent = value ? busyLabel : idleLabel;
      button.disabled = value;
      button.classList.toggle("is-busy", value);
      if (value) form.setAttribute("aria-busy", "true");
      else form.removeAttribute("aria-busy");
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (busy) return;
      errorBox.hidden = true;
      setBusy(true);
      try {
        await submitJSON(url, payload());
        window.location.href = "/dashboard";
      } catch (err) {
        setBusy(false);
        showError(err.message);
      }
    });
  }

  handleForm($("loginForm"), "/login", "Signing in…", () => ({
    username: $("username").value,
    password: $("password").value,
  }));

  handleForm($("registerForm"), "/register", "Creating your account…", () => ({
    username: $("username").value,
    password: $("password").value,
    confirm_password: $("confirmPassword").value,
  }));
})();
