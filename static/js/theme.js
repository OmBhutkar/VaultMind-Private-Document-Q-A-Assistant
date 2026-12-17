/* Theme bootstrap, loaded blocking in <head> (templates/_head.html) so the
   saved light/dark choice is on <html> before first paint and a dark-mode user
   never sees a white flash. The choice lives in localStorage "docai-theme"; no
   saved choice means follow the OS. ui.js drives the toggle button through
   window.DocAITheme. Also flags that JavaScript is running (html.js), which the
   entrance animation in ui.css needs before the body is parsed. */
(function () {
  var KEY = "docai-theme";
  // The page background of each theme (--bg in style.css), for the browser chrome.
  var CHROME = { light: "#f4f5fb", dark: "#0b0d16" };
  var root = document.documentElement;
  var os = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  root.classList.add("js");

  function saved() {
    try {
      var value = localStorage.getItem(KEY);
      return value === "light" || value === "dark" ? value : null;
    } catch (e) {
      return null;
    }
  }

  function current() {
    return root.getAttribute("data-theme") || (os && os.matches ? "dark" : "light");
  }

  // The metas follow the OS through their media attribute; an explicit choice
  // that disagrees with the OS has to override them.
  function paintChrome() {
    var choice = root.getAttribute("data-theme");
    var scheme = document.querySelector('meta[name="color-scheme"]');
    if (scheme) scheme.content = choice || "light dark";
    var bars = document.querySelectorAll('meta[name="theme-color"]');
    for (var i = 0; i < bars.length; i++) {
      bars[i].content = CHROME[choice || bars[i].getAttribute("data-scheme")];
    }
  }

  function apply(mode) {
    if (mode) root.setAttribute("data-theme", mode);
    else root.removeAttribute("data-theme");
    paintChrome();
  }

  function notify() {
    document.dispatchEvent(new CustomEvent("docai:theme", { detail: { theme: current() } }));
  }

  apply(saved());

  window.DocAITheme = {
    current: current,
    choose: function (mode) {
      apply(mode);
      try {
        localStorage.setItem(KEY, mode);
      } catch (e) { /* storage blocked: the choice lasts for this page only */ }
      notify();
    },
  };

  if (os && os.addEventListener) os.addEventListener("change", notify);
})();
