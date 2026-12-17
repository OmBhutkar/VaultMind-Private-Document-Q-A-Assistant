/* ---------------------------------------------------------------
   The chat's mic button (templates/chat.html, shared_chat.html).

   Click the mic and speak. Recording stops by itself once you have been quiet
   for a moment (or on a second click, or after VOICE_MAX_SECONDS); Esc cancels.
   The recording goes to POST /api/voice/transcribe, is turned into text on this
   computer (voice/transcriber.py) and the text is sent to the chat like a typed
   question (window.ChatComposer from chat.js). Nothing is kept: the server drops
   the audio once it has the text, and so does this page.

   Opened at http://<this PC's IP>:5000, the browser has no microphone to give
   (browsers allow one only on localhost or https) — so when the page is on the
   same computer as the app (data-local="1"), the app records from this
   computer's own microphone instead (/api/voice/local/*, voice/local_mic.py).
   Same button, same behaviour, no prompt.

   A click always does something. When neither can listen — another device on
   plain http, access blocked, no microphone, or one busy in another app — a
   panel above the message box says so and how to fix it.
----------------------------------------------------------------*/

(() => {
  // One mic button: `options.container` holds the help panel, `options.hint` (optional)
  // shows what it is doing, `options.onText(text)` receives the words, `options.what`
  // says what to speak ("your question").
  function setupMic(mic, options = {}) {
    const hint = options.hint || null;
    const composer = options.container;
    const onText = options.onText;
    const WHAT = options.what || "your question";
    if (!mic || !composer || !onText) return null;

    const TYPES = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/mp4"];
    const MAX_MS = (Number(mic.dataset.maxSeconds) || 60) * 1000;
    const QUIET_MS = 1600;       // this long without speech, after speaking: done
    const NO_SPEECH_MS = 9000;   // nothing said at all: give up
    const OFFLINE = "Can't reach the server. Check your connection and try again.";
    const LISTENING = `Listening… speak ${WHAT}, then pause · click the mic to finish · Esc cancels`;
    const LOCAL = mic.dataset.local === "1";   // this page may use this computer's own microphone
    const hintText = hint?.textContent || "";

    let state = "idle";          // idle | starting | recording | working
    let stream = null;
    let recorder = null;
    let chunks = [];
    let cancelled = false;
    let audioCtx = null;
    let meter = null;            // setInterval: level, silence and time limit (keeps running in a background tab)
    let startedAt = 0;
    let hintTimer = null;
    let mode = "browser";        // browser: MediaRecorder | local: this computer's microphone, via the server
    let poll = null;             // local mode: asks the server how the recording is going
    let polling = false;

    // -------------------------------------------------------------------
    // Messages: the hint line under the box, and a help panel above it
    // -------------------------------------------------------------------

    function setHint(text, kind) {
      clearTimeout(hintTimer);
      if (!hint) return;
      hint.textContent = text || hintText;
      hint.dataset.voice = kind || state;
    }

    function flashError(text) {
      setHint(text, "error");
      hintTimer = setTimeout(() => setHint(), 7000);
      window.UI?.toast?.(text, { type: "error" });
    }

    const help = document.createElement("div");
    help.className = "voice-help";
    help.hidden = true;
    help.setAttribute("role", "alert");
    composer.insertBefore(help, composer.firstChild);

    function el(tag, cls, text) {
      const node = document.createElement(tag);
      if (cls) node.className = cls;
      if (text) node.textContent = text;
      return node;
    }

    function closeHelp() {
      help.hidden = true;
      help.replaceChildren();
      if (state === "idle") setHint();
    }

    // actions: [{label, href} | {label, run, primary}]
    function showHelp(title, lines, actions = []) {
      help.replaceChildren();
      const body = el("div", "voice-help-body");
      body.append(el("p", "voice-help-title", title));
      for (const line of lines) body.append(el("p", "voice-help-text", line));
      const row = el("div", "voice-help-actions");
      for (const action of actions) {
        const node = action.href ? el("a", `btn sm${action.primary ? " primary" : ""}`, action.label)
          : el("button", `btn sm${action.primary ? " primary" : ""}`, action.label);
        if (action.href) node.href = action.href;
        else {
          node.type = "button";
          node.addEventListener("click", () => { closeHelp(); action.run(); });
        }
        row.append(node);
      }
      const close = el("button", "btn sm ghost", "Close");
      close.type = "button";
      close.addEventListener("click", () => { closeHelp(); mic.focus(); });
      row.append(close);
      body.append(row);
      help.append(body);
      help.hidden = false;
      (row.querySelector(".primary") || close).focus();
    }

    function localhostUrl() {
      const port = location.port ? `:${location.port}` : "";
      return `${location.protocol}//localhost${port}${location.pathname}${location.search}`;
    }

    function explainInsecure() {
      showHelp("The mic can't be used at this address", [
        `Browsers allow the microphone only on http://localhost or on https:// addresses. This page is open at ${location.origin}.`,
        "On the computer that runs the app, open it at localhost (you'll sign in once more there). From a phone or another computer, start the app with APP_HTTPS=1 in .env and open its https:// address.",
      ], [{ label: "Open this chat on localhost", href: localhostUrl(), primary: true }]);
      setHint("The mic needs http://localhost or https:// — see the note above the message box.", "error");
    }

    function explainBlocked() {
      showHelp("Microphone access is blocked for this site", [
        "Click the icon at the left end of the address bar (🔒 or ⓘ) → Site settings → Microphone → Allow, then click the mic again.",
        "Still blocked? In Windows: Settings → Privacy & security → Microphone → turn on access for desktop apps (your browser).",
      ], [{ label: "Try again", run: start, primary: true }]);
      setHint("Microphone access is blocked — see the note above the message box.", "error");
    }

    // -------------------------------------------------------------------
    // Recording
    // -------------------------------------------------------------------

    function setState(next, message) {
      state = next;
      mic.dataset.state = next;
      mic.setAttribute("aria-pressed", String(next === "recording"));
      mic.setAttribute("aria-label", {
        recording: "Stop and send your question",
        working: "Turning your speech into text",
        starting: "Opening the microphone",
      }[next] || "Speak your question");
      mic.disabled = next === "starting" || next === "working";
      setHint(message, next);
    }

    const clock = (ms) => {
      const s = Math.floor(ms / 1000);
      return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    };

    function release() {
      clearInterval(meter);
      meter = null;
      stream?.getTracks().forEach((track) => track.stop());   // the browser's mic light goes off
      stream = null;
      audioCtx?.close().catch(() => {});
      audioCtx = null;
      mic.style.setProperty("--level", "0");
    }

    // Watches the input level: shows it on the button, ends the recording after a
    // pause, and enforces the time limit. If the browser keeps the audio graph
    // suspended, only the pause detection is skipped — a click still finishes.
    function watch() {
      let analyser = null;
      let samples = null;
      try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        audioCtx.resume?.().catch(() => {});
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 1024;
        audioCtx.createMediaStreamSource(stream).connect(analyser);
        samples = new Float32Array(analyser.fftSize);
      } catch {
        analyser = null;
      }
      let floor = Infinity;
      let heardAt = 0;
      let lastLoud = startedAt;
      meter = setInterval(() => {
        const now = performance.now();
        const elapsed = now - startedAt;
        setHint(`Listening… ${clock(elapsed)} · speak ${WHAT}, then pause · click the mic to finish · Esc cancels`, "recording");
        if (elapsed > MAX_MS) return stop();
        if (!analyser || audioCtx?.state !== "running") return;
        analyser.getFloatTimeDomainData(samples);
        let sum = 0;
        for (const v of samples) sum += v * v;
        const rms = Math.sqrt(sum / samples.length);
        if (elapsed < 400) floor = Math.min(floor, rms);           // the room's own noise
        const loud = rms > Math.max(0.012, (Number.isFinite(floor) ? floor : 0) * 3);
        mic.style.setProperty("--level", Math.min(1, rms * 10).toFixed(3));
        if (loud) {
          lastLoud = now;
          heardAt = heardAt || now;
        }
        if (heardAt && now - lastLoud > QUIET_MS) return stop();
        if (!heardAt && elapsed > NO_SPEECH_MS) {
          return cancel("I didn't hear anything. Check that the right microphone is on, then click the mic and speak.");
        }
      }, 100);
    }

    async function permissionState() {
      try {
        return (await navigator.permissions?.query({ name: "microphone" }))?.state;
      } catch {
        return undefined;   // Firefox/Safari may not answer: just ask for the mic
      }
    }

    async function callApi(url, method = "POST") {
      let response;
      try {
        response = await fetch(url, { method, headers: { Accept: "application/json" } });
      } catch {
        throw new Error(OFFLINE);
      }
      let data = {};
      try { data = await response.json(); } catch { /* an HTML error page */ }
      if (!response.ok || !data.success) {
        throw new Error(data.error || (response.status === 401
          ? "Your session has ended. Sign in again." : "That didn't work. Please try again."));
      }
      return data;
    }

    // -- this computer's own microphone (the page is at http://<this PC's IP>) --

    async function startLocal() {
      mode = "local";
      setState("starting", "Opening the microphone…");
      try {
        await callApi("/api/voice/local/start");
      } catch (err) {
        setState("idle");
        flashError(err.message);
        return;
      }
      startedAt = performance.now();
      setState("recording", LISTENING);
      poll = setInterval(async () => {
        if (polling || state !== "recording") return;
        polling = true;
        try {
          const now = await callApi("/api/voice/local/status", "GET");
          if (state !== "recording") return;
          setHint(`Listening… ${clock(now.seconds * 1000)} · speak ${WHAT}, then pause · click the mic to finish · Esc cancels`, "recording");
          mic.style.setProperty("--level", String(now.level || 0));
          if (now.state !== "recording") stop();   // it ended by itself: a pause, the time limit, or silence
        } catch {
          // one missed update doesn't matter; the next one comes in 200 ms
        } finally {
          polling = false;
        }
      }, 200);
    }

    async function finishLocal() {
      clearInterval(poll);
      poll = null;
      mic.style.setProperty("--level", "0");
      try {
        deliver((await callApi("/api/voice/local/stop")).text);
      } catch (err) {
        setState("idle");
        flashError(err.message);
      }
    }

    // -- the browser's microphone ------------------------------------------------

    async function start() {
      closeHelp();
      const browserCan = window.isSecureContext && navigator.mediaDevices?.getUserMedia && window.MediaRecorder;
      if (!browserCan) {
        if (LOCAL) return startLocal();
        if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) return explainInsecure();
        flashError("This browser can't record audio. Use a recent Chrome, Edge or Firefox.");
        return;
      }
      mode = "browser";
      if (await permissionState() === "denied") return explainBlocked();

      setState("starting", "Opening the microphone… if the browser asks, choose Allow.");
      fetch("/api/voice/warmup", { method: "POST" }).catch(() => {});   // the model loads while you speak
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
      } catch (err) {
        setState("idle");
        if (err.name === "NotAllowedError" || err.name === "SecurityError") return explainBlocked();
        if (err.name === "NotFoundError" || err.name === "OverconstrainedError") {
          return showHelp("No microphone found", ["Connect a microphone or headset (or switch it on), then try again."],
            [{ label: "Try again", run: start, primary: true }]);
        }
        if (err.name === "NotReadableError" || err.name === "AbortError") {
          return showHelp("The microphone is busy", ["Another app is using it (a call or a recorder). Close that app, then try again."],
            [{ label: "Try again", run: start, primary: true }]);
        }
        flashError(`The microphone couldn't be opened (${err.name || "error"}).`);
        return;
      }
      const type = TYPES.find((t) => MediaRecorder.isTypeSupported(t));
      try {
        recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
      } catch {
        release();
        setState("idle");
        flashError("This browser can't record from the microphone.");
        return;
      }
      chunks = [];
      cancelled = false;
      recorder.addEventListener("dataavailable", (e) => { if (e.data.size) chunks.push(e.data); });
      recorder.addEventListener("stop", finish);
      recorder.start(250);
      startedAt = performance.now();
      setState("recording", LISTENING);
      watch();
    }

    function stop() {
      if (state !== "recording") return;
      clearInterval(meter);
      meter = null;
      setState("working", "Turning your speech into text on this computer…");
      if (mode === "local") {
        finishLocal();
        return;
      }
      if (recorder.state !== "inactive") recorder.stop();   // -> finish()
    }

    function cancel(message) {
      if (state !== "recording") return;
      if (mode === "local") {
        clearInterval(poll);
        poll = null;
        mic.style.setProperty("--level", "0");
        fetch("/api/voice/local/cancel", { method: "POST" }).catch(() => {});
      } else {
        cancelled = true;
        if (recorder.state !== "inactive") recorder.stop();
        release();
      }
      setState("idle");
      if (message) flashError(message);
    }

    function deliver(text) {
      setState("idle");
      onText(text);
    }

    async function finish() {
      const type = recorder?.mimeType || "audio/webm";
      release();
      if (cancelled) return;
      const blob = new Blob(chunks, { type });
      chunks = [];
      try {
        let response;
        try {
          response = await fetch("/api/voice/transcribe", {
            method: "POST",
            headers: { "Content-Type": type.split(";")[0] || "application/octet-stream" },
            body: blob,
          });
        } catch {
          throw new Error(OFFLINE);
        }
        let data = {};
        try { data = await response.json(); } catch { /* an HTML error page */ }
        if (!response.ok || !data.success) {
          throw new Error(data.error || (response.status === 401
            ? "Your session has ended. Sign in again." : "That didn't work. Please try again."));
        }
        deliver(data.text);
      } catch (err) {
        setState("idle");
        flashError(err.message);
      }
    }

    mic.addEventListener("click", () => {
      if (state === "idle") start();
      else if (state === "recording") stop();
    });
    // Esc cancels a recording (or closes the help panel) — and only that: it must
    // not also stop an answer that is being written.
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      if (state === "recording") {
        e.stopImmediatePropagation();
        cancel();
        mic.focus();
      } else if (!help.hidden) {
        e.stopImmediatePropagation();
        closeHelp();
        mic.focus();
      }
    }, true);
    window.addEventListener("pagehide", () => {
      if (mode === "local" && state === "recording") {
        navigator.sendBeacon?.("/api/voice/local/cancel");   // leaving the page frees the microphone
      }
      cancelled = true;
      if (recorder?.state === "recording") recorder.stop();
      release();
    });

    if (!window.isSecureContext && !LOCAL) {
      mic.title = "The mic needs the app opened at http://localhost or over https — click for help";
    }
    setState("idle");
    return { start, stop, cancel };
  }

  window.VoiceInput = { setup: setupMic };

  // The chat's own mic: the words are asked like a typed question (or wait in the box
  // while an answer is still being written).
  const chatMic = document.getElementById("micBtn");
  const chatInput = document.getElementById("questionInput");
  if (chatMic && chatInput) {
    setupMic(chatMic, {
      hint: document.getElementById("composerHint"),
      container: chatMic.closest(".composer"),
      onText(text) {
        const sent = window.ChatComposer?.ask(text);
        if (sent === false) {
          window.UI?.toast?.("Your question is in the box — send it once the current answer is done.", { type: "info" });
        } else if (sent === undefined) {
          chatInput.value = text;
          chatInput.dispatchEvent(new Event("input"));
          chatInput.focus();
        }
      },
    });
  }
})();
