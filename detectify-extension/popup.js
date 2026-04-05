const DEFAULTS = {
  backendUrl: "http://localhost:8000",
};

function normalizeBackendUrl(url) {
  return (url || "").trim().replace(/\/+$/, "");
}

function setConnectionBadge(kind, text) {
  const badge = document.getElementById("connBadge");
  badge.classList.remove("idle", "ok", "err");
  badge.classList.add(kind);
  badge.textContent = text;
}

function flashStatus(text, timeoutMs = 2200) {
  const status = document.getElementById("status");
  status.textContent = text;
  status.classList.remove("hidden");
  setTimeout(() => status.classList.add("hidden"), timeoutMs);
}

// ── Load settings on open ─────────────────────────────────────────────────────
chrome.storage.sync.get(DEFAULTS, (stored) => {
  document.getElementById("backendUrl").value = normalizeBackendUrl(stored.backendUrl || DEFAULTS.backendUrl);
});

// ── Save ──────────────────────────────────────────────────────────────────────
document.getElementById("saveBtn").addEventListener("click", () => {
  const backendUrl = normalizeBackendUrl(document.getElementById("backendUrl").value) || DEFAULTS.backendUrl;

  const settings = {
    backendUrl,
  };

  chrome.storage.sync.set(settings, () => {
    chrome.runtime.sendMessage({ type: "UPDATE_BACKEND_URL", url: settings.backendUrl });
    flashStatus("Saved");
  });
});

// ── Test connection ───────────────────────────────────────────────────────────
document.getElementById("testBtn").addEventListener("click", async () => {
  const btn = document.getElementById("testBtn");
  const url = normalizeBackendUrl(document.getElementById("backendUrl").value) || DEFAULTS.backendUrl;

  btn.textContent = "Testing";
  btn.disabled = true;
  setConnectionBadge("idle", "Checking");

  try {
    const res = await fetch(`${url}/health`, { method: "GET" });
    if (!res.ok) throw new Error(`Server error ${res.status}`);

    setConnectionBadge("ok", "Connected");
    flashStatus("Backend reachable");
  } catch {
    setConnectionBadge("err", "Offline");
    flashStatus("Could not reach backend", 2600);
  }

  setTimeout(() => {
    btn.textContent = "Test";
    btn.disabled = false;
  }, 1200);
});
