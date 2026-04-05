const BACKEND_URL = "http://localhost:8000";
let BACKEND_URL_RUNTIME = BACKEND_URL;
const WEBSITE_VISIT_WEBHOOK_URL = "http://localhost:5678/webhook-test/analyze-source";
const LAST_SENT_URL_BY_TAB = new Map();

const MENU_DEFINITIONS = [
  {
    id: "analyze-text",
    title: "Analyze selected text",
    contexts: ["selection"],
  },
  {
    id: "analyze-image",
    title: "Analyze this image",
    contexts: ["image"],
  },
  {
    id: "analyze-video",
    title: "Analyze this video",
    contexts: ["video"],
  },
];

chrome.storage.sync.get({ backendUrl: BACKEND_URL }, (stored) => {
  if (stored.backendUrl) {
    BACKEND_URL_RUNTIME = stored.backendUrl;
  }
});

function normalizeBackendUrl(url) {
  return String(url || "").trim().replace(/\/+$/, "");
}

function getBackendBaseUrl() {
  return normalizeBackendUrl(BACKEND_URL_RUNTIME || BACKEND_URL);
}

function isWebsiteUrl(url) {
  return /^https?:\/\//i.test(String(url || ""));
}

async function postWebsiteVisit(url) {
  const response = await fetch(WEBSITE_VISIT_WEBHOOK_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });

  if (!response.ok) {
    throw new Error(`Visit webhook failed (${response.status})`);
  }

  return response.json().catch(() => ({}));
}

function wait(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function askWebsiteAnalysisPermission(tabId, pageUrl) {
  try {
    const reply = await chrome.tabs.sendMessage(tabId, {
      type: "ASK_WEBSITE_ANALYSIS_PERMISSION",
      url: pageUrl,
    });
    return Boolean(reply?.allow);
  } catch (err) {
    const msg = String(err?.message || err || "");
    console.warn("[Detectify] permission prompt failed:", msg);
    return false;
  }
}

async function analyzeWebsiteVisitWithConsent(tabId, pageUrl) {
  const allow = await askWebsiteAnalysisPermission(tabId, pageUrl);
  if (!allow) return;

  await sendToTab(tabId, { type: "SHOW_WEBSITE_LOADING", url: pageUrl });

  try {
    const result = await postWebsiteVisit(pageUrl);
    await wait(1200);
    await sendToTab(tabId, {
      type: "SHOW_WEBSITE_RESULT",
      url: pageUrl,
      result,
    });
  } catch (err) {
    await sendToTab(tabId, {
      type: "SHOW_WEBSITE_ERROR",
      error: err?.message || "Website analysis failed",
    });
  }
}

async function sendToTab(tabId, message) {
  try {
    await chrome.tabs.sendMessage(tabId, message);
  } catch (err) {
    const msg = String(err?.message || err || "");
    const missingReceiver = msg.includes("Could not establish connection") || msg.includes("Receiving end does not exist");
    if (!missingReceiver) {
      console.warn("[Detectify] sendMessage failed:", msg);
    }
  }
}

function createContextMenu(item) {
  return new Promise((resolve) => {
    chrome.contextMenus.create(item, () => {
      if (chrome.runtime.lastError) {
        console.warn(`[Detectify] context menu create error (${item.id}):`, chrome.runtime.lastError.message);
      }
      resolve();
    });
  });
}

async function ensureContextMenus() {
  await new Promise((resolve) => chrome.contextMenus.removeAll(() => resolve()));
  for (const item of MENU_DEFINITIONS) {
    await createContextMenu(item);
  }
}

// ── Create context menus ──────────────────────────────────────────────────────
chrome.runtime.onInstalled.addListener(() => {
  void ensureContextMenus();
});

chrome.runtime.onStartup.addListener(() => {
  void ensureContextMenus();
});

// ── Auto webhook call on website entry ───────────────────────────────────────
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status !== "complete") return;

  const pageUrl = String(tab?.url || "");
  if (!isWebsiteUrl(pageUrl)) return;

  if (LAST_SENT_URL_BY_TAB.get(tabId) === pageUrl) return;
  LAST_SENT_URL_BY_TAB.set(tabId, pageUrl);

  void analyzeWebsiteVisitWithConsent(tabId, pageUrl);
});

chrome.tabs.onRemoved.addListener((tabId) => {
  LAST_SENT_URL_BY_TAB.delete(tabId);
});

// ── Context menu click handler ────────────────────────────────────────────────
chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (!tab?.id) return;

  await sendToTab(tab.id, { type: "SHOW_LOADING" });

  try {
    let result;

    if (info.menuItemId === "analyze-text") {
      result = await analyzeText(info.selectionText || "");
    } else if (info.menuItemId === "analyze-image") {
      result = await analyzeFile(info.srcUrl || "", "image");
    } else if (info.menuItemId === "analyze-video") {
      result = await analyzeFile(info.srcUrl || "", "video");
    }

    await sendToTab(tab.id, { type: "SHOW_RESULT", result });
  } catch (err) {
    await sendToTab(tab.id, {
      type: "SHOW_ERROR",
      error: err?.message || "Request failed",
    });
  }
});

// ── /analyze/text ─────────────────────────────────────────────────────────────
async function analyzeText(text) {
  const response = await fetch(`${getBackendBaseUrl()}/analyze/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || `Server error ${response.status}`);
  }

  return response.json();
}

// ── /analyze/file (image or video) ───────────────────────────────────────────
async function analyzeFile(srcUrl, type = "image") {
  // For YouTube or embedded players, srcUrl may be empty — use page URL instead
  if (!srcUrl || srcUrl === "") {
    throw new Error(
      type === "video"
        ? "Could not get video URL. Try on a direct video file or use the page URL."
        : "Could not get file URL."
    );
  }

  const fileResponse = await fetch(srcUrl);
  if (!fileResponse.ok) throw new Error(`Could not fetch ${type} (status ${fileResponse.status})`);

  const blob = await fileResponse.blob();

  // Determine extension from MIME type or URL
  let ext = blob.type.split("/")[1] || "";
  if (!ext || ext === "octet-stream") {
    const urlExt = srcUrl.split("?")[0].split(".").pop().toLowerCase();
    ext = urlExt || (type === "video" ? "mp4" : "bin");
  }

  const fileName = `${type}.${ext}`;

  const formData = new FormData();
  formData.append("file", blob, fileName);

  const response = await fetch(`${getBackendBaseUrl()}/analyze/file`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || `Server error ${response.status}`);
  }

  return response.json();
}

// Allow runtime URL override from popup settings
chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === "UPDATE_BACKEND_URL") {
    BACKEND_URL_RUNTIME = normalizeBackendUrl(msg.url) || BACKEND_URL;
  }
});