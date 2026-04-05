// ── State ─────────────────────────────────────────────────────────────────────
let panel = null;
let backdrop = null;
const WEBSITE_PERMISSION_TIMEOUT_MS = 15000;

// ── Message listener from background ─────────────────────────────────────────
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg.type === "SHOW_LOADING") showLoading();
  if (msg.type === "SHOW_RESULT")  showResult(msg.result);
  if (msg.type === "SHOW_ERROR")   showError(msg.error);

  if (msg.type === "ASK_WEBSITE_ANALYSIS_PERMISSION") {
    void askWebsiteAnalysisPermission(msg.url)
      .then((allow) => sendResponse({ allow }))
      .catch((err) => {
        console.warn("[Detectify] permission UI failed:", err?.message || err);
        sendResponse({ allow: false });
      });
    return true;
  }

  if (msg.type === "SHOW_WEBSITE_LOADING") showWebsiteLoading(msg.url);
  if (msg.type === "SHOW_WEBSITE_RESULT") showWebsiteResult(msg.result, msg.url);
  if (msg.type === "SHOW_WEBSITE_ERROR") showWebsiteError(msg.error);
});

// ── Panel factory ─────────────────────────────────────────────────────────────
function getOrCreatePanel() {
  if (panel && document.body.contains(panel)) return panel;

  panel = document.createElement("div");
  panel.id = "detectify-panel";
  panel.innerHTML = `
    <div id="detectify-header">
      <div class="detectify-brand">
        <span id="detectify-title">عينك ميزانك</span>
        <span class="detectify-subtitle">Qartaj Extension</span>
      </div>
      <button id="detectify-close">✕</button>
    </div>
    <div id="detectify-body"></div>
  `;
  document.body.appendChild(panel);

  document.getElementById("detectify-close").addEventListener("click", () => {
    setLoadingPopupMode(false);
    panel.classList.remove("visible");
  });

  return panel;
}

function getOrCreateBackdrop() {
  if (backdrop && document.body.contains(backdrop)) return backdrop;

  backdrop = document.createElement("div");
  backdrop.id = "detectify-backdrop";
  document.body.appendChild(backdrop);
  return backdrop;
}

function setLoadingPopupMode(enabled) {
  const el = getOrCreatePanel();
  const overlay = getOrCreateBackdrop();

  el.classList.toggle("loading-popup", Boolean(enabled));
  overlay.classList.toggle("visible", Boolean(enabled));
}

// ── Show states ───────────────────────────────────────────────────────────────
function showLoading() {
  const el = getOrCreatePanel();
  setLoadingPopupMode(true);
  el.querySelector("#detectify-body").innerHTML = `
    <div class="detectify-loading">
      <div class="detectify-spinner"></div>
      <span>Running Qartaj analysis...</span>
    </div>
  `;
  el.classList.add("visible");
}

function showResult(result) {
  const el = getOrCreatePanel();
  setLoadingPopupMode(false);
  const body = el.querySelector("#detectify-body");

  const verdict = getVerdict(result);
  const aiProb = getAiProbability(result);

  const verdictHTML = verdict === "ai"
    ? `<div class="detectify-verdict ai">AI Generated</div>`
    : verdict === "real"
    ? `<div class="detectify-verdict human">Human Written</div>`
    : verdict === "suspicious"
    ? `<div class="detectify-verdict suspicious">Review Required</div>`
    : "";

  const summary = typeof result?.explanation === "string" ? result.explanation.trim() : "";
  const summaryHTML = summary
    ? `<div class="detectify-summary">${escapeHtml(summary)}</div>`
    : "";

  const scoreHTML = aiProb !== null ? (() => {
    const confidence01 = aiProb < 0.5 ? (1 - aiProb) : aiProb;
    const pct = Math.round(confidence01 * 100);
    const kind = verdict === "real" ? "real" : verdict === "ai" ? "ai" : "neutral";
    const label = verdict === "real"
      ? "Real Confidence"
      : verdict === "ai"
      ? "AI Confidence"
      : "AI Score";

    return `
      <div class="detectify-score-wrap">
        <span class="detectify-score-label">${label}</span>
        <div class="detectify-bar-bg">
          <div class="detectify-bar-fill ${kind}" style="width:${pct}%"></div>
        </div>
        <span class="detectify-score-pct ${kind}">${pct}%</span>
      </div>`;
  })() : "";

  body.innerHTML = `
    ${verdictHTML}
    ${scoreHTML}
    ${summaryHTML}
  `;

  el.classList.add("visible");
}

function showError(error) {
  const el = getOrCreatePanel();
  setLoadingPopupMode(false);
  el.querySelector("#detectify-body").innerHTML = `
    <div class="detectify-error">
      <span>⚠️</span>
      <p>${error}</p>
    </div>
  `;
  el.classList.add("visible");
}

function escapeHtml(value) {
  return String(value || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function shortUrl(url) {
  const value = String(url || "");
  if (value.length <= 88) return value;
  return `${value.slice(0, 84)}...`;
}

function toLines(text) {
  return escapeHtml(text).replace(/\n/g, "<br>");
}

function splitInsightAnswer(rawAnswer) {
  const text = String(rawAnswer || "").trim();
  const matched = text.match(/^([^()]+?)(?:\s*\((.*)\))?$/);

  if (!matched) {
    return { main: text, details: "" };
  }

  return {
    main: String(matched[1] || "").trim(),
    details: String(matched[2] || "").trim(),
  };
}

function toneForInsight(question, answerMain) {
  const q = String(question || "").toLowerCase();
  const a = String(answerMain || "").toLowerCase();

  if (q.includes("phishing")) {
    if (/(^|\b)(non|no)\b/.test(a)) return "safe";
    if (/(^|\b)(oui|yes)\b/.test(a)) return "risk";
  }

  if (q.includes("legitime") || q.includes("fiable") || q.includes("reliable") || q.includes("trust")) {
    if (/(^|\b)(oui|yes)\b/.test(a)) return "safe";
    if (/(^|\b)(non|no)\b/.test(a)) return "risk";
  }

  if (q.includes("risque") || q.includes("risk")) {
    if (a.includes("low")) return "safe";
    if (a.includes("medium") || a.includes("moyen")) return "warn";
    if (a.includes("high") || a.includes("elev")) return "risk";
  }

  if (a.includes("low")) return "safe";
  if (a.includes("high")) return "risk";
  return "neutral";
}

function parseWebsiteInsights(text) {
  const raw = String(text || "").trim();
  if (!raw) return [];

  const lines = raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  const insights = [];

  lines.forEach((line, index) => {
    const numbered = line.match(/^\d+[.)]\s*(.*)$/);
    if (!numbered) return;

    const content = String(numbered[1] || "").trim();
    const pair = content.match(/^(.*?)\s*(?:→|->|:)\s*(.+)$/);

    if (!pair) {
      insights.push({
        id: `insight-${index}`,
        question: `Check ${insights.length + 1}`,
        answer: content || "No answer returned.",
        details: "",
        tone: "neutral",
      });
      return;
    }

    const question = String(pair[1] || "").replace(/\?$/, "").trim() || `Check ${insights.length + 1}`;
    const answerRaw = String(pair[2] || "").trim();
    const { main, details } = splitInsightAnswer(answerRaw);

    insights.push({
      id: `insight-${index}`,
      question,
      answer: main || answerRaw,
      details,
      tone: toneForInsight(question, main || answerRaw),
    });
  });

  return insights;
}

function normalizeWebsiteOutputs(result) {
  const items = Array.isArray(result?.results) ? result.results : [];
  const outputs = [];

  for (const item of items) {
    if (typeof item === "string" && item.trim()) {
      outputs.push(item.trim());
      continue;
    }

    if (item && typeof item === "object") {
      if (typeof item.output === "string" && item.output.trim()) {
        outputs.push(item.output.trim());
        continue;
      }

      const firstString = Object.values(item).find((value) => typeof value === "string" && value.trim());
      if (typeof firstString === "string" && firstString.trim()) {
        outputs.push(firstString.trim());
      }
    }
  }

  return outputs;
}

function askWebsiteAnalysisPermission(url) {
  const el = getOrCreatePanel();
  setLoadingPopupMode(false);
  const body = el.querySelector("#detectify-body");

  body.innerHTML = `
    <div class="detectify-consent-title">Analyze This Website?</div>
    <div class="detectify-consent-url">${escapeHtml(shortUrl(url || window.location.href))}</div>
    <div class="detectify-consent-text">
      عينك ميزانك will send this page URL to your webhook for source analysis.
    </div>
    <div class="detectify-consent-actions">
      <button id="detectify-consent-allow" class="detectify-consent-btn allow">Allow</button>
      <button id="detectify-consent-skip" class="detectify-consent-btn skip">Not now</button>
    </div>
    <div class="detectify-consent-note">This request expires in 15 seconds.</div>
  `;

  el.classList.add("visible");

  return new Promise((resolve) => {
    let settled = false;
    const allowBtn = document.getElementById("detectify-consent-allow");
    const skipBtn = document.getElementById("detectify-consent-skip");

    const settle = (allow) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (!allow) {
        el.classList.remove("visible");
      }
      resolve(Boolean(allow));
    };

    allowBtn?.addEventListener("click", () => settle(true), { once: true });
    skipBtn?.addEventListener("click", () => settle(false), { once: true });

    const timer = setTimeout(() => settle(false), WEBSITE_PERMISSION_TIMEOUT_MS);
  });
}

function showWebsiteLoading(url) {
  const el = getOrCreatePanel();
  setLoadingPopupMode(true);
  el.querySelector("#detectify-body").innerHTML = `
    <div class="detectify-loading">
      <div class="detectify-spinner"></div>
      <span>Running source analysis...</span>
    </div>
    <div class="detectify-site-url">${escapeHtml(shortUrl(url || window.location.href))}</div>
  `;
  el.classList.add("visible");
}

function showWebsiteResult(result, url) {
  const el = getOrCreatePanel();
  setLoadingPopupMode(false);
  const outputs = normalizeWebsiteOutputs(result);

  const firstOutput = outputs.length ? outputs[0] : null;
  const insights = parseWebsiteInsights(firstOutput || "");

  const insightsHtml = insights.length
    ? `<div class="detectify-insight-grid">${insights
        .map(
          (item) => `
            <article class="detectify-insight-card">
              <p class="detectify-insight-question">${escapeHtml(item.question)}</p>
              <p class="detectify-insight-answer ${escapeHtml(item.tone)}">${escapeHtml(item.answer)}</p>
              ${item.details ? `<p class="detectify-insight-details">${escapeHtml(item.details)}</p>` : ""}
            </article>`
        )
        .join("")}</div>`
    : "";

  const fallbackHtml = firstOutput
    ? `<div class="detectify-site-fallback">${toLines(firstOutput)}</div>`
    : `<div class="detectify-site-empty">No structured results returned from webhook.</div>`;

  el.querySelector("#detectify-body").innerHTML = `
    <div class="detectify-site-shell">
      <div class="detectify-site-url">${escapeHtml(shortUrl(url || window.location.href))}</div>
      ${insightsHtml || fallbackHtml}
    </div>
  `;
  el.classList.add("visible");
}

function showWebsiteError(error) {
  const el = getOrCreatePanel();
  setLoadingPopupMode(false);
  el.querySelector("#detectify-body").innerHTML = `
    <div class="detectify-error">
      <span>⚠️</span>
      <p>${escapeHtml(error || "Website analysis failed")}</p>
    </div>
  `;
  el.classList.add("visible");
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function clamp01(value) {
  return Math.max(0, Math.min(1, value));
}

function toNumber(value) {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string") {
    const parsed = Number(value.trim());
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function normalizeProbability(raw) {
  const value = toNumber(raw);
  if (value === null) return null;
  if (value > 1 && value <= 100) return clamp01(value / 100);
  if (value > 100) return null;
  return clamp01(value);
}

function getAiProbability(result) {
  const candidates = [
    result?.confidence,
    result?.score,
    result?.probability,
    result?.final_score,
    result?.raw?.final_score,
  ];

  for (const candidate of candidates) {
    const normalized = normalizeProbability(candidate);
    if (normalized !== null) return normalized;
  }
  return null;
}

function getVerdict(result) {
  if (typeof result?.ai_generated === "boolean") {
    return result.ai_generated ? "ai" : "real";
  }

  const labels = [result?.status, result?.label, result?.prediction]
    .filter((value) => typeof value === "string")
    .map((value) => value.trim().toLowerCase());

  for (const label of labels) {
    if (label === "real" || label === "human" || label === "authentic") return "real";
    if (label === "ai" || label === "fake" || label === "generated" || label === "synthetic") return "ai";
    if (label === "suspicious") return "suspicious";
  }

  return "unknown";
}