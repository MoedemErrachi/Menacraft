import { useEffect, useState } from "react";
import { ContextResultCard, MediaResultCard, ResultCard } from "./components/AnalysisCards";
import { ProcessToast } from "./components/AsyncIndicators";
import AppTopBar from "./components/AppTopBar";
import "./App.css";

const DEFAULT_ENDPOINTS = {
  authenticity: import.meta.env.VITE_AUTH_API || "http://localhost:8000",
  context: import.meta.env.VITE_CONTEXT_API || "http://localhost:8001",
  source: import.meta.env.VITE_SOURCE_API || "http://localhost:8002",
  sourceWebhook:
    import.meta.env.VITE_SOURCE_WEBHOOK || "http://localhost:5678/webhook-test/analyze-source",
};

const APP_TABS = [
  { id: "home", label: "Platform Overview", hint: "Features and setup" },
  { id: "text", label: "Authenticity Scanner", hint: "Paste text AI check" },
  { id: "media", label: "Media Authenticity Scanner", hint: "Image video audio docs" },
  { id: "context", label: "Image Context Verification", hint: "Caption date location" },
  { id: "source-url", label: "Website URL Trust Check", hint: "Webhook risk analysis" },
  { id: "source", label: "Writing Style Source Match", hint: "Compare two texts" },
  { id: "demo", label: "Contact and Demo Request", hint: "Talk with our team" },
];

const QUICK_ACCESS_TABS = [
  {
    id: "media",
    title: "Qartaj Lens",
    description: "Analyze image, audio, video, PDF, or document files.",
  },
  {
    id: "context",
    title: "Medina Pulse",
    description: "Cross-check caption, location, and timeline consistency.",
  },
  {
    id: "source",
    title: "Zitouna Script",
    description: "Compare writing style to validate source credibility.",
  },
  {
    id: "source-url",
    title: "URL Verifier",
    description: "Send a URL to the webhook flow for trust and source checks.",
  },
];

const LANDING_FEATURES = [
  {
    tag: "Web Extension",
    title: "Live Text & Image Fraud Detection",
    description:
      "Use the browser extension to inspect selected text or media in real time with instant authenticity verdicts.",
  },
  {
    tag: "Website Trust",
    title: "Legit or Suspicious Site Signals",
    description:
      "Analyze pages and source patterns to quickly identify potentially deceptive websites before sharing or acting.",
  },
  {
    tag: "Explainable AI",
    title: "Transparent Security Toolbox",
    description:
      "Every module reports confidence and explanation details to help clients stay secure with clear, auditable reasoning.",
  },
];

const PRICING_MODELS = [
  {
    name: "Free",
    price: "DT 0",
    cadence: "forever",
    badge: "Freemium",
    cta: "Start Free",
    ctaStyle: "ghost",
    note: "Best for quick personal checks and first-time verification.",
    features: [
      "Up to 25 text authenticity scans per day",
      "Up to 8 media/context scans per month",
      "Basic confidence score and verdict summary",
      "Single-device extension usage",
    ],
  },
  {
    name: "Pro",
    price: "DT 19",
    cadence: "per month",
    badge: "Most Popular",
    cta: "Upgrade to Pro",
    ctaStyle: "primary",
    note: "Built for creators, journalists, and fact-checking teams.",
    features: [
      "Unlimited text authenticity scans",
      "250 media/context scans per month",
      "Website legitimacy signals and risk flags",
      "Detailed explainability with downloadable reports",
      "Priority scan queue",
    ],
  },
  {
    name: "Ultimate",
    price: "DT 39",
    cadence: "per month",
    badge: "Advanced",
    cta: "Go Ultimate",
    ctaStyle: "primary",
    note: "For organizations that need full transparency and scale.",
    features: [
      "Everything in Pro",
      "Unlimited media/context/source scans",
      "Multi-user workspace with role-based access",
      "API access for internal platforms",
      "Audit trail exports and compliance-ready logs",
    ],
  },
];

const EXTENSION_GUIDE_URL =
  "https://github.com/Raed1920/Hackathon_GDGC/tree/main/detectify-extension";

function baseUrl(url) {
  return String(url || "").replace(/\/+$/, "");
}

function toPercent(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return null;
  if (num > 1 && num <= 100) return Math.round(num);
  if (num >= 0 && num <= 1) return Math.round(num * 100);
  return null;
}

function apiErrorMessage(error, fallback) {
  if (typeof error === "string" && error.trim()) return error;

  if (error && typeof error === "object") {
    if (typeof error.detail === "string") return error.detail;

    if (Array.isArray(error.detail)) {
      const lines = error.detail
        .map((item) => item?.msg)
        .filter((msg) => typeof msg === "string" && msg.trim());
      if (lines.length) return lines.join(" | ");
    }

    if (error.detail && typeof error.detail.error === "string") return error.detail.error;
  }

  return fallback;
}

function formatFileSize(bytes) {
  const value = Number(bytes);
  if (!Number.isFinite(value) || value < 0) return "--";
  if (value < 1024) return `${value} B`;

  const units = ["KB", "MB", "GB", "TB"];
  let size = value;
  let unitIndex = -1;

  while (size >= 1024 && unitIndex < units.length - 1) {
    size /= 1024;
    unitIndex += 1;
  }

  const precision = size >= 100 ? 0 : size >= 10 ? 1 : 2;
  return `${size.toFixed(precision)} ${units[unitIndex]}`;
}

function getMediaPreviewKind(file) {
  if (!file) return "none";

  const mime = String(file.type || "").toLowerCase();
  if (mime.startsWith("image/")) return "image";
  if (mime.startsWith("audio/")) return "audio";
  if (mime.startsWith("video/")) return "video";
  if (mime === "application/pdf") return "pdf";
  if (mime.startsWith("text/") || mime.includes("json") || mime.includes("csv")) return "text";

  const extension = file.name.split(".").pop()?.toLowerCase();
  if (!extension) return "other";

  if (["jpg", "jpeg", "png", "webp", "bmp", "gif"].includes(extension)) return "image";
  if (["wav", "mp3", "ogg", "flac", "aac", "m4a"].includes(extension)) return "audio";
  if (["mp4", "avi", "mov", "mkv", "webm"].includes(extension)) return "video";
  if (extension === "pdf") return "pdf";
  if (["txt", "md", "csv", "json"].includes(extension)) return "text";

  return "other";
}

function normalizeHttpUrl(value) {
  const raw = String(value || "").trim();
  if (!raw) return "";
  if (/^https?:\/\//i.test(raw)) return raw;
  return `https://${raw}`;
}

function isHttpUrlCandidate(value) {
  try {
    const parsed = new URL(value);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function webhookOutputBlocks(payload) {
  if (!payload || typeof payload !== "object") return [];
  if (!Array.isArray(payload.results)) return [];

  const firstEntry = payload.results[0];
  const fallbackTitle = "Check 1";

  if (typeof firstEntry === "string") {
    return [
      {
        id: "result-0",
        title: fallbackTitle,
        text: firstEntry.trim() || "No output returned for this check.",
      },
    ];
  }

  if (firstEntry && typeof firstEntry === "object") {
    const title = String(firstEntry.name || firstEntry.title || firstEntry.check || fallbackTitle);
    const text =
      typeof firstEntry.output === "string" && firstEntry.output.trim()
        ? firstEntry.output
        : JSON.stringify(firstEntry, null, 2);

    return [
      {
        id: "result-0",
        title,
        text,
      },
    ];
  }

  return [
    {
      id: "result-0",
      title: fallbackTitle,
      text: String(firstEntry ?? "No output returned for this check."),
    },
  ];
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

function parseWebhookCheckText(text) {
  const raw = String(text || "").trim();
  if (!raw) {
    return { intro: "", insights: [] };
  }

  const lines = raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  const introLines = [];
  const insights = [];

  lines.forEach((line, index) => {
    const numbered = line.match(/^\d+[.)]\s*(.*)$/);

    if (!numbered) {
      if (!insights.length) {
        introLines.push(line);
      }
      return;
    }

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

  return {
    intro: introLines.join(" "),
    insights,
  };
}

function App() {
  const endpoints = DEFAULT_ENDPOINTS;

  const [activeTab, setActiveTab] = useState("text");

  const [extensionMessage, setExtensionMessage] = useState("");

  const [quickText, setQuickText] = useState("");
  const [quickResult, setQuickResult] = useState(null);
  const [quickLoading, setQuickLoading] = useState(false);
  const [quickError, setQuickError] = useState("");

  const [mediaFile, setMediaFile] = useState(null);
  const [mediaResult, setMediaResult] = useState(null);
  const [mediaLoading, setMediaLoading] = useState(false);
  const [mediaError, setMediaError] = useState("");
  const [mediaPreviewUrl, setMediaPreviewUrl] = useState("");
  const [mediaTextPreview, setMediaTextPreview] = useState("");

  const [contextFile, setContextFile] = useState(null);
  const [contextCaption, setContextCaption] = useState("");
  const [contextDate, setContextDate] = useState("");
  const [contextLocation, setContextLocation] = useState("");
  const [contextResult, setContextResult] = useState(null);
  const [contextLoading, setContextLoading] = useState(false);
  const [contextError, setContextError] = useState("");
  const [contextPreviewUrl, setContextPreviewUrl] = useState("");
  const [contextAdvancedOpen, setContextAdvancedOpen] = useState(false);

  const [articleOne, setArticleOne] = useState("");
  const [articleTwo, setArticleTwo] = useState("");
  const [styleOnly, setStyleOnly] = useState(true);
  const [sourceResult, setSourceResult] = useState(null);
  const [sourceLoading, setSourceLoading] = useState(false);
  const [sourceError, setSourceError] = useState("");

  const [sourceUrlInput, setSourceUrlInput] = useState("");
  const [sourceUrlResult, setSourceUrlResult] = useState(null);
  const [sourceUrlLoading, setSourceUrlLoading] = useState(false);
  const [sourceUrlError, setSourceUrlError] = useState("");

  const mediaPreviewKind = getMediaPreviewKind(mediaFile);
  const sourceUrlOutputs = webhookOutputBlocks(sourceUrlResult);
  const sourceUrlOutput = sourceUrlOutputs.length ? sourceUrlOutputs[0] : null;
  const parsedSourceUrlOutput = parseWebhookCheckText(sourceUrlOutput?.text || "");
  const activeProcessLabel = quickLoading
    ? "Analyzing text authenticity..."
    : mediaLoading
    ? "Running Qartaj Lens file scan..."
    : contextLoading
    ? "Running Medina Pulse context checks..."
    : sourceUrlLoading
    ? "Verifying URL source via webhook..."
    : sourceLoading
    ? "Running Zitouna Script comparison..."
    : "";
  const isProcessing = Boolean(activeProcessLabel);

  useEffect(() => {
    setMediaPreviewUrl("");
    setMediaTextPreview("");

    if (!mediaFile) return undefined;

    const kind = getMediaPreviewKind(mediaFile);

    if (kind === "text") {
      let cancelled = false;

      mediaFile
        .text()
        .then((content) => {
          if (cancelled) return;
          const snippet = content.trim() ? content.slice(0, 2200) : "Selected text file is empty.";
          setMediaTextPreview(snippet);
        })
        .catch(() => {
          if (!cancelled) {
            setMediaTextPreview("Text preview is unavailable for this file.");
          }
        });

      return () => {
        cancelled = true;
      };
    }

    if (["image", "audio", "video", "pdf"].includes(kind)) {
      const objectUrl = URL.createObjectURL(mediaFile);
      setMediaPreviewUrl(objectUrl);

      return () => {
        URL.revokeObjectURL(objectUrl);
      };
    }

    return undefined;
  }, [mediaFile]);

  useEffect(() => {
    setContextPreviewUrl("");
    if (!contextFile) return undefined;

    const objectUrl = URL.createObjectURL(contextFile);
    setContextPreviewUrl(objectUrl);

    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [contextFile]);

  function openTab(tabId) {
    setActiveTab(tabId);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function copyExtensionFolder() {
    const extensionFolder = "detectify-extension/";

    try {
      await navigator.clipboard.writeText(extensionFolder);
      setExtensionMessage("Extension folder path copied.");
    } catch {
      setExtensionMessage("Clipboard unavailable. Use folder: detectify-extension/");
    }

    window.setTimeout(() => setExtensionMessage(""), 2600);
  }

  async function analyzeQuickText(event) {
    event.preventDefault();
    const text = quickText.trim();

    if (!text) {
      setQuickError("Paste text before running authenticity analysis.");
      return;
    }

    setQuickLoading(true);
    setQuickError("");
    setQuickResult(null);

    try {
      const response = await fetch(`${baseUrl(endpoints.authenticity)}/analyze/text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(apiErrorMessage(payload, "Text authenticity check is currently unavailable."));
      }

      setQuickResult(payload);
    } catch (error) {
      setQuickError(error?.message || "Text authenticity check is currently unavailable.");
    } finally {
      setQuickLoading(false);
    }
  }

  async function analyzeMediaAuthenticity() {
    setMediaError("");
    setMediaResult(null);

    if (!mediaFile) {
      setMediaError("Upload a media or document file first.");
      return;
    }

    setMediaLoading(true);

    try {
      const form = new FormData();
      form.append("file", mediaFile);

      const response = await fetch(`${baseUrl(endpoints.authenticity)}/analyze/file`, {
        method: "POST",
        body: form,
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(apiErrorMessage(payload, "Media authenticity check is currently unavailable."));
      }

      setMediaResult(payload);
    } catch (error) {
      setMediaError(error?.message || "Media authenticity check is currently unavailable.");
    } finally {
      setMediaLoading(false);
    }
  }

  function onMediaFileSelected(event) {
    const selected = event.target.files?.[0] || null;
    setMediaFile(selected);
    setMediaError("");
    setMediaResult(null);
  }

  function onContextFileSelected(event) {
    const selected = event.target.files?.[0] || null;
    setContextFile(selected);
    setContextError("");
    setContextResult(null);
  }

  async function analyzeContext() {
    setContextError("");
    setContextResult(null);

    if (!contextFile) {
      setContextError("Upload an image for context analysis.");
      return;
    }

    if (!contextCaption.trim()) {
      setContextError("Caption is required for context analysis.");
      return;
    }

    setContextLoading(true);

    try {
      const form = new FormData();
      form.append("image", contextFile);
      form.append("caption", contextCaption.trim());
      if (contextDate) form.append("claimed_date", contextDate);
      if (contextLocation.trim()) form.append("claimed_location", contextLocation.trim());

      const response = await fetch(`${baseUrl(endpoints.context)}/analyze`, {
        method: "POST",
        body: form,
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(apiErrorMessage(payload, "Context analysis is currently unavailable."));
      }

      setContextResult(payload);
    } catch (error) {
      setContextError(error?.message || "Context analysis is currently unavailable.");
    } finally {
      setContextLoading(false);
      setContextDate("");
      setContextLocation("");
    }
  }

  async function analyzeSourceUrl(event) {
    event.preventDefault();

    setSourceUrlError("");
    setSourceUrlResult(null);

    const normalizedUrl = normalizeHttpUrl(sourceUrlInput);
    if (!normalizedUrl || !isHttpUrlCandidate(normalizedUrl)) {
      setSourceUrlError("Enter a valid URL (http or https) before verification.");
      return;
    }

    setSourceUrlLoading(true);

    try {
      const response = await fetch(endpoints.sourceWebhook, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: normalizedUrl }),
      });

      const contentType = String(response.headers.get("content-type") || "").toLowerCase();
      const payload = contentType.includes("application/json")
        ? await response.json().catch(() => ({}))
        : await response.text().catch(() => "");

      if (!response.ok) {
        if (typeof payload === "string" && payload.trim()) {
          throw new Error(payload.trim());
        }

        throw new Error(apiErrorMessage(payload, "URL source verification is currently unavailable."));
      }

      if (typeof payload === "string") {
        setSourceUrlResult({ raw_output: payload.trim() || "No response body was returned." });
      } else {
        setSourceUrlResult(payload);
      }
    } catch (error) {
      setSourceUrlError(error?.message || "URL source verification is currently unavailable.");
    } finally {
      setSourceUrlLoading(false);
    }
  }

  async function analyzeSource() {
    setSourceError("");
    setSourceResult(null);

    if (articleOne.trim().length < 10 || articleTwo.trim().length < 10) {
      setSourceError("Each text should contain at least 10 characters.");
      return;
    }

    setSourceLoading(true);

    try {
      const response = await fetch(`${baseUrl(endpoints.source)}/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          article_1: articleOne,
          article_2: articleTwo,
          focus_on_style_only: styleOnly,
        }),
      });

      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(apiErrorMessage(payload, "Source credibility analysis is currently unavailable."));
      }

      setSourceResult(payload);
    } catch (error) {
      setSourceError(error?.message || "Source credibility analysis is currently unavailable.");
    } finally {
      setSourceLoading(false);
    }
  }

  return (
    <div className="page-shell">
      <AppTopBar tabs={APP_TABS} activeTab={activeTab} onOpenTab={openTab} />
      <ProcessToast message={isProcessing ? activeProcessLabel : ""} />

      {activeTab === "home" ? (
        <>
          <section className="home-grid">
            <article className="panel home-intro">
              <h2>What this app does</h2>
              <p>
                عينك ميزانك combines multi-model AI checks to validate digital content authenticity,
                cross-check visual context, and compare writing source identity in one workflow.
              </p>
              <ul className="home-list">
                <li>Text authenticity detection with confidence score and explanation.</li>
                <li>Media authenticity analysis for image, audio, video, and PDF inputs.</li>
                <li>Context and source credibility checks for investigative verification.</li>
              </ul>
            </article>

            <article className="panel home-flow">
              <h3>How to Start</h3>
              <p>
                Choose any module and begin directly. The platform is ready to run analysis without a
                connection step on Home.
              </p>

              <div className="home-flow-actions">
                <button type="button" className="primary-btn" onClick={() => openTab("text")}>
                  Start with Text
                </button>
                <button type="button" className="ghost-btn" onClick={() => openTab("media")}>
                  Open Qartaj Lens
                </button>
              </div>

              <div className="home-flow-actions">
                <button type="button" className="ghost-btn" onClick={() => openTab("context")}>
                  Open Medina Pulse
                </button>
                <button type="button" className="ghost-btn" onClick={() => openTab("source")}>
                  Open Zitouna Script
                </button>
              </div>
            </article>
          </section>

          <section className="panel feature-spotlight">
            <h3>What&apos;s New In The Platform</h3>
            <p>
              The platform now delivers a larger security toolbox with extension-native checks,
              website legitimacy insights, and explainable outputs that keep the client protected with full transparency.
            </p>

            <div className="feature-grid">
              {LANDING_FEATURES.map((feature, index) => (
                <article
                  key={feature.title}
                  className="feature-card"
                  style={{ "--delay": `${index * 0.1}s` }}
                >
                  <span className="feature-tag">{feature.tag}</span>
                  <h4>{feature.title}</h4>
                  <p>{feature.description}</p>
                </article>
              ))}
            </div>
          </section>

          <section className="panel pricing-spotlight">
            <div className="pricing-head">
              <h3>Pricing Models</h3>
              <p>
                Start with a free plan, then scale to Pro or Ultimate based on your verification volume,
                reporting depth, and collaboration needs.
              </p>
            </div>

            <div className="pricing-grid">
              {PRICING_MODELS.map((plan, index) => (
                <article
                  key={plan.name}
                  className={`pricing-card ${plan.name === "Pro" ? "featured" : ""}`}
                  style={{ "--delay": `${index * 0.08}s` }}
                >
                  <div className="pricing-meta">
                    <p className="pricing-name">{plan.name}</p>
                    <span className="pricing-badge">{plan.badge}</span>
                  </div>

                  <p className="pricing-price">
                    {plan.price}
                    <span>{plan.cadence}</span>
                  </p>

                  <p className="pricing-note">{plan.note}</p>

                  <ul className="pricing-features">
                    {plan.features.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>

                  <button
                    type="button"
                    className={plan.ctaStyle === "primary" ? "primary-btn pricing-btn" : "ghost-btn pricing-btn"}
                  >
                    {plan.cta}
                  </button>
                </article>
              ))}
            </div>
          </section>

          <section className="panel extension-panel">
            <h3>Install Browser Extension</h3>
            <p>
              Install the extension to use the same visual language and verification flow directly in
              your browser.
            </p>

            <ol className="extension-steps">
              <li>Open chrome://extensions and enable Developer mode.</li>
              <li>Click Load unpacked and select the detectify-extension folder.</li>
              <li>Pin the extension to your toolbar for quick analysis actions.</li>
            </ol>

            <div className="extension-actions">
              <button type="button" className="primary-btn" onClick={copyExtensionFolder}>
                Copy Extension Folder Path
              </button>
              <a href={EXTENSION_GUIDE_URL} target="_blank" rel="noreferrer" className="ghost-btn as-link">
                Open Extension Guide
              </a>
            </div>

            {extensionMessage ? <p className="extension-message">{extensionMessage}</p> : null}
          </section>
        </>
      ) : null}

      {activeTab === "text" ? (
        <>
          <section className="panel text-landing">
            <h2>Authenticity Scanner</h2>
            <p>
              Main landing mode: paste a text and instantly check whether it is likely human-written
              or AI-generated.
            </p>

            <form className="text-form" onSubmit={analyzeQuickText}>
              <textarea
                rows={8}
                value={quickText}
                onChange={(event) => setQuickText(event.target.value)}
                placeholder="Paste your text claim here to run authenticity verification..."
              />

              <div className="text-actions">
                <button type="submit" className="primary-btn" disabled={quickLoading}>
                  {quickLoading ? "Analyzing..." : "Verify Text Authenticity"}
                </button>
                <button
                  type="button"
                  className="ghost-btn"
                  disabled={quickLoading}
                  onClick={() => {
                    setQuickText("");
                    setQuickError("");
                    setQuickResult(null);
                  }}
                >
                  Clear
                </button>
              </div>
            </form>

            {quickError ? <p className="inline-error">{quickError}</p> : null}

            {quickResult ? (
              <ResultCard
                title={String(quickResult.status || "inconnu").toUpperCase()}
                confidence={toPercent(quickResult.confidence)}
                explanation={quickResult.explanation}
                details={`Endpoint: /analyze/text · Processing: ${quickResult.processing_ms || "--"} ms`}
              />
            ) : null}
          </section>

          <section className="panel quick-links">
            <h3>Quick Access to Other Functionalities</h3>
            <div className="quick-links-grid">
              {QUICK_ACCESS_TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  className="quick-link-card"
                  onClick={() => openTab(tab.id)}
                >
                  <strong>{tab.title}</strong>
                  <span>{tab.description}</span>
                </button>
              ))}
            </div>
          </section>
        </>
      ) : null}

      {activeTab === "media" ? (
        <section className="panel tab-section">
          <h2>Qartaj Lens</h2>
          <p>Run file-level authenticity checks for image, video, audio, document, and PDF inputs.</p>

          <label className={`upload-box ${mediaFile ? "has-file" : ""}`}>
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp,.bmp,.mp4,.avi,.mov,.mkv,.webm,.wav,.mp3,.ogg,.flac,.aac,.m4a,.txt,.md,.csv,.json,.pdf"
              onChange={onMediaFileSelected}
            />
            <span>
              {mediaFile
                ? `${mediaFile.name} (${formatFileSize(mediaFile.size)})`
                : "Drop or choose a file for authenticity scan"}
            </span>
          </label>

          {mediaFile ? (
            <article className="media-preview-card">
              <div className="media-preview-head">
                <h3>Selected File Preview</h3>
                <span className="media-preview-chip">{mediaPreviewKind}</span>
              </div>

              <div className="media-preview-meta">
                <span>{`Type: ${mediaFile.type || "Unknown"}`}</span>
                <span>{`Size: ${formatFileSize(mediaFile.size)}`}</span>
                <span>{`Name: ${mediaFile.name}`}</span>
              </div>

              <div className="media-preview-surface">
                {mediaPreviewKind === "image" && mediaPreviewUrl ? (
                  <img src={mediaPreviewUrl} alt={mediaFile.name} className="media-preview-image" />
                ) : null}

                {mediaPreviewKind === "video" && mediaPreviewUrl ? (
                  <video controls className="media-preview-video" src={mediaPreviewUrl} />
                ) : null}

                {mediaPreviewKind === "audio" && mediaPreviewUrl ? (
                  <audio controls className="media-preview-audio" src={mediaPreviewUrl} />
                ) : null}

                {mediaPreviewKind === "pdf" && mediaPreviewUrl ? (
                  <iframe title="PDF preview" className="media-preview-pdf" src={mediaPreviewUrl} />
                ) : null}

                {mediaPreviewKind === "text" ? (
                  <pre className="media-preview-text">{mediaTextPreview || "Preparing text preview..."}</pre>
                ) : null}

                {mediaPreviewKind === "other" ? (
                  <p className="media-preview-fallback">
                    Preview is not available for this format, but the file is ready for authenticity
                    analysis.
                  </p>
                ) : null}
              </div>
            </article>
          ) : (
            <p className="media-preview-empty">
              Select a file to preview it before running the Qartaj scan.
            </p>
          )}

          <button className="primary-btn" type="button" onClick={analyzeMediaAuthenticity} disabled={mediaLoading}>
            {mediaLoading ? "Analyzing file..." : "Run Qartaj Scan"}
          </button>

          {mediaError ? <p className="inline-error">{mediaError}</p> : null}

          {mediaResult ? (
            <MediaResultCard
              result={mediaResult}
              confidence={toPercent(mediaResult.confidence)}
              file={mediaFile}
            />
          ) : null}
        </section>
      ) : null}

      {activeTab === "context" ? (
        <section className="panel tab-section">
          <h2>Medina Pulse</h2>
          <p>Check if visual content matches claimed caption, date, and location.</p>

          <label className={`upload-box ${contextFile ? "has-file" : ""}`}>
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              onChange={onContextFileSelected}
            />
            <span>
              {contextFile
                ? `${contextFile.name} (${formatFileSize(contextFile.size)})`
                : "Upload context image"}
            </span>
          </label>

          {contextFile ? (
            <article className="media-preview-card">
              <div className="media-preview-head">
                <h3>Context Image Preview</h3>
                <span className="media-preview-chip">image</span>
              </div>

              <div className="media-preview-meta">
                <span>{`Type: ${contextFile.type || "Unknown"}`}</span>
                <span>{`Size: ${formatFileSize(contextFile.size)}`}</span>
                <span>{`Name: ${contextFile.name}`}</span>
              </div>

              <div className="media-preview-surface">
                {contextPreviewUrl ? (
                  <img src={contextPreviewUrl} alt={contextFile.name} className="media-preview-image" />
                ) : (
                  <p className="media-preview-fallback">Preparing image preview...</p>
                )}
              </div>
            </article>
          ) : (
            <p className="media-preview-empty">
              Select an image to preview it before running the Medina check.
            </p>
          )}

          <textarea
            rows={5}
            value={contextCaption}
            onChange={(event) => setContextCaption(event.target.value)}
            placeholder="Caption or claim associated with this image"
          />

          <div className="advanced-toggle-row">
            <button
              type="button"
              className={`advanced-arrow-toggle ${contextAdvancedOpen ? "open" : ""}`}
              onClick={() => setContextAdvancedOpen((prev) => !prev)}
              aria-expanded={contextAdvancedOpen}
              aria-controls="medina-advanced-options"
              aria-label={contextAdvancedOpen ? "Hide advanced options" : "Show advanced options"}
              title="Advanced options"
            >
              <span className="advanced-arrow-glyph" aria-hidden="true">
                &gt;
              </span>
            </button>
            <button
              type="button"
              className="advanced-toggle-note advanced-toggle-label"
              onClick={() => setContextAdvancedOpen((prev) => !prev)}
              aria-expanded={contextAdvancedOpen}
              aria-controls="medina-advanced-options"
            >
              Advanced options
            </button>
          </div>

          {contextAdvancedOpen ? (
            <div id="medina-advanced-options" className="advanced-options-panel">
              <div className="two-col">
                <label>
                  Claimed date
                  <input type="date" value={contextDate} onChange={(event) => setContextDate(event.target.value)} />
                </label>
                <label>
                  Claimed location
                  <input
                    type="text"
                    value={contextLocation}
                    onChange={(event) => setContextLocation(event.target.value)}
                    placeholder="Tunis, Gaza, Cairo..."
                  />
                </label>
              </div>
            </div>
          ) : null}

          <button className="primary-btn" type="button" onClick={analyzeContext} disabled={contextLoading}>
            {contextLoading ? "Checking context..." : "Run Medina Check"}
          </button>

          {contextError ? <p className="inline-error">{contextError}</p> : null}

          {contextResult ? (
            <ContextResultCard result={contextResult} />
          ) : null}
        </section>
      ) : null}

      {activeTab === "source-url" ? (
        <section className="panel tab-section">
          <h2>URL Source Verifier</h2>
          <p>
            Submit a URL to the webhook analyzer and review returned trust and source findings.
          </p>

          <form className="url-verify-form" onSubmit={analyzeSourceUrl}>
            <label className="url-input-label">
              URL to verify
              <input
                type="text"
                inputMode="url"
                value={sourceUrlInput}
                onChange={(event) => setSourceUrlInput(event.target.value)}
                placeholder="https://example.com/news-story"
                required
              />
            </label>

            <div className="text-actions">
              <button type="submit" className="primary-btn" disabled={sourceUrlLoading}>
                {sourceUrlLoading ? "Verifying URL..." : "Verify URL Source"}
              </button>
              <button
                type="button"
                className="ghost-btn"
                disabled={sourceUrlLoading}
                onClick={() => {
                  setSourceUrlInput("");
                  setSourceUrlError("");
                  setSourceUrlResult(null);
                }}
              >
                Clear
              </button>
            </div>
          </form>

          {sourceUrlError ? <p className="inline-error">{sourceUrlError}</p> : null}

          {sourceUrlResult ? (
            <article className="url-verify-result-card">
              {sourceUrlOutput ? (
                <article className="url-verify-item">
                  {parsedSourceUrlOutput.insights.length ? (
                    <div className="url-verify-insight-grid">
                      {parsedSourceUrlOutput.insights.map((item) => (
                        <article key={item.id} className="url-verify-insight-card">
                          <p className="url-verify-insight-question">{item.question}</p>
                          <p className={`url-verify-insight-answer ${item.tone}`}>{item.answer}</p>
                          {item.details ? (
                            <p className="url-verify-insight-details">{item.details}</p>
                          ) : null}
                        </article>
                      ))}
                    </div>
                  ) : (
                    <pre className="url-verify-item-output">{sourceUrlOutput.text}</pre>
                  )}
                </article>
              ) : (
                <pre className="url-verify-item-output">
                  {JSON.stringify(sourceUrlResult, null, 2)}
                </pre>
              )}
            </article>
          ) : null}
        </section>
      ) : null}

      {activeTab === "source" ? (
        <section className="panel tab-section">
          <h2>Zitouna Script</h2>
          <p>Compare two texts to estimate whether they come from the same writing source.</p>

          <textarea
            rows={6}
            value={articleOne}
            onChange={(event) => setArticleOne(event.target.value)}
            placeholder="Article 1 (reference source)"
          />

          <textarea
            rows={6}
            value={articleTwo}
            onChange={(event) => setArticleTwo(event.target.value)}
            placeholder="Article 2 (candidate source)"
          />

          <label className="check-row">
            <input type="checkbox" checked={styleOnly} onChange={(event) => setStyleOnly(event.target.checked)} />
            Compare style only (ignore topic overlap)
          </label>

          <button className="primary-btn" type="button" onClick={analyzeSource} disabled={sourceLoading}>
            {sourceLoading ? "Evaluating..." : "Run Zitouna Comparison"}
          </button>

          {sourceError ? <p className="inline-error">{sourceError}</p> : null}

          {sourceResult ? (
            <ResultCard
              title={sourceResult.same_author ? "Same author likely" : "Different author likely"}
              confidence={toPercent(sourceResult.confidence)}
              explanation={sourceResult.analysis}
              details={`Mode: ${styleOnly ? "Style only" : "Style + content"}`}
            />
          ) : null}
        </section>
      ) : null}

      {activeTab === "demo" ? (
        <section className="panel tab-section demo-shell">
          <h2>Contact & Request Demo</h2>
          <p>
            This is a template page for contact and demo requests. It is intentionally non-functional
            for now.
          </p>
          <p className="demo-note">Demo requests are not connected to backend logic yet.</p>

          <div className="demo-grid">
            <article className="demo-info-card">
              <h3>Talk with our team</h3>
              <p>
                Share your use case and we can walk you through how عينك ميزانك supports trust,
                verification, and explainable analysis workflows.
              </p>

              <ul className="home-list">
                <li>Newsroom and fact-checking workflows.</li>
                <li>Education and digital literacy programs.</li>
                <li>Risk and trust monitoring for organizations.</li>
              </ul>

              <div className="demo-contact-lines">
                <p>Email: demo@aynak-mizank.tn</p>
                <p>Phone: +216 00 000 000</p>
                <p>Location: Tunis, Tunisia</p>
              </div>
            </article>

            <article className="demo-form-card">
              <h3>Request a demo</h3>
              <form className="demo-form" onSubmit={(event) => event.preventDefault()}>
                <div className="two-col">
                  <label>
                    Full name
                    <input type="text" placeholder="Your name" />
                  </label>
                  <label>
                    Work email
                    <input type="email" placeholder="name@company.com" />
                  </label>
                </div>

                <div className="two-col">
                  <label>
                    Organization
                    <input type="text" placeholder="Company or institution" />
                  </label>
                  <label>
                    Team size
                    <select defaultValue="">
                      <option value="" disabled>
                        Select
                      </option>
                      <option>1-10</option>
                      <option>11-50</option>
                      <option>51-200</option>
                      <option>200+</option>
                    </select>
                  </label>
                </div>

                <label>
                  What should we focus on during the demo?
                  <textarea
                    rows={5}
                    placeholder="Example: media authenticity, context checks, extension usage..."
                  />
                </label>

                <button type="submit" className="primary-btn" disabled aria-disabled="true">
                  Submit Request (Coming Soon)
                </button>
              </form>
            </article>
          </div>
        </section>
      ) : null}

      <footer className="panel simple-footer">
        <p>
          © {new Date().getFullYear()} عينك ميزانك · Built for clarity, trust, and authentic
          content.
        </p>
      </footer>
    </div>
  );
}

export default App;
