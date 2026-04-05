import { useEffect, useState } from "react";
import "./App.css";

const DEFAULT_ENDPOINTS = {
  authenticity: import.meta.env.VITE_AUTH_API || "http://localhost:8000",
  context: import.meta.env.VITE_CONTEXT_API || "http://localhost:8001",
  source: import.meta.env.VITE_SOURCE_API || "http://localhost:8002",
};

const APP_TABS = [
  { id: "home", label: "Home", hint: "Overview" },
  { id: "text", label: "Text Authenticity", hint: "Main landing" },
  { id: "media", label: "Qartaj Lens", hint: "Media/file scan" },
  { id: "context", label: "Medina Pulse", hint: "Context check" },
  { id: "source", label: "Zitouna Script", hint: "Source style" },
  { id: "demo", label: "Contact / Demo", hint: "Template page" },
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
    price: "$0",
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
    price: "$19",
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
    price: "$49",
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

function scoreClass(score) {
  if (!Number.isFinite(score)) return "score-neutral";
  if (score >= 70) return "score-verified";
  if (score >= 50) return "score-watch";
  return "score-risk";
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

  const [articleOne, setArticleOne] = useState("");
  const [articleTwo, setArticleTwo] = useState("");
  const [styleOnly, setStyleOnly] = useState(true);
  const [sourceResult, setSourceResult] = useState(null);
  const [sourceLoading, setSourceLoading] = useState(false);
  const [sourceError, setSourceError] = useState("");

  const mediaPreviewKind = getMediaPreviewKind(mediaFile);
  const activeProcessLabel = quickLoading
    ? "Analyzing text authenticity..."
    : mediaLoading
    ? "Running Qartaj Lens file scan..."
    : contextLoading
    ? "Running Medina Pulse context checks..."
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
      <header className="top-bar panel">
        <div className="brand-wrap">
          <h1>عينك ميزانك</h1>
          <p>Authenticity intelligence workspace</p>
        </div>

        <nav className="tab-row" aria-label="Application tabs">
          {APP_TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
              onClick={() => openTab(tab.id)}
              aria-current={activeTab === tab.id ? "page" : undefined}
            >
              <span className="tab-label">{tab.label}</span>
              <span className="tab-hint">{tab.hint}</span>
            </button>
          ))}
        </nav>
      </header>

      {isProcessing ? (
        <div className="process-toast" role="status" aria-live="polite">
          <div className="process-spinner" aria-hidden="true" />
          <span>{activeProcessLabel}</span>
        </div>
      ) : null}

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
            <h2>Text Authenticity Scanner</h2>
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

            {quickLoading ? <InlineLoader message="Analyzing text authenticity..." /> : null}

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

          {mediaLoading ? <InlineLoader message="Running Qartaj Lens file scan..." /> : null}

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

          <button className="primary-btn" type="button" onClick={analyzeContext} disabled={contextLoading}>
            {contextLoading ? "Checking context..." : "Run Medina Check"}
          </button>

          {contextLoading ? <InlineLoader message="Running Medina Pulse context checks..." /> : null}

          {contextError ? <p className="inline-error">{contextError}</p> : null}

          {contextResult ? (
            <ContextResultCard result={contextResult} />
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

          {sourceLoading ? <InlineLoader message="Running Zitouna Script comparison..." /> : null}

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

function InlineLoader({ message }) {
  return (
    <div className="inline-loader" role="status" aria-live="polite">
      <span className="inline-loader-spinner" aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}

function ResultCard({ title, confidence, explanation, details }) {
  return (
    <div className="result-card">
      <div className="result-head">
        <p className="result-title">{title}</p>
        <p className={`calligraphy-score ${scoreClass(confidence)}`}>
          {Number.isFinite(confidence) ? `${confidence}%` : "--"}
        </p>
      </div>
      <p className="result-explanation">{explanation || "No explanation returned by the backend."}</p>
      <p className="result-details">{details}</p>
    </div>
  );
}

function MediaResultCard({ result, confidence, file }) {
  const meterWidth = Number.isFinite(confidence) ? `${confidence}%` : "16%";
  const verdict = String(result?.status || "Inconnu").replaceAll("_", " ").toUpperCase();

  return (
    <div className="media-result-card">
      <div className="media-result-head">
        <div>
          <p className="media-result-overline">Qartaj Lens Verdict</p>
          <p className="media-result-title">{verdict}</p>
        </div>
        <p className={`media-confidence-value ${scoreClass(confidence)}`}>
          {Number.isFinite(confidence) ? `${confidence}%` : "--"}
        </p>
      </div>

      <div className="media-confidence-track" aria-hidden="true">
        <span style={{ width: meterWidth }} />
      </div>

      <div className="media-result-metrics">
        <span>{`File: ${file?.name || "--"}`}</span>
        <span>{`Detected type: ${result?.content_type || file?.type || "--"}`}</span>
        <span>{`Processing: ${result?.processing_ms || "--"} ms`}</span>
      </div>

      <p className="media-result-explanation">
        {result?.explanation || "No explanation returned by the backend."}
      </p>
    </div>
  );
}

function ContextResultCard({ result }) {
  const confidence = toPercent(result?.consistency_score);
  const verdict = String(result?.verdict || "Indefini").replaceAll("_", " ").toUpperCase();
  const clipPercent = toPercent(result?.clip_similarity_score);

  const checks = [
    { id: "event", label: "Event", block: result?.comparison?.event_match },
    { id: "location", label: "Location", block: result?.comparison?.location_match },
    { id: "time", label: "Time", block: result?.comparison?.time_match },
  ];

  const contradictions = Array.isArray(result?.comparison?.contradictions)
    ? result.comparison.contradictions
        .map((item) => String(item || "").trim())
        .filter(Boolean)
    : [];

  return (
    <div className="context-result-card">
      <div className="context-result-head">
        <div>
          <p className="context-result-overline">Medina Pulse Verdict</p>
          <p className="context-result-title">{verdict}</p>
        </div>
        <p className={`calligraphy-score ${scoreClass(confidence)}`}>
          {Number.isFinite(confidence) ? `${confidence}%` : "--"}
        </p>
      </div>

      <div className="context-result-metrics">
        <span>{`Confidence level: ${result?.confidence_level || "--"}`}</span>
        <span>{`CLIP similarity: ${Number.isFinite(clipPercent) ? `${clipPercent}%` : "--"}`}</span>
        <span>{`Processing: ${result?.processing_time_seconds ?? "--"} s`}</span>
      </div>

      <p className="context-main-explanation">
        {result?.explanation || "No summary explanation returned by the backend."}
      </p>

      <div className="context-check-grid">
        {checks.map((check) => {
          const isMatch = check.block?.match;
          const state = isMatch === true ? "aligned" : isMatch === false ? "mismatch" : "unknown";
          const stateLabel =
            isMatch === true ? "Aligned" : isMatch === false ? "Potential mismatch" : "Not evaluated";

          return (
            <article key={check.id} className="context-check-card">
              <div className="context-check-top">
                <p className="context-check-title">{check.label} check</p>
                <span className={`context-check-state ${state}`}>{stateLabel}</span>
              </div>
              <p className="context-check-explanation">
                {check.block?.explanation || "No detailed explanation provided for this check."}
              </p>
            </article>
          );
        })}
      </div>

      {contradictions.length ? (
        <div className="context-contradictions">
          <p>Key contradictions</p>
          <ul>
            {contradictions.map((item, index) => (
              <li key={`${item}-${index}`}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

export default App;
