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

function isSkippedOptionalCheck(checkId, block) {
  if (!block || typeof block !== "object") return false;

  const explanation = String(block.explanation || "").trim().toLowerCase();

  if (checkId === "location") {
    return explanation.includes("not evaluated: claimed location not provided");
  }

  if (checkId === "time") {
    return explanation.includes("not evaluated: claimed date not provided");
  }

  return false;
}

export function ResultCard({ title, confidence, explanation, details }) {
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

export function MediaResultCard({ result, confidence, file }) {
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

export function ContextResultCard({ result }) {
  const confidence = toPercent(result?.consistency_score);
  const verdict = String(result?.verdict || "Indefini").replaceAll("_", " ").toUpperCase();
  const clipPercent = toPercent(result?.clip_similarity_score);

  const checks = [
    { id: "event", label: "Event", block: result?.comparison?.event_match },
    { id: "location", label: "Location", block: result?.comparison?.location_match },
    { id: "time", label: "Time", block: result?.comparison?.time_match },
  ];
  const visibleChecks = checks.filter((check) => !isSkippedOptionalCheck(check.id, check.block));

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

      {visibleChecks.length ? (
        <div className="context-check-grid">
          {visibleChecks.map((check) => {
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
      ) : null}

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
