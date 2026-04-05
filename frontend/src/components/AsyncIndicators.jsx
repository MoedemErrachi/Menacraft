export function ProcessToast({ message }) {
  if (!message) return null;

  return (
    <div className="process-toast" role="status" aria-live="polite" aria-busy="true">
      <div className="process-toast-card">
        <div className="process-spinner" aria-hidden="true" />
        <p className="process-title">Processing</p>
        <span className="process-message">{message}</span>
        <p className="process-subline">
          Please wait
          <span className="process-dots" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
        </p>
      </div>
    </div>
  );
}

export function InlineLoader({ message }) {
  return (
    <div className="inline-loader" role="status" aria-live="polite">
      <span className="inline-loader-spinner" aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}
