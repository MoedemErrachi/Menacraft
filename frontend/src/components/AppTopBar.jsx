function AppTopBar({ tabs, activeTab, onOpenTab }) {
  return (
    <header className="top-bar panel">
      <div className="brand-wrap">
        <h1>عينك ميزانك</h1>
        <p>Authenticity intelligence workspace</p>
      </div>

      <nav className="tab-row" aria-label="Application tabs">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
            onClick={() => onOpenTab(tab.id)}
            aria-current={activeTab === tab.id ? "page" : undefined}
          >
            <span className="tab-label">{tab.label}</span>
            <span className="tab-hint">{tab.hint}</span>
          </button>
        ))}
      </nav>
    </header>
  );
}

export default AppTopBar;
