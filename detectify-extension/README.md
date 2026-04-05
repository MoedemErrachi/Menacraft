# Detectify Chrome Extension

Analyze selected text or right-clicked images using your FastAPI Detectify backend.

## Features
- Right-click any **selected text** → "🔍 Analyze selected text" → calls `/analyze/text`
- Right-click any **image** → "🔍 Analyze this image" → calls `/analyze/file`
- Beautiful dark overlay panel shows the result (AI / Human verdict, confidence bar, all fields)
- Settings popup to configure your backend URL and model parameters
- "Test" button to verify your backend is reachable

## Installation

1. Open Chrome and go to `chrome://extensions`
2. Enable **Developer Mode** (top-right toggle)
3. Click **Load unpacked**
4. Select this folder (`detectify-extension/`)
5. The extension icon appears in your toolbar

## Configuration

Click the extension icon (🔍) to open Settings:

| Setting | Description | Default |
|---|---|---|
| Server URL | Your FastAPI backend URL | `http://localhost:8000` |
| Detectify Root | `detectify_root` form param | *(empty = backend default)* |
| Keira CNN Weights | `keira_cnn_weights` form param | *(empty = backend default)* |
| Text BERT Dir | `text_bert_dir` form param | *(empty = backend default)* |
| Sequence | `detectify_sequence` | `1` |
| Chunk Size | `pdf_chunk_size` | `500` |

## CORS — Required on your FastAPI backend

Add this to your `main.py` so the extension can reach your API:

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # or ["chrome-extension://*"]
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## Result Display

The overlay panel auto-detects common result fields:
- `ai_generated` (bool) → shows AI 🤖 or Human ✅ verdict
- `label` / `prediction` (string "AI" or "Human") → same
- `confidence` / `score` / `probability` (float 0–1) → animated confidence bar
- All other fields are listed as key-value rows
- "Show raw JSON" toggle for full response

## File Structure

```
detectify-extension/
├── manifest.json       # Extension config
├── background.js       # Context menus + API calls
├── content.js          # Injects overlay into pages
├── content.css         # Overlay styles
├── popup.html          # Settings UI
├── popup.js            # Settings logic
└── icons/
    ├── icon16.png
    ├── icon48.png
    └── icon128.png
```
