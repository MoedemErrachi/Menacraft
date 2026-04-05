# Backend Service

Independent FastAPI backend for multimodal authenticity detection.

## Structure

- `app/main.py` - FastAPI app and API routes
- `app/config.py` - default paths and runtime configuration
- `app/schemas.py` - request schemas
- `app/pipeline.py` - preprocessing + detector orchestration
- `app/hf_detectors.py` - image/audio/video model wrappers
- `app/splitter.py` - PDF extraction and chunking helpers
- `assets/detectify/` - Detectify repo and checkpoints
- `assets/Real-vs-AI-Image-Detector/` - Keira CNN weights
- `assets/bert_ai_detector/` - local BERT model folder
- `fastapi_backend.py` - compatibility launcher entrypoint
- `requirements.txt` - backend dependencies

## Run

From the `backend` folder:

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open:

- `http://127.0.0.1:8000/docs`

## Defaults

The backend now uses only backend-internal model paths:

- `backend/assets/detectify`
- `backend/assets/Real-vs-AI-Image-Detector/CNN_model_weight/model_weights.weights.h5`
- `backend/assets/bert_ai_detector`

These paths are immutable at API level and cannot be overridden by request payloads.

## API Input

- `POST /analyze/file` accepts only the uploaded file.
- `POST /analyze/text` accepts only:
	- `text` (string)

## Hugging Face Token

To remove Hub unauthenticated warnings and get higher rate limits:

1. Copy `.env.example` to `.env` inside `backend/`.
2. Set `HF_TOKEN` in `backend/.env`.
3. Restart the backend server.

Example:

```env
HF_TOKEN=hf_your_token_here
```
