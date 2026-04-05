# عينك ميزانك Frontend

Frontend React (Vite) for the 3-axis authenticity system:

- Axis 1: Authenticity (`/analyze/file`, `/analyze/text`)
- Axis 2: Context consistency (`/analyze`)
- Axis 3: Source credibility (`/verify`)

## Prerequisites

- Node.js 18+
- The 3 backends running (default ports: `8000`, `8001`, `8002`)

## Setup

1. Install dependencies:

	```bash
	npm install
	```

2. Copy environment variables:

	```bash
	copy .env.example .env
	```

3. Start development server:

	```bash
	npm run dev
	```

4. Open the local URL shown by Vite (usually `http://localhost:5173`).

## Environment Variables

Defined in `.env`:

- `VITE_AUTH_API`: URL of authenticity backend (default `http://localhost:8000`)
- `VITE_CONTEXT_API`: URL of context backend (default `http://localhost:8001`)
- `VITE_SOURCE_API`: URL of source-credibility backend (default `http://localhost:8002`)
- `VITE_SOURCE_WEBHOOK`: URL verifier webhook endpoint (default `http://localhost:5678/webhook-test/analyze-source`)

## Build

```bash
npm run build
```

The production files are generated in `dist/`.
