# System Architecture Diagram

## High-Level Architecture

```mermaid
flowchart LR
  %% Clients
  U[End User]
  FE[Frontend Web App\nVite + React\nPort 5173]
  EXT[Chrome Extension\nDetectify]
  API_CLIENT[Manual/API Clients\nPostman / scripts]

  %% Orchestration
  ORCH[start_all_backends.ps1\nstop_all_backends.ps1]

  %% Core backends
  AUTH[Backend Auth Service\nFastAPI\nPort 8000\n/analyze/text\n/analyze/file]
  CTX[Backend Context Service\nFastAPI\nPort 8001\n/analyze]
  SRC[Backend Source Service\nFastAPI\nPort 8002\n/verify]

  %% Context internals
  subgraph CTX_PIPE[Context Pipeline Internals]
    IMG[image_analyzer\nGemini vision]
    TXT[text_analyzer\nfast local or Gemini]
    CMP[comparator\nconsistency scoring]
    CLIP[clip_similarity\nlocal CLIP model]
    REV[reverse_search\noptional]
    REF[reference_dataset\noptional]
    EXP[explainer\nlocal fallback or Gemini]
    CAC[request cache + stage timeouts\nperformance metadata]
  end

  %% Assets and external services
  MODELS[Local Model Assets\nbackend/assets/*]
  HF[Hugging Face Models / APIs]
  GEM[Google Gemini API]
  WEB[Web Search Providers\nDuckDuckGo + GDELT + RSS]
  HOOK[Website Visit Webhook\nlocalhost:5678]

  %% User flows
  U --> FE
  U --> EXT
  U --> API_CLIENT

  %% App to backend flows
  FE -->|text + file authenticity| AUTH
  FE -->|context consistency| CTX
  FE -->|source style check| SRC

  EXT -->|selected text/image/video| AUTH
  EXT -->|website URL event| HOOK

  API_CLIENT --> AUTH
  API_CLIENT --> CTX
  API_CLIENT --> SRC

  %% Service startup
  ORCH --> AUTH
  ORCH --> CTX
  ORCH --> SRC

  %% Backend dependencies
  AUTH --> MODELS
  AUTH --> HF

  CTX --> IMG
  CTX --> TXT
  CTX --> CMP
  CTX --> CLIP
  CTX --> REV
  CTX --> REF
  CTX --> EXP
  CTX --> CAC

  IMG --> GEM
  TXT --> GEM
  CMP --> GEM
  EXP --> GEM

  REV --> WEB
  REF --> WEB

  SRC --> HF
```

## How The Architecture Works

1. The platform exposes two user channels:
   - A web UI (React frontend) for full workflows.
   - A Chrome extension for quick checks directly on web pages.

2. Three independent FastAPI services separate responsibilities:
   - Port 8000: multimodal authenticity (text/file AI detection).
   - Port 8001: context verification pipeline (image + caption consistency).
   - Port 8002: authorship/source-style verification.

3. The frontend routes each feature to the correct backend:
   - Text/file authenticity goes to 8000.
   - Context verification goes to 8001.
   - Source comparison goes to 8002.

4. The context backend is pipeline-based:
   - It combines image analysis, claim extraction, comparator logic, CLIP similarity, optional reverse search/reference checks, and explanation generation.
   - It now includes request caching and stage timeouts to improve latency and resilience.

5. External AI/search dependencies are isolated behind modules:
   - Gemini is used by selected context-analysis stages.
   - Web search providers are used for optional reverse/reference evidence.
   - Hugging Face is used by authenticity and source services.

6. Operationally, all three services can be started/stopped together using the root PowerShell orchestration scripts.

## Why This Design Is Good

- Separation of concerns: each backend has one clear domain.
- Independent scaling: heavy services can be tuned separately.
- Fault isolation: one backend failing does not fully stop the platform.
- Flexibility: extension and web app share core APIs but support different user journeys.
- Performance controls: context backend can trade depth vs speed via env flags.
