from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from config import get_settings, Settings
from schemas import (
    AuthorshipRequest, AuthorshipResponse, ErrorResponse
)
from services.llm_client import llm_client

# ─── Lifecycle ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: validation de la config
    settings = get_settings()
    if not settings.hf_api_key.startswith("hf_"):
        print("⚠️ Warning: HF API key format may be invalid")
    print(f"✅ {settings.app_name} v{settings.app_version} started")
    yield
    # Shutdown: nettoyage si nécessaire
    print("👋 Application shutting down...")

# ─── App Initialization ──────────────────────────────────────────────────────
settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="API de vérification d'authorship par analyse stylistique via LLM",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS (ajuster selon vos besoins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 🔒 À restreindre en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    """Endpoint de santé"""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "healthy",
        "docs": "/docs"
    }

@app.post(
    "/verify",
    response_model=AuthorshipResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    tags=["Authorship"]
)
async def verify_authorship(
    request: AuthorshipRequest,
    settings: Settings = Depends(get_settings)
) -> AuthorshipResponse:
    """
    Vérifie si deux textes ont été écrits par le même auteur.
    
    - **article_1**: Premier texte (min. 10 caractères)
    - **article_2**: Deuxième texte (min. 10 caractères)  
    - **focus_on_style_only**: Si True, ignore les différences de sujet
    """
    try:
        result = llm_client.verify_authorship(
            article_1=request.article_1,
            article_2=request.article_2,
            style_only=request.focus_on_style_only
        )
        return AuthorshipResponse(**result)
        
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    except Exception as e:
        # Log l'erreur ici en production (ex: structlog, sentry...)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during verification"
        )

@app.get("/models", tags=["Info"])
async def get_model_info():
    """Retourne les informations du modèle utilisé"""
    return {
        "model": settings.hf_model,
        "max_tokens": settings.max_tokens,
        "temperature": settings.temperature
    }

@app.post(
    "/report",
    tags=["Reports"]
)
async def generate_report(
    request_body: dict
):
    """
    Endpoint factice qui retourne simplement le corps de la requête.
    """
    return request_body

# ─── Error Handlers ──────────────────────────────────────────────────────────

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "Request failed", "detail": exc.detail}
    )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )