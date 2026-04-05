from pydantic import BaseModel, Field, field_validator
from typing import Optional

class AuthorshipRequest(BaseModel):
    article_1: str = Field(..., min_length=10, max_length=10000, description="Premier texte à analyser")
    article_2: str = Field(..., min_length=10, max_length=10000, description="Deuxième texte à analyser")
    focus_on_style_only: bool = Field(default=True, description="Ignorer les différences de sujet")

    @field_validator('article_1', 'article_2')
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()

class AuthorshipResponse(BaseModel):
    same_author: bool = Field(..., description="Résultat : les textes sont-ils du même auteur ?")
    analysis: str = Field(..., description="Raisonnement de l'IA")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Niveau de confiance (optionnel)")

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

