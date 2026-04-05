from __future__ import annotations

from pydantic import BaseModel, Field

class TextAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text content to analyze")
