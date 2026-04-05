from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # HuggingFace API
    hf_api_url: str = "https://router.huggingface.co/v1/chat/completions"
    hf_api_key: str
    hf_model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    
    # Application
    app_name: str = "Authorship Verification API"
    app_version: str = "1.0.0"
    max_tokens: int = 300
    temperature: float = 0.2
    
    class Config:
        env_file = ".env"
        case_sensitive = True

@lru_cache()
def get_settings() -> Settings:
    return Settings()