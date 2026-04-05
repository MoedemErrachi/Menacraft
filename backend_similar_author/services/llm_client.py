import json
import requests
from typing import Dict, Any
from config import get_settings

settings = get_settings()

class LLMAuthorshipClient:
    def __init__(self):
        self.api_url = settings.hf_api_url
        self.headers = {
            "Authorization": f"Bearer {settings.hf_api_key}",
            "Content-Type": "application/json"
        }
        self.model = settings.hf_model

    def _build_prompts(self, article_1: str, article_2: str, style_only: bool = True) -> tuple[str, str]:
        system_prompt = (
            "You are an authorship verification expert. "
            "Respond ONLY with a valid JSON object — no explanation, no markdown, no extra text. "
            'Format: {"analysis": "your reasoning", "answer": true or false, "confidence": 0.85}'
        )

        style_instruction = "Focus on writing style only (ignore topic differences). " if style_only else ""
        
        user_prompt = f"""{style_instruction}Verify if the two texts below were written by the same author.

Text 1:
{article_1}

Text 2:
{article_2}"""
        return system_prompt, user_prompt

    def _extract_json(self, text: str) -> Dict[str, Any]:
        """Extrait le JSON d'une réponse potentiellement bruitée"""
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
        raise ValueError("No valid JSON found in response")

    def verify_authorship(self, article_1: str, article_2: str, style_only: bool = True) -> Dict[str, Any]:
        system_prompt, user_prompt = self._build_prompts(article_1, article_2, style_only)
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature
        }

        try:
            response = requests.post(
                self.api_url, 
                headers=self.headers, 
                json=payload, 
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            generated_text = data["choices"][0]["message"]["content"].strip()
            result = self._extract_json(generated_text)
            
            return {
                "same_author": bool(result.get("answer", False)),
                "analysis": str(result.get("analysis", "No analysis provided")),
                "confidence": result.get("confidence")
            }

        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 401:
                raise RuntimeError("Invalid HuggingFace API key")
            raise RuntimeError(f"HTTP error {e.response.status_code if e.response else 'unknown'}: {e}")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse LLM response as JSON: {e}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error during authorship verification: {e}")

# Instance singleton pour réutilisation
llm_client = LLMAuthorshipClient()