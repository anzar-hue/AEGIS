import json
import os
import re
from typing import Any, Dict
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


class UnifiedLLMClient:
    """
    Groq-first LLM client with automatic fast-model fallback (70B -> 8B)
    and strict JSON extraction for the 4-Agent AgenticX council.
    """

    def __init__(self):
        self.provider = "groq"
        self.primary_model = os.getenv("GROQ_MODEL_PRIMARY", "openai/gpt-oss-120b")
        self.fallback_model = os.getenv("GROQ_MODEL_FALLBACK", "openai/gpt-oss-20b")
        self.active_model = self.primary_model

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in backend/.env")
        self.groq = Groq(api_key=api_key)

    def call_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        last_err = None
        for model_id in [self.primary_model, self.fallback_model]:
            try:
                kwargs = {
                    "model": model_id,
                    "temperature": temperature,
                    "max_tokens": 4096,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}

                response = self.groq.chat.completions.create(**kwargs)
                self.active_model = model_id
                return (response.choices[0].message.content or "").strip()
            except Exception as e:
                print(f"[GroqClient] {model_id} failed: {e}")
                last_err = e
                continue

        raise RuntimeError(f"All Groq models failed: {last_err}")

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        raw = self.call_text(
            system_prompt=system_prompt + "\n\nCRITICAL: Return ONLY valid JSON. Keep string values concise.",
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                return json.loads(match.group(0))
            raise ValueError(f"LLM did not return valid JSON:\n{raw}")