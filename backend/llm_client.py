"""
AEGIS-HIA Dual-Provider LLM Client (Groq Primary + Circuit Breaker + Gemini Failover).

Routing priority for ALL tasks (structured + narrative):
  1. Groq: openai/gpt-oss-120b -> openai/gpt-oss-20b -> llama-3.3-70b-versatile
  2. Google Gemini Failover: gemini-3.5-flash-lite -> gemini-4-hydrogen

Includes a 60-second per-model circuit breaker so any model that times out or throws 503
is skipped immediately without stalling the live demo.
"""
import json
import logging
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import groq as groq_sdk
from groq import Groq
import httpx

load_dotenv()
log = logging.getLogger("aegis.llm")

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
GEMINI_OPENAI_URL = os.getenv(
    "GEMINI_OPENAI_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
)


class LLMUnavailable(RuntimeError):
    """Raised when all configured providers/models fail or are in cooldown."""


class _ModelError(Exception):
    """Internal: one model failed."""


def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class UnifiedLLMClient:
    def __init__(self):
        # Groq models (Primary for ALL agents including Chronicle)
        self.groq_primary = os.getenv("GROQ_MODEL_PRIMARY", "openai/gpt-oss-120b")
        self.groq_fallback = os.getenv("GROQ_MODEL_FALLBACK", "openai/gpt-oss-20b")
        self.groq_tertiary = os.getenv("GROQ_MODEL_TERTIARY", "llama-3.3-70b-versatile")
        self.max_completion_tokens = int(os.getenv("GROQ_MAX_COMPLETION_TOKENS", "4096"))
        self.reasoning_effort = os.getenv("GROQ_REASONING_EFFORT", "low")
        self.reasoning_format = os.getenv("GROQ_REASONING_FORMAT", "hidden")

        # Google Gemini models (Secondary cloud failover)
        self.gemini_primary = os.getenv("GEMINI_MODEL_PRIMARY", "gemini-3.5-flash-lite")
        self.gemini_fallback = os.getenv("GEMINI_MODEL_FALLBACK", "gemini-4-hydrogen")

        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", "1"))
        self.timeout_s = float(os.getenv("LLM_TIMEOUT_S", "14"))
        self.cooldown_s = float(os.getenv("LLM_CIRCUIT_COOLDOWN_S", "60"))

        self._level: Dict[str, int] = {}
        self._cooldown_until: Dict[str, float] = {}

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

        self.groq = Groq(api_key=groq_key, timeout=self.timeout_s, max_retries=0) if groq_key else None
        self.gemini_key = gemini_key or None
        self._http = httpx.Client(timeout=self.timeout_s) if self.gemini_key else None

        self.groq_configured = bool(self.groq)
        self.gemini_configured = bool(self.gemini_key)
        self.configured = self.groq_configured or self.gemini_configured

        self.provider = "groq+gemini" if (self.groq_configured and self.gemini_configured) else (
            "groq" if self.groq_configured else ("gemini" if self.gemini_configured else "offline-fallback")
        )
        self.active_model = self.groq_primary if self.groq_configured else self.gemini_primary

    # ------------------------------------------------------------------ circuit breaker & helpers
    def _is_cooling_down(self, key: str) -> bool:
        until = self._cooldown_until.get(key, 0.0)
        if until > time.monotonic():
            return True
        if key in self._cooldown_until:
            self._cooldown_until.pop(key, None)
        return False

    def _trip_circuit(self, key: str, reason: str) -> None:
        self._cooldown_until[key] = time.monotonic() + self.cooldown_s
        log.warning("Circuit breaker tripped for %s for %.0fs (%s)", key, self.cooldown_s, reason)

    def _extra_groq_params(self, model_id: str, level: int) -> Dict[str, Any]:
        # Only gpt-oss models accept reasoning_effort / reasoning_format on Groq
        if "gpt-oss" not in model_id:
            return {}
        params: Dict[str, Any] = {}
        if level <= 1 and self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        if level == 0 and self.reasoning_format:
            params["reasoning_format"] = self.reasoning_format
        return params

    @staticmethod
    def _retry_after(headers: Any) -> Optional[float]:
        if not headers:
            return None
        val = headers.get("retry-after") or headers.get("Retry-After")
        try:
            return float(val) if val else None
        except (TypeError, ValueError):
            return None

    def _sleep_backoff(self, attempt: int, label: str, retry_after: Optional[float] = None) -> None:
        delay = min(4.0, 0.6 * (2 ** attempt)) + random.uniform(0.0, 0.25)
        if retry_after:
            delay = min(5.0, max(delay, retry_after))
        log.warning("%s transient error; retry %d in %.1fs", label, attempt + 1, delay)
        time.sleep(delay)

    def _call_groq(self, model_id: str, system_prompt: str, user_prompt: str, temperature: float, json_mode: bool) -> str:
        if not self.groq:
            raise _ModelError("Groq not configured")
        attempt = 0
        while True:
            level = self._level.get(model_id, 0)
            kwargs: Dict[str, Any] = {
                "model": model_id,
                "temperature": temperature,
                "max_completion_tokens": self.max_completion_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                **self._extra_groq_params(model_id, level),
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self.groq.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                text = (choice.message.content or "").strip()
                if getattr(choice, "finish_reason", None) == "length":
                    raise _ModelError("output truncated (finish_reason=length)")
                if not text:
                    raise _ModelError("empty completion")
                return text
            except groq_sdk.BadRequestError as e:
                if level < 2 and "reasoning" in str(e).lower():
                    self._level[model_id] = level + 1
                    continue
                raise _ModelError(f"400 bad request: {e}")
            except groq_sdk.APIStatusError as e:
                code = getattr(e, "status_code", None)
                if code in RETRYABLE_STATUS and attempt < self.max_retries:
                    ra = self._retry_after(getattr(getattr(e, "response", None), "headers", None))
                    self._sleep_backoff(attempt, f"Groq/{model_id}", ra)
                    attempt += 1
                    continue
                if code in {502, 503, 504}:
                    self._trip_circuit(f"groq:{model_id}", f"HTTP {code}")
                raise _ModelError(f"HTTP {code}: {e}")
            except groq_sdk.APIConnectionError as e:
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt, f"Groq/{model_id}")
                    attempt += 1
                    continue
                self._trip_circuit(f"groq:{model_id}", "timeout/connection")
                raise _ModelError(f"connection error: {e}")

    def _call_gemini(self, model_id: str, system_prompt: str, user_prompt: str, temperature: float, json_mode: bool) -> str:
        if not self._http or not self.gemini_key:
            raise _ModelError("Gemini not configured")
        attempt = 0
        headers = {
            "Authorization": f"Bearer {self.gemini_key}",
            "Content-Type": "application/json",
        }
        while True:
            payload: Dict[str, Any] = {
                "model": model_id,
                "temperature": temperature,
                "max_tokens": self.max_completion_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = self._http.post(GEMINI_OPENAI_URL, headers=headers, json=payload)
                if resp.status_code in RETRYABLE_STATUS:
                    if attempt < self.max_retries:
                        ra = self._retry_after(resp.headers)
                        self._sleep_backoff(attempt, f"Gemini/{model_id}", ra)
                        attempt += 1
                        continue
                    if resp.status_code in {502, 503, 504}:
                        self._trip_circuit(f"gemini:{model_id}", f"HTTP {resp.status_code}")
                    raise _ModelError(f"HTTP {resp.status_code}: {resp.text[:160]}")
                if resp.status_code >= 400:
                    raise _ModelError(f"HTTP {resp.status_code}: {resp.text[:160]}")
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                text = ((choice.get("message") or {}).get("content") or "").strip()
                if choice.get("finish_reason") == "length":
                    raise _ModelError("output truncated (finish_reason=length)")
                if not text:
                    raise _ModelError("empty completion")
                return text
            except httpx.RequestError as e:
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt, f"Gemini/{model_id}")
                    attempt += 1
                    continue
                self._trip_circuit(f"gemini:{model_id}", "timeout/connection")
                raise _ModelError(f"connection error: {e}")

    def _route_chain(self) -> List[Tuple[str, str]]:
        chain: List[Tuple[str, str]] = []
        if self.groq_configured:
            for m in dict.fromkeys([self.groq_primary, self.groq_fallback, self.groq_tertiary]):
                if m:
                    chain.append(("groq", m))
        if self.gemini_configured:
            for m in dict.fromkeys([self.gemini_primary, self.gemini_fallback]):
                if m:
                    chain.append(("gemini", m))
        return chain

    # ------------------------------------------------------------------ public API
    def call_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        task: str = "structured",
    ) -> str:
        chain = self._route_chain()
        if not chain:
            raise LLMUnavailable("No cloud API keys configured; using local fallback engine.")
        last: Optional[Exception] = None
        for provider, model_id in chain:
            ckey = f"{provider}:{model_id}"
            if self._is_cooling_down(ckey):
                continue
            try:
                if provider == "groq":
                    text = self._call_groq(model_id, system_prompt, user_prompt, temperature, json_mode)
                else:
                    text = self._call_gemini(model_id, system_prompt, user_prompt, temperature, json_mode)
                self.active_model = ckey
                return text
            except _ModelError as e:
                log.warning("[LLMClient:%s] failed: %s", ckey, e)
                last = e
        raise LLMUnavailable(f"All cloud models failed or cooling down: {last}")

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        task: str = "structured",
    ) -> Dict[str, Any]:
        sys_prompt = (
            system_prompt
            + "\n\nCRITICAL: Return ONLY one valid JSON object. No markdown, no commentary. Keep string values concise."
        )
        raw = ""
        for attempt in range(2):
            prompt = user_prompt if attempt == 0 else (
                user_prompt + "\n\nYour previous reply was not valid JSON. Reply again with ONLY the JSON object."
            )
            raw = self.call_text(sys_prompt, prompt, temperature=temperature, json_mode=True, task=task)
            obj = _extract_json(raw)
            if obj is not None:
                return obj
        raise LLMUnavailable(f"LLM did not return valid JSON:\n{raw[:300]}")