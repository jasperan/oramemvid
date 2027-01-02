import json
from abc import ABC, abstractmethod
import httpx
from oramemvid.config import Settings
from oramemvid.errors import LLMReplyError, ServiceUnavailableError

EXTRACTION_PROMPT = """Extract structured memory cards from the following text.
Return a JSON array of objects with these fields:
- entity: the subject (person, thing, concept)
- slot: the relationship or attribute
- value: the specific information
- kind: one of Fact, Preference, Event, Profile, Relationship, Goal
- confidence: 0.0 to 1.0

Return ONLY the JSON array, no other text. If no memories can be extracted, return [].

Text:
{content}"""

MUSE_TIMEOUT = 600.0
MUSE_REASONING_EFFORT = "low"


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, prompt: str) -> str: ...

    def extract_memories(self, content: str) -> list[dict]:
        raw = self.complete(EXTRACTION_PROMPT.format(content=content))
        try:
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                cleaned = cleaned.rsplit("```", 1)[0]
            cards = json.loads(cleaned)
            if not isinstance(cards, list):
                return []
            return cards
        except (json.JSONDecodeError, IndexError):
            return []


class OllamaLLM(LLMProvider):
    def __init__(self, ollama_url: str, model: str):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model

    def complete(self, prompt: str) -> str:
        resp = httpx.post(
            f"{self.ollama_url}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False},
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()["response"]


class MuseLLM(LLMProvider):
    """Muse-Glimmer through its OpenAI-compatible chat completions server."""

    def __init__(self, base_url: str, model: str, max_tokens: int = 4096):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.max_tokens,
                    "reasoning_effort": MUSE_REASONING_EFFORT,
                    "stream": False,
                },
                timeout=MUSE_TIMEOUT,
            )
        except httpx.HTTPError as exc:
            raise ServiceUnavailableError(
                f"Muse-Glimmer request failed: {exc}. "
                "Check that its server is running and that ORAMEMVID_MUSE_BASE_URL points to it."
            ) from exc
        if resp.status_code >= 400:
            raise ServiceUnavailableError(
                f"Muse-Glimmer request failed with HTTP {resp.status_code}: "
                f"{resp.text.strip()[:500]}"
            )
        try:
            choice = resp.json()["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMReplyError("Muse-Glimmer returned a reply with no choices.") from exc
        content = choice.get("message", {}).get("content")
        if content:
            return content
        if choice.get("finish_reason") == "length":
            raise LLMReplyError(
                f"Muse-Glimmer used all {self.max_tokens} tokens on reasoning and returned no answer. "
                "Raise ORAMEMVID_MUSE_MAX_TOKENS or shorten the prompt."
            )
        raise LLMReplyError("Muse-Glimmer returned an empty answer.")


def get_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "muse":
        return MuseLLM(
            base_url=settings.muse_base_url,
            model=settings.muse_model,
            max_tokens=settings.muse_max_tokens,
        )
    return OllamaLLM(ollama_url=settings.ollama_url, model=settings.ollama_model)
