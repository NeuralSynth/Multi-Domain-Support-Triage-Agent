import os
import re
import sys
import json
import time
import hashlib
import threading
from pathlib import Path
from openai import OpenAI
from config import LLM_TIMEOUT_LOCAL, LLM_TIMEOUT_HOSTED, LLM_MAX_RETRIES

# Load .env so this module works whether imported via main.py or standalone
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=False)
except ImportError:
    pass  # dotenv not installed; rely on environment variables being set externally


class LLMClient:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "ollama")
        self.model = os.getenv("LLM_MODEL")  # must match `ollama list` output exactly
        self.client = self._init_client()
        self.usage = {}  # stage -> {calls, input_tokens, output_tokens, seconds}
        self._usage_lock = threading.Lock()

    def _init_client(self):
        hosted = {"timeout": LLM_TIMEOUT_HOSTED, "max_retries": LLM_MAX_RETRIES}
        if self.provider == "ollama":
            return OpenAI(
                base_url=os.getenv("LOCAL_LLM_URL", "http://localhost:11434/v1"),
                api_key=os.getenv("LOCAL_LLM_KEY", "ollama"),  # required by openai lib, value ignored by ollama
                timeout=LLM_TIMEOUT_LOCAL,
                max_retries=LLM_MAX_RETRIES,
            )
        elif self.provider == "groq":
            from groq import Groq
            return Groq(api_key=os.getenv("GROQ_API_KEY"), **hosted)
        elif self.provider == "anthropic":
            import anthropic
            return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), **hosted)
        elif self.provider == "openai":
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"), **hosted)
        elif self.provider == "gemini":
            from google import genai
            return genai.Client(
                api_key=os.getenv("GOOGLE_API_KEY"),
                http_options={
                    "timeout": LLM_TIMEOUT_HOSTED * 1000,  # milliseconds
                    "retry_options": {"attempts": LLM_MAX_RETRIES + 1},  # includes the first try
                },
            )
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

    def complete(self, system: str, user: str) -> str:
        """Run one completion and record its calls, tokens and duration."""
        # The calling module (safety, classifier, escalation, generator) is the stage.
        stage = sys._getframe(1).f_globals.get("__name__", "unknown")
        tokens_in = tokens_out = 0
        started = time.perf_counter()
        try:
            text, tokens_in, tokens_out = self._complete(system, user)
            return text
        finally:
            seconds = time.perf_counter() - started
            with self._usage_lock:
                stats = self.usage.setdefault(
                    stage, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0})
                stats["calls"] += 1
                stats["input_tokens"] += tokens_in or 0
                stats["output_tokens"] += tokens_out or 0
                stats["seconds"] += seconds

    def usage_summary(self) -> str:
        """Per-stage table for this process. SDK-internal retries count as one call."""
        lines = [f"{'LLM stage':<12}{'calls':>7}{'tokens in':>12}{'tokens out':>12}{'avg s':>8}"]
        for stage, s in sorted(self.usage.items()):
            lines.append(f"{stage:<12}{s['calls']:>7}{s['input_tokens']:>12}"
                         f"{s['output_tokens']:>12}{s['seconds'] / s['calls']:>8.2f}")
        lines.append(f"{'total':<12}" + "".join(
            f"{sum(s[k] for s in self.usage.values()):>{w}}"
            for k, w in (("calls", 7), ("input_tokens", 12), ("output_tokens", 12))))
        return "\n".join(lines)

    def _complete(self, system: str, user: str) -> tuple[str, int, int]:
        """Return (text, input_tokens, output_tokens)."""
        if self.provider in ("ollama", "groq", "openai"):
            # Prompt caching is automatic for the OpenAI-shaped providers:
            #   - openai: caches prefixes >=1024 tokens on gpt-4o / gpt-4o-mini
            #     / o-series. Passing prompt_cache_key (a stable hash of the
            #     system prompt) gives the load balancer a consistent routing
            #     key so cache hits don't bounce across backend servers.
            #   - groq: server-side automatic prefix caching on supported
            #     models; no API parameter to tune.
            #   - ollama: llama.cpp KV cache reuses the system prefix as long
            #     as the model stays loaded; no API knob in OpenAI-compat.
            # prompt_cache_key is OpenAI-only — it's sent via extra_body so
            # this stays compatible with older openai SDK versions, and only
            # for the openai provider since Groq/Ollama may reject unknown
            # body fields.
            kwargs = {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if self.provider == "openai":
                kwargs["extra_body"] = {"prompt_cache_key": _cache_key_for(system)}
            response = self.client.chat.completions.create(**kwargs)
            usage = response.usage
            return (
                response.choices[0].message.content.strip(),
                usage.prompt_tokens if usage else 0,
                usage.completion_tokens if usage else 0,
            )
        elif self.provider == "anthropic":
            # Prompt caching: the five system prompts (safety, classifier,
            # escalation, generator-normal, generator-escalate) are static
            # across every ticket, so we mark the system block with
            # cache_control so Anthropic serves it from the prompt cache after
            # the first call (lower TTFT, ~90% lower cost on cached tokens).
            # If the prompt is below the model's minimum cacheable size,
            # cache_control is silently ignored — harmless. Other providers
            # cache implicitly (Ollama KV cache) or automatically (OpenAI /
            # Groq server-side prefix cache), so no change is needed there.
            message = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                temperature=0,
                system=[{
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": user}],
            )
            usage = message.usage
            return (
                message.content[0].text.strip(),
                usage.input_tokens + (usage.cache_creation_input_tokens or 0)
                + (usage.cache_read_input_tokens or 0),
                usage.output_tokens,
            )
        elif self.provider == "gemini":
            # Prompt caching: Gemini supports implicit caching on 2.5+ models
            # (Flash / Pro) for prefixes above the model's minimum size — no
            # API parameter required, the platform detects and reuses cached
            # prefixes automatically. Explicit caching via client.caches.create
            # exists for heavier reuse patterns but is overkill here.
            response = self.client.models.generate_content(
                model=self.model,
                contents=user,
                config={
                    "system_instruction": system,
                    "temperature": 0,
                },
            )
            usage = response.usage_metadata
            return (
                (response.text or "").strip(),
                (usage.prompt_token_count or 0) if usage else 0,
                ((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)) if usage else 0,
            )
        else:
            raise ValueError(f"Unknown provider: {self.provider}")


def _cache_key_for(system: str) -> str:
    """Stable 16-char hex key derived from the system prompt. Two calls with
    the same system prompt share a key, which helps OpenAI route them to the
    same backend so the cached prefix is hit reliably."""
    return hashlib.sha256(system.encode("utf-8")).hexdigest()[:16]


def _extract_json_object(text: str) -> str | None:
    """Return the first balanced {...} span, ignoring braces inside strings,
    or None if there is no balanced object. Lets us tolerate preamble/suffix
    prose around the JSON (e.g. "Sure! {...}") that weaker models add."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def clean_json_response(text: str) -> str:
    """Strip thinking tags and Markdown fences, then isolate the JSON object."""
    # Remove <think>...</think> blocks (Qwen3 chain-of-thought)
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # If wrapped in a Markdown code fence, take its contents
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    text = text.strip()
    # Tolerate preamble/suffix prose around the object
    extracted = _extract_json_object(text)
    return extracted if extracted is not None else text


llm = LLMClient()  # singleton — import this everywhere
