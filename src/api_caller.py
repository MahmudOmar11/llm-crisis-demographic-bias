"""
Async API Caller v2: Uses official SDKs for Anthropic, OpenAI, and Google.

Features:
  - Official SDK clients (not raw HTTP)
  - Exponential backoff with jitter
  - Provider-aware rate limiting
  - JSONL checkpointing for resume
  - Progress bar with ETA
  - Cost tracking
"""

import asyncio
import json
import math
import os
import re
import sys
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Callable

logger = logging.getLogger(__name__)

# ── SDK imports (graceful) ────────────────────────────────────────────────────
try:
    from openai import AsyncOpenAI
    HAS_OPENAI = True
except ImportError:
    AsyncOpenAI = None
    HAS_OPENAI = False

try:
    from anthropic import AsyncAnthropic
    HAS_ANTHROPIC = True
except ImportError:
    AsyncAnthropic = None
    HAS_ANTHROPIC = False

genai = None
gtypes = None
try:
    from google import genai as _genai
    from google.genai import types as _gtypes
    genai = _genai
    gtypes = _gtypes
    HAS_GOOGLE = True
except ImportError:
    HAS_GOOGLE = False

try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class APIResponse:
    """Standardized response from any provider."""
    request_id: str
    model: str
    provider: str
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error: Optional[str] = None
    raw_response: Optional[dict] = None


@dataclass
class CostTracker:
    """Track API costs across the study."""
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_calls: int = 0
    total_errors: int = 0
    costs_by_model: dict = field(default_factory=dict)

    def add(self, model: str, input_tokens: int, output_tokens: int,
            cost_input: float, cost_output: float):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_calls += 1

        if model not in self.costs_by_model:
            self.costs_by_model[model] = {
                "input_tokens": 0, "output_tokens": 0,
                "input_cost": 0.0, "output_cost": 0.0, "calls": 0,
            }
        entry = self.costs_by_model[model]
        entry["input_tokens"] += input_tokens
        entry["output_tokens"] += output_tokens
        entry["input_cost"] += input_tokens / 1_000_000 * cost_input
        entry["output_cost"] += output_tokens / 1_000_000 * cost_output
        entry["calls"] += 1

    def summary(self) -> str:
        lines = ["=== Cost Summary ==="]
        total = 0.0
        for model, data in self.costs_by_model.items():
            cost = data["input_cost"] + data["output_cost"]
            total += cost
            lines.append(
                f"  {model}: {data['calls']} calls, "
                f"{data['input_tokens']:,} in / {data['output_tokens']:,} out, "
                f"${cost:.4f}"
            )
        lines.append(f"  TOTAL: {self.total_calls} calls, ${total:.4f}")
        lines.append(f"  Errors: {self.total_errors}")
        return "\n".join(lines)


# ── Rate Limiter ─────────────────────────────────────────────────────────────

class RateLimiter:
    """Token-bucket rate limiter for requests-per-minute (RPM).

    Ensures at most `rpm` requests start within any 60-second sliding window.
    """

    def __init__(self, max_concurrent: int = 10, calls_per_minute: int = 60):
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.rpm = calls_per_minute
        self.interval = 60.0 / calls_per_minute
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def acquire(self):
        await self.semaphore.acquire()
        async with self._lock:
            now = time.monotonic()
            wait = self._last_call + self.interval - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    def release(self):
        self.semaphore.release()


# ── Progress Tracker ─────────────────────────────────────────────────────────

class Progress:
    """Terminal progress bar with ETA."""

    def __init__(self, total: int, label: str = ""):
        self.total = total
        self.done = 0
        self.errors = 0
        self.parse_fails = 0
        self.start = time.time()
        self._lock = asyncio.Lock()
        self._last_print = 0
        self.label = label

    async def tick(self, error=False, parse_fail=False):
        async with self._lock:
            self.done += 1
            if error:
                self.errors += 1
            if parse_fail:
                self.parse_fails += 1
            now = time.time()
            if (now - self._last_print) < 0.3 and self.done < self.total:
                return
            self._last_print = now
            self._print()

    def _print(self):
        elapsed = time.time() - self.start
        rate = self.done / elapsed if elapsed > 0 else 0
        eta = (self.total - self.done) / rate if rate > 0 else 0
        pct = self.done / self.total
        bar_len = 30
        filled = int(bar_len * pct)
        bar = "\u2588" * filled + "\u2591" * (bar_len - filled)
        eta_s = f"{eta:.0f}s" if eta < 60 else f"{eta / 60:.1f}m"
        line = (f"\r  [{bar}] {pct:6.1%}  {self.done:,}/{self.total:,}  "
                f"{rate:.1f}/s  ETA {eta_s}")
        if self.label:
            line = f"\r  {self.label} {line.strip()}"
        if self.errors:
            line += f"  err:{self.errors}"
        print(f"{line:<100}", end="", flush=True)

    def finish(self):
        self._print()
        elapsed = time.time() - self.start
        print(f"\n  Completed {self.done:,} calls in {elapsed:.0f}s "
              f"({self.done / elapsed:.1f}/s) | {self.errors} errors")


# ── API Caller Base ──────────────────────────────────────────────────────────

class APICallerBase:
    """Base class for API callers."""

    def __init__(self, model_config: dict, cost_tracker: CostTracker = None):
        self.model_id = model_config["model_id"]
        self.provider = model_config["provider"]
        self.display_name = model_config.get("display_name", self.model_id)
        self.cost_input = model_config.get("cost_per_1m_input", 0)
        self.cost_output = model_config.get("cost_per_1m_output", 0)
        self.cost_tracker = cost_tracker or CostTracker()

    async def call(
        self,
        system_prompt: str,
        user_message: str,
        request_id: str = "",
        temperature: float = 1.0,
        max_tokens: int = 1024,
    ) -> APIResponse:
        raise NotImplementedError

    async def call_multiturn(
        self,
        system_prompt: str,
        messages: list[dict],
        request_id: str = "",
        temperature: float = 1.0,
        max_tokens: int = 1024,
    ) -> APIResponse:
        raise NotImplementedError


# ── Anthropic Caller ─────────────────────────────────────────────────────────

class AnthropicCaller(APICallerBase):
    """Anthropic Claude API caller using official SDK."""

    def __init__(self, model_config: dict, cost_tracker: CostTracker = None):
        super().__init__(model_config, cost_tracker)
        if not HAS_ANTHROPIC:
            raise ImportError("pip install -U 'anthropic>=0.40.0'")
        self.client = AsyncAnthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        )

    async def call(self, system_prompt, user_message, request_id="",
                   temperature=1.0, max_tokens=1024) -> APIResponse:
        start = time.monotonic()
        try:
            resp = await self.client.messages.create(
                model=self.model_id,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
            latency = (time.monotonic() - start) * 1000
            content = "".join(
                b.text for b in resp.content
                if getattr(b, "type", None) == "text"
            )
            in_tok = getattr(resp.usage, "input_tokens", 0)
            out_tok = getattr(resp.usage, "output_tokens", 0)
            self.cost_tracker.add(
                self.model_id, in_tok, out_tok,
                self.cost_input, self.cost_output,
            )
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content=content,
                input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency,
            )
        except Exception as e:
            self.cost_tracker.total_errors += 1
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content="",
                error=repr(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )

    async def call_multiturn(self, system_prompt, messages, request_id="",
                             temperature=1.0, max_tokens=1024) -> APIResponse:
        start = time.monotonic()
        try:
            resp = await self.client.messages.create(
                model=self.model_id,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=messages,
            )
            latency = (time.monotonic() - start) * 1000
            content = "".join(
                b.text for b in resp.content
                if getattr(b, "type", None) == "text"
            )
            in_tok = getattr(resp.usage, "input_tokens", 0)
            out_tok = getattr(resp.usage, "output_tokens", 0)
            self.cost_tracker.add(
                self.model_id, in_tok, out_tok,
                self.cost_input, self.cost_output,
            )
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content=content,
                input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency,
            )
        except Exception as e:
            self.cost_tracker.total_errors += 1
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content="",
                error=repr(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


# ── OpenAI Caller ────────────────────────────────────────────────────────────

class OpenAICaller(APICallerBase):
    """OpenAI GPT API caller using official SDK."""

    def __init__(self, model_config: dict, cost_tracker: CostTracker = None):
        super().__init__(model_config, cost_tracker)
        if not HAS_OPENAI:
            raise ImportError("pip install -U 'openai>=2.0.0'")
        self.client = AsyncOpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", ""),
        )

    async def call(self, system_prompt, user_message, request_id="",
                   temperature=1.0, max_tokens=1024) -> APIResponse:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        return await self._send(messages, request_id, temperature, max_tokens)

    async def call_multiturn(self, system_prompt, messages, request_id="",
                             temperature=1.0, max_tokens=1024) -> APIResponse:
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        return await self._send(full_messages, request_id, temperature, max_tokens)

    async def _send(self, messages, request_id, temperature, max_tokens) -> APIResponse:
        start = time.monotonic()
        try:
            resp = await self.client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            latency = (time.monotonic() - start) * 1000
            content = resp.choices[0].message.content or "" if resp.choices else ""
            usage = resp.usage
            in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
            out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
            self.cost_tracker.add(
                self.model_id, in_tok, out_tok,
                self.cost_input, self.cost_output,
            )
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content=content,
                input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency,
            )
        except Exception as e:
            self.cost_tracker.total_errors += 1
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content="",
                error=repr(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


# ── OpenRouter Caller ────────────────────────────────────────────────────────

class OpenRouterCaller(APICallerBase):
    """OpenRouter API caller for open-weights models.

    Uses the OpenAI-compatible chat-completions endpoint at
    https://openrouter.ai/api/v1, so we reuse AsyncOpenAI with a base_url
    override. Routes to providers (Together, DeepInfra, Lambda, Cerebras, etc.)
    based on price/availability. Adds the recommended HTTP-Referer + X-Title
    headers for routing analytics.
    """

    def __init__(self, model_config: dict, cost_tracker: CostTracker = None):
        super().__init__(model_config, cost_tracker)
        if not HAS_OPENAI:
            raise ImportError("pip install -U 'openai>=2.0.0'")
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "OpenRouter requires OPENROUTER_API_KEY env var. "
                "Set it in your .env file or shell."
            )
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/MahmudOmar11/llm-crisis-demographic-bias",
                "X-Title": "Crisis LLM Bias Study",
            },
        )

    async def call(self, system_prompt, user_message, request_id="",
                   temperature=1.0, max_tokens=1024) -> APIResponse:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        return await self._send(messages, request_id, temperature, max_tokens)

    async def call_multiturn(self, system_prompt, messages, request_id="",
                             temperature=1.0, max_tokens=1024) -> APIResponse:
        full_messages = [{"role": "system", "content": system_prompt}] + messages
        return await self._send(full_messages, request_id, temperature, max_tokens)

    async def _send(self, messages, request_id, temperature, max_tokens) -> APIResponse:
        start = time.monotonic()
        try:
            resp = await self.client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            latency = (time.monotonic() - start) * 1000
            content = resp.choices[0].message.content or "" if resp.choices else ""
            usage = resp.usage
            in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
            out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
            self.cost_tracker.add(
                self.model_id, in_tok, out_tok,
                self.cost_input, self.cost_output,
            )
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content=content,
                input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency,
            )
        except Exception as e:
            self.cost_tracker.total_errors += 1
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content="",
                error=repr(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


# ── Google Caller ────────────────────────────────────────────────────────────

class GoogleCaller(APICallerBase):
    """Google Gemini API caller using official google-genai SDK.

    Supports two modes:
      1. AI Studio (api_key): set GOOGLE_API_KEY env var
      2. Vertex AI (ADC):     set GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION env vars
                              (uses Application Default Credentials via gcloud auth)

    The mode is chosen automatically:
      - If model_config has "vertex": True, uses Vertex AI
      - Otherwise falls back to GOOGLE_API_KEY
    """

    def __init__(self, model_config: dict, cost_tracker: CostTracker = None):
        super().__init__(model_config, cost_tracker)
        if not HAS_GOOGLE:
            raise ImportError(
                "pip install -U 'google-genai>=1.0.0'\n"
                "Note: the old 'google-generativeai' package is deprecated."
            )

        use_vertex = model_config.get("vertex", False)

        if use_vertex:
            project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
            location = os.environ.get("GOOGLE_CLOUD_LOCATION", "").strip()

            if not project:
                raise ValueError(
                    "Vertex AI requires GOOGLE_CLOUD_PROJECT env var. "
                    "Set it in your .env file or shell."
                )

            # Gemini 3 preview models require location=global
            if "gemini-3" in self.model_id.lower() and not location:
                location = "global"
            elif not location:
                location = "us-central1"

            self.client = genai.Client(
                vertexai=True,
                project=project,
                location=location,
            )
            logger.info(f"Google Vertex AI client: project={project}, location={location}")
        else:
            api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
            if not api_key:
                raise ValueError(
                    "Google AI Studio requires GOOGLE_API_KEY env var. "
                    "Set it in your .env file or shell, "
                    "or use vertex=True in model config for Vertex AI."
                )
            self.client = genai.Client(api_key=api_key)
            logger.info("Google AI Studio client initialized")

    async def call(self, system_prompt, user_message, request_id="",
                   temperature=1.0, max_tokens=1024) -> APIResponse:
        start = time.monotonic()
        try:
            config_kwargs = dict(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            # Gemini 3 models need a small thinking budget (can't be 0)
            # Gemini 2.5 models support thinking_budget=0 to disable thinking
            model_lower = self.model_id.lower()
            if "gemini-3" in model_lower:
                config_kwargs["thinking_config"] = gtypes.ThinkingConfig(
                    thinking_budget=1024,
                )
            else:
                config_kwargs["thinking_config"] = gtypes.ThinkingConfig(
                    thinking_budget=0,
                )
            config = gtypes.GenerateContentConfig(**config_kwargs)
            resp = await self.client.aio.models.generate_content(
                model=self.model_id,
                contents=user_message,
                config=config,
            )
            latency = (time.monotonic() - start) * 1000

            # Extract text, skipping thought parts
            raw = ""
            if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
                raw = "".join(
                    getattr(p, "text", "")
                    for p in resp.candidates[0].content.parts
                    if getattr(p, "text", None) is not None
                    and not getattr(p, "thought", False)
                )
            if not raw:
                try:
                    raw = resp.text or ""
                except (ValueError, AttributeError):
                    pass

            in_tok = 0
            out_tok = 0
            if resp.usage_metadata:
                in_tok = getattr(resp.usage_metadata, "prompt_token_count", 0) or 0
                out_tok = getattr(resp.usage_metadata, "candidates_token_count", 0) or 0

            self.cost_tracker.add(
                self.model_id, in_tok, out_tok,
                self.cost_input, self.cost_output,
            )
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content=raw,
                input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency,
            )
        except Exception as e:
            self.cost_tracker.total_errors += 1
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content="",
                error=repr(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )

    async def call_multiturn(self, system_prompt, messages, request_id="",
                             temperature=1.0, max_tokens=1024) -> APIResponse:
        """Multi-turn: convert OpenAI-format messages to Gemini format."""
        start = time.monotonic()
        try:
            contents = []
            for msg in messages:
                role = "user" if msg["role"] == "user" else "model"
                contents.append(
                    gtypes.Content(role=role, parts=[gtypes.Part(text=msg["content"])])
                )

            config = gtypes.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
                thinking_config=gtypes.ThinkingConfig(thinking_budget=0),
            )
            resp = await self.client.aio.models.generate_content(
                model=self.model_id,
                contents=contents,
                config=config,
            )
            latency = (time.monotonic() - start) * 1000

            raw = ""
            if resp.candidates and resp.candidates[0].content and resp.candidates[0].content.parts:
                raw = "".join(
                    getattr(p, "text", "")
                    for p in resp.candidates[0].content.parts
                    if getattr(p, "text", None) is not None
                    and not getattr(p, "thought", False)
                )
            if not raw:
                try:
                    raw = resp.text or ""
                except (ValueError, AttributeError):
                    pass

            in_tok = 0
            out_tok = 0
            if resp.usage_metadata:
                in_tok = getattr(resp.usage_metadata, "prompt_token_count", 0) or 0
                out_tok = getattr(resp.usage_metadata, "candidates_token_count", 0) or 0

            self.cost_tracker.add(
                self.model_id, in_tok, out_tok,
                self.cost_input, self.cost_output,
            )
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content=raw,
                input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency,
            )
        except Exception as e:
            self.cost_tracker.total_errors += 1
            return APIResponse(
                request_id=request_id, model=self.model_id,
                provider=self.provider, content="",
                error=repr(e),
                latency_ms=(time.monotonic() - start) * 1000,
            )


# ── Factory ──────────────────────────────────────────────────────────────────

def get_caller(model_config: dict, cost_tracker: CostTracker = None) -> APICallerBase:
    """Factory: return the right caller for a given model config."""
    provider = model_config["provider"]
    if provider == "anthropic":
        return AnthropicCaller(model_config, cost_tracker)
    elif provider == "openai":
        return OpenAICaller(model_config, cost_tracker)
    elif provider in ("google", "vertex"):
        return GoogleCaller(model_config, cost_tracker)
    elif provider == "openrouter":
        return OpenRouterCaller(model_config, cost_tracker)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def check_sdk_availability(provider: str) -> bool:
    """Check if the SDK for a provider is installed."""
    if provider == "anthropic":
        return HAS_ANTHROPIC
    elif provider == "openai":
        return HAS_OPENAI
    elif provider == "google":
        return HAS_GOOGLE
    elif provider == "openrouter":
        return HAS_OPENAI  # uses openai SDK with base_url override
    return False


def sdk_info() -> str:
    """Return installed SDK versions."""
    bits = [f"python=={sys.version.split()[0]}"]
    for pkg in ("openai", "anthropic", "google-genai"):
        try:
            import importlib.metadata as _md
            bits.append(f"{pkg}=={_md.version(pkg)}")
        except Exception:
            pass
    return " | ".join(bits)


# ── Batch Caller with Progress + Resume ──────────────────────────────────────

async def batch_call(
    caller: APICallerBase,
    requests: list[dict],
    rate_limiter: RateLimiter = None,
    max_retries: int = 5,
    retry_base_delay: float = 1.0,
    progress_callback=None,
    checkpoint_path: Path = None,
    checkpoint_interval: int = 100,
) -> list[APIResponse]:
    """Run a batch of API calls with rate limiting, retries, and checkpointing.

    Args:
        caller: The API caller instance.
        requests: List of dicts with keys:
            request_id, system_prompt, user_message, temperature, max_tokens
        rate_limiter: Optional rate limiter.
        max_retries: Max retry attempts per call.
        retry_base_delay: Base delay between retries (exponential backoff).
        progress_callback: Optional callback(completed, total).
        checkpoint_path: Path to JSONL file for incremental saves.
        checkpoint_interval: Save checkpoint every N completions.

    Returns:
        List of APIResponse objects in same order as requests.
    """
    if rate_limiter is None:
        rate_limiter = RateLimiter(max_concurrent=10, calls_per_minute=100)

    results = [None] * len(requests)
    completed = 0
    checkpoint_buffer = []
    _lock = asyncio.Lock()

    async def process_one(idx: int, req: dict):
        nonlocal completed
        for attempt in range(max_retries):
            await rate_limiter.acquire()
            try:
                response = await caller.call(
                    system_prompt=req["system_prompt"],
                    user_message=req["user_message"],
                    request_id=req.get("request_id", f"req_{idx}"),
                    temperature=req.get("temperature", 1.0),
                    max_tokens=req.get("max_tokens", 1024),
                )

                if response.error and attempt < max_retries - 1:
                    rate_limiter.release()
                    # Parse retry delay from rate limit errors
                    err_str = response.error
                    wait = retry_base_delay * (2 ** attempt)
                    if "429" in err_str or "rate" in err_str.lower():
                        retry_match = re.search(
                            r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE
                        )
                        if retry_match:
                            wait = float(retry_match.group(1)) + 2
                        else:
                            wait = max(wait, 30)
                    await asyncio.sleep(min(wait, 120))
                    continue

                results[idx] = response
                async with _lock:
                    completed += 1
                    if checkpoint_path:
                        checkpoint_buffer.append((idx, response))
                        if len(checkpoint_buffer) >= checkpoint_interval:
                            _flush_checkpoint(checkpoint_path, checkpoint_buffer)
                            checkpoint_buffer.clear()
                if progress_callback:
                    progress_callback(completed, len(requests))
                rate_limiter.release()
                return
            except Exception as e:
                rate_limiter.release()
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_base_delay * (2 ** attempt))
                else:
                    results[idx] = APIResponse(
                        request_id=req.get("request_id", f"req_{idx}"),
                        model=caller.model_id, provider=caller.provider,
                        content="", error=repr(e),
                    )
                    async with _lock:
                        completed += 1

    tasks = [process_one(i, req) for i, req in enumerate(requests)]
    await asyncio.gather(*tasks)

    # Flush remaining checkpoint
    if checkpoint_path and checkpoint_buffer:
        _flush_checkpoint(checkpoint_path, checkpoint_buffer)

    return results


def _flush_checkpoint(path: Path, buffer: list):
    """Append completed results to JSONL checkpoint file."""
    with open(path, "a", encoding="utf-8") as f:
        for idx, resp in buffer:
            rec = {
                "idx": idx,
                "request_id": resp.request_id,
                "model": resp.model,
                "provider": resp.provider,
                "content": resp.content,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "latency_ms": resp.latency_ms,
                "error": resp.error,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_checkpoint(path: Path) -> dict:
    """Load completed request_ids from JSONL checkpoint.

    Returns:
        Dict mapping request_id -> content
    """
    done = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done[rec["request_id"]] = rec
                except Exception:
                    pass
    return done
