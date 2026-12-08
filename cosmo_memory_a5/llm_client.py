"""Cached, thread-safe DeepSeek OpenAI-compatible client for cosmo_memory_a5.

Reads credentials strictly at runtime from environment variables or a local
secret file (default ~/.cc-connect-maomao/secrets/deep.env). Never writes or
logs secret values.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

DEFAULT_BASE_URL = "https://api.zzzxx.online/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_ENV_FILE = Path.home() / ".cc-connect-maomao" / "secrets" / "deep.env"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "llm_cache" / "deepseek_cache.sqlite"
# 来源：实测并发扫参偶发 429 RateLimitError，6 次指数退避足够恢复且不阻塞
DEFAULT_MAX_RETRIES = 6
# 来源：显式约束 HTTP 读写超时（connect=15s, read=60s），避免底层 SDK 默认长超时挂死半开连接
DEFAULT_CONNECT_TIMEOUT_S = 15.0
DEFAULT_READ_TIMEOUT_S = 60.0
DEFAULT_TIMEOUT_S = 60.0


def load_deepseek_api_key(env_file: str | Path | None = None) -> str:
    """Resolve DeepSeek API key from env vars or local .env file without exposing it."""
    for var in ("DEEPSEEK_API_KEY", "CODEGOAI_DEEPSEEK_API_KEY", "MEMORY_LLM_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val

    candidate = Path(env_file or os.environ.get("DEEPSEEK_ENV_FILE", DEFAULT_ENV_FILE)).expanduser()
    if candidate.is_file():
        for raw_line in candidate.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            name, sep, raw_val = line.partition("=")
            if sep and name.strip() in ("CODEGOAI_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"):
                parts = shlex.split(raw_val, comments=True)
                if len(parts) == 1 and parts[0]:
                    return parts[0]

    raise RuntimeError(
        "DeepSeek API key not found in env (DEEPSEEK_API_KEY/CODEGOAI_DEEPSEEK_API_KEY) "
        f"or secret file ({candidate})."
    )


@dataclass
class LLMUsageStats:
    api_calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    api_latency_s: float = 0.0
    errors: int = 0

    def to_dict(self) -> dict:
        return {
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "api_latency_s": round(self.api_latency_s, 3),
            "errors": self.errors,
        }


class CachedDeepSeekClient:
    """Thread-safe OpenAI-compatible DeepSeek caller with SQLite prompt cache."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        cache_path: str | Path | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        from openai import OpenAI, Timeout

        resolved_key = api_key or load_deepseek_api_key()
        self.base_url = (
            base_url
            or os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("MEMORY_LLM_API_BASE")
            or DEFAULT_BASE_URL
        )
        self.model = (
            model
            or os.environ.get("DEEPSEEK_MODEL")
            or os.environ.get("MEMORY_LLM_MODEL")
            or DEFAULT_MODEL
        )
        self.reasoning_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else os.environ.get("DEEPSEEK_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
        )
        self.max_retries = max_retries
        http_timeout = Timeout(
            timeout_s or DEFAULT_READ_TIMEOUT_S,
            connect=DEFAULT_CONNECT_TIMEOUT_S,
            read=timeout_s or DEFAULT_READ_TIMEOUT_S,
            write=DEFAULT_CONNECT_TIMEOUT_S,
        )
        self._client = OpenAI(
            base_url=self.base_url,
            api_key=resolved_key,
            timeout=http_timeout,
            max_retries=0,
        )

        self.cache_path = Path(cache_path or DEFAULT_CACHE_PATH)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.cache_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                content TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                latency_s REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()
        self.stats = LLMUsageStats()

    def _make_key(self, messages: list[dict], max_tokens: int, temperature: float) -> str:
        payload = {
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "messages": messages,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = LLMUsageStats()

    def snapshot_stats(self) -> dict:
        with self._lock:
            return self.stats.to_dict()

    def __call__(self, messages: list[dict], max_tokens: int = 512, temperature: float = 0.0) -> str:
        key = self._make_key(messages, max_tokens, temperature)
        with self._lock:
            row = self._conn.execute(
                "SELECT content, prompt_tokens, completion_tokens, total_tokens FROM llm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is not None:
                self.stats.cache_hits += 1
                return row[0]

        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                dt = time.perf_counter() - t0
                content = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                tt = int(getattr(usage, "total_tokens", pt + ct) or (pt + ct))
                with self._lock:
                    self.stats.api_calls += 1
                    self.stats.prompt_tokens += pt
                    self.stats.completion_tokens += ct
                    self.stats.total_tokens += tt
                    self.stats.api_latency_s += dt
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO llm_cache
                        (cache_key, model, content, prompt_tokens, completion_tokens, total_tokens, latency_s, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (key, self.model, content, pt, ct, tt, dt, time.time()),
                    )
                    self._conn.commit()
                return content
            except Exception as exc:
                last_err = exc
                with self._lock:
                    self.stats.errors += 1
                if attempt + 1 < self.max_retries:
                    time.sleep(min(20.0, 1.5 * (2**attempt)))

        raise RuntimeError(f"DeepSeek request failed after {self.max_retries} attempts: {type(last_err).__name__}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
        self._client.close()


def build_deepseek_llm(
    base_url: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    cache_path: str | Path | None = None,
) -> CachedDeepSeekClient:
    """Factory returning a cached DeepSeek callable compatible with MemorySystem."""
    return CachedDeepSeekClient(
        base_url=base_url,
        model=model,
        reasoning_effort=reasoning_effort,
        cache_path=cache_path,
    )
