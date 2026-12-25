"""free_llm_pool: one OpenAI-compatible chat call across several free LLM tiers, built to survive their quirks.

What it does on every request:
- picks each provider's strongest listed chat model first ("prefer" words), weaker ones only as a last resort;
- skips models that are cooling down: a 429 rests for the server's own Retry-After (seconds or HTTP date, or a
  "try again in 7m12s" hint in the body), a 404 for a day, other errors for an hour, an empty reply for 5 minutes;
- detects "your free plan / trial / credits are used up" (402, or 401/403/429 saying so) and benches the whole
  provider for 1 day, then 2, 4 ... up to 30 days while it keeps happening; one real answer resets it. A 401/403
  about one gated model ("the model X requires a subscription") rests only that model for a day;
- a provider that can't be reached (connection refused, timeout) rests that model for 5 minutes;
- hedges: if the first model hasn't sent a token after `hedge_after` seconds, the next one starts too and whichever
  speaks first answers (the other is cancelled); at most `max_parallel` requests are in flight at once;
- a prompt too large for one model moves on to the next without punishing the model.

Keys come only from the user's own environment variables. It never signs up for anything. Follow each provider's
terms of use: free tiers exist at their discretion, and some (e.g. NVIDIA's trial) may log prompts.
"""
from __future__ import annotations

import asyncio
import email.utils
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

from .reliability import QuietHistory

# name -> base URL, the environment variable holding the key, model-name words strongest first
DEFAULT_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "groq": {"base": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "prefer": ["gpt-oss-120b", "qwen3", "llama-3.3-70b", "70b", "qwen", "gpt-oss-20b", "llama"]},
    "cerebras": {"base": "https://api.cerebras.ai/v1", "key_env": "CEREBRAS_API_KEY",
                 "prefer": ["235b", "70b", "qwen", "llama"]},
    "mistral": {"base": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY",
                "prefer": ["mistral-large-latest", "mistral-medium-latest", "codestral-latest",
                           "mistral-small-latest"]},
    "nvidia": {"base": "https://integrate.api.nvidia.com/v1", "key_env": "NVIDIA_API_KEY",
               "prefer": ["nemotron", "gpt-oss-120b", "glm", "minimax", "gpt-oss-20b"]},
    "cohere": {"base": "https://api.cohere.ai/compatibility/v1", "key_env": "COHERE_API_KEY",
               "prefer": ["command-a", "command-r-plus", "command-r"]},
}

SKIP_WORDS = ("whisper", "tts", "embed", "guard", "rerank", "vision", "translate", "audio", "moderation",
              "transcribe", "speech", "image", "ocr")
PLAN_GONE_S, PLAN_GONE_MAX_S = 86400.0, 30 * 86400.0
COOL_404_S, COOL_ERROR_S, COOL_EMPTY_S, COOL_429_DEFAULT_S = 86400.0, 3600.0, 300.0, 60.0
COOL_TRANSPORT_S = 300.0
MAX_RETRY_AFTER_S = 86400.0   # a huge or broken Retry-After never rests a model longer than a day
MODELS_TTL_S = 3600.0

_RETRY_HINT = re.compile(r"try again in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:(\d+(?:\.\d+)?)s)?", re.I)
_PLAN_GONE = re.compile(r"requires?_subscription|subscription|insufficient|not enough balance|\bbalance\b|"
                        r"credits?\b|quota exceeded|exceeded your (?:current )?quota|billing|payment required|"
                        r"trial (?:requests|limit|expired)|free[- ]tier (?:limit|exhausted)", re.I)
_RETRY_MS = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*ms\b", re.I)
# account-wide wording: the whole key is out of allowance, even when the message also names a model
_ACCOUNT_WIDE = re.compile(r"insufficient|not enough balance|\bbalance\b|credits?\b|quota|billing|payment required|"
                           r"trial (?:requests|limit|expired)|free[- ]tier (?:limit|exhausted)", re.I)
_MODEL_GATED = re.compile(r"\bmodels?\b", re.I)
_MONTHLY_CAP = re.compile(r"trial key|per month|/\s*month|monthly (?:limit|quota|cap)", re.I)
_TOO_LARGE = re.compile(r"too large|context length|maximum context|too many tokens|reduce the length", re.I)


class AllFailed(RuntimeError):
    """No model in the pool produced an answer; the message lists the last errors."""


@dataclass
class Answer:
    text: str
    provider: str
    model: str
    seconds: float


def retry_after_seconds(headers: Dict[str, str], body: str = "", now: Optional[float] = None) -> Optional[float]:
    """Seconds to wait from a Retry-After header (seconds or an HTTP date) or a "try again in 1h2m3s" / "500ms" body
    hint, capped at MAX_RETRY_AFTER_S; non-finite values are ignored."""
    wait = _retry_after_raw(headers, body, time.time() if now is None else now)
    if wait is None or not math.isfinite(wait):
        return None
    return min(max(0.0, wait), MAX_RETRY_AFTER_S)


def _retry_after_raw(headers: Dict[str, str], body: str, now: float) -> Optional[float]:
    raw = next((v for k, v in (headers or {}).items() if k.lower() == "retry-after"), None)
    if raw:
        raw = str(raw).strip()
        try:
            value = float(raw)
            if math.isfinite(value):
                return value
        except ValueError:
            try:
                return max(0.0, email.utils.parsedate_to_datetime(raw).timestamp() - now)
            except (TypeError, ValueError):
                pass
    ms = _RETRY_MS.search(body or "")
    if ms:
        return float(ms.group(1)) / 1000.0
    m = _RETRY_HINT.search(body or "")
    if m and any(m.groups()):
        h, mi, s = (float(g) if g else 0.0 for g in m.groups())
        return h * 3600 + mi * 60 + s
    return None


def plan_gone(status: Optional[int], body: str) -> bool:
    """True when the reply says the account's free allowance is used up (not a short rate limit)."""
    text = body or ""
    if status == 402:
        return True
    if status in (401, 403) and _PLAN_GONE.search(text):
        return not model_gated(status, text)
    return status == 429 and bool(_MONTHLY_CAP.search(text)) and bool(_PLAN_GONE.search(text) or "limit" in text)


def model_gated(status: Optional[int], body: str) -> bool:
    """True when a 401/403 is about one model being off-limits (e.g. "the model X requires a subscription"), not
    about the account running out: only that model should rest."""
    text = body or ""
    return status in (401, 403) and bool(_MODEL_GATED.search(text)) and not _ACCOUNT_WIDE.search(text)


def rank_models(ids: Sequence[str], prefer: Sequence[str]) -> Tuple[List[str], List[str]]:
    """(strong, weak): chat models matching a "prefer" word, strongest word first; the rest are last-resort."""
    chat = [m for m in ids if not any(w in m.lower() for w in SKIP_WORDS)]
    strong: List[str] = []
    for word in prefer:
        strong += [m for m in chat if word.lower() in m.lower() and m not in strong]
    return strong, [m for m in chat if m not in strong]


class _State:
    """Cooldowns and benches, optionally kept in a JSON file so several processes and restarts share them."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self.cool: Dict[str, float] = {}
        self.bench: Dict[str, float] = {}
        self._ended: set = set()   # providers whose used-up streak a real answer ended in this process
        self.cool, self.bench, self.streak = self._read()

    def _read(self) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, int]]:
        if not self.path:
            return {}, {}, {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return ({k: float(v) for k, v in (data.get("cool") or {}).items()},
                    {k: float(v) for k, v in (data.get("bench") or {}).items()},
                    {k: int(v) for k, v in (data.get("streak") or {}).items()})
        except (OSError, ValueError, TypeError, AttributeError):
            return {}, {}, {}

    def end_streak(self, name: str) -> None:
        self.streak.pop(name, None)
        self._ended.add(name)

    def save(self) -> None:
        """Merge with what other processes wrote since we loaded (the later cooldown/bench and the longer streak
        win), then replace the file atomically."""
        if not self.path:
            return
        now = time.time()
        cool, bench, streak = self._read()
        for mine, theirs in ((self.cool, cool), (self.bench, bench)):
            for k, v in theirs.items():
                if v > mine.get(k, 0):
                    mine[k] = v
        for k, v in streak.items():
            if k not in self._ended and v > self.streak.get(k, 0):
                self.streak[k] = v
        data = {"cool": {k: v for k, v in self.cool.items() if v > now},
                "bench": {k: v for k, v in self.bench.items() if v > now}, "streak": self.streak}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
        except OSError:
            pass


class Pool:
    """Ask `chat(messages)`; it walks the providers' models with cooldowns, benches and hedging."""

    def __init__(self, providers: Optional[Dict[str, Dict[str, Any]]] = None, state_path: Optional[Path] = None,
                 hedge_after: float = 6.0, max_tries: int = 8, models_per_provider: int = 2,
                 request_timeout: float = 120.0, client: Optional[httpx.AsyncClient] = None,
                 max_parallel: int = 2):
        self.providers = dict(providers if providers is not None else DEFAULT_PROVIDERS)
        self.state = _State(state_path)
        self.history = QuietHistory()
        self.hedge_after = hedge_after
        self.max_tries = max_tries
        self.max_parallel = max(1, max_parallel)   # hedging never has more requests than this in flight
        self.models_per_provider = models_per_provider
        self.request_timeout = request_timeout
        self._client = client
        self._models: Dict[str, Tuple[float, List[str]]] = {}
        self.errors: List[str] = []

    # ---- keys and models -----------------------------------------------------------------------------------
    def _key(self, name: str) -> Optional[str]:
        env = self.providers[name].get("key_env")
        return os.environ.get(env, "").strip() or None if env else None

    def _usable_providers(self) -> List[str]:
        now = time.time()
        out = []
        for name, cfg in self.providers.items():
            if cfg.get("key_env") and not self._key(name):
                continue   # no key for it in this environment
            if self.state.bench.get(name, 0) > now:
                continue   # its free plan is used up for now
            out.append(name)
        return out

    async def _list_models(self, http: httpx.AsyncClient, name: str) -> List[str]:
        cfg = self.providers[name]
        if cfg.get("models"):
            return list(cfg["models"])
        cached = self._models.get(name)
        if cached and time.time() - cached[0] < MODELS_TTL_S:
            return cached[1]
        headers = {"Authorization": f"Bearer {self._key(name)}"} if self._key(name) else {}
        try:
            r = await http.get(f"{cfg['base'].rstrip('/')}/models", headers=headers, timeout=20)
            data = r.json() if r.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            data = {}
        rows = data.get("data") if isinstance(data, dict) else data
        ids = [str(m.get("id")) for m in rows or [] if isinstance(m, dict) and m.get("id")]
        self._models[name] = (time.time(), ids)
        return ids

    async def candidates(self, http: httpx.AsyncClient) -> List[Tuple[str, str]]:
        """(provider, model) in the order they will be tried: every provider's strong models, then weak ones."""
        now = time.time()
        names = self._usable_providers()
        listed = await asyncio.gather(*(self._list_models(http, n) for n in names))
        strong, weak = [], []
        for name, ids in zip(names, listed):
            s, w = rank_models(ids, self.providers[name].get("prefer") or [])
            ready = [m for m in s if self.state.cool.get(f"{name}/{m}", 0) <= now]
            ready.sort(key=lambda m: self.history.deferred(f"{name}/{m}"))
            strong += [(name, m) for m in ready[: self.models_per_provider]]
            weak += [(name, m) for m in w if self.state.cool.get(f"{name}/{m}", 0) <= now][:1]
        for tier in (strong, weak):
            tier.sort(key=lambda pair: self.history.deferred("/".join(pair)))
        return strong + weak

    # ---- one model -----------------------------------------------------------------------------------------
    async def _stream(self, http: httpx.AsyncClient, name: str, model: str, messages: List[Dict[str, str]],
                      max_tokens: int, temperature: float, first_token: asyncio.Event) -> str:
        """The model's whole answer, or raises; `first_token` is set as soon as any text arrives."""
        cfg = self.providers[name]
        tag = f"{name}/{model}"
        headers = {"Content-Type": "application/json"}
        if self._key(name):
            headers["Authorization"] = f"Bearer {self._key(name)}"
        payload = {"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens,
                   "temperature": temperature}
        url = cfg.get("chat_url") or f"{cfg['base'].rstrip('/')}/chat/completions"
        try:
            return await self._read_stream(http, name, model, url, payload, headers, first_token)
        except httpx.TransportError as e:   # unreachable or timed out: rest it briefly so it isn't first every call
            if isinstance(e, httpx.TimeoutException):
                self.history.quiet(tag)
            self.state.cool[tag] = time.time() + COOL_TRANSPORT_S
            raise RuntimeError(f"{tag}: {type(e).__name__}") from None

    async def _read_stream(self, http: httpx.AsyncClient, name: str, model: str, url: str, payload: Dict[str, Any],
                           headers: Dict[str, str], first_token: asyncio.Event) -> str:
        tag = f"{name}/{model}"
        parts: List[str] = []
        async with http.stream("POST", url, json=payload, headers=headers, timeout=self.request_timeout) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode("utf-8", "replace")
                self._punish(name, model, r.status_code, dict(r.headers), body)
                raise RuntimeError(f"{tag} HTTP {r.status_code}: {' '.join(body.split())[:160]}")
            async for line in r.aiter_lines():
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    choice = (json.loads(data).get("choices") or [{}])[0]
                except (ValueError, AttributeError, IndexError):
                    continue
                if not isinstance(choice, dict):
                    continue
                chunk = choice.get("delta") or choice.get("message")
                piece = chunk.get("content") if isinstance(chunk, dict) else None
                if isinstance(piece, str) and piece:
                    parts.append(piece)
                    if piece.strip():
                        first_token.set()
        text = "".join(parts)
        if not text.strip():
            self.history.quiet(tag)
            self.state.cool[tag] = time.time() + COOL_EMPTY_S
            raise RuntimeError(f"{tag}: empty reply")
        self.history.success(tag)
        self.state.end_streak(name)   # a real answer ends a used-up-plan streak
        return text

    def _punish(self, name: str, model: str, status: int, headers: Dict[str, str], body: str) -> None:
        tag, now = f"{name}/{model}", time.time()
        if plan_gone(status, body):
            if self.state.bench.get(name, 0) <= now:   # never shorten or re-double a bench another call set
                n = self.state.streak.get(name, 0) + 1
                self.state.streak[name] = n
                self.state.bench[name] = now + min(PLAN_GONE_S * 2 ** min(n - 1, 10), PLAN_GONE_MAX_S)
            return
        if status == 413 or _TOO_LARGE.search(body or ""):
            return   # this prompt is too big for this model; the model itself is fine
        if model_gated(status, body):
            self.state.cool[tag] = now + COOL_404_S   # only this model is off-limits on this key
            return
        if status == 429:
            wait = retry_after_seconds(headers, body)
            self.state.cool[tag] = now + (wait if wait is not None
                                          else float(self.providers[name].get("cooldown_429", COOL_429_DEFAULT_S)))
        elif status == 404:
            self.state.cool[tag] = now + COOL_404_S
        else:
            self.state.cool[tag] = now + COOL_ERROR_S

    # ---- the pool ------------------------------------------------------------------------------------------
    async def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024, temperature: float = 0.2) -> Answer:
        """The first model to answer, with hedging. Raises AllFailed when none can."""
        own = self._client is None
        http = self._client or httpx.AsyncClient()
        t0 = time.time()
        self.errors = []
        running: Dict[asyncio.Task, Tuple[str, str, asyncio.Event]] = {}
        try:
            queue = await self.candidates(http)
            started = 0

            def start_next() -> bool:
                nonlocal started
                while queue and started < self.max_tries:
                    name, model = queue.pop(0)
                    now = time.time()
                    if (self.state.bench.get(name, 0) <= now
                            and self.state.cool.get(f"{name}/{model}", 0) <= now):
                        break
                else:
                    return False
                started += 1
                ev = asyncio.Event()
                task = asyncio.create_task(self._stream(http, name, model, messages, max_tokens, temperature, ev))
                running[task] = (name, model, ev)
                return True

            start_next()
            while running:
                waits = list(running) + [asyncio.create_task(ev.wait()) for _n, _m, ev in running.values()
                                         if not ev.is_set()]   # a set event would finish at once and spin the loop
                can_hedge = (queue and started < self.max_tries and len(running) < self.max_parallel
                             and not any(ev.is_set() for _, _, ev in running.values()))
                done, _ = await asyncio.wait(waits, timeout=self.hedge_after if can_hedge else None,
                                             return_when=asyncio.FIRST_COMPLETED)
                for w in waits:
                    if w not in running and not w.done():
                        w.cancel()
                finished = [t for t in done if t in running]
                for task in finished:
                    name, model, _ev = running.pop(task)
                    if task.exception() is None:
                        return Answer(task.result(), name, model, round(time.time() - t0, 2))
                    self.errors.append(str(task.exception())[:200])
                if finished and not running:
                    start_next()   # a model failed outright: the next one gets its turn
                elif (not done and len(running) < self.max_parallel
                      and not any(ev.is_set() for _n, _m, ev in running.values())):
                    start_next()   # silent too long: hedge with the next model as well
            raise AllFailed("no free model answered. Last errors: " + " | ".join(self.errors[-4:])
                            if self.errors else "no usable models (missing keys, or all cooling down)")
        finally:
            for other in running:   # the losers: cancel and let their streams unwind before the client closes
                other.cancel()
            if running:
                await asyncio.gather(*running, return_exceptions=True)
            self.state.save()
            if own:
                await http.aclose()


def chat(prompt: str, system: str = "", **kwargs: Any) -> Answer:
    """One-line helper: chat("Explain X") -> Answer, using the default providers and your env keys. It uses
    asyncio.run, so inside Jupyter or another running event loop use `await Pool().chat(...)` instead."""
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    pool_kwargs = {k: kwargs.pop(k) for k in ("providers", "state_path", "hedge_after", "max_tries",
                                                      "max_parallel", "models_per_provider", "request_timeout") if k in kwargs}
    return asyncio.run(Pool(**pool_kwargs).chat(messages, **kwargs))
