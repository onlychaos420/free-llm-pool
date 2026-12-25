"""One OpenAI-compatible chat call across several free LLM tiers, with cooldowns, plan-exhaustion benches and hedging.
See README.md."""
from .reliability import QuietHistory
from .pool import (DEFAULT_PROVIDERS, AllFailed, Answer, Pool, chat, model_gated, plan_gone, rank_models,  # noqa: F401
                   retry_after_seconds)

__version__ = "0.2.0"
