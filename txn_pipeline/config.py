"""Runtime settings. Everything tunable is read from environment variables so the
same code runs in tests (MOCK_LLM=1), locally and in a live demo."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_MODELS = (
    # Free, tool-calling models on OpenRouter. Free models come and go, so the
    # list is overridable with OPENROUTER_MODELS="model_a,model_b".
    "meta-llama/llama-3.3-70b-instruct:free",
    "mistralai/mistral-small-3.2-24b-instruct:free",
    "qwen/qwen3-235b-a22b:free",
)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM
    mock_llm: bool = False
    models: tuple[str, ...] = DEFAULT_MODELS
    openrouter_url: str = "https://openrouter.ai/api/v1/chat/completions"
    llm_timeout_s: float = 20.0          # per HTTP call
    request_deadline_s: float = 60.0     # whole LLM phase of one request
    max_retries_per_model: int = 2       # retries after the first attempt
    backoff_base_s: float = 1.0
    backoff_max_s: float = 8.0
    max_tool_rounds: int = 3
    temperature: float = 0.1
    send_name_to_llm: bool = False       # data minimisation, see README

    # Circuit breaker
    breaker_threshold: int = 3           # consecutive failed requests
    breaker_cooldown_s: float = 60.0

    # Guardrails / budgets
    max_prompt_chars: int = 500
    token_budget: int = 6000             # input + output tokens per LLM call
    max_output_tokens: int = 700

    # Cache
    profile_ttl_s: int = 3600
    history_ttl_s: int = 24 * 3600
    viz_ttl_s: int = 24 * 3600
    history_size: int = 5
    cache_max_entries: int = 10_000

    # IO
    output_dir: str = "./output"
    audit_log_path: str = "./logs/audit.jsonl"

    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        models_env = os.getenv("OPENROUTER_MODELS")
        models = tuple(m.strip() for m in models_env.split(",") if m.strip()) if models_env else DEFAULT_MODELS
        values = dict(
            mock_llm=_env_bool("MOCK_LLM", False),
            models=models,
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", 20.0),
            request_deadline_s=_env_float("LLM_DEADLINE_S", 60.0),
            max_retries_per_model=_env_int("LLM_MAX_RETRIES", 2),
            breaker_threshold=_env_int("BREAKER_THRESHOLD", 3),
            breaker_cooldown_s=_env_float("BREAKER_COOLDOWN_S", 60.0),
            max_prompt_chars=_env_int("MAX_PROMPT_CHARS", 500),
            token_budget=_env_int("TOKEN_BUDGET", 6000),
            max_output_tokens=_env_int("MAX_OUTPUT_TOKENS", 700),
            profile_ttl_s=_env_int("PROFILE_TTL_S", 3600),
            history_size=_env_int("HISTORY_SIZE", 5),
            send_name_to_llm=_env_bool("SEND_NAME_TO_LLM", False),
            output_dir=os.getenv("OUTPUT_DIR", "./output"),
            audit_log_path=os.getenv("AUDIT_LOG_PATH", "./logs/audit.jsonl"),
        )
        values.update(overrides)
        return cls(**values)
