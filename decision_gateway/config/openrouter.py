"""OpenRouter's endpoint and the decision models bundled with the gateway."""

import re

OPENROUTER_PROVIDER = "openrouter"
OPENROUTER_PREFIX = OPENROUTER_PROVIDER
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
MODEL_ID_PATTERN = r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.:-]+$"
MODEL_ID_MAX_LENGTH = 180
OPENROUTER_BUILTIN_MODELS = (
    "cloudflare/clef-flash",
    "typesafe/jev-1.14",
    "google/gemini-decision-1",
    "openai/gpt-6-luna-decisions",
    "microsoft/microsoft-decision-1.1",
)


def openrouter_model_id(name: str) -> str | None:
    prefix, _, model_id = name.partition("/")
    if prefix == OPENROUTER_PREFIX and len(model_id) <= MODEL_ID_MAX_LENGTH and re.fullmatch(MODEL_ID_PATTERN, model_id):
        return model_id
    return None
