"""Request schemas for console credentials and model routing."""

from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints, field_validator

from ..config.openrouter import MODEL_ID_MAX_LENGTH, MODEL_ID_PATTERN, openrouter_model_id

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
ModelID = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=MODEL_ID_PATTERN, max_length=MODEL_ID_MAX_LENGTH),
]


class Login(BaseModel):
    password: Annotated[str, StringConstraints(min_length=1, max_length=256)]


class KeyInput(BaseModel):
    name: Name


class ProviderInput(BaseModel):
    provider: Literal["openrouter"]
    api_key: Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^[!-~]+$", max_length=512)]


class ProviderModelInput(BaseModel):
    model_id: ModelID

    @field_validator("model_id", mode="before")
    @classmethod
    def strip_gateway_prefix(cls, value):
        if isinstance(value, str):
            return openrouter_model_id(value.strip()) or value
        return value
