"""Manage console access and resolve stored OpenRouter credentials."""

from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile

from cryptography.fernet import Fernet

from ..config.openrouter import (
    OPENROUTER_BUILTIN_MODELS,
    OPENROUTER_PREFIX,
    OPENROUTER_PROVIDER,
)
from ..models.settings import DEFAULT_ADMIN_PASSWORD, Settings
from ..repository.console import ConsoleRepository

SECRET_PATH = Path(__file__).resolve().parents[1] / ".secrets" / "provider.key"


class ProviderNotConfigured(Exception):
    """The selected provider API key has not been saved."""


def load_cipher(path: Path = SECRET_PATH) -> Fernet:
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as file:
            file.write(Fernet.generate_key())
            file.flush()
            try:
                path.hardlink_to(file.name)
            except FileExistsError:
                pass
    return Fernet(path.read_bytes())


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


class ConsoleService:
    def __init__(self, store: ConsoleRepository, settings: Settings, cipher: Fernet) -> None:
        self.store = store
        self._settings = settings
        self._cipher = cipher

    @property
    def uses_default_password(self) -> bool:
        return self._settings.admin_password == DEFAULT_ADMIN_PASSWORD

    async def login(self, password: str) -> str | None:
        if not compare_digest(digest(password), digest(self._settings.admin_password)):
            return None
        token = token_urlsafe(32)
        await self.store.create_session(digest(token))
        return token

    async def valid_session(self, token: str | None) -> bool:
        return bool(token and await self.store.has_session(digest(token)))

    async def logout(self, token: str | None) -> None:
        if token:
            await self.store.delete_session(digest(token))

    async def valid_api_key(self, token: str | None) -> bool:
        return bool(token and token.startswith("dg_") and await self.store.has_api_key(digest(token)))

    async def create_api_key(self, name: str) -> dict:
        while True:
            token = "dg_" + token_urlsafe(32)
            if row := await self.store.insert_api_key(token[:13], name, digest(token)):
                return {**row, "key": token}

    async def save_openrouter_key(self, key: str) -> None:
        await self.store.save_openrouter_key(self._cipher.encrypt(key.encode()))

    async def list_openrouter_models(self) -> list[dict]:
        custom = await self.store.list_provider_models(OPENROUTER_PROVIDER)
        return [
            {"model_id": model_id, "model_name": f"{OPENROUTER_PREFIX}/{model_id}", "builtin": builtin}
            for builtin, model_ids in (
                (True, OPENROUTER_BUILTIN_MODELS),
                (False, [row["model_id"] for row in custom]),
            )
            for model_id in model_ids
        ]

    async def add_openrouter_model(self, model_id: str) -> bool:
        if model_id in OPENROUTER_BUILTIN_MODELS:
            return False
        return await self.store.add_provider_model(OPENROUTER_PROVIDER, model_id)

    async def delete_openrouter_model(self, model_id: str) -> None:
        await self.store.delete_provider_model(OPENROUTER_PROVIDER, model_id)

    async def openrouter_api_key(self) -> str:
        row = await self.store.provider_credentials(OPENROUTER_PROVIDER)
        if row is None:
            raise ProviderNotConfigured("Save the OpenRouter API key in Providers before calling this model.")
        return self._cipher.decrypt(row["encrypted_key"]).decode()
