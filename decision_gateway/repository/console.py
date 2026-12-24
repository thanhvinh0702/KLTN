"""Persist console sessions, credentials, and the provider model catalog."""

from psycopg_pool import AsyncConnectionPool

SCHEMA = (
    """CREATE TABLE IF NOT EXISTS gateway_api_keys (
        prefix text PRIMARY KEY,
        name text NOT NULL,
        digest text UNIQUE NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    )""",
    """CREATE TABLE IF NOT EXISTS gateway_provider_credentials (
        provider text PRIMARY KEY,
        encrypted_key bytea NOT NULL,
        updated_at timestamptz NOT NULL DEFAULT now()
    )""",
    """CREATE TABLE IF NOT EXISTS gateway_provider_models (
        provider text NOT NULL,
        model_id text NOT NULL,
        PRIMARY KEY (provider, model_id)
    )""",
    """CREATE TABLE IF NOT EXISTS gateway_console_sessions (
        digest text PRIMARY KEY,
        expires_at timestamptz NOT NULL
    )""",
)


class ConsoleRepository:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def initialize(self) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(711306801)")
            for statement in SCHEMA:
                await conn.execute(statement)

    async def create_session(self, digest: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM gateway_console_sessions WHERE expires_at <= now()")
            await conn.execute(
                "INSERT INTO gateway_console_sessions VALUES (%s, now() + interval '12 hours')", (digest,)
            )

    async def has_session(self, digest: str) -> bool:
        return bool(await self._one(
            "SELECT 1 FROM gateway_console_sessions WHERE digest = %s AND expires_at > now()", (digest,)
        ))

    async def delete_session(self, digest: str) -> None:
        await self._execute("DELETE FROM gateway_console_sessions WHERE digest = %s", (digest,))

    async def has_api_key(self, digest: str) -> bool:
        return bool(await self._one("SELECT 1 FROM gateway_api_keys WHERE digest = %s", (digest,)))

    async def list_api_keys(self) -> list[dict]:
        return await self._all("SELECT prefix, name, created_at FROM gateway_api_keys ORDER BY created_at DESC")

    async def insert_api_key(self, prefix: str, name: str, digest: str) -> dict | None:
        return await self._one(
            "INSERT INTO gateway_api_keys (prefix, name, digest) VALUES (%s, %s, %s) "
            "ON CONFLICT DO NOTHING RETURNING prefix, name, created_at", (prefix, name, digest)
        )

    async def delete_api_key(self, prefix: str) -> None:
        await self._execute("DELETE FROM gateway_api_keys WHERE prefix = %s", (prefix,))

    async def provider_status(self) -> dict | None:
        return await self._one("SELECT provider, updated_at FROM gateway_provider_credentials WHERE provider = 'openrouter'")

    async def save_openrouter_key(self, encrypted_key: bytes) -> None:
        await self._execute(
            "INSERT INTO gateway_provider_credentials (provider, encrypted_key) VALUES ('openrouter', %s) "
            "ON CONFLICT (provider) DO UPDATE SET encrypted_key = EXCLUDED.encrypted_key, updated_at = now()",
            (encrypted_key,),
        )

    async def list_provider_models(self, provider: str) -> list[dict]:
        return await self._all(
            "SELECT model_id FROM gateway_provider_models WHERE provider = %s ORDER BY model_id", (provider,)
        )

    async def add_provider_model(self, provider: str, model_id: str) -> bool:
        return await self._one(
            "INSERT INTO gateway_provider_models (provider, model_id) VALUES (%s, %s) "
            "ON CONFLICT DO NOTHING RETURNING model_id", (provider, model_id)
        ) is not None

    async def delete_provider_model(self, provider: str, model_id: str) -> None:
        await self._execute(
            "DELETE FROM gateway_provider_models WHERE provider = %s AND model_id = %s", (provider, model_id)
        )

    async def provider_credentials(self, provider: str) -> dict | None:
        return await self._one(
            "SELECT encrypted_key FROM gateway_provider_credentials WHERE provider = %s", (provider,)
        )

    async def _one(self, sql: str, params: tuple = ()) -> dict | None:
        async with self._pool.connection() as conn:
            return await (await conn.execute(sql, params)).fetchone()

    async def _all(self, sql: str, params: tuple = ()) -> list[dict]:
        async with self._pool.connection() as conn:
            return await (await conn.execute(sql, params)).fetchall()

    async def _execute(self, sql: str, params: tuple) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(sql, params)
