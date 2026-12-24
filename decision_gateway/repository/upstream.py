"""Send decision requests to a configured model endpoint."""

import httpx


class UpstreamUnavailable(Exception):
    """The gateway could not reach or read from the upstream server."""


class UpstreamTimeout(Exception):
    """The upstream server did not respond within its timeout."""


class UpstreamRepository:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def forward(self, endpoint: str, payload: dict, *, api_key: str | None = None) -> httpx.Response:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        try:
            return await self._client.post(endpoint, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise UpstreamTimeout("Model endpoint timed out") from exc
        except httpx.RequestError as exc:
            raise UpstreamUnavailable("Could not reach model endpoint") from exc
