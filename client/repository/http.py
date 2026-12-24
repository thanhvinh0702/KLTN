"""Send JSON over HTTP and decode the response."""

import json
from typing import Any

import httpx


class DecisionClientError(RuntimeError):
    """An HTTP, connection, or response parsing error."""


class DecisionHTTPError(DecisionClientError):
    """A non-success HTTP response, with gateway prompt snapshots when available."""

    def __init__(self, response: httpx.Response) -> None:
        self.status_code = response.status_code
        self.detail = response.text
        self.prompts = {}
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            for key in ("prompt_before", "prompt_after"):
                if key in body:
                    self.prompts[key] = body.pop(key)
            if self.prompts:
                self.detail = json.dumps(body, ensure_ascii=False)
        super().__init__(f"HTTP {self.status_code}: {self.detail}")


class DecisionTransportError(DecisionClientError):
    """The request failed before a complete HTTP response arrived."""


class HttpDecisionRepository:
    def __init__(self) -> None:
        self._client = httpx.Client(follow_redirects=True)

    def close(self) -> None:
        self._client.close()

    def post(
        self,
        payload: dict[str, Any],
        *,
        url: str,
        api_key: str | None,
        timeout: float,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            response = self._client.post(url, json=payload, headers=headers, timeout=timeout)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise DecisionHTTPError(exc.response) from exc
        except httpx.TransportError as exc:
            raise DecisionTransportError(f"Request failed: {exc}") from exc
        except httpx.RequestError as exc:
            raise DecisionClientError(f"Request failed: {exc}") from exc
        try:
            result = json.loads(response.content)
        except ValueError as exc:
            raise DecisionClientError("Server returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise DecisionClientError("Server response must be a JSON object")
        return result
