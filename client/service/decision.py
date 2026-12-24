"""Validate decision requests before submitting them over HTTP."""

from typing import Any

from ..repository.http import HttpDecisionRepository


class DecisionService:
    def __init__(self, repository: HttpDecisionRepository) -> None:
        self._repository = repository

    def send(
        self,
        payload: dict[str, Any],
        *,
        url: str,
        api_key: str | None,
        timeout: float,
    ) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("request must be a JSON object")
        if "state" not in payload:
            raise ValueError("request must contain state (which can be null)")
        questions = payload.get("questions")
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a non-empty object of named questions")

        return self._repository.post(payload, url=url, api_key=api_key, timeout=timeout)
