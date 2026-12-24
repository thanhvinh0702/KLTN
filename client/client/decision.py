"""Public interface for submitting decision requests."""

import math
from typing import Any

from ..config.settings import DEFAULT_TIMEOUT, load_config
from ..repository.http import HttpDecisionRepository
from ..service.decision import DecisionService


class DecisionClient:
    """Send decision requests to a configured HTTP endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        api_key: str | None = None,
    ) -> None:
        config = load_config(base_url, api_key)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number of seconds")
        self.base_url = config.base_url
        self.api_key = config.api_key
        self.timeout = timeout
        self._request_config = config
        self._repository = HttpDecisionRepository()
        self._service = DecisionService(self._repository)

    def close(self) -> None:
        """Close the HTTP connection pool when this client is no longer needed."""
        self._repository.close()

    def __enter__(self) -> "DecisionClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def system_one(
        self,
        state: Any,
        questions: dict[str, Any],
        **extra: Any,
    ) -> dict[str, Any]:
        """Send one state and a dictionary of named decision questions.

        Args:
            state: Text or any JSON-serializable value, such as a dict, list,
                or None. Use None for a request whose context is entirely media.
            questions: Non-empty mapping of question IDs to question objects.
                Each object has a `type` and typically an `instructions` string
                containing the question. The question ID identifies its answer
                in the response. Common question types:

                - `choice`: Pick one option. Set `criteria` to a mapping of
                  option IDs to descriptions (strings or None). Set
                  `multiple=True` if the endpoint supports selecting several options.
                - `noul`: Answer a true/false question. Optionally set
                  `criteria` to descriptions keyed by the strings "true" and
                  "false". The answer reports the probability of true.
                - `score`: Pick an ordered level. Set `criteria` to a list of
                  2 to 10 descriptions, ordered from lowest to highest.

            **extra: Additional top-level JSON fields accepted by the endpoint.
                These fields are forwarded as provided.

        Returns:
            The response JSON object, typically with `answers` keyed by question
            ID and `usage` containing token counts when provided.

        Example:
            client.system_one(
                state="I was charged twice.",
                questions={
                    "team": {
                        "type": "choice",
                        "instructions": "Which team should handle this?",
                        "criteria": {"billing": "Payments", "support": "App issues"},
                    },
                    "refund": {
                        "type": "noul",
                        "instructions": "Did the customer request a refund?",
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is this?",
                        "criteria": ["Low", "Medium", "High"],
                    },
                },
            )
        """
        payload = {"state": state, "questions": questions, **extra}
        return self.send(payload)

    def send(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send a complete System One request and return the unchanged JSON object."""
        if isinstance(payload, dict):
            payload = self._apply_request_defaults(payload)
        return self._service.send(
            payload,
            url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def _apply_request_defaults(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = payload.copy()
        config = self._request_config
        if config.model and "model_name" not in request:
            request.setdefault("model", config.model)
        if config.compress:
            request.setdefault("compress", True)
        if request.get("compress") is True:
            if config.compression_ratio is not None:
                request.setdefault("compression_ratio", config.compression_ratio)
            if config.compression_strategy is not None:
                request.setdefault("compression_strategy", config.compression_strategy)
        return request
