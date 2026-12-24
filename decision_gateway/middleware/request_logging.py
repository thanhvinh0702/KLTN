"""Record one log entry for each System One request."""

from dataclasses import asdict
from logging import getLogger
from time import perf_counter

from fastapi import Request, Response
from starlette.middleware.base import RequestResponseEndpoint

from ..models.request_metrics import DecisionRequestMetrics

logger = getLogger("uvicorn.error.decision_gateway")


async def log_decision_request(request: Request, call_next: RequestResponseEndpoint) -> Response:
    if request.method != "POST" or request.url.path != "/v1/systemone":
        return await call_next(request)

    metrics = DecisionRequestMetrics()
    request.state.decision_metrics = metrics
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        fields = {
            "status": status,
            "total_ms": round((perf_counter() - started) * 1000, 1),
            **asdict(metrics),
        }
        details = " ".join(f"{key}={value!r}" for key, value in fields.items())
        logger.info("decision_request %s", details)
