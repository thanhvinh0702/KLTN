"""Expose the System One HTTP interface."""

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..repository.upstream import UpstreamTimeout, UpstreamUnavailable
from ..service.console import ProviderNotConfigured
from ..service.decision import CompressionUnavailable, InvalidDecisionRequest, UnknownModel

router = APIRouter()
bearer = HTTPBearer(auto_error=False, scheme_name="GatewayApiKey")


async def require_gateway_key(
    request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)
) -> None:
    if credentials is None or not await request.app.state.console_service.valid_api_key(credentials.credentials):
        raise HTTPException(401, "A valid gateway API key is required.", headers={"WWW-Authenticate": "Bearer"})


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.post("/v1/systemone", dependencies=[Depends(require_gateway_key)])
async def system_one(payload: dict, request: Request) -> Response:
    try:
        metrics = request.state.decision_metrics
        result = await request.app.state.decision_service.decide(payload, metrics=metrics)
    except InvalidDecisionRequest as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnknownModel as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProviderNotConfigured as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CompressionUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except UpstreamTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except UpstreamUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    upstream = result.upstream
    headers = {"cache-control": "no-store"}
    if content_type := upstream.headers.get("content-type"):
        headers["content-type"] = content_type
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type == "application/json" or media_type.endswith("+json"):
            try:
                body = upstream.json()
            except ValueError:
                body = None
            if isinstance(body, dict):
                if upstream.is_success:
                    metrics.record_usage(body)
                body.update(prompt_before=result.prompt_before, prompt_after=result.prompt_after)
                return JSONResponse(content=body, status_code=upstream.status_code, headers=headers)
    return Response(content=upstream.content, status_code=upstream.status_code, headers=headers)
