"""Serve the single-admin console management API."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ..models.console import KeyInput, Login, ModelID, ProviderInput, ProviderModelInput
from ..models.settings import DEFAULT_ADMIN_PASSWORD
from ..service.console import ConsoleService

router = APIRouter(prefix="/api/console", tags=["Console"])
SESSION_COOKIE = "gateway_console"


async def authenticated(request: Request) -> ConsoleService:
    service = request.app.state.console_service
    if not await service.valid_session(request.cookies.get(SESSION_COOKIE)):
        raise HTTPException(401, "Sign in to manage the gateway.")
    return service


Admin = Annotated[ConsoleService, Depends(authenticated)]


@router.get("/session")
async def session(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    service = request.app.state.console_service
    return {
        "authenticated": await service.valid_session(request.cookies.get(SESSION_COOKIE)),
        "default_password": DEFAULT_ADMIN_PASSWORD if service.uses_default_password else None,
    }


@router.post("/login")
async def login(body: Login, request: Request, response: Response):
    service = request.app.state.console_service
    token = await service.login(body.password)
    if token is None:
        raise HTTPException(401, "Incorrect password.")
    await service.logout(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/api/console")
    response.set_cookie(
        SESSION_COOKIE, token, httponly=True, samesite="strict", path="/",
        secure=request.url.scheme == "https", max_age=12 * 3600,
    )
    response.headers["Cache-Control"] = "no-store"
    return {"authenticated": True}


@router.post("/logout", status_code=204)
async def logout(request: Request, response: Response):
    await request.app.state.console_service.logout(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(SESSION_COOKIE, path="/api/console")


@router.get("/workspace")
async def workspace(service: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return {
        "provider": await service.store.provider_status(),
        "keys": await service.store.list_api_keys(),
    }


@router.put("/provider", status_code=204)
async def save_provider(body: ProviderInput, service: Admin):
    await service.save_openrouter_key(body.api_key)


@router.get("/providers/openrouter")
async def openrouter_workspace(service: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return {
        "provider": await service.store.provider_status(),
        "models": await service.list_openrouter_models(),
    }


@router.post("/providers/openrouter/models", status_code=204)
async def add_openrouter_model(body: ProviderModelInput, service: Admin):
    if not await service.add_openrouter_model(body.model_id):
        raise HTTPException(409, "This model is already in the catalog.")


@router.delete("/providers/openrouter/models", status_code=204)
async def delete_openrouter_model(model_id: ModelID, service: Admin):
    await service.delete_openrouter_model(model_id)


@router.post("/keys", status_code=201)
async def create_key(body: KeyInput, service: Admin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return await service.create_api_key(body.name)


@router.delete("/keys/{prefix}", status_code=204)
async def revoke_key(prefix: str, service: Admin):
    await service.store.delete_api_key(prefix)
