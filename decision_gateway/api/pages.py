"""Serve the landing page, sign-in page, and authenticated dashboard."""

from pathlib import Path
from urllib.parse import urlencode

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates

from ..models.settings import DEFAULT_ADMIN_PASSWORD
from .console import SESSION_COOKIE

router = APIRouter(include_in_schema=False)
FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
templates = Jinja2Templates(directory=FRONTEND / "templates")
PAGES = {
    "overview": ("/console", "Overview", "overview.html"),
    "providers": ("/console/providers", "Providers", "providers.html"),
    "keys": ("/console/keys", "API keys", "keys.html"),
}
OPENROUTER_PAGE = ("/console/providers/openrouter", "OpenRouter", "openrouter.html")
PAGE_PATHS = {page[0] for page in PAGES.values()} | {OPENROUTER_PAGE[0]}
NO_CACHE = {"Cache-Control": "no-store"}


@router.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request, "landing.html")


@router.get("/login")
async def login_page(request: Request, next: str = "/console"):
    destination = next if next in PAGE_PATHS else "/console"
    service = request.app.state.console_service
    if await service.valid_session(request.cookies.get(SESSION_COOKIE)):
        return RedirectResponse(destination, headers=NO_CACHE)
    return templates.TemplateResponse(
        request,
        "login.html",
        {"destination": destination, "default_password": DEFAULT_ADMIN_PASSWORD if service.uses_default_password else None},
        headers=NO_CACHE,
    )


async def console_page(request: Request, page: str):
    path, title, template = OPENROUTER_PAGE if page == "openrouter" else PAGES[page]
    service = request.app.state.console_service
    if not await service.valid_session(request.cookies.get(SESSION_COOKIE)):
        destination = urlencode({"next": path})
        return RedirectResponse(f"/login?{destination}", headers=NO_CACHE)
    return templates.TemplateResponse(
        request, template, {"page": page, "title": title, "pages": PAGES}, headers=NO_CACHE
    )


@router.get("/console")
async def overview(request: Request):
    return await console_page(request, "overview")


@router.get("/console/providers")
async def providers(request: Request):
    return await console_page(request, "providers")


@router.get("/console/providers/openrouter")
async def openrouter(request: Request):
    return await console_page(request, "openrouter")


@router.get("/console/keys")
async def keys(request: Request):
    return await console_page(request, "keys")
