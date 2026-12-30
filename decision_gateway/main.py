"""Compose and serve the decision gateway."""

from contextlib import asynccontextmanager
from functools import partial

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from .api.console import router as console_router
from .api.pages import FRONTEND, router as pages_router
from .api.routes import router
from .config.settings import load_settings
from .middleware.request_logging import log_decision_request
from .repository.console import ConsoleRepository
from .repository.upstream import UpstreamRepository
from .service.compress import (
    CPCCompressor,
    HCCCompressor,
    HiDCCAnchorCompressor,
    HiDCCCompressor,
    HiDCCSpecAnchorCompressor,
    LeanCompressor,
    LLMLingua2Compressor,
    LLMLingua2PrefixCompressor,
    ProvenceCompressor,
    RandomTokenCompressor,
    SentinelCompressor,
)
from .service.console import ConsoleService, load_cipher
from .service.decision import DecisionService


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    async with (
        AsyncConnectionPool(settings.database_url, min_size=1, max_size=8, open=False,
                            kwargs={"row_factory": dict_row}) as pool,
        httpx.AsyncClient(timeout=settings.timeout, trust_env=False) as client,
    ):
        await pool.wait(timeout=10)
        store = ConsoleRepository(pool)
        await store.initialize()
        app.state.console_service = ConsoleService(store, settings, load_cipher())
        app.state.decision_service = DecisionService(
            settings,
            UpstreamRepository(client),
            {
                "random": RandomTokenCompressor,
                "cpc": partial(CPCCompressor, device=settings.cpc_device),
                "hcc": partial(
                    HCCCompressor,
                    device=settings.hcc_device,
                    checkpoint=settings.hcc_checkpoint,
                ),
                "hidcc": partial(
                    HiDCCCompressor,
                    device=settings.hidcc_device,
                    checkpoint=settings.hidcc_checkpoint,
                ),
                "hidcc-anchor": partial(
                    HiDCCAnchorCompressor,
                    device=settings.hidcc_anchor_device,
                    checkpoint=settings.hidcc_anchor_checkpoint,
                ),
                "hidcc-spec-anchor": partial(
                    HiDCCSpecAnchorCompressor,
                    device=settings.hidcc_spec_anchor_device,
                    checkpoint=settings.hidcc_spec_anchor_checkpoint,
                ),
                "provence": partial(
                    ProvenceCompressor,
                    device=settings.provence_device,
                    threshold=settings.provence_threshold,
                ),
                "lean": partial(LeanCompressor, device=settings.lean_device),
                "sentinel": partial(
                    SentinelCompressor,
                    device=settings.sentinel_device,
                    window_tokens=settings.sentinel_window_tokens,
                    probe=settings.sentinel_probe,
                ),
                "llmlingua2": partial(
                    LLMLingua2Compressor,
                    device=settings.llmlingua_device,
                    batch_size=settings.llmlingua_batch_size,
                    checkpoint=settings.llmlingua_checkpoint,
                ),
                "llmlingua2-prefix": partial(
                    LLMLingua2PrefixCompressor,
                    device=settings.llmlingua_device,
                    batch_size=settings.llmlingua_batch_size,
                    checkpoint=settings.llmlingua_prefix_checkpoint,
                ),
            },
            console=app.state.console_service,
        )
        yield


app = FastAPI(title="Decision Gateway", lifespan=lifespan)
app.middleware("http")(log_decision_request)
app.include_router(router)
app.include_router(console_router)
app.include_router(pages_router)
app.mount("/assets", StaticFiles(directory=FRONTEND / "public"), name="assets")
