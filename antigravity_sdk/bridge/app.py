"""FastAPI application setup and graceful shutdown lifespan for the Antigravity Bridge.

Use case:
Configures CORS, optional Bearer auth, OpenAI error handling, and shutdown cleanup.

Functions:
- lifespan(): Drains background jobs and terminates remaining bridge-owned agy processes.
- optional_bearer_auth(): Enforces AGY_BRIDGE_API_KEY when configured.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..errors import AntigravityError
from ..process import terminate_all_active_processes
from .jobs import set_accepting_jobs, shutdown_jobs
from .routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage bridge startup and bounded graceful shutdown."""
    set_accepting_jobs(True)
    try:
        yield
    finally:
        await shutdown_jobs()
        try:
            await asyncio.wait_for(terminate_all_active_processes(), timeout=3.0)
        except asyncio.TimeoutError:
            pass


app = FastAPI(
    title="Antigravity OpenAI Bridge",
    description="Drop-in OpenAI-compatible server wrapping headless Antigravity (agy) CLI agent engine",
    version="0.1.0",
    lifespan=lifespan,
)

_cors_origins = [
    o.strip()
    for o in os.environ.get("AGY_BRIDGE_CORS_ORIGINS", "*").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def optional_bearer_auth(request: Request, call_next):
    api_key = os.environ.get("AGY_BRIDGE_API_KEY")
    if api_key and request.url.path not in ("/health", "/"):
        auth = request.headers.get("Authorization", "")
        expected = f"Bearer {api_key}"
        if not hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8")):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Invalid API key provided.",
                        "type": "authentication_error",
                        "code": "invalid_api_key",
                    }
                },
            )
    return await call_next(request)


app.include_router(router)


@app.exception_handler(AntigravityError)
async def antigravity_error_handler(_request: Request, exc: AntigravityError) -> JSONResponse:
    return JSONResponse(status_code=exc.http_status, content=exc.to_openai_error())


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "antigravity-bridge"}


@app.get("/")
async def root():
    return {
        "service": "antigravity-bridge",
        "endpoints": {
            "models": "/v1/models",
            "chat_completions": "/v1/chat/completions",
            "conversations": "/v1/conversations",
            "health": "/health",
        },
    }
