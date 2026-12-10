"""FastAPI application setup for the Antigravity OpenAI Bridge (`CORS`, optional Bearer auth, health check)."""

from __future__ import annotations

import logging
import os
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ..errors import AntigravityError
from .routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="Antigravity OpenAI Bridge",
    description="Drop-in OpenAI-compatible server wrapping headless Antigravity (agy) CLI agent engine",
    version="0.1.0",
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
        if auth != f"Bearer {api_key}":
            return JSONResponse(status_code=401, content={"error": "Unauthorized"})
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
