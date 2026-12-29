"""FastAPI application setup and graceful shutdown lifespan for the Antigravity Bridge.

Use case:
Configures CORS, optional Bearer auth, OpenAI error handling, and shutdown cleanup.

Functions:
- lifespan(): Drains background jobs and terminates remaining bridge-owned agy processes.
- optional_bearer_auth(): Enforces AGY_BRIDGE_API_KEY when configured.
"""

from __future__ import annotations

import asyncio
import getpass
import hmac
import logging
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..errors import AntigravityError, AuthenticationError
from ..process import terminate_all_active_processes
from .jobs import set_accepting_jobs, shutdown_jobs
from .routes import get_client, router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("antigravity.bridge.app")


async def _check_agy_auth_on_startup() -> None:
    """Log a clear warning at startup if the underlying agy CLI is not signed in."""
    try:
        await asyncio.wait_for(get_client().list_models(), timeout=5.0)
    except AuthenticationError:
        logger.warning(
            "Antigravity CLI (agy) is not signed in. Requests will return 401 until you run 'agy' to sign in."
        )
    except Exception:
        # Missing binary, timeout, or transient failure; surfaced on request instead of blocking startup.
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage bridge startup and bounded graceful shutdown."""
    set_accepting_jobs(True)
    no_auth = os.environ.get("AGY_BRIDGE_NO_AUTH", "").lower() in ("1", "true", "yes")
    if not no_auth and not os.environ.get("AGY_BRIDGE_API_KEY"):
        logger.warning("Generated AGY_BRIDGE_API_KEY for this session: %s", _GENERATED_API_KEY)
    logger.warning("Anyone with this key can run commands as %s", getpass.getuser())
    await _check_agy_auth_on_startup()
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
    version="0.1.3",
    lifespan=lifespan,
)

def _get_allowed_origins() -> list[str]:
    return [
        o.strip()
        for o in os.environ.get("AGY_BRIDGE_CORS_ORIGINS", "").split(",")
        if o.strip()
    ]


_GENERATED_API_KEY = secrets.token_urlsafe(32)
_DEFAULT_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}


def _extract_host_without_port(host_header: str) -> str:
    h = host_header.strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.split(":", 1)[0]


def _get_allowed_hosts() -> set[str]:
    extra = {
        h.strip().lower()
        for h in os.environ.get("AGY_BRIDGE_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    }
    return _DEFAULT_ALLOWED_HOSTS | extra


@app.middleware("http")
async def security_and_auth_middleware(request: Request, call_next):
    host_header = request.headers.get("Host", "")
    if host_header:
        host_name = _extract_host_without_port(host_header)
        if host_name not in _get_allowed_hosts():
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "message": "Invalid Host header.",
                        "type": "permission_error",
                        "code": "invalid_host",
                    }
                },
            )

    origin = request.headers.get("Origin")
    allowed_origins = _get_allowed_origins()
    cors_allow_origin: str | None = None
    if origin is not None:
        if not allowed_origins or ("*" not in allowed_origins and origin not in allowed_origins):
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "message": "Origin not allowed.",
                        "type": "permission_error",
                        "code": "origin_not_allowed",
                    }
                },
            )
        cors_allow_origin = "*" if "*" in allowed_origins else origin

    if request.method == "OPTIONS" and cors_allow_origin is not None and "access-control-request-method" in {
        k.lower() for k in request.headers
    }:
        req_headers = request.headers.get("Access-Control-Request-Headers", "*")
        preflight_headers = {
            "Access-Control-Allow-Origin": cors_allow_origin,
            "Access-Control-Allow-Methods": "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT",
            "Access-Control-Allow-Headers": req_headers,
        }
        if cors_allow_origin != "*":
            preflight_headers["Vary"] = "Origin"
        return Response(status_code=200, headers=preflight_headers)

    if request.method == "POST":
        ct = request.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if ct != "application/json":
            return JSONResponse(
                status_code=415,
                content={
                    "error": {
                        "message": "Content-Type must be application/json.",
                        "type": "invalid_request_error",
                        "code": "unsupported_media_type",
                    }
                },
            )

    no_auth = os.environ.get("AGY_BRIDGE_NO_AUTH", "").lower() in ("1", "true", "yes")
    if not no_auth and request.method != "OPTIONS" and request.url.path not in ("/health", "/"):
        api_key = os.environ.get("AGY_BRIDGE_API_KEY") or _GENERATED_API_KEY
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
    response = await call_next(request)
    if cors_allow_origin is not None:
        response.headers["Access-Control-Allow-Origin"] = cors_allow_origin
        if cors_allow_origin != "*":
            existing_vary = response.headers.get("Vary", "")
            if "origin" not in existing_vary.lower():
                response.headers["Vary"] = f"{existing_vary}, Origin" if existing_vary else "Origin"
    return response


app.include_router(router)


_HTTP_ERROR_MAP = {
    400: ("invalid_request_error", "invalid_request"),
    401: ("authentication_error", "authentication_failed"),
    403: ("permission_error", "permission_denied"),
    404: ("not_found_error", "not_found"),
    413: ("invalid_request_error", "payload_too_large"),
    429: ("rate_limit_error", "rate_limit_exceeded"),
    502: ("server_error", "bad_gateway"),
    503: ("service_unavailable", "service_unavailable"),
    504: ("timeout_error", "gateway_timeout"),
}


@app.exception_handler(AntigravityError)
async def antigravity_error_handler(_request: Request, exc: AntigravityError) -> JSONResponse:
    logger.error("Bridge error (%s, status=%d): %s", exc.error_code, exc.http_status, exc.detail)
    return JSONResponse(status_code=exc.http_status, content=exc.to_openai_error())


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    err_type, err_code = _HTTP_ERROR_MAP.get(exc.status_code, ("api_error", "http_error"))
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": str(exc.detail),
                "type": err_type,
                "code": err_code,
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    parts = [
        f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', 'invalid')}"
        for err in exc.errors()
    ]
    message = "; ".join(parts) if parts else "Invalid request body"
    return JSONResponse(
        status_code=400,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": "invalid_request",
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled exception in bridge request: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "An unexpected internal error occurred.",
                "type": "server_error",
                "code": "internal_error",
            }
        },
    )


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
