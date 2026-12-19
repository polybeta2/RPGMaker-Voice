"""Starlette ASGI app factory and Uvicorn launcher for RPGMaker-Voice Web Studio."""

from __future__ import annotations

import hmac
import html
import os
import re
import secrets
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from rpgv.ai.provider import DEFAULT_ENV_PATH
from rpgv.config import WEB_DIST_DIR, WORKSPACES_DIR
from rpgv.server.events import EventHub
from rpgv.server.jobs import JobManager
from rpgv.server.routes import build_api_routes

TOKEN_HEADER_NAME = "x-rpgv-token"
TOKEN_COOKIE_NAME = "rpgv_token"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]", "testserver"})
_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_HEAD_TAG_RE = re.compile(r"<head(\s[^>]*)?>", re.IGNORECASE)


def _extract_hostname(host_header: str) -> str:
    """Extract normalized lowercase hostname (without port or brackets) from a Host header."""
    raw = (host_header or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return ""
        return raw[1:end]
    # Unbracketed IPv4/hostname (may have :port)
    if raw.count(":") == 1:
        return raw.rsplit(":", 1)[0]
    return raw


def _is_loopback_host(host: str) -> bool:
    return _extract_hostname(host) in _LOOPBACK_HOSTS


def _token_matches(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _inject_token_meta(html_text: str, token: str) -> str:
    meta = f'<meta name="rpgv-token" content="{html.escape(token, quote=True)}">'
    # Remove any pre-existing rpgv-token meta tag before injecting fresh token.
    cleaned = re.sub(
        r'<meta\s+name=["\']rpgv-token["\'][^>]*>\s*',
        "",
        html_text,
        flags=re.IGNORECASE,
    )
    match = _HEAD_TAG_RE.search(cleaned)
    if match:
        pos = match.end()
        return f"{cleaned[:pos]}\n    {meta}{cleaned[pos:]}"
    return f"{meta}\n{cleaned}"


def _build_token_html_response(html_text: str, token: str, *, status_code: int = 200) -> HTMLResponse:
    injected = _inject_token_meta(html_text, token)
    resp = HTMLResponse(
        injected,
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )
    resp.set_cookie(
        key=TOKEN_COOKIE_NAME,
        value=token,
        httponly=False,  # Frontend fallback reads cookie when meta tag is unavailable.
        samesite="strict",
        path="/",
    )
    return resp


def _is_api_path(path: str) -> bool:
    return path == "/api" or path.startswith("/api/")


def _allows_query_token(path: str) -> bool:
    return path == "/api/events" or path.startswith("/api/media/")


def _allows_multipart(path: str) -> bool:
    return path.endswith("/upload-ref")


def _has_request_body(request: Request) -> bool:
    te = (request.headers.get("transfer-encoding") or "").strip()
    if te:
        return True
    cl_raw = (request.headers.get("content-length") or "").strip()
    if not cl_raw:
        return False
    try:
        return int(cl_raw) > 0
    except ValueError:
        return True


class StudioSecurityMiddleware(BaseHTTPMiddleware):
    """Enforces Host/Origin validation, per-session token auth, CSRF protection, and Content-Type checks."""

    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[override]
        path = request.url.path
        if _is_api_path(path):
            allowed_hosts: frozenset[str] = request.app.state.allowed_hosts
            expected_token: str = request.app.state.auth_token

            # 1) Host header validation (DNS rebinding defense)
            host_header = request.headers.get("host", "")
            req_host = _extract_hostname(host_header)
            if not req_host or req_host not in allowed_hosts:
                return JSONResponse({"error": "Forbidden Host header."}, status_code=403)

            # 2) Origin header validation (cross-site request defense)
            origin = (request.headers.get("origin") or "").strip()
            if origin:
                if origin.lower() == "null":
                    return JSONResponse({"error": "Forbidden Origin header."}, status_code=403)
                parsed = urlparse(origin)
                origin_host = (parsed.hostname or "").lower()
                if parsed.scheme not in ("http", "https") or not origin_host or origin_host not in allowed_hosts:
                    return JSONResponse({"error": "Forbidden Origin header."}, status_code=403)

            method = request.method.upper()
            if method != "OPTIONS":
                header_token = request.headers.get(TOKEN_HEADER_NAME, "")
                cookie_token = request.cookies.get(TOKEN_COOKIE_NAME, "")
                query_token = request.query_params.get("token", "")

                # 3) Per-session token auth
                if method in _STATE_CHANGING_METHODS:
                    # Cookie or query param alone is NEVER sufficient for state-changing requests (CSRF defense).
                    if not _token_matches(header_token, expected_token):
                        return JSONResponse(
                            {"error": "Missing or invalid X-RPGV-Token header."},
                            status_code=401,
                        )
                    # Content-Type check for requests carrying a body
                    if _has_request_body(request):
                        ctype = (request.headers.get("content-type") or "").strip().lower()
                        is_json = ctype.startswith("application/json")
                        is_multipart = ctype.startswith("multipart/form-data") and _allows_multipart(path)
                        if not (is_json or is_multipart):
                            return JSONResponse(
                                {"error": "Unsupported Content-Type. Expected application/json."},
                                status_code=415,
                            )
                else:
                    ok = (
                        _token_matches(header_token, expected_token)
                        or _token_matches(cookie_token, expected_token)
                        or (_allows_query_token(path) and _token_matches(query_token, expected_token))
                    )
                    if not ok:
                        return JSONResponse(
                            {"error": "Missing or invalid API token."},
                            status_code=401,
                        )

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response


def create_app(
    *,
    workspaces_root: Path | None = None,
    web_dist: Path | None = None,
    env_path: Path | None = None,
    auth_token: str | None = None,
    allowed_hosts: Iterable[str] | None = None,
) -> Starlette:
    ws_root = Path(workspaces_root) if workspaces_root is not None else WORKSPACES_DIR
    dist_dir = Path(web_dist) if web_dist is not None else WEB_DIST_DIR
    env_file = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH

    token = (auth_token or os.environ.get("RPGV_API_TOKEN") or "").strip() or secrets.token_urlsafe(32)
    host_set = {"localhost", "127.0.0.1", "::1", "testserver"}
    if allowed_hosts:
        for h in allowed_hosts:
            norm = _extract_hostname(h)
            if norm and norm not in ("0.0.0.0", "::"):
                host_set.add(norm)
    env_allowed = os.environ.get("RPGV_ALLOWED_HOSTS", "").strip()
    if env_allowed:
        for h in env_allowed.split(","):
            norm = _extract_hostname(h)
            if norm and norm not in ("0.0.0.0", "::"):
                host_set.add(norm)

    hub = EventHub(ws_root)
    jobs = JobManager(hub)

    @asynccontextmanager
    async def lifespan(app: Starlette):
        hub.start_watcher()
        try:
            yield
        finally:
            await jobs.shutdown()
            await hub.stop_watcher()

    routes = list(build_api_routes())

    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            routes.append(Mount("/assets", app=StaticFiles(directory=str(assets_dir)), name="static_assets"))

        index_html = dist_dir / "index.html"

        async def spa_fallback(request: Request):
            rel = request.path_params.get("full_path", "").lstrip("/")
            if rel == "api" or rel.startswith("api/"):
                return JSONResponse({"error": "Not found"}, status_code=404)
            if rel:
                candidate = (dist_dir / rel).resolve()
                try:
                    candidate.relative_to(dist_dir.resolve())
                    if candidate.exists() and candidate.is_file():
                        if candidate.name == "index.html":
                            return _build_token_html_response(candidate.read_text(encoding="utf-8"), token)
                        return FileResponse(str(candidate))
                except ValueError:
                    pass
            return _build_token_html_response(index_html.read_text(encoding="utf-8"), token)

        routes.append(Route("/", spa_fallback, methods=["GET"]))
        routes.append(Route("/{full_path:path}", spa_fallback, methods=["GET"]))
    else:
        async def dev_hint(request: Request):
            body = (
                "<!doctype html><html><head><meta charset='utf-8'><title>RPGMaker-Voice Studio</title></head>"
                "<body><h2>RPGMaker-Voice Studio API is running</h2>"
                "<p>Frontend build not found at <code>web/dist</code>. "
                "Run <code>cd web && npm install && npm run build</code> or start Vite dev server with <code>npm run dev</code>.</p>"
                "</body></html>"
            )
            return _build_token_html_response(body, token, status_code=200)

        routes.append(Route("/", dev_hint, methods=["GET"]))

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=[
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:8765",
                "http://127.0.0.1:8765",
            ],
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "X-RPGV-Token"],
        ),
        Middleware(StudioSecurityMiddleware),
    ]

    app = Starlette(debug=False, routes=routes, middleware=middleware, lifespan=lifespan)
    app.state.workspaces_root = ws_root
    app.state.env_path = env_file
    app.state.hub = hub
    app.state.jobs = jobs
    app.state.auth_token = token
    app.state.allowed_hosts = frozenset(host_set)
    return app


def run_studio_server(*, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    if not _is_loopback_host(host):
        print(
            "\n"
            "========================================================================\n"
            f"  SECURITY WARNING: Binding RPGMaker-Voice Studio to '{host}'!\n"
            "  Non-loopback binding exposes destructive API endpoints to your network.\n"
            "  Prefer default 127.0.0.1 unless you understand the risks and set\n"
            "  RPGV_API_TOKEN + RPGV_ALLOWED_HOSTS explicitly.\n"
            "========================================================================\n",
            file=sys.stderr,
            flush=True,
        )
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{display_host}:{port}"
    print(f"[RPGMaker-Voice Studio] Serving at {url}", flush=True)
    if open_browser:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()
    allowed = [host] if _is_loopback_host(host) else None
    app = create_app(allowed_hosts=allowed)
    uvicorn.run(app, host=host, port=port, log_level="info")
