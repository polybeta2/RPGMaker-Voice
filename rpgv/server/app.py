"""Starlette ASGI app factory and Uvicorn launcher for RPGMaker-Voice Web Studio."""

from __future__ import annotations

import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from rpgv.ai.provider import DEFAULT_ENV_PATH
from rpgv.config import WEB_DIST_DIR, WORKSPACES_DIR
from rpgv.server.events import EventHub
from rpgv.server.jobs import JobManager
from rpgv.server.routes import build_api_routes


def create_app(
    *,
    workspaces_root: Path | None = None,
    web_dist: Path | None = None,
    env_path: Path | None = None,
) -> Starlette:
    ws_root = Path(workspaces_root) if workspaces_root is not None else WORKSPACES_DIR
    dist_dir = Path(web_dist) if web_dist is not None else WEB_DIST_DIR
    env_file = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH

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
                        return FileResponse(str(candidate))
                except ValueError:
                    pass
            return FileResponse(str(index_html))

        routes.append(Route("/", spa_fallback, methods=["GET"]))
        routes.append(Route("/{full_path:path}", spa_fallback, methods=["GET"]))
    else:
        async def dev_hint(request: Request):
            return HTMLResponse(
                "<h2>RPGMaker-Voice Studio API is running</h2>"
                "<p>Frontend build not found at <code>web/dist</code>. "
                "Run <code>cd web && npm install && npm run build</code> or start Vite dev server with <code>npm run dev</code>.</p>",
                status_code=200,
            )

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
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ]

    app = Starlette(debug=False, routes=routes, middleware=middleware, lifespan=lifespan)
    app.state.workspaces_root = ws_root
    app.state.env_path = env_file
    app.state.hub = hub
    app.state.jobs = jobs
    return app


def run_studio_server(*, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    url = f"http://{host}:{port}"
    print(f"[RPGMaker-Voice Studio] Serving at {url}", flush=True)
    if open_browser:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()
    app = create_app()
    uvicorn.run(app, host=host, port=port, log_level="info")
