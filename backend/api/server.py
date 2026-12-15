"""FastAPI backend for the Next.js UI.   Run:  uvicorn api.server:app --port 8000
Every endpoint calls the same algorithms/ code that run_all.py and the notebooks use.

  api/server.py      this file: the app, CORS, optional password, static results, and the routers
  api/core.py        shared state and helpers
  api/schemas.py     request bodies (Pydantic)
  api/routes/        instance, planning, game, agent, system
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from data import loader as D
from .routes import agent, game, instance, planning, system, tower, graphs
from . import perf

app = FastAPI(title="CityPilot API")

# OEL_CORS_ORIGINS: comma separated exact origins ("*" = any). OEL_CORS_REGEX: optional pattern, e.g. https://.*\.vercel\.app so Vercel preview URLs work too.
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in os.environ.get("OEL_CORS_ORIGINS", "*").split(",") if o.strip()],
                   allow_origin_regex=os.environ.get("OEL_CORS_REGEX") or None, allow_methods=["*"], allow_headers=["*"])

@app.on_event("startup")
def warm_up():
    """Learn the risk network in the background so the first visitor of the Control Tower does not wait (cold start on Railway)."""
    import threading
    def work():
        try:
            from .core import current
            from algorithms.tower.state import get_tower
            get_tower(current())
        except Exception as e:                      # never block or crash the API because of the warm-up
            print("tower warm-up skipped:", e)
    threading.Thread(target=work, daemon=True).start()

@app.middleware("http")
async def basic_auth(request, call_next):
    """Optional password for a public deployment: set OEL_BASIC_AUTH=user:password (the browser then asks once; same-origin / single-container setup)."""
    cred = os.environ.get("OEL_BASIC_AUTH")
    if cred and request.url.path != "/api/health" and request.method != "OPTIONS":
        import base64
        sent = request.headers.get("authorization", "")
        ok = sent.startswith("Basic ") and base64.b64decode(sent[6:] + "==").decode("utf-8", "ignore") == cred
        if not ok:
            from fastapi.responses import Response
            return Response("authentication required", status_code=401, headers={"WWW-Authenticate": 'Basic realm="OEL delivery agent"'})
    return await call_next(request)

perf.install(app)          # gzip + ETag/304 + cache headers (weak-connection speed)

for _name, _dir in (("figures", os.path.join(D.ROOT, "results", "figures")), ("tables", os.path.join(D.ROOT, "results"))):
    if os.path.isdir(_dir): app.mount(f"/{_name}", StaticFiles(directory=_dir), name=_name)

for module in (system, instance, planning, game, agent, tower, graphs):
    app.include_router(module.router)
