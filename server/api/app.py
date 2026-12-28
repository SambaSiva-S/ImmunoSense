"""FastAPI application factory.

create_app() wires the DB engine, session factory, evaluation service, tracelog
middleware, and routes. Production calls create_app() with no args (reads env).
Tests call it with an injected session_factory pointing at in-memory SQLite.
"""

from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import sessionmaker

from server.api.config import Settings, get_settings
from server.api.guard import SessionGuard
from server.api.hardening import BodyLimitMiddleware, RateLimitMiddleware, SecurityHeadersMiddleware
from server.api.routes import router
from server.api.service import EvaluationService
from server.api.tracelog import TracelogMiddleware
from server.db import crypto
from server.db.base import Base, make_engine
from server.db.encryption_check import check_room_for_encrypted_text


def create_app(session_factory: sessionmaker | None = None,
               settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.check_production()
    encryption_on = crypto.is_on()

    docs = {} if not settings.production else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(
        title="ImmunoSense API",
        version="0.1.0",
        description="Phase 1 wellness API — log, evaluate, report.",
        **docs,
    )

    # Middleware order: add inner-to-outer. Starlette runs the LAST-added first,
    # so the final order per request is: RateLimit -> SecurityHeaders -> CORS ->
    # Tracelog -> route handler.
    app.add_middleware(TracelogMiddleware)
    origins = settings.cors_origin_list()
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,          # strict allowlist (never "*")
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-Trace-Id"]
            + (["X-Dev-User"] if settings.dev_auth else []),
            max_age=600,
        )
    app.add_middleware(SecurityHeadersMiddleware, enable_hsts=settings.enable_hsts)
    app.add_middleware(
        RateLimitMiddleware,
        requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
        heavy_requests=settings.rate_limit_heavy_requests,
        behind_cloudflare=settings.production,
    )
    app.add_middleware(BodyLimitMiddleware)

    # DB wiring
    if session_factory is None:
        # Prefer the restricted runtime role (RLS-enforced) when configured;
        # fall back to the migration/superuser URL for dev/tests.
        runtime_url = settings.app_database_url or settings.database_url
        engine = make_engine(runtime_url)
        # In dev/SQLite, create tables if absent (prod uses Alembic migrations).
        if runtime_url.startswith("sqlite"):
            Base.metadata.create_all(engine)
        # Install the connection-level RLS hook so EVERY transaction on this
        # engine sets app.current_user_id from the request context (covers the
        # service + conductor sessions, not just routes). No-op on SQLite.
        if encryption_on:
            check_room_for_encrypted_text(engine)
        from server.db.user_context import install_rls_hook
        install_rls_hook(engine)
        session_factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)

    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.service = EvaluationService(session_factory, settings)

    app.state.guard = SessionGuard(session_factory)

    app.include_router(router)

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "immunosense-api", "version": "0.1.0",
                "commit": os.environ.get("RENDER_GIT_COMMIT", ""),
                "models": app.state.service.model_version or "none",
                "text_encryption": "on" if encryption_on else "off"}

    return app


# Module-level app for `uvicorn server.api.app:app`
app = create_app()
