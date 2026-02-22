"""FastAPI application factory."""
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqladmin import Admin
from starlette.middleware.sessions import SessionMiddleware

from app.admin.auth import AdminAuth
from app.admin.views import ALL_ADMIN_VIEWS
from app.api.middleware import CorrelationMiddleware
from app.api.routes import generate, reference
from app.core.config import settings
from app.core.log import configure_logging, get_logger
from app.db.session import engine

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    configure_logging()
    logger.info(
        "application_startup",
        environment=settings.ENVIRONMENT,
        version=settings.APP_VERSION,
    )
    yield
    logger.info("application_shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_TITLE,
        version=settings.APP_VERSION,
        description=(
            "AI-powered learning path generator demonstrating "
            "CAG + RAG + Agno 6-step workflow with SSE streaming."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── Middleware ────────────────────────────────────────────────────────────
    # SessionMiddleware must come before CorrelationMiddleware for admin auth
    app.add_middleware(SessionMiddleware, secret_key=settings.ADMIN_SESSION_SECRET)
    app.add_middleware(CorrelationMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.ENVIRONMENT == "development" else [],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # ── Admin UI ──────────────────────────────────────────────────────────────
    authentication_backend = AdminAuth(secret_key=settings.ADMIN_SESSION_SECRET)
    admin = Admin(
        app=app,
        engine=engine,
        authentication_backend=authentication_backend,
        title="Learning Path Generator — Admin",
        base_url="/admin",
    )
    for view in ALL_ADMIN_VIEWS:
        admin.add_view(view)

    # ── Exception handlers ────────────────────────────────────────────────────
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed",
                "details": exc.errors(),
            },
        )

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(reference.router, prefix="/api/v1", tags=["Reference"])
    app.include_router(generate.router, prefix="/api/v1", tags=["Generate"])

    return app


app: FastAPI = create_app()
