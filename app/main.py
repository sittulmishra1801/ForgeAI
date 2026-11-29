"""FastAPI entrypoint for ForgeAI (OceanAI GenAI Agent Factory)."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.config import get_settings
from app.logging_config import logger, setup_logging
from app.services.factory_service import FactoryService


def create_app(factory_service: FactoryService | None = None) -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if factory_service is not None:
            app.state.factory_service = factory_service
        else:
            app.state.factory_service = FactoryService(settings=settings)
        logger.info(
            "ForgeAI FastAPI backend started (provider=%s, model=%s)",
            settings.llm_provider,
            settings.factory_model,
        )
        yield
        logger.info("ForgeAI FastAPI backend shutting down.")

    application = FastAPI(
        title="ForgeAI — OceanAI GenAI Agent Factory API",
        description="Automated agent synthesis, grounding verification, evaluation, critic optimization, and runtime chat.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router)
    return application


app = create_app()
