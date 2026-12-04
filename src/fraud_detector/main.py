from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
import uvicorn
from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from fraud_detector.api import system
from fraud_detector.api.v1 import router as api_v1_router
from fraud_detector.core.config import Settings, get_settings
from fraud_detector.core.logs import setup_logging
from fraud_detector.core.meta import DISTRIBUTION_NAME, get_app_version
from fraud_detector.core.middleware import log_requests
from fraud_detector.core.telemetry import (
    API_SERVICE,
    build_resource,
    load_otel_env_file,
    register_queue_limit,
    setup_telemetry,
)
from fraud_detector.db.engine import create_engine
from fraud_detector.db.tasks import ensure_schema
from fraud_detector.messaging import declare_topology, make_broker

logger = structlog.stdlib.get_logger(__name__)

NOT_TRACED_URLS = "/healthz$"


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()
    setup_logging(app_settings.log_level, build_resource(API_SERVICE).attributes)
    broker = make_broker(app_settings.rabbit_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = create_engine(app_settings.database_url)
        try:
            await ensure_schema(app.state.engine)
        except Exception as exc:
            logger.warning(
                "не удалось подготовить таблицу задач",
                _event="api.schema_failed",
                error=repr(exc),
            )

        await broker.connect()
        await declare_topology(broker, app_settings)
        logger.info("API запущено", _event="api.started", version=app.version)
        try:
            yield
        finally:
            logger.info("начинается остановка API", _event="shutdown.started")
            await broker.stop()
            await app.state.engine.dispose()
            logger.info("API остановлено, соединения закрыты", _event="shutdown.finished")

    app = FastAPI(title=DISTRIBUTION_NAME, version=get_app_version(), lifespan=lifespan)
    app.state.settings = app_settings
    app.state.broker = broker

    app.middleware("http")(log_requests)
    app.include_router(system.router)
    app.include_router(api_v1_router)
    FastAPIInstrumentor.instrument_app(
        app, excluded_urls=NOT_TRACED_URLS, exclude_spans=["receive", "send"]
    )

    return app


app = create_app()


def run() -> None:
    settings = get_settings()
    load_otel_env_file()
    resource = build_resource(API_SERVICE)
    setup_logging(settings.log_level, resource.attributes)
    telemetry = setup_telemetry(settings, resource, database=True)
    register_queue_limit(settings)
    try:
        uvicorn.run(
            app, host=settings.app_host, port=settings.app_port, log_config=None, access_log=False
        )
    finally:
        telemetry.shutdown()
