import os
from collections.abc import AsyncIterator, Iterator

import pytest
import structlog
from fakes import DEAD_DATABASE, DEAD_RABBIT
from fastapi import FastAPI
from faststream.rabbit import TestRabbitBroker
from httpx import ASGITransport, AsyncClient
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import models

from fraud_detector.core.config import Settings

models.ALLOW_MODEL_REQUESTS = False

SPANS = InMemorySpanExporter()
METRICS = InMemoryMetricReader()
_tracer_provider = TracerProvider()
_tracer_provider.add_span_processor(SimpleSpanProcessor(SPANS))
trace.set_tracer_provider(_tracer_provider)
metrics.set_meter_provider(MeterProvider(metric_readers=[METRICS]))

from fraud_detector.main import create_app  # noqa: E402


@pytest.fixture
def spans() -> InMemorySpanExporter:
    SPANS.clear()
    return SPANS


@pytest.fixture
def metric_reader() -> InMemoryMetricReader:
    return METRICS


@pytest.fixture(autouse=True)
def clean_log_context() -> Iterator[None]:
    structlog.contextvars.clear_contextvars()
    yield
    structlog.contextvars.clear_contextvars()


@pytest.fixture
def settings() -> Settings:
    return Settings(
        database_url=DEAD_DATABASE,
        rabbit_url=DEAD_RABBIT,
        health_timeout_seconds=0.5,
    )


@pytest.fixture
async def app(settings: Settings) -> AsyncIterator[FastAPI]:
    application = create_app(settings)
    async with (
        TestRabbitBroker(application.state.broker),
        application.router.lifespan_context(application),
    ):
        yield application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


@pytest.fixture
def database_url() -> str:
    url = os.getenv("TEST_DATABASE_URL")
    if url is None:
        pytest.skip("не задан TEST_DATABASE_URL, тест с живой базой пропущен")
    return url


@pytest.fixture(scope="session")
def rabbit_url() -> Iterator[str]:
    url = os.getenv("TEST_RABBIT_URL")
    if url is not None:
        yield url
        return

    try:
        from testcontainers.core.container import DockerContainer
        from testcontainers.core.wait_strategies import LogMessageWaitStrategy

        ready = LogMessageWaitStrategy("Server startup complete").with_startup_timeout(120)
        container = (
            DockerContainer("rabbitmq:4.1-management").with_exposed_ports(5672).waiting_for(ready)
        )
        container.start()
    except Exception as exc:
        pytest.skip(f"не удалось поднять rabbitmq через testcontainers: {exc}")

    try:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(5672)
        yield f"amqp://guest:guest@{host}:{port}/"
    finally:
        container.stop()
