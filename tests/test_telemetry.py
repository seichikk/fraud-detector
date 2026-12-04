import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import structlog
from fakes import metric_points
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from fraud_detector.core import telemetry
from fraud_detector.core.config import Settings
from fraud_detector.core.meta import get_app_version
from fraud_detector.core.telemetry import (
    RedactingSpanExporter,
    Telemetry,
    api_buckets,
    build_resource,
    create_providers,
    inference_buckets,
    load_otel_env_file,
    metric_views,
    process_buckets,
    register_queue_limit,
    run_in_executor,
    setup_telemetry,
    task_duration_buckets,
)


@pytest.fixture
def clean_otel_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("OTEL_SERVICE_NAME", "OTEL_RESOURCE_ATTRIBUTES", "OTEL_SDK_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_resource_defaults_identify_service_and_instance(
    clean_otel_env: pytest.MonkeyPatch,
) -> None:
    attributes = build_resource("fraud-worker").attributes

    assert attributes["service.name"] == "fraud-worker"
    assert attributes["service.instance.id"] == f"{socket.gethostname()}-{os.getpid()}"
    assert attributes["service.version"] == get_app_version()
    assert attributes["deployment.environment.name"] == "local"


def test_resource_takes_otel_variables_first(clean_otel_env: pytest.MonkeyPatch) -> None:
    clean_otel_env.setenv("OTEL_SERVICE_NAME", "custom")
    clean_otel_env.setenv(
        "OTEL_RESOURCE_ATTRIBUTES",
        "service.instance.id=worker-2,deployment.environment.name=stand,service.version=2.0",
    )

    attributes = build_resource("fraud-worker").attributes

    assert attributes["service.name"] == "custom"
    assert attributes["service.instance.id"] == "worker-2"
    assert attributes["deployment.environment.name"] == "stand"
    assert attributes["service.version"] == "2.0"


def test_inference_buckets_surround_configured_inference_time() -> None:
    buckets = inference_buckets(Settings(inference_seconds=0.2))

    assert buckets == sorted(buckets)
    assert 0.2 in buckets
    assert sum(0.2 <= bound <= 0.3 for bound in buckets) >= 5
    assert buckets[-1] == pytest.approx(2.0)


def test_inference_without_delay_falls_back_to_fast_buckets() -> None:
    assert inference_buckets(Settings(inference_seconds=0))[0] == 0.001


def test_task_buckets_follow_queue_drain_time() -> None:
    settings = Settings(queue_max_length=100, inference_seconds=0.2, worker_concurrency=4)

    buckets = task_duration_buckets(settings)

    assert settings.retry_after_seconds == 5
    assert {2.5, 5.0, 10.0} <= set(buckets)


def test_api_buckets_reach_publish_timeout() -> None:
    buckets = api_buckets(Settings(publish_timeout_seconds=1))

    assert buckets[0] < 0.01
    assert 1.0 in buckets


def test_views_cover_every_histogram_of_the_pipeline() -> None:
    names = {view._instrument_name for view in metric_views(Settings())}

    assert {
        "fraud.inference.duration",
        "fraud.task.duration",
        "fraud.task.queue_wait",
        "http.server.request.duration",
        "messaging.publish.duration",
        "messaging.process.duration",
    } <= names


def test_process_buckets_include_retry_pauses() -> None:
    buckets = process_buckets(Settings(inference_seconds=0.2, retry_base_seconds=0.5))

    assert {0.2, 0.5, 1.0} <= set(buckets)
    assert buckets == sorted(buckets)


def test_disabled_sdk_skips_export(clean_otel_env: pytest.MonkeyPatch) -> None:
    clean_otel_env.setenv("OTEL_SDK_DISABLED", "true")

    result = setup_telemetry(Settings(), build_resource("fraud-api"))

    assert result.enabled is False
    result.shutdown()


def test_setup_is_idempotent_when_providers_exist(clean_otel_env: pytest.MonkeyPatch) -> None:
    assert isinstance(trace.get_tracer_provider(), TracerProvider)

    assert setup_telemetry(Settings(), build_resource("fraud-api")).enabled is False


def test_providers_export_over_otlp_and_shut_down_quickly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "0.2")
    tracer_provider, meter_provider = create_providers(Settings(), build_resource("fraud-api"))
    with tracer_provider.get_tracer("test").start_as_current_span("никуда не уйдёт"):
        pass

    Telemetry(tracer_provider, meter_provider).shutdown(timeout_millis=1000)

    assert tracer_provider.resource.attributes["service.name"] == "fraud-api"


def test_full_setup_installs_global_providers(
    clean_otel_env: pytest.MonkeyPatch,
) -> None:
    installed: list[object] = []
    fake_tracer = TracerProvider()
    fake_meter = MeterProvider(metric_readers=[InMemoryMetricReader()])
    clean_otel_env.setattr(telemetry, "create_providers", lambda s, r: (fake_tracer, fake_meter))
    clean_otel_env.setattr(trace, "get_tracer_provider", lambda: object())
    clean_otel_env.setattr(trace, "set_tracer_provider", installed.append)
    clean_otel_env.setattr(metrics, "set_meter_provider", installed.append)

    result = setup_telemetry(Settings(), build_resource("fraud-source"))

    assert result.enabled is True
    assert installed == [fake_tracer, fake_meter]
    result.shutdown()


def test_queue_limit_is_exported_as_gauge(metric_reader: InMemoryMetricReader) -> None:
    register_queue_limit(Settings(queue_max_length=0))
    register_queue_limit(Settings(queue_max_length=100, tasks_queue="tasks-limit-test"))

    points = metric_points(metric_reader, "fraud.queue.max_length")

    assert [point.value for point in points if point.attributes["queue"] == "tasks-limit-test"] == [
        100
    ]


async def test_executor_receives_span_and_log_context() -> None:
    tracer = trace.get_tracer("test")
    seen: dict[str, object] = {}

    def inside_pool() -> str:
        seen["span"] = trace.get_current_span()
        seen["log_context"] = structlog.contextvars.get_contextvars()
        return threading.current_thread().name

    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="pool") as pool,
        structlog.contextvars.bound_contextvars(task_id="t-7"),
        tracer.start_as_current_span("process") as span,
    ):
        thread = await run_in_executor(pool, inside_pool)

    assert thread.startswith("pool")
    assert seen["span"] is span
    assert seen["log_context"] == {"task_id": "t-7"}


def test_otel_variables_from_env_file_reach_the_sdk(
    tmp_path: Path, clean_otel_env: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OTEL_SERVICE_NAME=from-file\nOTEL_SDK_DISABLED=true\nLOG_LEVEL=ERROR\n",
        encoding="utf-8",
    )
    clean_otel_env.setenv("OTEL_SDK_DISABLED", "false")
    clean_otel_env.delenv("LOG_LEVEL", raising=False)

    load_otel_env_file(env_file)

    assert os.environ["OTEL_SERVICE_NAME"] == "from-file"
    assert os.environ["OTEL_SDK_DISABLED"] == "false"
    assert "LOG_LEVEL" not in os.environ


def test_missing_env_file_is_fine(tmp_path: Path) -> None:
    load_otel_env_file(tmp_path / "нет.env")


def test_exported_spans_do_not_carry_passwords() -> None:
    exported = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(RedactingSpanExporter(exported)))
    tracer = provider.get_tracer("test")

    with (
        pytest.raises(ConnectionError),
        tracer.start_as_current_span("model.load", attributes={"url": "http://u:secret@mlflow"}),
    ):
        raise ConnectionError("нет связи с http://user:secret@mlflow:5000/api")

    span = exported.get_finished_spans()[0]
    dumped = repr(span.attributes) + repr([event.attributes for event in span.events])
    dumped += str(span.status.description)
    assert "secret" not in dumped
    assert "user:***@mlflow" in dumped
    provider.shutdown()
