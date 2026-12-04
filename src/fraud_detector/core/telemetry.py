import asyncio
import contextvars
import functools
import os
import socket
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path

import structlog
from dotenv import dotenv_values
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import CallbackOptions, Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import (
    DropAggregation,
    ExplicitBucketHistogramAggregation,
    View,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status
from opentelemetry.util.types import Attributes, AttributeValue

from fraud_detector.core.config import Settings
from fraud_detector.core.logs import mask_secrets
from fraud_detector.core.meta import get_app_version

API_SERVICE = "fraud-api"
WORKER_SERVICE = "fraud-worker"
SOURCE_SERVICE = "fraud-source"

os.environ.setdefault("OTEL_SEMCONV_STABILITY_OPT_IN", "http")

PROCESS_METRICS: dict[str, list[str] | None] = {
    "process.memory.usage": None,
    "process.cpu.time": ["user", "system"],
    "process.thread.count": None,
}

logger = structlog.stdlib.get_logger(__name__)


def load_otel_env_file(path: Path = Path(".env")) -> None:
    """Переменные OTEL_* из .env для запуска через uv run.

    Settings читает .env сам, а OpenTelemetry SDK смотрит только в окружение процесса,
    поэтому без переноса отключение, адрес Collector и семплер из .env молча не работали бы.
    Выставленные в окружении значения главнее файла, как и у Settings. В контейнере .env нет.
    Адрес Collector по умолчанию — 127.0.0.1, а не localhost: localhost резолвится сначала
    в ::1, а Docker публикует порт только на IPv4, и экспорт падает с Network is down.
    """
    if path.is_file():
        for key, value in dotenv_values(path).items():
            if key.startswith("OTEL_") and value is not None:
                os.environ.setdefault(key, value)
    os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318")


def telemetry_disabled() -> bool:
    return os.environ.get("OTEL_SDK_DISABLED", "false").strip().lower() == "true"


def _set_in_resource_env(attribute: str) -> bool:
    pairs = os.environ.get("OTEL_RESOURCE_ATTRIBUTES", "").split(",")
    return any(pair.split("=", 1)[0].strip() == attribute for pair in pairs)


def build_resource(default_service: str) -> Resource:
    """Атрибуты ресурса из OTEL_SERVICE_NAME и OTEL_RESOURCE_ATTRIBUTES плюс разумные умолчания.

    service.instance.id по умолчанию — имя хоста и pid. В контейнере имя хоста совпадает
    с коротким id контейнера из docker ps, так что два воркера из --scale worker=2 различаются
    сами, без ручной настройки каждой реплики.
    """
    detected = Resource.create()
    attributes = dict(detected.attributes)
    if not os.environ.get("OTEL_SERVICE_NAME") and not _set_in_resource_env("service.name"):
        attributes["service.name"] = default_service
    if not _set_in_resource_env("service.instance.id"):
        attributes["service.instance.id"] = f"{socket.gethostname()}-{os.getpid()}"
    attributes.setdefault("service.version", get_app_version())
    attributes.setdefault("deployment.environment.name", "local")
    return Resource(attributes, detected.schema_url)


def _scaled(base: float, factors: Iterable[float]) -> list[float]:
    return sorted({round(base * factor, 4) for factor in factors})


def inference_buckets(settings: Settings) -> list[float]:
    """Границы вокруг INFERENCE_SECONDS: основная масса чуть выше искусственной задержки."""
    if settings.inference_seconds <= 0:
        return [0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
    factors = (0.5, 1.0, 1.025, 1.05, 1.1, 1.25, 1.5, 2, 3, 5, 10)
    return _scaled(settings.inference_seconds, factors)


def task_duration_buckets(settings: Settings) -> list[float]:
    """Границы вокруг времени, за которое один воркер разбирает полную очередь.

    С лимитом очереди задача живёт не дольше QUEUE_MAX_LENGTH × INFERENCE_SECONDS /
    WORKER_CONCURRENCY, это 5 секунд при настройках по умолчанию. Бакеты густо стоят
    вокруг этого значения и его долей: так видно и один воркер, и два.
    """
    drain = settings.retry_after_seconds
    factors = (0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5, 10, 20)
    return _scaled(drain, factors)


def api_buckets(settings: Settings) -> list[float]:
    """Ответ API — вставка строки и подтверждение брокера: миллисекунды, хвост до таймаута."""
    timeout = settings.publish_timeout_seconds
    fast = [0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5]
    return sorted({*fast, timeout, timeout * 2, timeout * 5})


def process_buckets(settings: Settings) -> list[float]:
    """Обработка сообщения: inference, запись в базу, при ошибке ещё пауза перед повтором."""
    retries = [settings.retry_base_seconds * 2**attempt for attempt in range(3)]
    return sorted({*inference_buckets(settings), *(round(delay, 4) for delay in retries)})


def metric_views(settings: Settings) -> list[View]:
    histograms = {
        "fraud.inference.duration": inference_buckets(settings),
        "fraud.task.duration": task_duration_buckets(settings),
        "fraud.task.queue_wait": task_duration_buckets(settings),
        "http.server.request.duration": api_buckets(settings),
        "messaging.publish.duration": api_buckets(settings),
        "messaging.process.duration": process_buckets(settings),
    }
    views = [
        View(instrument_name=name, aggregation=ExplicitBucketHistogramAggregation(bounds))
        for name, bounds in histograms.items()
    ]
    dropped = ("http.server.request.body.size", "http.server.response.body.size")
    views += [View(instrument_name=name, aggregation=DropAggregation()) for name in dropped]
    return views


def _clean_value(value: AttributeValue) -> AttributeValue:
    if isinstance(value, str):
        return mask_secrets(value) if "://" in value else value
    if isinstance(value, tuple | list) and all(isinstance(item, str) for item in value):
        return tuple(mask_secrets(str(item)) for item in value)
    return value


def _clean_attributes(attributes: Attributes) -> dict[str, AttributeValue]:
    return {key: _clean_value(value) for key, value in (attributes or {}).items()}


def redact_span(span: ReadableSpan) -> ReadableSpan:
    """Копия спана без паролей из URL в атрибутах, событиях и описании статуса.

    Исключения пишутся в спан вместе со стектрейсом и цепочкой причин, а сообщения
    библиотек (MLflow, драйверов) любят включать туда адрес с логином и паролем.
    """
    events = [
        Event(event.name, _clean_attributes(event.attributes), event.timestamp)
        for event in span.events
    ]
    status = span.status
    if status.description and "://" in status.description:
        status = Status(status.status_code, mask_secrets(status.description))
    return ReadableSpan(
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource,
        attributes=_clean_attributes(span.attributes),
        events=events,
        links=span.links,
        kind=span.kind,
        status=status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class RedactingSpanExporter(SpanExporter):
    """Обёртка экспортёра: та же маскировка секретов, что и в логах, но для трейсов."""

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        return self._inner.export([redact_span(span) for span in spans])

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._inner.force_flush(timeout_millis)


@dataclass
class Telemetry:
    tracer_provider: TracerProvider | None = None
    meter_provider: MeterProvider | None = None

    @property
    def enabled(self) -> bool:
        return self.tracer_provider is not None

    def flush(self, timeout_millis: int = 3000) -> None:
        """Отправить накопленное сейчас, не дожидаясь очередного интервала экспорта."""
        if self.meter_provider is not None:
            self.meter_provider.force_flush(timeout_millis)

    def shutdown(self, timeout_millis: int = 5000) -> None:
        """Досылает накопленное: для короткоживущего источника это последние значения метрик."""
        if self.tracer_provider is not None:
            self.tracer_provider.force_flush(timeout_millis)
            self.tracer_provider.shutdown()
        if self.meter_provider is not None:
            self.meter_provider.shutdown(timeout_millis=timeout_millis)


def create_providers(
    settings: Settings, resource: Resource
) -> tuple[TracerProvider, MeterProvider]:
    """Провайдеры с экспортом по OTLP/HTTP. Адрес, таймаут и семплер — только из OTEL_*."""
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(
        BatchSpanProcessor(RedactingSpanExporter(OTLPSpanExporter()))
    )
    reader = PeriodicExportingMetricReader(OTLPMetricExporter())
    meter_provider = MeterProvider(
        resource=resource, metric_readers=[reader], views=metric_views(settings)
    )
    return tracer_provider, meter_provider


def setup_telemetry(settings: Settings, resource: Resource, *, database: bool = False) -> Telemetry:
    """Включает экспорт трейсов и метрик процесса. Вызывается один раз из точки входа."""
    if telemetry_disabled():
        logger.info("телеметрия отключена через OTEL_SDK_DISABLED", _event="telemetry.disabled")
        return Telemetry()
    if isinstance(trace.get_tracer_provider(), TracerProvider):
        return Telemetry()

    tracer_provider, meter_provider = create_providers(settings, resource)
    trace.set_tracer_provider(tracer_provider)
    metrics.set_meter_provider(meter_provider)

    from opentelemetry.instrumentation.system_metrics import SystemMetricsInstrumentor

    SystemMetricsInstrumentor(config=PROCESS_METRICS).instrument(meter_provider=meter_provider)
    if database:
        from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor

        AsyncPGInstrumentor().instrument(  # type: ignore[no-untyped-call]
            tracer_provider=tracer_provider
        )

    logger.info(
        "телеметрия включена",
        _event="telemetry.enabled",
        endpoint=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318"),
        sampler=os.environ.get("OTEL_TRACES_SAMPLER", "parentbased_always_on"),
    )
    return Telemetry(tracer_provider=tracer_provider, meter_provider=meter_provider)


_queue_limits: dict[str, int] = {}


def _observe_queue_limits(options: CallbackOptions) -> Iterable[Observation]:
    return [Observation(limit, {"queue": queue}) for queue, limit in _queue_limits.items()]


def register_queue_limit(settings: Settings) -> None:
    """Лимит очереди как метрика: линия x-max-length на дашборде и знаменатель алерта.

    Инструмент с тем же именем SDK второй раз не создаёт, поэтому gauge один на процесс,
    а очереди с лимитами копятся в словаре, который читает его callback.
    """
    if not settings.bounded_queue:
        return
    first = not _queue_limits
    _queue_limits[settings.tasks_queue] = settings.queue_max_length
    if first:
        metrics.get_meter("fraud_detector").create_observable_gauge(
            "fraud.queue.max_length",
            callbacks=[_observe_queue_limits],
            unit="{message}",
            description="Лимит очереди задач x-max-length из конфигурации",
        )


async def run_in_executor[**P, T](
    executor: Executor, func: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Запускает func в пуле, передав туда контекст текущей задачи.

    Пул потоков не наследует contextvars. Без копии контекста спан inference стал бы корнем
    нового трейса, а в логах из потока пропали бы task_id и trace_id.
    """
    context = contextvars.copy_context()
    future = executor.submit(functools.partial(context.run, func, *args, **kwargs))
    return await asyncio.wrap_future(future)
