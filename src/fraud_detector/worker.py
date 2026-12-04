import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import structlog
import uvicorn
from faststream import AckPolicy
from faststream.asgi import AsgiFastStream, AsgiResponse, Request, get, make_ping_asgi, post
from faststream.asgi.types import Scope
from faststream.exceptions import RejectMessage
from faststream.rabbit import Channel, RabbitBroker
from faststream.rabbit.annotations import RabbitMessage
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode
from pydantic import ValidationError

from fraud_detector.core.config import Settings, get_settings
from fraud_detector.core.logs import setup_logging
from fraud_detector.core.metrics import (
    INFERENCE_DURATION,
    QUEUE_WAIT,
    TASK_DURATION,
    WORKER_IN_FLIGHT,
    WORKER_REDELIVERIES,
    WORKER_TASKS,
)
from fraud_detector.core.telemetry import (
    WORKER_SERVICE,
    build_resource,
    load_otel_env_file,
    register_queue_limit,
    run_in_executor,
    setup_telemetry,
)
from fraud_detector.db.engine import create_engine
from fraud_detector.db.tasks import ResultStore, TaskRepository, ensure_schema
from fraud_detector.messaging import (
    dead_letter_queue_name,
    declare_dead_letters,
    make_broker,
    tasks_exchange,
    tasks_queue,
)
from fraud_detector.ml import Predictor, load_predictor
from fraud_detector.schemas.tasks import Prediction, TaskMessage, TaskResult, Transaction

logger = structlog.stdlib.get_logger(__name__)
tracer = trace.get_tracer(__name__)


@dataclass
class WorkerStats:
    in_flight: int = 0
    processed: int = 0
    duplicates: int = 0
    rejected: int = 0
    failed: int = 0
    cancelled: int = 0


@dataclass
class WorkerState:
    settings: Settings
    executor: ThreadPoolExecutor
    predictor: Predictor | None = None
    store: ResultStore | None = None
    stats: WorkerStats = field(default_factory=WorkerStats)
    shutdown_span: Span | None = None
    shutdown_started: float | None = None


async def raw_body(message: RabbitMessage) -> bytes:
    return message.body


def retry_delay(settings: Settings, attempt: int) -> float:
    return float(settings.retry_base_seconds * 2 ** (attempt - 1))


def as_utc(moment: datetime) -> datetime:
    """Время без пояса считаем UTC: так его пишут и API, и источник."""
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def delivery_attempt(raw: RabbitMessage) -> int:
    """Номер попытки: quorum-очередь сама считает доставки в заголовке x-delivery-count."""
    return int(raw.headers.get("x-delivery-count", 0) or 0) + 1


def run_inference(
    settings: Settings, predictor: Predictor, message: TaskMessage
) -> tuple[datetime, float]:
    """Работает в потоке пула. Контекст передан через run_in_executor, поэтому спан inference
    становится дочерним к спану process, а не корнем нового трейса."""
    attributes = {
        "ml.model.name": settings.mlflow_model_name,
        "ml.model.alias": settings.mlflow_model_alias,
        "ml.model.version": predictor.version,
        "fraud.task.id": str(message.task_id),
    }
    with tracer.start_as_current_span(
        "inference", attributes=attributes, record_exception=False, set_status_on_exception=False
    ) as span:
        started_at = datetime.now(UTC)
        began = time.perf_counter()
        try:
            probability = predictor.predict(message.transaction)
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))
            raise
        finally:
            INFERENCE_DURATION.record(time.perf_counter() - began)
        span.set_attribute("fraud.probability", probability)
    return started_at, probability


async def save_result(store: ResultStore, message: TaskMessage, result: TaskResult) -> bool:
    attributes = {
        "db.system.name": "postgresql",
        "db.collection.name": "tasks",
        "db.operation.name": "INSERT ON CONFLICT",
        "fraud.task.id": str(message.task_id),
    }
    with tracer.start_as_current_span(
        "db.save_result",
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            saved = await store.save_result(message, result)
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise
        span.set_attribute("fraud.task.duplicate", not saved)
    return saved


async def process_task(state: WorkerState, message: TaskMessage) -> bool:
    predictor, store = state.predictor, state.store
    if predictor is None or store is None:
        raise RuntimeError("Воркер ещё не готов: нет модели или хранилища")

    started_at, probability = await run_in_executor(
        state.executor, run_inference, state.settings, predictor, message
    )
    result = TaskResult(
        is_fraud=probability >= state.settings.prediction_threshold,
        fraud_probability=probability,
        model_version=predictor.version,
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )
    saved = await save_result(store, message, result)
    if saved:
        done_at = datetime.now(UTC)
        created_at = as_utc(message.created_at)
        queue_wait = max(0.0, (started_at - created_at).total_seconds())
        total = max(0.0, (done_at - created_at).total_seconds())
        QUEUE_WAIT.record(queue_wait)
        TASK_DURATION.record(total)
        logger.info(
            "задача обработана, результат записан",
            _event="task.done",
            is_fraud=result.is_fraud,
            fraud_probability=round(probability, 4),
            model_version=result.model_version,
            queue_wait_seconds=round(queue_wait, 3),
            total_seconds=round(total, 3),
        )
    return saved


def build_broker(state: WorkerState) -> RabbitBroker:
    settings = state.settings
    broker = make_broker(settings.rabbit_url, graceful_timeout=settings.worker_graceful_timeout)
    dlq = dead_letter_queue_name(settings)

    async def handle_attempt(message: TaskMessage, attempt: int, span: Span) -> bool:
        try:
            return await process_task(state, message)
        except Exception as exc:
            state.stats.failed += 1
            span.set_status(
                Status(
                    StatusCode.ERROR,
                    f"попытка {attempt} из {settings.max_deliveries}: {type(exc).__name__}",
                )
            )
            logger.error(
                "обработка задачи упала",
                _event="task.failed",
                attempt=attempt,
                max_attempts=settings.max_deliveries,
                exc_info=exc,
            )
            if attempt >= settings.max_deliveries:
                WORKER_TASKS.add(1, {"result": "dlq"})
                span.add_event(
                    "dead_lettered",
                    {"reason": "delivery_limit", "attempt": attempt, "queue": dlq},
                )
                logger.error(
                    "попытки исчерпаны, задача переведена в DLQ",
                    _event="task.dead_lettered",
                    reason="delivery_limit",
                    attempts=attempt,
                    dlq=dlq,
                )
            else:
                WORKER_TASKS.add(1, {"result": "error"})
                delay = retry_delay(settings, attempt)
                span.add_event("retry_scheduled", {"attempt": attempt, "delay_seconds": delay})
                await asyncio.sleep(delay)
            raise

    @broker.subscriber(
        tasks_queue(settings),
        tasks_exchange(settings),
        channel=Channel(prefetch_count=settings.effective_prefetch),
        ack_policy=AckPolicy.NACK_ON_ERROR,
        decoder=raw_body,
    )
    async def handle_task(body: bytes, raw: RabbitMessage) -> None:
        span = trace.get_current_span()
        attempt = delivery_attempt(raw)
        span.set_attribute("fraud.delivery.attempt", attempt)
        span.set_attribute("fraud.delivery.max_attempts", settings.max_deliveries)
        if attempt > 1:
            WORKER_REDELIVERIES.add(1)

        try:
            message = TaskMessage.model_validate_json(body)
        except ValidationError as exc:
            state.stats.rejected += 1
            WORKER_TASKS.add(1, {"result": "dlq"})
            span.set_status(Status(StatusCode.ERROR, "сообщение не подходит под схему"))
            span.add_event(
                "dead_lettered", {"reason": "schema", "errors": exc.error_count(), "queue": dlq}
            )
            logger.error(
                "сообщение не подходит под схему, переведено в DLQ без повторов",
                _event="task.dead_lettered",
                reason="schema",
                errors=exc.error_count(),
                message_id=raw.message_id,
                dlq=dlq,
            )
            raise RejectMessage from None

        structlog.contextvars.bind_contextvars(task_id=str(message.task_id))
        span.set_attribute("fraud.task.id", str(message.task_id))
        span.set_attribute("fraud.task.source", message.source)
        state.stats.in_flight += 1
        WORKER_IN_FLIGHT.add(1)
        try:
            saved = await handle_attempt(message, attempt, span)
        except asyncio.CancelledError:
            state.stats.cancelled += 1
            WORKER_TASKS.add(1, {"result": "cancelled"})
            span.set_status(Status(StatusCode.ERROR, "обработка прервана остановкой воркера"))
            span.add_event("cancelled_on_shutdown", {"attempt": attempt})
            logger.warning(
                "обработка прервана остановкой воркера, брокер вернёт задачу в очередь",
                _event="task.cancelled",
                attempt=attempt,
            )
            raise
        finally:
            state.stats.in_flight -= 1
            WORKER_IN_FLIGHT.add(-1)

        if saved:
            state.stats.processed += 1
            WORKER_TASKS.add(1, {"result": "ok"})
        else:
            state.stats.duplicates += 1
            WORKER_TASKS.add(1, {"result": "duplicate"})
            span.add_event("duplicate_skipped")
            logger.info("задача уже обработана, повтор пропущен", _event="task.duplicate")

    return broker


def json_response(payload: object, status_code: int = 200) -> AsgiResponse:
    return AsgiResponse(
        json.dumps(payload, ensure_ascii=False).encode(),
        status_code=status_code,
        headers={"content-type": "application/json"},
    )


def create_worker_app(settings: Settings, state: WorkerState | None = None) -> AsgiFastStream:
    if state is None:
        executor = ThreadPoolExecutor(
            max_workers=settings.worker_concurrency, thread_name_prefix="inference"
        )
        state = WorkerState(settings=settings, executor=executor)
    broker = build_broker(state)
    engine = create_engine(settings.database_url)

    async def prepare() -> None:
        await ensure_schema(engine)
        state.store = TaskRepository(engine)
        state.predictor = await load_predictor(settings)
        await broker.connect()
        await declare_dead_letters(broker, settings)
        logger.info(
            "воркер готов принимать задачи",
            _event="worker.ready",
            concurrency=settings.worker_concurrency,
            prefetch=settings.effective_prefetch,
            inference_seconds=settings.inference_seconds,
            queue=settings.tasks_queue,
        )

    async def begin_shutdown() -> None:
        state.shutdown_started = time.monotonic()
        state.shutdown_span = tracer.start_span(
            "worker.shutdown",
            attributes={
                "fraud.worker.in_flight_at_start": state.stats.in_flight,
                "fraud.worker.graceful_timeout_seconds": settings.worker_graceful_timeout,
            },
        )
        logger.info(
            "начинается мягкая остановка: новые задачи не берём, начатые доводим до конца",
            _event="shutdown.started",
            in_flight=state.stats.in_flight,
            graceful_timeout=settings.worker_graceful_timeout,
        )

    async def release() -> None:
        unfinished = state.stats.in_flight + state.stats.cancelled
        await asyncio.to_thread(state.executor.shutdown, wait=True)
        await engine.dispose()
        took = None
        if state.shutdown_started is not None:
            took = round(time.monotonic() - state.shutdown_started, 3)
        log = logger.warning if unfinished else logger.info
        log(
            "воркер остановлен",
            _event="shutdown.finished",
            unfinished=unfinished,
            took_seconds=took,
            stats=asdict(state.stats),
        )
        if state.shutdown_span is not None:
            state.shutdown_span.set_attribute("fraud.worker.unfinished", unfinished)
            state.shutdown_span.set_attribute("fraud.worker.processed", state.stats.processed)
            state.shutdown_span.end()

    @get
    async def liveness(scope: Scope) -> AsgiResponse:
        return json_response({"status": "ok"})

    @get
    async def stats(scope: Scope) -> AsgiResponse:
        return json_response(
            {
                **asdict(state.stats),
                "model_version": state.predictor.version if state.predictor else None,
                "concurrency": settings.worker_concurrency,
                "prefetch": settings.effective_prefetch,
            }
        )

    @post
    async def process(scope: Scope, request: Request) -> AsgiResponse:
        predictor = state.predictor
        if predictor is None:
            logger.warning("POST /process до загрузки модели, ответ 503", _event="worker.503")
            return json_response({"detail": "модель ещё не загружена"}, status_code=503)
        try:
            transaction = Transaction.model_validate_json(await request.body())
        except ValidationError as exc:
            errors = exc.errors(include_url=False, include_context=False, include_input=False)
            return json_response({"detail": errors}, status_code=422)

        probability = await run_in_executor(state.executor, predictor.predict, transaction)
        is_fraud = probability >= settings.prediction_threshold
        prediction = Prediction(
            prediction="FRAUD" if is_fraud else "NORMAL",
            is_fraud=is_fraud,
            fraud_probability=probability,
            threshold=settings.prediction_threshold,
            model_name=settings.mlflow_model_name,
            model_version=predictor.version,
            model_alias=settings.mlflow_model_alias,
        )
        return json_response(prediction.model_dump(mode="json"))

    return AsgiFastStream(
        broker,
        asgi_routes=[
            ("/healthz", liveness),
            ("/health", make_ping_asgi(broker, timeout=settings.health_timeout_seconds)),
            ("/stats", stats),
            ("/process", process),
        ],
        logger=logging.getLogger("fraud_detector.worker.app"),
        on_startup=[prepare],
        on_shutdown=[begin_shutdown],
        after_shutdown=[release],
    )


def traced_http(app: AsgiFastStream) -> Any:
    """HTTP-ручки воркера тоже дают трейсы, кроме проверок живости и статистики."""
    from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware

    return OpenTelemetryMiddleware(
        app, excluded_urls="/healthz$,/health$,/stats$", exclude_spans=["receive", "send"]
    )


def main() -> None:
    settings = get_settings()
    load_otel_env_file()
    resource = build_resource(WORKER_SERVICE)
    setup_logging(settings.log_level, resource.attributes)
    telemetry = setup_telemetry(settings, resource, database=True)
    register_queue_limit(settings)
    try:
        uvicorn.run(
            traced_http(create_worker_app(settings)),
            host=settings.worker_host,
            port=settings.worker_port,
            log_config=None,
            access_log=False,
        )
    finally:
        telemetry.shutdown()
