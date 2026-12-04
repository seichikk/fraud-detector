import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import uvicorn
from fakes import (
    DEAD_DATABASE,
    DEAD_RABBIT,
    FakePredictor,
    MemoryStore,
    counter_value,
    make_message,
    make_transaction,
    metric_points,
)
from faststream.rabbit import RabbitBroker, TestRabbitBroker
from httpx import ASGITransport, AsyncClient
from numpy.typing import NDArray
from opentelemetry import trace
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from fraud_detector import worker
from fraud_detector.core.config import Settings
from fraud_detector.messaging import publish_task, tasks_exchange
from fraud_detector.ml import MlflowPredictor
from fraud_detector.schemas.tasks import TaskMessage, TaskResult, Transaction
from fraud_detector.worker import (
    WorkerState,
    build_broker,
    create_worker_app,
    process_task,
    retry_delay,
)


@pytest.fixture
def worker_settings() -> Settings:
    return Settings(
        rabbit_url=DEAD_RABBIT,
        database_url=DEAD_DATABASE,
        retry_base_seconds=0,
        worker_concurrency=2,
    )


@pytest.fixture
def executor() -> Iterator[ThreadPoolExecutor]:
    pool = ThreadPoolExecutor(max_workers=2)
    yield pool
    pool.shutdown(wait=True)


@pytest.fixture
def state(worker_settings: Settings, executor: ThreadPoolExecutor) -> WorkerState:
    return WorkerState(
        settings=worker_settings,
        executor=executor,
        predictor=FakePredictor(),
        store=MemoryStore(),
    )


@pytest.fixture
async def broker(state: WorkerState) -> AsyncIterator[RabbitBroker]:
    real = build_broker(state)
    async with TestRabbitBroker(real) as test_broker:
        yield test_broker


async def publish(broker: RabbitBroker, settings: Settings, body: str | bytes) -> None:
    await broker.publish(body, exchange=tasks_exchange(settings), routing_key=settings.tasks_queue)


async def test_valid_task_is_scored_and_saved(broker: RabbitBroker, state: WorkerState) -> None:
    message = make_message()

    await publish(broker, state.settings, message.model_dump_json(by_alias=True))

    assert isinstance(state.store, MemoryStore)
    result = state.store.results[message.task_id]
    assert result.is_fraud is True
    assert result.fraud_probability == pytest.approx(0.9)
    assert result.model_version == "7"
    assert result.started_at <= result.finished_at
    assert state.stats.processed == 1
    assert state.stats.in_flight == 0


async def test_low_probability_is_not_fraud(broker: RabbitBroker, state: WorkerState) -> None:
    state.predictor = FakePredictor(probability=0.1)
    message = make_message()

    await publish(broker, state.settings, message.model_dump_json(by_alias=True))

    assert isinstance(state.store, MemoryStore)
    assert state.store.results[message.task_id].is_fraud is False


async def test_redelivery_does_not_duplicate_result(
    broker: RabbitBroker, state: WorkerState
) -> None:
    body = make_message().model_dump_json(by_alias=True)

    await publish(broker, state.settings, body)
    await publish(broker, state.settings, body)

    assert isinstance(state.store, MemoryStore)
    assert len(state.store.results) == 1
    assert state.stats.processed == 1
    assert state.stats.duplicates == 1


async def test_message_with_wrong_schema_is_rejected(
    broker: RabbitBroker, state: WorkerState
) -> None:
    await publish(broker, state.settings, b"{not a json")
    await publish(broker, state.settings, '{"task_id": "nope"}')

    assert isinstance(state.store, MemoryStore)
    assert state.store.results == {}
    assert state.stats.rejected == 2
    assert isinstance(state.predictor, FakePredictor)
    assert state.predictor.calls == 0


async def test_failed_inference_is_returned_to_queue(
    broker: RabbitBroker, state: WorkerState
) -> None:
    state.predictor = FakePredictor(fail=True)

    with pytest.raises(ValueError, match="модель не смогла"):
        await publish(broker, state.settings, make_message().model_dump_json(by_alias=True))

    assert state.stats.failed == 1
    assert state.stats.in_flight == 0


async def test_worker_without_model_refuses_to_process(state: WorkerState) -> None:
    state.predictor = None

    with pytest.raises(RuntimeError, match="не готов"):
        await process_task(state, make_message())


def test_retry_delay_grows_exponentially() -> None:
    settings = Settings(retry_base_seconds=0.5)

    assert [retry_delay(settings, attempt) for attempt in (1, 2, 3)] == [0.5, 1.0, 2.0]


def test_prefetch_keeps_one_task_ready_for_thread_pool() -> None:
    assert Settings(worker_concurrency=6).effective_prefetch == 7
    assert Settings(worker_concurrency=6, prefetch_count=0).effective_prefetch == 0


def test_mlflow_predictor_uses_model_probability() -> None:
    class Model:
        def predict_proba(self, frame: object) -> NDArray[np.float64]:
            return np.asarray([[0.3, 0.7]])

    predictor = MlflowPredictor(model=Model(), version="3", inference_seconds=0)

    assert predictor.predict(make_transaction()) == pytest.approx(0.7)


async def test_worker_http_endpoints_answer(worker_settings: Settings) -> None:
    app = create_worker_app(worker_settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://w") as http:
        liveness = await http.get("/healthz")
        stats = await http.get("/stats")

    assert liveness.status_code == 200
    assert liveness.json() == {"status": "ok"}
    assert stats.json()["prefetch"] == 3
    assert stats.json()["model_version"] is None


async def test_process_scores_with_loaded_model(state: WorkerState) -> None:
    app = create_worker_app(state.settings, state)
    transaction = make_transaction().model_dump(by_alias=True)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://w") as http:
        response = await http.post("/process", json=transaction)

    assert response.status_code == 200
    assert response.json() == {
        "prediction": "FRAUD",
        "is_fraud": True,
        "fraud_probability": pytest.approx(0.9),
        "threshold": 0.5,
        "model_name": "FraudDetectionModel",
        "model_version": "7",
        "model_alias": "champion",
    }


async def test_process_rejects_invalid_transaction(state: WorkerState) -> None:
    app = create_worker_app(state.settings, state)
    transaction = make_transaction().model_dump(by_alias=True)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://w") as http:
        response = await http.post("/process", json={**transaction, "amount": -1})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["amount"]
    assert isinstance(state.predictor, FakePredictor)
    assert state.predictor.calls == 0


async def test_process_without_model_is_unavailable(worker_settings: Settings) -> None:
    app = create_worker_app(worker_settings)
    transaction = make_transaction().model_dump(by_alias=True)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://w") as http:
        response = await http.post("/process", json=transaction)
        wrong_method = await http.get("/process")

    assert response.status_code == 503
    assert wrong_method.status_code == 405


def by_name(exported: InMemorySpanExporter) -> dict[str, list[ReadableSpan]]:
    grouped: dict[str, list[ReadableSpan]] = {}
    for span in exported.get_finished_spans():
        grouped.setdefault(span.name, []).append(span)
    return grouped


async def test_task_trace_continues_from_publisher(
    broker: RabbitBroker, state: WorkerState, spans: InMemorySpanExporter
) -> None:
    message = make_message()
    with trace.get_tracer("test").start_as_current_span("POST /api/v1/tasks") as parent:
        await publish_task(broker, state.settings, message)

    named = by_name(spans)
    process = named["tasks.tasks process"][0]
    inference = named["inference"][0]
    save = named["db.save_result"][0]
    trace_id = parent.get_span_context().trace_id
    assert {span.context.trace_id for span in spans.get_finished_spans()} == {trace_id}
    assert inference.parent is not None
    assert inference.parent.span_id == process.context.span_id
    assert save.parent is not None
    assert save.parent.span_id == process.context.span_id
    assert inference.attributes is not None
    assert inference.attributes["ml.model.alias"] == "champion"
    assert inference.attributes["ml.model.version"] == "7"
    assert process.attributes is not None
    assert process.attributes["fraud.task.id"] == str(message.task_id)
    assert process.attributes["fraud.delivery.attempt"] == 1


async def test_handler_logs_carry_task_id_from_header(
    broker: RabbitBroker, state: WorkerState, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    message = make_message()

    await publish_task(broker, state.settings, message)

    done = [record.msg for record in caplog.records if isinstance(record.msg, dict)]
    task_records = [entry for entry in done if entry.get("_event") == "task.done"]
    assert task_records
    assert task_records[0]["task_id"] == str(message.task_id)
    assert len(task_records[0]["trace_id"]) == 32


async def test_failure_is_visible_in_trace_and_metrics(
    broker: RabbitBroker,
    state: WorkerState,
    spans: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    state.predictor = FakePredictor(fail=True)
    errors_before = counter_value(metric_reader, "fraud.worker.tasks", result="error")

    with pytest.raises(ValueError, match="модель не смогла"):
        await publish(broker, state.settings, make_message().model_dump_json(by_alias=True))

    named = by_name(spans)
    process = named["tasks.tasks process"][0]
    inference = named["inference"][0]
    assert process.status.status_code is StatusCode.ERROR
    assert inference.status.status_code is StatusCode.ERROR
    assert any(event.name == "exception" for event in inference.events)
    assert any(event.name == "retry_scheduled" for event in process.events)
    assert counter_value(metric_reader, "fraud.worker.tasks", result="error") == errors_before + 1


async def test_last_attempt_is_reported_as_dead_letter(
    broker: RabbitBroker,
    state: WorkerState,
    spans: InMemorySpanExporter,
    metric_reader: InMemoryMetricReader,
) -> None:
    state.predictor = FakePredictor(fail=True)
    dlq_before = counter_value(metric_reader, "fraud.worker.tasks", result="dlq")
    redeliveries_before = counter_value(metric_reader, "fraud.worker.redeliveries")
    body = make_message().model_dump_json(by_alias=True)

    with pytest.raises(ValueError, match="модель не смогла"):
        await broker.publish(
            body,
            exchange=tasks_exchange(state.settings),
            routing_key=state.settings.tasks_queue,
            headers={"x-delivery-count": state.settings.max_deliveries - 1},
        )

    process = by_name(spans)["tasks.tasks process"][0]
    assert process.attributes is not None
    assert process.attributes["fraud.delivery.attempt"] == state.settings.max_deliveries
    dead = [event for event in process.events if event.name == "dead_lettered"]
    assert dead
    assert dead[0].attributes is not None
    assert dead[0].attributes["reason"] == "delivery_limit"
    assert counter_value(metric_reader, "fraud.worker.tasks", result="dlq") == dlq_before + 1
    assert counter_value(metric_reader, "fraud.worker.redeliveries") == redeliveries_before + 1


async def test_garbage_is_dead_lettered_in_trace(
    broker: RabbitBroker, state: WorkerState, spans: InMemorySpanExporter
) -> None:
    await publish(broker, state.settings, b"{not a json")

    process = by_name(spans)["tasks.tasks process"][0]
    assert process.status.status_code is StatusCode.ERROR
    reasons = [
        (event.attributes or {}).get("reason")
        for event in process.events
        if event.name == "dead_lettered"
    ]
    assert reasons == ["schema"]


async def test_successful_task_updates_metrics(
    broker: RabbitBroker, state: WorkerState, metric_reader: InMemoryMetricReader
) -> None:
    ok_before = counter_value(metric_reader, "fraud.worker.tasks", result="ok")

    await publish_task(broker, state.settings, make_message())

    assert counter_value(metric_reader, "fraud.worker.tasks", result="ok") == ok_before + 1
    assert metric_points(metric_reader, "fraud.inference.duration")
    assert metric_points(metric_reader, "fraud.task.duration")
    assert counter_value(metric_reader, "fraud.worker.in_flight") == 0


async def test_shutdown_is_logged_and_traced(
    state: WorkerState, spans: InMemorySpanExporter, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    app = create_worker_app(state.settings, state)

    await app.stop()

    events = [record.msg.get("_event") for record in caplog.records if isinstance(record.msg, dict)]
    assert events.index("shutdown.started") < events.index("shutdown.finished")
    shutdown = by_name(spans)["worker.shutdown"][0]
    assert shutdown.attributes is not None
    assert shutdown.attributes["fraud.worker.unfinished"] == 0


def test_main_runs_traced_app_and_flushes_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[object] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append(app))

    worker.main()

    assert type(served[0]).__name__ == "OpenTelemetryMiddleware"


async def test_message_without_header_still_logs_task_id(
    broker: RabbitBroker, state: WorkerState, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    message = make_message()

    await publish(broker, state.settings, message.model_dump_json(by_alias=True))

    done = [
        record.msg
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("_event") == "task.done"
    ]
    assert done[0]["task_id"] == str(message.task_id)


async def test_task_duration_includes_database_write(
    broker: RabbitBroker, state: WorkerState, metric_reader: InMemoryMetricReader
) -> None:
    class SlowStore(MemoryStore):
        async def save_result(self, message: TaskMessage, result: TaskResult) -> bool:
            await asyncio.sleep(0.2)
            return await super().save_result(message, result)

    state.store = SlowStore()
    before = sum(point.sum for point in metric_points(metric_reader, "fraud.task.duration"))

    await publish_task(broker, state.settings, make_message())

    after = sum(point.sum for point in metric_points(metric_reader, "fraud.task.duration"))
    assert after - before >= 0.2


async def test_cancelled_task_is_reported_as_unfinished(
    broker: RabbitBroker, state: WorkerState, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    started = threading.Event()

    class SlowPredictor(FakePredictor):
        def predict(self, transaction: Transaction) -> float:
            started.set()
            return super().predict(transaction)

    state.predictor = SlowPredictor(delay=0.5)
    publishing = asyncio.create_task(publish_task(broker, state.settings, make_message()))
    assert await asyncio.to_thread(started.wait, 5)

    publishing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await publishing
    await create_worker_app(state.settings, state).stop()

    assert state.stats.cancelled == 1
    finished = [
        (record.levelname, record.msg)
        for record in caplog.records
        if isinstance(record.msg, dict) and record.msg.get("_event") == "shutdown.finished"
    ]
    level, entry = finished[0]
    assert entry["unfinished"] == 1
    assert level == "WARNING"


async def test_naive_created_at_does_not_turn_success_into_error(
    broker: RabbitBroker, state: WorkerState
) -> None:
    message = make_message()
    body = message.model_dump(mode="json", by_alias=True)
    body["created_at"] = "2026-11-13T12:00:00"

    await publish(broker, state.settings, json.dumps(body))

    assert state.stats.processed == 1
    assert state.stats.failed == 0


async def test_cancel_during_retry_pause_is_counted(state: WorkerState) -> None:
    state.settings = state.settings.model_copy(update={"retry_base_seconds": 30})
    state.predictor = FakePredictor(fail=True)
    async with TestRabbitBroker(build_broker(state)) as broker:
        publishing = asyncio.create_task(publish_task(broker, state.settings, make_message()))
        while state.stats.failed == 0:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        publishing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await publishing

    assert state.stats.cancelled == 1
    assert state.stats.in_flight == 0
