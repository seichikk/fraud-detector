import io
import json
import logging
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import structlog
from opentelemetry import trace

from fraud_detector.core.logs import ThrottleFilter, mask_secrets, setup_logging

IDENTITY = {
    "service.name": "fraud-worker",
    "deployment.environment.name": "test",
    "service.instance.id": "abc123-1",
    "service.version": "9.9.9",
}

type ReadLogs = Callable[[], list[dict[str, Any]]]


@pytest.fixture
def json_logs() -> Iterator[ReadLogs]:
    stream = io.StringIO()
    setup_logging("DEBUG", IDENTITY, stream=stream)

    def read() -> list[dict[str, Any]]:
        lines = stream.getvalue().strip().splitlines()
        return [json.loads(line) for line in lines]

    yield read
    logging.getLogger().handlers.clear()


def test_structlog_record_is_json_with_identity(json_logs: ReadLogs) -> None:
    structlog.stdlib.get_logger("fraud_detector.test").info(
        "модель загружена", _event="model.loaded", model_version="3"
    )

    record = json_logs()[-1]
    assert record["message"] == "модель загружена"
    assert record["event"] == "model.loaded"
    assert record["level"] == "info"
    assert record["service"] == "fraud-worker"
    assert record["env"] == "test"
    assert record["instance"] == "abc123-1"
    assert record["logger"] == "fraud_detector.test"
    assert record["model_version"] == "3"
    assert record["timestamp"].endswith("Z")
    assert list(record)[:4] == ["timestamp", "level", "service", "event"]


def test_library_records_share_the_same_format(json_logs: ReadLogs) -> None:
    library = logging.getLogger("faststream")
    library.warning("брокер %s недоступен", "rabbitmq", extra={"queue": "q"})

    record = json_logs()[-1]
    assert record["message"] == "брокер rabbitmq недоступен"
    assert record["level"] == "warning"
    assert record["service"] == "fraud-worker"
    assert record["queue"] == "q"


def test_bound_task_id_and_span_ids_are_added_automatically(json_logs: ReadLogs) -> None:
    logger = structlog.stdlib.get_logger("fraud_detector.test")
    tracer = trace.get_tracer("test")

    with (
        structlog.contextvars.bound_contextvars(task_id="t-1"),
        tracer.start_as_current_span("process") as span,
    ):
        logger.info("внутри обработчика")
        logging.getLogger("faststream").info("запись библиотеки")

    context = span.get_span_context()
    records = json_logs()[-2:]
    assert len(records) == 2
    for record in records:
        assert record["task_id"] == "t-1"
        assert record["trace_id"] == format(context.trace_id, "032x")
        assert record["span_id"] == format(context.span_id, "016x")


def test_record_outside_span_has_no_trace_fields(json_logs: ReadLogs) -> None:
    structlog.stdlib.get_logger("x").info("без спана")

    record = json_logs()[-1]
    assert "trace_id" not in record
    assert "task_id" not in record


def test_exception_is_logged_with_stack_trace(json_logs: ReadLogs) -> None:
    logger = structlog.stdlib.get_logger("x")
    try:
        raise ValueError("модель не смогла")
    except ValueError as exc:
        logger.error("упало", attempt=2, exc_info=exc)

    record = json_logs()[-1]
    assert record["level"] == "error"
    assert record["attempt"] == 2
    assert "Traceback" in record["exception"]
    assert "ValueError: модель не смогла" in record["exception"]


def test_passwords_never_reach_the_log(json_logs: ReadLogs) -> None:
    logger = structlog.stdlib.get_logger("x")
    logger.info(
        "подключаюсь к postgresql+asyncpg://fraud:s3cret@db:5432/fraud",
        dsn="amqp://guest:guest-pass@rabbitmq:5672/",
        password="hunter2",  # noqa: S106
    )
    logging.getLogger("aiormq.lib").warning("connect to amqp://user:topsecret@host/")

    output = json.dumps(json_logs())
    assert "s3cret" not in output
    assert "guest-pass" not in output
    assert "hunter2" not in output
    assert "fraud:***@db" in output


def test_mask_secrets_keeps_url_without_password() -> None:
    assert mask_secrets("http://otel-collector:4318") == "http://otel-collector:4318"
    assert mask_secrets("amqp://u:p@h/") == "amqp://u:***@h/"
    assert mask_secrets("http://h/path?mail=a@b") == "http://h/path?mail=a@b"


@pytest.mark.parametrize(
    ("raw", "masked"),
    [
        ("http://:secret@127.0.0.1:4318", "http://:***@127.0.0.1:4318"),
        ("http://user:p@ss@host/x", "http://user:***@host/x"),
        ("https://ghp_token@github.com/repo", "https://***@github.com/repo"),
        (
            "сначала amqp://a:b@r/ потом pg://c:d@db/x",
            "сначала amqp://a:***@r/ потом pg://c:***@db/x",
        ),
    ],
)
def test_mask_secrets_hides_whole_password(raw: str, masked: str) -> None:
    assert mask_secrets(raw) == masked


def test_level_comes_from_configuration() -> None:
    stream = io.StringIO()
    setup_logging("WARNING", IDENTITY, stream=stream)
    structlog.stdlib.get_logger("x").info("не попадёт")
    structlog.stdlib.get_logger("x").warning("попадёт")

    lines = stream.getvalue().strip().splitlines()
    logging.getLogger().handlers.clear()
    assert [json.loads(line)["message"] for line in lines] == ["попадёт"]


def test_throttle_filter_lets_one_exporter_complaint_per_period() -> None:
    throttle = ThrottleFilter(period=60)

    def record(name: str, msg: str) -> logging.LogRecord:
        return logging.LogRecord(name, logging.WARNING, __file__, 1, msg, None, None)

    exporter = "opentelemetry.exporter.otlp.proto.http.trace_exporter"
    assert throttle.filter(record(exporter, "Transient error %s")) is True
    assert throttle.filter(record(exporter, "Transient error %s")) is False
    assert throttle.filter(record(exporter, "другая жалоба")) is True
    assert throttle.filter(record("fraud_detector.worker", "x")) is True
    assert throttle.filter(record("fraud_detector.worker", "x")) is True
