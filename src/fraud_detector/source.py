import argparse
import asyncio
import csv
import itertools
import secrets
import signal
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import structlog
from faststream.rabbit import RabbitBroker
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Link, SpanKind, Status, StatusCode

from fraud_detector.core.config import Settings, get_settings
from fraud_detector.core.logs import setup_logging
from fraud_detector.core.metrics import (
    SOURCE_BACKOFF,
    SOURCE_PAUSE,
    SOURCE_PUBLISHED,
    SOURCE_REJECTED,
)
from fraud_detector.core.telemetry import (
    SOURCE_SERVICE,
    Telemetry,
    build_resource,
    load_otel_env_file,
    register_queue_limit,
    setup_telemetry,
)
from fraud_detector.messaging import TaskRejectedError, declare_topology, make_broker, publish_task
from fraud_detector.schemas.tasks import TaskMessage, Transaction

logger = structlog.stdlib.get_logger(__name__)
tracer = trace.get_tracer(__name__)

RESUME_AFTER_SECONDS = 5.0

TASK_NAMESPACE = uuid.UUID("5b1f3c3e-8a0e-4a8e-9c2a-7f6d4b1e2a90")
COLUMNS = [field.alias or name for name, field in Transaction.model_fields.items()]


class Backoff:
    def __init__(self, minimum: float, maximum: float) -> None:
        self.minimum = minimum
        self.maximum = maximum
        self.delay = 0.0

    def on_reject(self) -> float:
        self.delay = min(self.maximum, max(self.minimum, self.delay * 2))
        jitter = 0.5 + secrets.randbelow(501) / 1000
        return self.delay * jitter

    def on_success(self) -> None:
        self.delay = self.delay / 2 if self.delay / 2 >= self.minimum else 0.0


@dataclass
class SourceStats:
    published: int = 0
    rejected: int = 0
    pause_seconds: float = 0.0
    waited_seconds: float = 0.0
    throttled: bool = False
    last_reject: float = 0.0

    def on_reject(self, pause: float, reason: str) -> None:
        self.rejected += 1
        self.pause_seconds = pause
        self.last_reject = time.monotonic()
        if not self.throttled:
            self.throttled = True
            logger.warning(
                "брокер отказал: очередь заполнена, источник замедляется",
                _event="source.throttled",
                reason=reason,
                pause_ms=round(pause * 1000),
                published=self.published,
            )

    def on_publish(self, pause: float) -> None:
        self.published += 1
        self.pause_seconds = pause
        calm = time.monotonic() - self.last_reject >= RESUME_AFTER_SECONDS
        if self.throttled and pause == 0 and calm:
            self.throttled = False
            logger.info(
                "отказов больше нет, источник снова публикует без пауз",
                _event="source.resumed",
                published=self.published,
                rejected=self.rejected,
            )


def read_transactions(path: Path, limit: int | None = None) -> Iterator[Transaction]:
    with path.open(newline="", encoding="utf-8") as file:
        for number, row in enumerate(csv.DictReader(file)):
            if limit is not None and number >= limit:
                return
            yield Transaction.model_validate({column: row[column] for column in COLUMNS})


def task_id_for(batch_id: str, number: int) -> uuid.UUID:
    return uuid.uuid5(TASK_NAMESPACE, f"{batch_id}:{number}")


async def publish_with_backoff(
    broker: RabbitBroker,
    settings: Settings,
    message: TaskMessage,
    backoff: Backoff,
    stats: SourceStats,
    stop: asyncio.Event | None = None,
) -> None:
    """Публикует задачу, пока брокер её не примет. Каждый отказ и каждая пауза видны в трейсе."""
    span = trace.get_current_span()
    for attempt_number in itertools.count(1):
        attempt = message.model_copy(update={"created_at": datetime.now(UTC)})
        try:
            await publish_task(broker, settings, attempt)
        except TaskRejectedError as exc:
            pause = backoff.on_reject()
            stats.on_reject(pause, str(exc))
            SOURCE_REJECTED.add(1)
            SOURCE_PAUSE.set(pause)
            span.add_event(
                "broker_rejected",
                {"attempt": attempt_number, "reason": str(exc), "pause_seconds": pause},
            )
            logger.debug(
                "брокер отказал, жду и повторяю ту же задачу",
                _event="source.rejected",
                attempt=attempt_number,
                pause_ms=round(pause * 1000, 1),
            )
            with tracer.start_as_current_span(
                "source.backoff",
                attributes={
                    "fraud.publish.attempt": attempt_number,
                    "fraud.backoff.seconds": pause,
                },
            ):
                await asyncio.sleep(pause)
            stats.waited_seconds += pause
            SOURCE_BACKOFF.add(pause)
            if stop is not None and stop.is_set():
                span.set_status(Status(StatusCode.ERROR, "источник остановлен до публикации"))
                return
        else:
            backoff.on_success()
            stats.on_publish(backoff.delay)
            SOURCE_PUBLISHED.add(1)
            SOURCE_PAUSE.set(backoff.delay)
            span.set_attribute("fraud.publish.attempts", attempt_number)
            logger.info("задача опубликована", _event="task.published", attempts=attempt_number)
            return


async def run_batch(
    broker: RabbitBroker,
    settings: Settings,
    transactions: Iterator[Transaction],
    batch_id: str,
    stats: SourceStats,
    stop: asyncio.Event | None = None,
) -> None:
    backoff = Backoff(settings.source_min_backoff_seconds, settings.source_max_backoff_seconds)
    batch = trace.get_current_span().get_span_context()
    links = [Link(batch)] if batch.is_valid else None
    for number, transaction in enumerate(transactions):
        if stop is not None and stop.is_set():
            logger.info(
                "получен сигнал остановки, источник прекращает чтение файла",
                _event="source.stopping",
                published=stats.published,
            )
            return
        message = TaskMessage(
            task_id=task_id_for(batch_id, number),
            source="batch",
            created_at=datetime.now(UTC),
            transaction=transaction,
        )
        with (
            structlog.contextvars.bound_contextvars(task_id=str(message.task_id)),
            tracer.start_as_current_span(
                "source.task",
                context=Context(),
                kind=SpanKind.PRODUCER,
                links=links,
                attributes={
                    "fraud.task.id": str(message.task_id),
                    "fraud.batch.id": batch_id,
                    "fraud.batch.row": number,
                },
            ),
        ):
            await publish_with_backoff(broker, settings, message, backoff, stats, stop)


async def write_metrics(stats: SourceStats, path: Path | None, period: float = 1.0) -> None:
    started = time.monotonic()
    last_moment, last_published = started, 0
    metrics = path.open("w", newline="", encoding="utf-8") if path else None
    writer = csv.writer(metrics, lineterminator="\n") if metrics else None
    if writer:
        writer.writerow(["elapsed", "published", "rejected", "rate", "pause_seconds"])

    def record() -> float:
        nonlocal last_moment, last_published
        now = time.monotonic()
        interval = now - last_moment
        rate = (stats.published - last_published) / interval if interval > 0.05 else 0.0
        last_moment, last_published = now, stats.published
        if writer and metrics:
            row = [round(now - started, 2), stats.published, stats.rejected, round(rate, 1)]
            writer.writerow([*row, round(stats.pause_seconds, 4)])
            metrics.flush()
        return rate

    try:
        while True:
            await asyncio.sleep(period)
            rate = record()
            if round(last_moment - started) % 5 == 0:
                logger.info(
                    "источник работает",
                    _event="source.progress",
                    published=stats.published,
                    rejected=stats.rejected,
                    rate=round(rate, 1),
                    pause_ms=round(stats.pause_seconds * 1000),
                    waited_seconds=round(stats.waited_seconds, 2),
                )
    finally:
        record()
        if metrics:
            metrics.close()


async def run_source(settings: Settings, args: argparse.Namespace) -> SourceStats:
    stats = SourceStats()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    batch_id = args.batch_id or f"{args.file.name}:{args.file.stat().st_size}"
    broker = make_broker(settings.rabbit_url)
    logger.info(
        "источник запущен",
        _event="source.started",
        file=args.file.name,
        limit=args.limit,
        batch_id=batch_id,
    )
    with tracer.start_as_current_span(
        "source.batch",
        attributes={"fraud.batch.id": batch_id, "fraud.batch.limit": args.limit or 0},
    ) as span:
        async with broker:
            await declare_topology(broker, settings)
            reporter = asyncio.create_task(write_metrics(stats, args.metrics))
            try:
                await run_batch(
                    broker,
                    settings,
                    read_transactions(args.file, args.limit),
                    batch_id,
                    stats,
                    stop,
                )
            finally:
                reporter.cancel()
        span.set_attribute("fraud.batch.published", stats.published)
        span.set_attribute("fraud.batch.rejected", stats.rejected)
    logger.info(
        f"источник закончил: опубликовано {stats.published}, отказов {stats.rejected}",
        _event="source.finished",
        published=stats.published,
        rejected=stats.rejected,
        waited_seconds=round(stats.waited_seconds, 2),
    )
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="пакетный скоринг csv через очередь задач")
    parser.add_argument("--file", type=Path, default=Path("data/raw/transactions.csv"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    return parser.parse_args(argv)


def report_zero_baseline(telemetry: Telemetry) -> None:
    """Нулевые значения счётчиков источника сразу при старте.

    Каждый запуск — новый ряд с новым instance. Если первая точка, которую увидит
    Prometheus, уже накопленная, rate и increase потеряют всё до неё. Нулевая точка до
    первой публикации это исправляет для запусков длиннее интервала скрейпа; итоги совсем
    коротких запусков дашборд берёт через max_over_time.
    """
    SOURCE_PUBLISHED.add(0)
    SOURCE_REJECTED.add(0)
    SOURCE_BACKOFF.add(0)
    SOURCE_PAUSE.set(0)
    telemetry.flush()


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    load_otel_env_file()
    resource = build_resource(SOURCE_SERVICE)
    setup_logging(settings.log_level, resource.attributes)
    telemetry = setup_telemetry(settings, resource)
    register_queue_limit(settings)
    report_zero_baseline(telemetry)
    try:
        asyncio.run(run_source(settings, parse_args(argv)))
    finally:
        telemetry.shutdown()
