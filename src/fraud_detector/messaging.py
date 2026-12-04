import logging
from collections.abc import Mapping
from typing import Any

import structlog
from aiormq.abc import DeliveredMessage
from aiormq.exceptions import AMQPError
from faststream import BaseMiddleware
from faststream.rabbit import ExchangeType, QueueType, RabbitBroker, RabbitExchange, RabbitQueue
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from faststream.rabbit.schemas.queue import QuorumQueueArgs

from fraud_detector.core.config import Settings
from fraud_detector.schemas.tasks import TaskMessage

TASK_ID_HEADER = "x-task-id"


class TaskRejectedError(Exception):
    pass


def task_id_from_headers(headers: Mapping[str, Any] | None) -> str | None:
    value = (headers or {}).get(TASK_ID_HEADER)
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return str(value) if value else None


class TaskContextMiddleware(BaseMiddleware):
    """Кладёт task_id из заголовка в contextvars, и он попадает во все записи обработчика.

    on_receive срабатывает раньше всех остальных шагов обработки, поэтому task_id есть
    и в служебных записях FastStream о получении и об ошибке. aiormq обрабатывает каждое
    сообщение в своей asyncio-задаче, значит, привязка не протекает в соседние сообщения.
    """

    async def on_receive(self) -> None:
        if self.msg is None:
            return
        task_id = task_id_from_headers(getattr(self.msg, "headers", None))
        if task_id is None:
            structlog.contextvars.unbind_contextvars("task_id")
        else:
            structlog.contextvars.bind_contextvars(task_id=task_id)


def make_broker(url: str, **options: Any) -> RabbitBroker:
    """Брокер с трейсингом через заголовок traceparent и логами в общем JSON-формате."""
    return RabbitBroker(
        url,
        logger=logging.getLogger("faststream"),
        log_level=logging.DEBUG,
        middlewares=[RabbitTelemetryMiddleware(), TaskContextMiddleware],
        **options,
    )


def tasks_exchange(settings: Settings) -> RabbitExchange:
    return RabbitExchange(settings.tasks_exchange, type=ExchangeType.DIRECT, durable=True)


def dead_letter_exchange(settings: Settings) -> RabbitExchange:
    return RabbitExchange(f"{settings.tasks_exchange}.dlx", type=ExchangeType.DIRECT, durable=True)


def dead_letter_queue_name(settings: Settings) -> str:
    return f"{settings.tasks_queue}.dlq"


def tasks_queue(settings: Settings) -> RabbitQueue:
    arguments: QuorumQueueArgs = {
        "x-dead-letter-exchange": dead_letter_exchange(settings).name,
        "x-dead-letter-routing-key": dead_letter_queue_name(settings),
        "x-dead-letter-strategy": "at-least-once",
        "x-overflow": "reject-publish",
        "x-delivery-limit": settings.max_deliveries - 1,
    }
    if settings.bounded_queue:
        arguments["x-max-length"] = settings.queue_max_length

    return RabbitQueue(
        settings.tasks_queue,
        queue_type=QueueType.QUORUM,
        durable=True,
        arguments=arguments,
        routing_key=settings.tasks_queue,
    )


def dead_letter_queue(settings: Settings) -> RabbitQueue:
    name = dead_letter_queue_name(settings)
    return RabbitQueue(name, queue_type=QueueType.QUORUM, durable=True, routing_key=name)


async def declare_dead_letters(broker: RabbitBroker, settings: Settings) -> None:
    dlx = await broker.declare_exchange(dead_letter_exchange(settings))
    dlq = await broker.declare_queue(dead_letter_queue(settings))
    await dlq.bind(dlx, routing_key=dead_letter_queue_name(settings))


async def declare_topology(broker: RabbitBroker, settings: Settings) -> None:
    await declare_dead_letters(broker, settings)
    exchange = await broker.declare_exchange(tasks_exchange(settings))
    queue = await broker.declare_queue(tasks_queue(settings))
    await queue.bind(exchange, routing_key=settings.tasks_queue)


async def publish_task(broker: RabbitBroker, settings: Settings, message: TaskMessage) -> None:
    try:
        confirmation = await broker.publish(
            message.model_dump_json(by_alias=True),
            exchange=tasks_exchange(settings),
            routing_key=settings.tasks_queue,
            persist=True,
            mandatory=True,
            message_id=str(message.task_id),
            correlation_id=str(message.task_id),
            headers={TASK_ID_HEADER: str(message.task_id)},
            content_type="application/json",
            timeout=settings.publish_timeout_seconds,
        )
    except TimeoutError as exc:
        raise TaskRejectedError("брокер не подтвердил публикацию вовремя") from exc
    except (AMQPError, ConnectionError) as exc:
        raise TaskRejectedError("брокер отклонил сообщение") from exc

    if isinstance(confirmation, DeliveredMessage):
        raise TaskRejectedError("сообщение не попало ни в одну очередь")
