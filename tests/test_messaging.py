from types import SimpleNamespace
from typing import Any

import structlog
from faststream import ContextRepo

from fraud_detector.messaging import TASK_ID_HEADER, TaskContextMiddleware, task_id_from_headers


def middleware(msg: Any) -> TaskContextMiddleware:
    return TaskContextMiddleware(msg, context=ContextRepo())


def test_task_id_is_read_from_header() -> None:
    assert task_id_from_headers({TASK_ID_HEADER: "abc"}) == "abc"
    assert task_id_from_headers({TASK_ID_HEADER: b"abc"}) == "abc"
    assert task_id_from_headers({}) is None
    assert task_id_from_headers(None) is None


async def test_received_message_binds_task_id_for_logs() -> None:
    await middleware(SimpleNamespace(headers={TASK_ID_HEADER: "t-42"})).on_receive()

    assert structlog.contextvars.get_contextvars() == {"task_id": "t-42"}


async def test_message_without_header_does_not_inherit_old_task_id() -> None:
    structlog.contextvars.bind_contextvars(task_id="stale", request_id="r")

    await middleware(SimpleNamespace(headers={})).on_receive()

    assert structlog.contextvars.get_contextvars() == {"request_id": "r"}


async def test_publish_side_leaves_context_alone() -> None:
    structlog.contextvars.bind_contextvars(task_id="api-task")

    await middleware(None).on_receive()

    assert structlog.contextvars.get_contextvars() == {"task_id": "api-task"}
