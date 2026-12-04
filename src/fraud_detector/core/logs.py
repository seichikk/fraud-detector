import logging
import re
import sys
import threading
import time
import warnings
from collections.abc import Mapping
from logging.config import dictConfig
from typing import Any, TextIO

import structlog
from opentelemetry import trace
from structlog.typing import EventDict, Processor, WrappedLogger

SECRET_IN_URL = re.compile(r"(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*://)(?P<userinfo>[^/\s]*)@")
SECRET_KEYS = frozenset({"password", "passwd", "secret", "token", "authorization", "api_key"})
MASK = "***"

NOISY_LOGGERS = {
    "uvicorn.access": "WARNING",
    "aiormq": "WARNING",
    "aio_pika": "WARNING",
    "asyncio": "WARNING",
    "urllib3": "WARNING",
    "botocore": "WARNING",
    "alembic": "WARNING",
    "mlflow": "WARNING",
}

OWN_HANDLER_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access", "mlflow", "faststream")


class Identity:
    """Кто пишет лог: те же service.name, окружение и экземпляр, что и в трейсах."""

    service = "fraud-detector"
    env = "local"
    instance = ""
    version = ""


IDENTITY = Identity()


def set_identity(attributes: Mapping[str, Any]) -> None:
    IDENTITY.service = str(attributes.get("service.name", IDENTITY.service))
    IDENTITY.env = str(attributes.get("deployment.environment.name", IDENTITY.env))
    IDENTITY.instance = str(attributes.get("service.instance.id", IDENTITY.instance))
    IDENTITY.version = str(attributes.get("service.version", IDENTITY.version))


def add_identity(logger: WrappedLogger, method: str, event_dict: EventDict) -> EventDict:
    event_dict.setdefault("service", IDENTITY.service)
    event_dict.setdefault("env", IDENTITY.env)
    if IDENTITY.instance:
        event_dict.setdefault("instance", IDENTITY.instance)
    if IDENTITY.version:
        event_dict.setdefault("version", IDENTITY.version)
    return event_dict


def add_trace_context(logger: WrappedLogger, method: str, event_dict: EventDict) -> EventDict:
    """Добавляет trace_id и span_id текущего спана, если запись сделана внутри спана."""
    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict["trace_id"] = format(context.trace_id, "032x")
        event_dict["span_id"] = format(context.span_id, "016x")
    return event_dict


def _mask_userinfo(match: re.Match[str]) -> str:
    user, colon, _ = match["userinfo"].partition(":")
    masked = f"{user}:{MASK}" if colon else MASK
    return f"{match['scheme']}{masked}@"


def mask_secrets(value: str) -> str:
    return SECRET_IN_URL.sub(_mask_userinfo, value)


def redact_secrets(logger: WrappedLogger, method: str, event_dict: EventDict) -> EventDict:
    """Последний рубеж: пароль из DSN или поле с секретом не должны уйти в лог."""
    for key, value in event_dict.items():
        if key.lower() in SECRET_KEYS:
            event_dict[key] = MASK
        elif isinstance(value, str) and "://" in value:
            event_dict[key] = mask_secrets(value)
    return event_dict


class ThrottleFilter(logging.Filter):
    """Ограничивает повторяющиеся записи SDK телеметрии.

    Когда Collector недоступен, экспортёр жалуется на каждую пачку. Одной записи в минуту
    на одну и ту же жалобу достаточно, чтобы заметить проблему и не утонуть в шуме.
    """

    def __init__(
        self, prefixes: tuple[str, ...] = ("opentelemetry",), period: float = 60.0
    ) -> None:
        super().__init__()
        self.prefixes = prefixes
        self.period = period
        self._last_seen: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.name.startswith(self.prefixes):
            return True
        key = (record.name, str(record.msg))
        now = time.monotonic()
        with self._lock:
            last = self._last_seen.get(key)
            if last is not None and now - last < self.period:
                return False
            self._last_seen[key] = now
        return True


LEADING_KEYS = ("timestamp", "level", "service", "event", "message", "task_id", "trace_id")


def order_keys(logger: WrappedLogger, method: str, event_dict: EventDict) -> EventDict:
    ordered = {key: event_dict[key] for key in LEADING_KEYS if key in event_dict}
    ordered.update((key, value) for key, value in event_dict.items() if key not in ordered)
    return ordered


def shared_processors() -> list[Processor]:
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        add_identity,
        add_trace_context,
    ]


def json_formatter() -> structlog.stdlib.ProcessorFormatter:
    return structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=[*shared_processors(), structlog.stdlib.ExtraAdder()],
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.format_exc_info,
            structlog.processors.StackInfoRenderer(),
            redact_secrets,
            structlog.processors.EventRenamer("message", replace_by="_event"),
            order_keys,
            structlog.processors.JSONRenderer(ensure_ascii=False, default=str),
        ],
    )


def setup_logging(
    level: str, identity: Mapping[str, Any] | None = None, stream: TextIO | None = None
) -> None:
    """Один JSON-формат: structlog для своего кода, stdlib-логи библиотек через тот же форматтер."""
    if identity is not None:
        set_identity(identity)

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(json_formatter())
    handler.addFilter(ThrottleFilter())

    loggers: dict[str, dict[str, Any]] = {
        name: {"handlers": [], "propagate": True} for name in OWN_HANDLER_LOGGERS
    }
    for name, noisy_level in NOISY_LOGGERS.items():
        loggers.setdefault(name, {"handlers": [], "propagate": True})["level"] = noisy_level

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "root": {"level": level, "handlers": []},
            "loggers": loggers,
        }
    )
    root = logging.getLogger()
    for old in list(root.handlers):
        root.removeHandler(old)
    root.addHandler(handler)

    logging.captureWarnings(True)
    warnings.filterwarnings(
        "ignore", message=".*iscoroutinefunction.*", category=DeprecationWarning
    )

    structlog.configure(
        processors=[
            *shared_processors(),
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )
