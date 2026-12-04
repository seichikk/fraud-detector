import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from fraud_detector.agent.tools import AgentDeps, build_agent
from fraud_detector.core.config import Settings

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

TRANSACTION = {
    "step": 1,
    "type": "TRANSFER",
    "amount": 181,
    "oldbalanceOrg": 181,
    "newbalanceOrig": 0,
    "oldbalanceDest": 0,
    "newbalanceDest": 0,
}

Respond = Callable[[list[ModelMessage], AgentInfo], ModelResponse]


def stand_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "prometheus_url": "http://prometheus",
        "loki_url": "http://loki",
        "api_url": "http://api",
        "llm_api_key": None,
    }
    return Settings(_env_file=None, **{**defaults, **overrides})


def ok(data: dict[str, Any], warnings: list[str] | None = None) -> httpx.Response:
    payload: dict[str, Any] = {"status": "success", "data": data}
    if warnings:
        payload["warnings"] = warnings
    return httpx.Response(200, json=payload)


def done_task(task_id: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "source": "api",
        "status": "done",
        "created_at": "2026-12-04T12:00:00Z",
        "result": {
            "is_fraud": True,
            "fraud_probability": 0.97,
            "model_version": "3",
            "started_at": "2026-12-04T12:00:00.1Z",
            "finished_at": "2026-12-04T12:00:00.4Z",
        },
    }


def busy_services() -> dict[str, float]:
    return {"fraud-api": 120.0, "fraud-worker": 40.0}


def healthy() -> list[dict[str, Any]]:
    return [
        {"name": "postgres", "status": "ok", "version": "17.6", "latency_ms": 3.1},
        {"name": "rabbitmq", "status": "ok", "version": "4.1.4", "latency_ms": 9.8},
    ]


@dataclass
class FakeStand:
    """Prometheus, Loki и API стенда за одним MockTransport, различаются по хосту."""

    metrics: dict[str, float] = field(default_factory=dict)
    rejected: set[str] = field(default_factory=set)
    failing: set[str] = field(default_factory=set)
    lines: list[tuple[int, dict[str, str], str]] = field(default_factory=list)
    volume: dict[str, float] = field(default_factory=busy_services)
    errors: dict[str, float] = field(default_factory=dict)
    tasks: dict[str, dict[str, Any] | int | str] = field(default_factory=dict)
    answers: list[int] = field(default_factory=list)
    accepted_body: dict[str, Any] | None = None
    poll: tuple[int, str] | None = None
    lose_answer: bool = False
    warnings: list[str] = field(default_factory=list)
    finish: bool = True
    components: list[dict[str, Any]] = field(default_factory=healthy)
    down: set[str] = field(default_factory=set)
    requests: list[httpx.Request] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host in self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.host == "prometheus":
            return self.prometheus(request)
        if request.url.host == "loki":
            return self.loki(request)
        return self.api(request)

    def prometheus(self, request: httpx.Request) -> httpx.Response:
        query = request.url.params["query"]
        if query in self.rejected:
            return httpx.Response(400, json={"status": "error", "error": "parse error: oops"})
        if query in self.failing:
            return httpx.Response(503, text="query timed out")
        value = self.metrics.get(query)
        labels = {"job": "fraud-worker", "otel_scope_name": "fraud_detector"}
        if request.url.path.endswith("query_range"):
            values = [] if value is None else [[100.0, str(value)], [105.0, str(value * 2)]]
            series = [{"metric": labels, "values": values}] if values else []
            return ok({"resultType": "matrix", "result": series})
        sample = [] if value is None else [{"metric": labels, "value": [100.0, str(value)]}]
        return ok({"resultType": "vector", "result": sample}, self.warnings)

    def loki(self, request: httpx.Request) -> httpx.Response:
        query = request.url.params["query"]
        if query in self.rejected:
            return httpx.Response(400, text="parse error at line 1, col 1: syntax error")
        if request.url.path.endswith("query_range"):
            streams = [
                {"stream": labels, "values": [[str(moment), line]]}
                for moment, labels, line in self.lines
            ]
            return ok({"resultType": "streams", "result": streams}, self.warnings)
        if "by (service, level)" in query:
            levels = [("info", self.volume), ("error", self.errors)]
            series = [
                {"metric": {"service": service, "level": level}, "value": [100.0, str(count)]}
                for level, counts in levels
                for service, count in counts.items()
            ]
            return ok({"resultType": "vector", "result": series}, self.warnings)
        counts = self.errors if "error" in query else self.volume
        series = [
            {"metric": {"service": service}, "value": [100.0, str(count)]}
            for service, count in counts.items()
        ]
        return ok({"resultType": "vector", "result": series}, self.warnings)

    def api(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/health":
            return httpx.Response(200, json={"status": "ok", "components": self.components})
        if path == "/api/v1/tasks" and request.method == "POST":
            accepted = self.accept()
            if self.lose_answer:
                raise httpx.ReadTimeout("ответ не дошёл", request=request)
            return accepted
        task = self.tasks.get(path.rsplit("/", 1)[-1])
        if task is None:
            return httpx.Response(404, json={"detail": "Задача не найдена"})
        if self.poll is not None:
            return httpx.Response(self.poll[0], text=self.poll[1])
        if isinstance(task, int):
            return httpx.Response(task, json={"detail": "сломалось"})
        if isinstance(task, str):
            return httpx.Response(200, text=task)
        return httpx.Response(200, json=task)

    def accept(self) -> httpx.Response:
        status = self.answers.pop(0) if self.answers else 202
        if status == 503:
            return httpx.Response(
                503, json={"detail": "очередь полна"}, headers={"Retry-After": "5"}
            )
        if status != 202:
            return httpx.Response(status, json={"detail": [{"msg": "плохая транзакция"}]})
        if self.accepted_body is not None:
            return httpx.Response(202, json=self.accepted_body)
        task_id = str(uuid.uuid4())
        pending = {"task_id": task_id, "source": "api", "status": "pending", "result": None}
        self.tasks[task_id] = done_task(task_id) if self.finish else pending
        return httpx.Response(202, json={"task_id": task_id, "status": "pending"})


def calls_tool(tool: str, args: dict[str, Any] | None = None) -> FunctionModel:
    """Модель, которая сначала вызывает инструмент, а получив ответ, говорит «готово»."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool, args or {})])
        return ModelResponse(parts=[TextPart("готово")])

    return FunctionModel(respond)


def tool_outputs(messages: list[ModelMessage]) -> list[Any]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart | RetryPromptPart)
    ]


@dataclass
class ToolRun:
    output: Any
    asked: list[str]
    shown: list[str]


async def run_tool(
    stand: FakeStand,
    tool: str,
    args: dict[str, Any] | None = None,
    *,
    approve: bool = True,
    settings: Settings | None = None,
) -> ToolRun:
    asked: list[str] = []
    shown: list[str] = []

    async def confirm(text: str) -> bool:
        asked.append(text)
        return approve

    settings = settings or stand_settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(stand.handle)) as http:
        deps = AgentDeps(settings=settings, http=http, confirm=confirm, report=shown.append)
        result = await build_agent(calls_tool(tool, args), settings).run("вопрос", deps=deps)
    return ToolRun(output=tool_outputs(result.all_messages())[0], asked=asked, shown=shown)
