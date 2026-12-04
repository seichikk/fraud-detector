import json
import math
import time
from collections.abc import Callable, Iterator

import httpx
import pytest
from agent_fakes import ok

from fraud_detector.agent.backends import (
    MAX_ENTRY_CHARS,
    MAX_FETCH,
    MAX_POINTS,
    MAX_RESULT_CHARS,
    MAX_SERIES,
    MAX_VECTOR,
    BackendError,
    QueryError,
    clean,
    clean_text,
    compact_matrix,
    compact_streams,
    compact_vector,
    get_data,
    hide_secrets,
    lines,
    log_entry,
    loki_query,
    number,
    prometheus_query,
    prometheus_range,
    shorten,
)

Handler = Callable[[httpx.Request], httpx.Response]


def client(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def replies(*responses: httpx.Response) -> Handler:
    queue: Iterator[httpx.Response] = iter(responses)
    return lambda request: next(queue)


def test_numbers_are_short_and_json_safe() -> None:
    assert number("0.123456789") == 0.123457
    assert number("123456789") == 123457000.0
    assert number("NaN") is None
    assert number(math.inf) is None


def test_long_text_keeps_head_and_tail() -> None:
    text = "Traceback" + "x" * 1000 + "ValueError: модель не смогла посчитать"

    short = shorten(text)

    assert len(short) < 310
    assert short.startswith("Traceback")
    assert short.endswith("модель не смогла посчитать")
    assert shorten("коротко") == "коротко"


def test_vector_drops_scope_labels() -> None:
    result = compact_vector(
        [{"metric": {"job": "fraud-worker", "otel_scope_name": "x"}, "value": [1.0, "2.5"]}]
    )

    assert result == {
        "series": [{"labels": {"job": "fraud-worker"}, "value": 2.5}],
        "series_total": 1,
    }


def test_vector_keeps_biggest_values_first_and_says_how_many_there_were() -> None:
    many = [{"metric": {"pod": str(index)}, "value": [1.0, str(index)]} for index in range(60)]
    many.append({"metric": {"pod": "nan"}, "value": [1.0, "NaN"]})

    result = compact_vector(many)

    assert len(result["series"]) == MAX_VECTOR
    assert result["series_total"] == 61
    assert [item["value"] for item in result["series"][:3]] == [59.0, 58.0, 57.0]


def test_matrix_is_summarised_with_points_relative_to_now() -> None:
    values = [[940.0, "10"], [970.0, "NaN"], [1000.0, "30"]]

    result = compact_matrix([{"metric": {"queue": "tasks"}, "values": values}], now=1000.0, step=30)

    assert result == {
        "step_seconds": 30,
        "series": [
            {
                "labels": {"queue": "tasks"},
                "min": 10.0,
                "max": 30.0,
                "avg": 20.0,
                "last": 30.0,
                "points": [[60, 10.0], [30, None], [0, 30.0]],
            }
        ],
        "series_total": 1,
    }


def test_matrix_keeps_first_series_and_says_how_many_there_were() -> None:
    many = [{"metric": {"instance": str(index)}, "values": []} for index in range(MAX_SERIES + 1)]

    result = compact_matrix(many, now=0.0, step=5)

    assert len(result["series"]) == MAX_SERIES
    assert result["series_total"] == f"больше {MAX_SERIES}"
    assert compact_matrix(many[:3], now=0.0, step=5)["series_total"] == 3
    assert result["series"][0]["avg"] is None
    assert result["series"][0]["last"] is None


def test_matrix_stats_see_the_peak_between_shown_points() -> None:
    values = [[float(moment), "100" if moment == 13 else "0"] for moment in range(721)]

    result = compact_matrix([{"metric": {}, "values": values}], now=720.0, step=5)

    series = result["series"][0]
    assert series["max"] == 100.0
    assert len(series["points"]) == MAX_POINTS
    assert series["points"][0] == [720, 0.0]
    assert series["points"][-1] == [0, 0.0]
    assert [720 - 13, 100.0] not in series["points"]


def test_json_log_line_keeps_record_fields_without_noise() -> None:
    record = {
        "timestamp": "2026-12-04T12:00:00Z",
        "level": "error",
        "service": "fraud-worker",
        "event": "task.failed",
        "message": "обработка задачи упала",
        "task_id": "t-1",
        "logger": "fraud_detector.worker",
        "env": "dev",
        "instance": "abc-1",
        "version": "1.0.0",
        "span_id": "0123",
        "attempt": 2,
        "exception": "Traceback" + "x" * 1000 + "ValueError: модель не смогла посчитать",
    }

    entry = log_entry(
        1_700_000_000_000_000_000, {"service": "fraud-worker", "level": "error"}, json.dumps(record)
    )

    assert entry["time"] == "2023-11-14T22:13:20.000+00:00"
    assert entry["service"] == "fraud-worker"
    assert entry["level"] == "error"
    assert entry["event"] == "task.failed"
    assert entry["attempt"] == 2
    assert entry["exception"].endswith("модель не смогла посчитать")
    assert len(entry["exception"]) < 310
    assert (entry["instance"], entry["version"]) == ("abc-1", "1.0.0")
    assert not {"timestamp", "logger", "env", "span_id"} & entry.keys()


def test_passwords_in_addresses_do_not_reach_the_model() -> None:
    error = "AMQPConnectionError: amqp://guest:guest@rabbitmq:5672/ недоступен"
    record = {
        "event": "worker.failed",
        "error": error,
        "attempt": 1,
        "api_key": "sk-live-1",
        "metadata": {"dsn": "postgresql://u:p4ss@db/x", "Authorization": "Basic Zm9vOmJhcg=="},
        "hosts": ["redis://:hunter2@cache:6379", "http://prometheus:9090/api/v1/query"],
        "input_tokens": 12,
    }

    entry = log_entry(0, {}, json.dumps(record))
    text = log_entry(0, {}, "dsn postgresql+asyncpg://fraud:s3cr3t@db:5432/fraud")

    assert entry["error"] == "AMQPConnectionError: amqp://guest:***@rabbitmq:5672/ недоступен"
    assert entry["api_key"] == "***"
    assert entry["metadata"] == {"dsn": "postgresql://u:***@db/x", "Authorization": "***"}
    assert entry["hosts"] == ["redis://:***@cache:6379", "http://prometheus:9090/api/v1/query"]
    assert entry["input_tokens"] == 12
    assert text["line"] == "dsn postgresql+asyncpg://fraud:***@db:5432/fraud"


def test_secrets_in_free_text_and_labels_are_hidden() -> None:
    assert hide_secrets("retry with token=abc123, user=bob") == "retry with token=***, user=bob"
    assert hide_secrets('{"password": "hunter2"}') == '{"password": "***"}'
    assert hide_secrets("header Authorization: Bearer abcdefghijkl") == "header Authorization: ***"
    assert hide_secrets("sent Bearer abcdefghijkl") == "sent Bearer ***"
    assert hide_secrets("password authentication failed for user fraud") == (
        "password authentication failed for user fraud"
    )
    assert hide_secrets('{"Authorization": "ApiKey abc123", "password": "my secret pass"}') == (
        '{"Authorization": "***", "password": "***"}'
    )
    assert hide_secrets("password='a b' and more") == "password='***' and more"
    assert hide_secrets("Cookie: sid=42; theme=dark") == "Cookie: ***"
    assert hide_secrets("authorization failed for user fraud") == (
        "authorization failed for user fraud"
    )
    labels = compact_vector(
        [{"metric": {"dsn": "amqp://a:b@h/", "secret": "x"}, "value": [1, "1"]}]
    )
    assert labels["series"][0]["labels"] == {"dsn": "amqp://a:***@h/", "secret": "***"}


def test_secret_fields_are_found_in_any_naming_style() -> None:
    record = {
        "clientSecret": "a",
        "accessToken": "b",
        "X-Api-Key": "c",
        "APIKey": "d",
        "user_password": "e",
        "credentials": {"user": "u"},
        "Set-Cookie": "sid=1",
        "tokens_used": 5,
        "secretary": "Анна",
        "tokenizer": "bpe",
    }

    assert clean(record) == {
        "clientSecret": "***",
        "accessToken": "***",
        "X-Api-Key": "***",
        "APIKey": "***",
        "user_password": "***",
        "credentials": "***",
        "Set-Cookie": "***",
        "tokens_used": 5,
        "secretary": "Анна",
        "tokenizer": "bpe",
    }


def test_deep_and_wide_records_are_cut() -> None:
    assert clean({"a": {"b": {"c": {"d": 1}}}}) == {"a": {"b": {"c": "…"}}}
    wide = clean({f"field{index}": index for index in range(25)})
    assert len(wide) == 21
    assert wide["…"] == "ещё полей: 5"
    assert clean(list(range(30)))[-2:] == [19, "… ещё 10"]


def test_long_text_is_masked_at_the_cut_and_in_linear_time() -> None:
    text = "postgresql://u:" + "p" * 140 + "@db " + "x" * 100_000 + " token=abc123"

    cleaned = clean_text(text)

    assert cleaned.startswith("postgresql://u:***@db x")
    assert cleaned.endswith("x token=***")
    assert clean_text("Authorization: Bearer " + "A" * 2000) == "Authorization: ***"
    assert clean_text("retry with Bearer " + "A" * 2000) == "retry with Bearer ***"
    started = time.perf_counter()
    assert hide_secrets("a" * 50_000 + "://x") == "a" * 50_000 + "://x"
    assert time.perf_counter() - started < 2


def test_series_with_long_labels_fit_the_budget() -> None:
    labeled = [
        {"metric": {"a": "x" * 300, "b": "y" * 300}, "value": [1, str(index)]}
        for index in range(MAX_VECTOR)
    ]

    result = compact_vector(labeled)

    shown = result["series"]
    assert sum(len(json.dumps(item, ensure_ascii=False)) for item in shown) <= MAX_RESULT_CHARS
    assert result["hidden_series"] == MAX_VECTOR - len(shown) > 0
    assert result["series_total"] == MAX_VECTOR
    assert "hidden_series" not in compact_vector(labeled[:3])


def test_log_answer_fits_the_budget() -> None:
    record = json.dumps(
        {"event": "task.failed", "context": {f"field{index}": "x" * 250 for index in range(20)}}
    )
    stream = {
        "stream": {"service": "fraud-worker", "level": "error"},
        "values": [[str(moment), record] for moment in range(30)],
    }

    result = lines([stream], limit=30)

    kept = result["lines"]
    assert sum(len(json.dumps(entry, ensure_ascii=False)) for entry in kept) <= MAX_RESULT_CHARS
    assert result["hidden_lines"] == 30 - len(kept)
    assert set(kept[0]) == {"time", "service", "level", "record"}
    assert len(kept[0]["record"]) <= MAX_ENTRY_CHARS + 3
    assert lines([], limit=5) == {"lines": []}


def test_plain_text_line_is_kept_as_text() -> None:
    entry = log_entry(0, {"service": "rabbitmq", "level": "warning"}, "  connection closed \n")

    assert entry == {
        "time": "1970-01-01T00:00:00.000+00:00",
        "service": "rabbitmq",
        "level": "warning",
        "line": "connection closed",
    }
    assert log_entry(0, {}, "42")["line"] == "42"


def test_streams_are_merged_newest_first() -> None:
    result = compact_streams(
        [
            {"stream": {"service": "fraud-api"}, "values": [["3", "c"], ["1", "a"]]},
            {"stream": {"service": "fraud-worker"}, "values": [["2", "b"]]},
        ],
        limit=2,
    )

    assert [(entry["service"], entry["line"]) for entry in result] == [
        ("fraud-api", "c"),
        ("fraud-worker", "b"),
    ]


async def test_unreachable_backend_is_backend_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async with client(refuse) as http:
        with pytest.raises(BackendError, match="Prometheus недоступен: ConnectError"):
            await prometheus_query(http, "http://prometheus", "up")


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(400, json={"status": "error", "error": "parse error: x"}), "parse error"),
        (httpx.Response(422, json={"status": "error", "error": "many-to-many"}), "many-to-many"),
        (httpx.Response(400, text="parse error at line 1, col 2"), "at line 1"),
        (httpx.Response(400, json=["strange"]), "strange"),
    ],
)
async def test_rejected_query_carries_backend_message(
    response: httpx.Response, message: str
) -> None:
    async with client(replies(response)) as http:
        with pytest.raises(QueryError, match=message):
            await get_data(http, "http://prometheus/api/v1/query", {}, "Prometheus")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(503, text="not ready"),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json={"status": "success"}),
        httpx.Response(200, json={"status": "success", "data": []}),
    ],
)
async def test_broken_backend_answer_is_backend_error(response: httpx.Response) -> None:
    async with client(replies(response)) as http:
        with pytest.raises(BackendError):
            await get_data(http, "http://loki/loki/api/v1/query", {}, "Loki")


async def test_instant_query_reads_vector_and_scalar() -> None:
    vector = ok({"resultType": "vector", "result": [{"metric": {}, "value": [1, "1"]}]})
    scalar = ok({"resultType": "scalar", "result": [1, "0.5"]})

    async with client(replies(vector, scalar)) as http:
        assert await prometheus_query(http, "http://p", "up") == {
            "series": [{"labels": {}, "value": 1.0}],
            "series_total": 1,
        }
        assert await prometheus_query(http, "http://p", "0.5") == {
            "series": [{"labels": {}, "value": 0.5}],
            "series_total": 1,
        }


async def test_instant_query_says_when_prometheus_cut_series() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        result = [
            {"metric": {"pod": str(index)}, "value": [1, str(index)]}
            for index in range(MAX_FETCH + 1)
        ]
        return ok({"resultType": "vector", "result": result}, ["results truncated due to limit"])

    async with client(answer) as http:
        result = await prometheus_query(http, "http://p", "up")

    assert seen[0].url.params["limit"] == str(MAX_FETCH + 1)
    assert result["series_total"] == f"больше {MAX_FETCH}"
    assert "не из всех" in result["note"]
    assert result["series"][0]["value"] == MAX_FETCH - 1
    assert result["warnings"] == ["results truncated due to limit"]


async def test_backend_error_text_has_no_secrets() -> None:
    rejected = httpx.Response(400, json={"status": "error", "error": "dsn amqp://u:p4ss@mq/"})

    async with client(replies(rejected)) as http:
        with pytest.raises(QueryError) as error:
            await get_data(http, "http://p/api/v1/query", {}, "Prometheus")

    assert str(error.value) == "dsn amqp://u:***@mq/"


async def test_range_vector_in_instant_query_asks_model_to_fix_it() -> None:
    async with client(replies(ok({"resultType": "matrix", "result": []}))) as http:
        with pytest.raises(QueryError, match="rate"):
            await prometheus_query(http, "http://p", "fraud_worker_tasks_total[5m]")


async def test_malformed_prometheus_answers_are_backend_errors() -> None:
    broken_vector = ok({"resultType": "vector", "result": [{"value": [1, "1"]}]})
    broken_matrix = ok({"resultType": "matrix", "result": [{"metric": {}}]})

    async with client(replies(broken_vector, broken_matrix)) as http:
        with pytest.raises(BackendError):
            await prometheus_query(http, "http://p", "up")
        with pytest.raises(BackendError):
            await prometheus_range(http, "http://p", "up", minutes=1)


async def test_range_query_uses_fine_step_and_caps_series() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok({"resultType": "matrix", "result": [{"metric": {}, "values": [[1.0, "1"]]}]})

    async with client(answer) as http:
        hour = await prometheus_range(http, "http://p", "up", minutes=60)
        minute = await prometheus_range(http, "http://p", "up", minutes=1)

    params = seen[0].url.params
    assert seen[0].url.path == "/api/v1/query_range"
    assert params["step"] == "6"
    assert params["limit"] == str(MAX_SERIES + 1)
    assert float(params["end"]) - float(params["start"]) == pytest.approx(3600)
    assert seen[1].url.params["step"] == "5"
    assert hour["step_seconds"] == 6
    assert hour["series"][0]["last"] == minute["series"][0]["last"] == 1.0


async def test_log_query_searches_window_newest_first() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        stream = {"stream": {"service": "fraud-worker"}, "values": [["1", "x"]]}
        return ok({"resultType": "streams", "result": [stream]})

    async with client(answer) as http:
        result = await loki_query(http, "http://loki", ' {service="w"}', minutes=5, limit=7)

    params = seen[0].url.params
    assert seen[0].url.path == "/loki/api/v1/query_range"
    assert params["direction"] == "backward"
    assert params["limit"] == "7"
    assert int(params["end"]) - int(params["start"]) == 5 * 60 * 10**9
    assert result == {"lines": [log_entry(1, {"service": "fraud-worker"}, "x")]}


async def test_metric_log_query_is_instant() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        sample = {"metric": {"service": "fraud-worker"}, "value": [1, "3"]}
        return ok({"resultType": "vector", "result": [sample]})

    async with client(answer) as http:
        result = await loki_query(
            http, "http://loki", 'sum(count_over_time({level="error"}[15m]))', 15, 10
        )

    assert seen[0].url.path == "/loki/api/v1/query"
    assert "time" in seen[0].url.params
    assert result == {
        "series": [{"labels": {"service": "fraud-worker"}, "value": 3.0}],
        "series_total": 1,
    }


async def test_instant_log_query_may_return_lines_or_garbage() -> None:
    lines = ok({"resultType": "streams", "result": []})
    garbage = ok({"resultType": "vector", "result": [{"bad": 1}]})

    async with client(replies(lines, garbage)) as http:
        assert await loki_query(http, "http://loki", "(x)", 1, 1) == {"lines": []}
        with pytest.raises(BackendError, match="Loki вернул неожиданный ответ"):
            await loki_query(http, "http://loki", "sum(x)", 1, 1)
