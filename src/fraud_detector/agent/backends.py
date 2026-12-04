"""Запросы агента к Prometheus и Loki.

Ответы хранилищ ужимаются до того, что нужно модели: значения с шестью значащими цифрами,
лейблы без служебных otel_scope_*, у логов только поля записи без повторов, рядов не больше
лимита. Каждый ответ инструмента уходит в модель и потом повторяется во всех следующих запросах
диалога, а у ключа лимит 100 тысяч токенов в минуту. Шлюз хранит запросы 30 дней, поэтому
пароли и токены из логов и лейблов заменяются на *** до отправки.
"""

import json
import math
import re
import time
from datetime import UTC, datetime
from typing import Any

import httpx

MAX_POINTS = 20
FINE_POINTS = 600
MAX_SERIES = 10
MAX_VECTOR = 50
MAX_FETCH = 1000
MAX_TEXT = 300
MAX_ITEMS = 20
MAX_DEPTH = 3
MAX_ENTRY_CHARS = 2_000
MAX_RESULT_CHARS = 20_000
SKIPPED_FIELDS = frozenset({"timestamp", "logger", "env", "span_id"})
SENSITIVE_WORDS = r"password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key"
SECRET_KEY = re.compile(rf"(?:{SENSITIVE_WORDS}|authorization|credentials?|cookie)(?![a-z])")
QUOTED = r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'"
SECRET_VALUE = re.compile(
    rf"({SENSITIVE_WORDS})([\"']?\s*[=:]\s*)({QUOTED}|[^\s,;&\"']+)", re.IGNORECASE
)
HEADER_VALUE = re.compile(
    rf"((?:proxy-)?authorization|cookie)([\"']?\s*[=:]\s*)({QUOTED}|[^\r\n\"']+)", re.IGNORECASE
)
URL_PASSWORD = re.compile(r"(?<![\w+.-])([a-z][\w+.-]*://[^\s:/@]*):[^\s/@]+@", re.IGNORECASE)
BEARER = re.compile(r"\b(Bearer|Basic)\s+[\w\-.~+/=]{8,}", re.IGNORECASE)
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


class BackendError(Exception):
    """Хранилище недоступно или сломалось: повторять тот же запрос бессмысленно."""


class QueryError(Exception):
    """Хранилище отвергло запрос. Текст ошибки уходит модели, чтобы она исправила запрос."""


def number(raw: str | float) -> float | None:
    value = float(raw)
    return float(f"{value:.6g}") if math.isfinite(value) else None


def shorten(text: str, limit: int = MAX_TEXT) -> str:
    """Начало и конец длинной строки: у стектрейса самое важное — последняя строка."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} … {text[-half:]}"


def masked(match: re.Match[str]) -> str:
    """Имя и разделитель остаются, значение — нет; у значения в кавычках закрывается всё
    между кавычками, даже с пробелами."""
    value = match[3]
    quote = value[0] if value[0] in "\"'" else ""
    return f"{match[1]}{match[2]}{quote}***{quote}"


def hide_secrets(text: str) -> str:
    """Все выражения без вложенных повторов и проходят строку за линейное время."""
    text = URL_PASSWORD.sub(r"\1:***@", text)
    text = HEADER_VALUE.sub(masked, text)
    text = SECRET_VALUE.sub(masked, text)
    return BEARER.sub(r"\1 ***", text)


def clean_text(text: str) -> str:
    """Строка без секретов, длинная — без середины. Сначала маскировка, потом обрезка:
    иначе в хвосте длинного токена не осталось бы слова Bearer, по которому его узнают."""
    return shorten(hide_secrets(text))


def is_secret(key: str) -> bool:
    """clientSecret, access_token, X-Api-Key: имя приводится к snake_case и ищется по словам."""
    return bool(SECRET_KEY.search(CAMEL.sub("_", key).lower()))


def clean(value: Any, key: str = "", depth: int = 0) -> Any:
    """Значение из лога или лейбла в том виде, в каком его увидит модель."""
    if key and is_secret(key):
        return "***"
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict | list) and depth >= MAX_DEPTH:
        return "…"
    if isinstance(value, dict):
        fields = list(value.items())
        cleaned = {
            str(name): clean(item, str(name), depth + 1) for name, item in fields[:MAX_ITEMS]
        }
        if len(fields) > MAX_ITEMS:
            cleaned["…"] = f"ещё полей: {len(fields) - MAX_ITEMS}"
        return cleaned
    if isinstance(value, list):
        items = [clean(item, "", depth + 1) for item in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            items.append(f"… ещё {len(value) - MAX_ITEMS}")
        return items
    return value


def series_labels(metric: dict[str, str]) -> dict[str, Any]:
    return {
        key: clean(value, key) for key, value in metric.items() if not key.startswith("otel_scope")
    }


def by_value(item: dict[str, Any]) -> float:
    value = item["value"]
    return -math.inf if value is None else float(value)


def compact_vector(result: list[dict[str, Any]], complete: bool = True) -> dict[str, Any]:
    """Самые большие значения первыми; series_total — сколько рядов было до обрезки,
    hidden_series — сколько из первых MAX_VECTOR не влезло в бюджет ответа.

    complete=False — хранилище само отрезало ряды по limit, и топ посчитан не по всем.
    """
    series: list[dict[str, Any]] = [
        {"labels": series_labels(item["metric"]), "value": number(item["value"][1])}
        for item in result
    ]
    series.sort(key=by_value, reverse=True)
    shown, hidden = fit(series[:MAX_VECTOR])
    compact: dict[str, Any] = {"series": shown, "series_total": len(result)}
    if not complete:
        compact["series_total"] = f"больше {len(result)}"
        compact["note"] = (
            f"самые большие из первых {len(result)} рядов, не из всех: сузь запрос или "
            "возьми topk()"
        )
    if hidden:
        compact["hidden_series"] = hidden
    return compact


def thin(points: list[Any], limit: int) -> list[Any]:
    if len(points) <= limit:
        return points
    last = len(points) - 1
    return [points[round(index * last / (limit - 1))] for index in range(limit)]


def compact_matrix(result: list[dict[str, Any]], now: float, step: int) -> dict[str, Any]:
    """min, max и avg по всем точкам с шагом step; модели уходит не больше MAX_POINTS из них."""
    series = []
    for item in result[:MAX_SERIES]:
        points = [(float(moment), number(raw)) for moment, raw in item["values"]]
        values = [value for _, value in points if value is not None]
        series.append(
            {
                "labels": series_labels(item["metric"]),
                "min": min(values, default=None),
                "max": max(values, default=None),
                "avg": number(sum(values) / len(values)) if values else None,
                "last": points[-1][1] if points else None,
                "points": [
                    [round(now - moment), value] for moment, value in thin(points, MAX_POINTS)
                ],
            }
        )
    total: int | str = len(result) if len(result) <= MAX_SERIES else f"больше {MAX_SERIES}"
    return {"step_seconds": step, "series": series, "series_total": total}


def log_entry(moment_ns: int, labels: dict[str, str], line: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "time": datetime.fromtimestamp(moment_ns / 1e9, UTC).isoformat(timespec="milliseconds"),
        "service": labels.get("service"),
        "level": labels.get("level"),
    }
    try:
        record = json.loads(line)
    except ValueError:
        record = None
    if not isinstance(record, dict):
        entry["line"] = clean_text(line.strip())
        return entry
    fields = {
        key: value
        for key, value in record.items()
        if key not in SKIPPED_FIELDS and key not in entry
    }
    entry.update(clean(fields))
    return entry


def compact_streams(result: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Записи всех потоков вперемешку, новые первыми: Loki сортирует только внутри потока."""
    entries = [
        (int(moment), stream.get("stream", {}), line)
        for stream in result
        for moment, line in stream.get("values", [])
    ]
    entries.sort(key=lambda entry: entry[0], reverse=True)
    return [log_entry(*entry) for entry in entries[:limit]]


def fit(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Элементы, пока их JSON укладывается в MAX_RESULT_CHARS; второе число — сколько не влезло."""
    kept: list[dict[str, Any]] = []
    size = 0
    for item in items:
        size += len(json.dumps(item, ensure_ascii=False))
        if size > MAX_RESULT_CHARS:
            break
        kept.append(item)
    return kept, len(items) - len(kept)


def squeeze(entry: dict[str, Any]) -> dict[str, Any]:
    """Огромная запись лога сворачивается в строку, чтобы одна она не съела весь бюджет."""
    text = json.dumps(entry, ensure_ascii=False)
    if len(text) <= MAX_ENTRY_CHARS:
        return entry
    return {
        "time": entry.get("time"),
        "service": entry.get("service"),
        "level": entry.get("level"),
        "record": shorten(text, MAX_ENTRY_CHARS),
    }


def with_warnings(result: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    if data.get("warnings"):
        result["warnings"] = data["warnings"]
    return result


def error_text(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return clean_text(response.text.strip())
    if isinstance(payload, dict) and "error" in payload:
        return clean_text(str(payload["error"]))
    return clean_text(response.text.strip())


async def get_data(
    http: httpx.AsyncClient, url: str, params: dict[str, Any], backend: str
) -> dict[str, Any]:
    try:
        response = await http.get(url, params=params)
    except httpx.HTTPError as exc:
        raise BackendError(f"{backend} недоступен: {type(exc).__name__}") from exc
    if response.status_code in (400, 422):
        raise QueryError(error_text(response))
    if response.is_error:
        raise BackendError(f"{backend} ответил {response.status_code}")
    try:
        payload = response.json()
        data = payload["data"]
    except (ValueError, KeyError, TypeError) as exc:
        raise BackendError(f"{backend} вернул неожиданный ответ") from exc
    if not isinstance(data, dict):
        raise BackendError(f"{backend} вернул неожиданный ответ")
    notes = [*(payload.get("warnings") or []), *(payload.get("infos") or [])]
    if notes:
        data = {**data, "warnings": [clean_text(str(note)) for note in notes[:5]]}
    return data


async def prometheus_query(http: httpx.AsyncClient, base_url: str, promql: str) -> dict[str, Any]:
    """Значение на сейчас. limit на один больше MAX_FETCH: так видно, что рядов больше."""
    params = {"query": promql, "limit": MAX_FETCH + 1}
    data = await get_data(http, f"{base_url}/api/v1/query", params, "Prometheus")
    kind = data.get("resultType")
    try:
        if kind == "vector":
            result = data["result"]
            return with_warnings(
                compact_vector(result[:MAX_FETCH], complete=len(result) <= MAX_FETCH), data
            )
        if kind == "scalar":
            scalar: dict[str, Any] = {"labels": {}, "value": number(data["result"][1])}
            return with_warnings({"series": [scalar], "series_total": 1}, data)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise BackendError("Prometheus вернул неожиданный ответ") from exc
    raise QueryError(
        f"запрос вернул {kind}, а не числа: счётчик оберни в rate() или increase(), "
        "а для ряда за период передай minutes и убери окно [..] в конце"
    )


async def prometheus_range(
    http: httpx.AsyncClient, base_url: str, promql: str, minutes: int
) -> dict[str, Any]:
    """Ряд с шагом не реже 5 с, чтобы min и max не пропустили короткий пик между точками.

    limit на один ряд больше MAX_SERIES: так Prometheus не тащит тысячи рядов, а мы видим,
    что показаны не все.
    """
    end = time.time()
    step = max(5, math.ceil(minutes * 60 / FINE_POINTS))
    params = {
        "query": promql,
        "start": end - minutes * 60,
        "end": end,
        "step": step,
        "limit": MAX_SERIES + 1,
    }
    data = await get_data(http, f"{base_url}/api/v1/query_range", params, "Prometheus")
    try:
        return with_warnings(compact_matrix(data["result"], end, step), data)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise BackendError("Prometheus вернул неожиданный ответ") from exc


def lines(result: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    kept, hidden = fit([squeeze(entry) for entry in compact_streams(result, limit)])
    return {"lines": kept, "hidden_lines": hidden} if hidden else {"lines": kept}


async def loki_query(
    http: httpx.AsyncClient, base_url: str, logql: str, minutes: int, limit: int
) -> dict[str, Any]:
    """Запрос строк ({...} в начале) — за последние minutes минут, метрический — на сейчас."""
    end = time.time_ns()
    try:
        if logql.lstrip().startswith("{"):
            params = {
                "query": logql,
                "start": end - minutes * 60 * 10**9,
                "end": end,
                "limit": limit,
                "direction": "backward",
            }
            data = await get_data(http, f"{base_url}/loki/api/v1/query_range", params, "Loki")
            return with_warnings(lines(data["result"], limit), data)

        data = await get_data(
            http, f"{base_url}/loki/api/v1/query", {"query": logql, "time": end}, "Loki"
        )
        if data.get("resultType") == "streams":
            return with_warnings(lines(data["result"], limit), data)
        return with_warnings(compact_vector(data["result"]), data)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise BackendError("Loki вернул неожиданный ответ") from exc
