import argparse
import asyncio
import io
import os
import shlex
import signal
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from pydantic_ai import Agent, BinaryContent, UsageLimits
from pydantic_ai.exceptions import (
    AgentRunError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelRateLimitError,
    UsageLimitExceeded,
)
from pydantic_ai.messages import ModelMessage, ModelRequest, UserContent, UserPromptPart
from pydantic_ai.models.openai import OpenAIChatModel

from fraud_detector.agent.backends import hide_secrets
from fraud_detector.agent.tools import MAX_TOOL_CALLS, AgentDeps, build_agent, build_model
from fraud_detector.core.config import Settings, get_settings
from fraud_detector.core.logs import setup_logging

REQUEST_LIMIT = 10
HISTORY_TURNS = 5
MAX_IMAGE_BYTES = 10 * 1024 * 1024
TTY = Path("/dev/tty")
YES = frozenset({"y", "yes", "д", "да"})
EXIT = frozenset({"/exit", "/quit", "выход"})
DEFAULT_IMAGE_QUESTION = "что на картинке? сверь с текущими метриками"

GREETING = """\
агент дежурного fraud-detector: спрашивайте о нагрузке, логах, ошибках, задачах.
    /image <путь> [вопрос]  приложить картинку, например скриншот дашборда
    /exit или ctrl+d        выйти"""


class ImageError(Exception):
    pass


def image_type(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def load_image(path: Path) -> BinaryContent:
    """Картинка для модели. Формат — по содержимому, а не по расширению: текстовый файл
    с расширением .png иначе ушёл бы во внешний шлюз."""
    path = path.expanduser()
    try:
        with path.open("rb") as image:
            data = image.read(MAX_IMAGE_BYTES + 1)
    except OSError as exc:
        raise ImageError(f"не удалось прочитать {path}: {exc.strerror}") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError(f"{path.name} больше 10 МБ")
    media_type = image_type(data)
    if media_type is None:
        raise ImageError(f"{path.name}: нужна картинка png, jpeg, webp или gif")
    return BinaryContent(data, media_type=media_type)


def parse_image_command(rest: str) -> tuple[Path, str]:
    """Путь — первое слово; пробелы в нём экранируются, как при перетаскивании файла в терминал."""
    stream = io.StringIO(rest)
    lexer = shlex.shlex(stream, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        path = lexer.get_token()
    except ValueError as exc:
        raise ImageError(f"не разобрать путь: {exc}") from exc
    if not path:
        raise ImageError("после /image нужен путь к картинке")
    return Path(path), stream.read().strip()


def build_prompt(question: str, images: Sequence[BinaryContent]) -> str | list[UserContent]:
    """Вопрос для модели; пароли и токены из вставленных в него логов заменяются на ***."""
    question = hide_secrets(question)
    if not images:
        return question
    return [question or DEFAULT_IMAGE_QUESTION, *images]


def trim_history(messages: list[ModelMessage], turns: int) -> list[ModelMessage]:
    """Последние turns вопросов вместе с вызовами инструментов и ответами.

    Режем только по границе вопроса пользователя: вызов инструмента без его результата
    шлюз отвергнет. Вся история уходит в каждый запрос, а у ключа 100 тысяч токенов в минуту.
    """
    starts = [
        index
        for index, message in enumerate(messages)
        if isinstance(message, ModelRequest)
        and any(isinstance(part, UserPromptPart) for part in message.parts)
    ]
    if turns <= 0:
        return []
    if len(starts) <= turns:
        return messages
    return messages[starts[-turns] :]


def describe_error(exc: AgentRunError) -> str:
    if isinstance(exc, UsageLimitExceeded):
        return f"агент упёрся в лимит {REQUEST_LIMIT} запросов на вопрос, сузьте вопрос ({exc})"
    if isinstance(exc, ModelRateLimitError) or (
        isinstance(exc, ModelHTTPError) and exc.status_code == 429
    ):
        return "шлюз LLM ответил 429: лимит ключа 20 запросов в минуту, подождите минуту"
    if isinstance(exc, ModelAuthenticationError):
        return "шлюз LLM не принял ключ, проверьте LLM_API_KEY"
    if isinstance(exc, ModelAPIError):
        return f"шлюз LLM недоступен или ответил ошибкой: {exc}"
    return f"агент не смог ответить: {exc}"


def on_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def read_answer(prompt: str) -> str:
    """Ответ с терминала. Если вопросы пришли из файла или трубы, ответ читается из /dev/tty:
    действие подтверждает человек, а не заранее записанный ввод. Если вывод ушёл в файл,
    вопрос о действии всё равно печатается на терминал, иначе агент выглядел бы зависшим.

    Терминал открывается без буфера, как в getpass: open(..., "r+") требует, чтобы по файлу
    можно было перемещаться, и на терминале падает.
    """
    if on_terminal():
        return input(prompt)
    with io.FileIO(os.open(TTY, os.O_RDWR | os.O_NOCTTY), "r+") as tty:
        tty.write(prompt.encode())
        line = tty.readline()
    if not line:
        raise EOFError
    return line.decode(errors="replace")


def ask_human(text: str) -> bool | None:
    """Ответ человека на вопрос о действии; None — Ctrl+C: отказ и прерывание вопроса.

    input() держит цикл событий, и обработчик SIGINT из asyncio.Runner, который только отменяет
    задачу, сработал бы уже после ответа. Поэтому на время вопроса Ctrl+C снова бросает
    KeyboardInterrupt, а после отказа вызывается прежний обработчик, и вопрос прерывается.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        answer = read_answer(f"  выполнить: {text}? [y/N] ")
    except EOFError:
        return False
    except OSError:
        print(f"  · нет терминала для подтверждения, не выполнено: {text}")
        return False
    except KeyboardInterrupt:
        print()
        signal.signal(signal.SIGINT, previous)
        if callable(previous):
            previous(signal.SIGINT, None)
        return None
    finally:
        signal.signal(signal.SIGINT, previous)
    return answer.strip().lower() in YES


def show_tool_call(text: str) -> None:
    print(f"  · {text}")


@dataclass
class Operator:
    """Человек у терминала. После Ctrl+C на подтверждении до конца вопроса отказывает сам:
    модель может попросить несколько действий одним ответом."""

    interrupted: bool = False

    async def confirm(self, text: str) -> bool:
        if self.interrupted:
            return False
        answer = ask_human(text)
        if answer is None:
            self.interrupted = True
            return False
        return answer


@dataclass
class Session:
    agent: Agent[AgentDeps, str]
    deps: AgentDeps
    history: list[ModelMessage] = field(default_factory=list)
    operator: Operator = field(default_factory=Operator)

    async def answer(self, prompt: str | list[UserContent]) -> bool:
        self.operator.interrupted = False
        try:
            result = await self.agent.run(
                prompt,
                deps=self.deps,
                message_history=trim_history(self.history, HISTORY_TURNS),
                usage_limits=UsageLimits(
                    request_limit=REQUEST_LIMIT, tool_calls_limit=MAX_TOOL_CALLS * 2
                ),
            )
        except AgentRunError as exc:
            print(f"агент> {describe_error(exc)}")
            return False
        except Exception as exc:
            print(f"агент> сбой: {type(exc).__name__}: {exc}")
            return False
        self.history = result.all_messages()
        print(f"агент> {result.output}")
        return True

    async def close(self) -> None:
        await self.deps.http.aclose()
        if isinstance(self.agent.model, OpenAIChatModel):
            await self.agent.model.client.close()


async def open_session(settings: Settings) -> Session:
    operator = Operator()
    deps = AgentDeps(
        settings=settings,
        http=httpx.AsyncClient(timeout=httpx.Timeout(10.0)),
        confirm=operator.confirm,
        report=show_tool_call,
    )
    agent = build_agent(build_model(settings), settings)
    return Session(agent=agent, deps=deps, operator=operator)


def read_question() -> tuple[str, list[BinaryContent]] | None:
    """Следующий вопрос из терминала; None — пора выходить."""
    while True:
        try:
            line = input("вы> ").strip()
        except EOFError:
            print()
            return None
        if line in EXIT:
            return None
        if not line:
            continue
        command, _, rest = line.partition(" ")
        if command != "/image":
            return line, []
        if not sys.stdin.isatty():
            print("ошибка: /image работает только с клавиатуры, иначе картинку передают --image")
            continue
        try:
            path, question = parse_image_command(rest)
            return question, [load_image(path)]
        except ImageError as exc:
            print(f"ошибка: {exc}")


def chat(runner: asyncio.Runner, session: Session) -> None:
    print(GREETING)
    while (question := read_question()) is not None:
        text, images = question
        try:
            runner.run(session.answer(build_prompt(text, images)))
        except KeyboardInterrupt:
            print("\nвопрос прерван")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ии-агент дежурного: отвечает о конвейере по логам и метрикам"
    )
    parser.add_argument("question", nargs="?", help="вопрос; без него откроется диалог")
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="картинка к вопросу, например скриншот дашборда; можно несколько раз",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()
    setup_logging("WARNING", stream=sys.stderr)
    if settings.llm_api_key is None:
        print("не задан LLM_API_KEY: положите ключ в .env или в окружение", file=sys.stderr)
        raise SystemExit(2)
    try:
        images = [load_image(path) for path in args.image]
    except ImageError as exc:
        print(f"ошибка: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    one_shot = bool(args.question or images)
    try:
        with asyncio.Runner() as runner:
            session = runner.run(open_session(settings))
            try:
                if one_shot:
                    answered = runner.run(session.answer(build_prompt(args.question or "", images)))
                    if not answered:
                        raise SystemExit(1)
                else:
                    chat(runner, session)
            finally:
                runner.run(session.close())
    except KeyboardInterrupt:
        print()
        if one_shot:
            raise SystemExit(130) from None
