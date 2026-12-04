import asyncio
import io
import os
import signal
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from agent_fakes import PNG, TRANSACTION, FakeStand, Respond, stand_settings
from pydantic_ai import BinaryContent
from pydantic_ai.exceptions import (
    AgentRunError,
    ModelAPIError,
    ModelAuthenticationError,
    ModelHTTPError,
    ModelRateLimitError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel

from fraud_detector.agent import cli
from fraud_detector.agent.cli import (
    DEFAULT_IMAGE_QUESTION,
    ImageError,
    Operator,
    Session,
    ask_human,
    build_prompt,
    chat,
    describe_error,
    image_type,
    load_image,
    open_session,
    parse_image_command,
    read_question,
    trim_history,
)
from fraud_detector.agent.tools import MAX_TOOL_CALLS, AgentDeps, build_agent


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def type_in(monkeypatch: pytest.MonkeyPatch, answer: Callable[[str], str]) -> None:
    monkeypatch.setattr("sys.stdin", Terminal())
    monkeypatch.setattr(cli, "on_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", answer)


def feed(monkeypatch: pytest.MonkeyPatch, *lines: str) -> None:
    answers = iter(lines)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    type_in(monkeypatch, fake_input)


@pytest.fixture
def keyboard(monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    master, slave = os.openpty()
    monkeypatch.setattr(cli, "TTY", Path(os.ttyname(slave)))
    monkeypatch.setattr("sys.stdin", io.StringIO("да\n"))
    yield master
    os.close(master)
    os.close(slave)


def answer_with(text: str) -> Respond:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(text)])

    return respond


def user_prompts(messages: list[ModelMessage]) -> list[Any]:
    return [
        part.content
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


async def never(text: str) -> bool:
    return False


def turn(question: str) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(question)]),
        ModelResponse(parts=[ToolCallPart("system_overview", {}, tool_call_id=question)]),
        ModelRequest(parts=[ToolReturnPart("system_overview", {}, tool_call_id=question)]),
        ModelResponse(parts=[TextPart("ответ")]),
    ]


def test_image_becomes_binary_content(tmp_path: Path) -> None:
    path = tmp_path / "dashboard.png"
    path.write_bytes(PNG)

    image = load_image(path)

    assert image.media_type == "image/png"
    assert image.data == PNG


def test_not_an_image_or_missing_file_is_rejected(tmp_path: Path) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    scan = tmp_path / "scan.tiff"
    scan.write_bytes(b"II*\x00")

    disguised = tmp_path / "shot.png"
    disguised.write_text("password=hunter2")

    with pytest.raises(ImageError, match="нужна картинка png, jpeg, webp или gif"):
        load_image(notes)
    with pytest.raises(ImageError, match="нужна картинка"):
        load_image(scan)
    with pytest.raises(ImageError, match=r"shot\.png: нужна картинка"):
        load_image(disguised)
    with pytest.raises(ImageError, match="не удалось прочитать"):
        load_image(tmp_path / "missing.png")


@pytest.mark.parametrize(
    ("data", "media_type"),
    [
        (PNG, "image/png"),
        (b"\xff\xd8\xff\xe0\x00\x10JFIF", "image/jpeg"),
        (b"GIF89a\x01\x00", "image/gif"),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", None),
        (b"II*\x00", None),
        (b"", None),
    ],
)
def test_image_format_is_read_from_bytes(data: bytes, media_type: str | None) -> None:
    assert image_type(data) == media_type


def test_huge_image_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "MAX_IMAGE_BYTES", 3)
    path = tmp_path / "big.jpg"
    path.write_bytes(b"1234")

    with pytest.raises(ImageError, match="больше 10 МБ"):
        load_image(path)


def test_image_command_understands_escaped_and_quoted_paths() -> None:
    assert parse_image_command(r"shots/Снимок\ экрана.png что не так?") == (
        Path("shots/Снимок экрана.png"),
        "что не так?",
    )
    assert parse_image_command("'shots/a b.png'") == (Path("shots/a b.png"), "")
    assert parse_image_command("shots/#1.png что тут?") == (Path("shots/#1.png"), "что тут?")
    with pytest.raises(ImageError, match="нужен путь"):
        parse_image_command("   ")
    with pytest.raises(ImageError, match="не разобрать путь"):
        parse_image_command("'shots/a.png")


def test_prompt_with_image_gets_default_question() -> None:
    image = BinaryContent(PNG, media_type="image/png")

    assert build_prompt("вопрос", []) == "вопрос"
    assert build_prompt("", [image]) == [DEFAULT_IMAGE_QUESTION, image]
    assert build_prompt("что тут?", [image]) == ["что тут?", image]


def test_secrets_pasted_into_question_are_hidden() -> None:
    image = BinaryContent(PNG, media_type="image/png")
    question = "почему падает? postgresql://fraud:hunter2@db/fraud token=abc123"

    assert build_prompt(question, []) == (
        "почему падает? postgresql://fraud:***@db/fraud token=***"
    )
    assert build_prompt("token=abc123", [image]) == ["token=***", image]


def test_history_is_cut_only_at_user_questions() -> None:
    history = turn("1") + turn("2") + turn("3")

    assert trim_history(history, 5) is history
    assert trim_history(history, 2) == history[4:]
    assert trim_history(history, 0) == []


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (UsageLimitExceeded("request_limit"), "лимит 10 запросов"),
        (ModelHTTPError(429, "bonsai2-27b"), "429"),
        (ModelRateLimitError("bonsai2-27b", "slow down"), "429"),
        (ModelAuthenticationError("bonsai2-27b", "bad key"), "LLM_API_KEY"),
        (ModelHTTPError(502, "bonsai2-27b"), "недоступен или ответил ошибкой"),
        (ModelAPIError("bonsai2-27b", "boom"), "недоступен или ответил ошибкой"),
        (UnexpectedModelBehavior("странно"), "не смог ответить"),
    ],
)
def test_errors_are_explained_in_plain_words(error: AgentRunError, text: str) -> None:
    assert text in describe_error(error)


@pytest.mark.parametrize(("typed", "approved"), [("да", True), (" Y ", True), ("", False)])
def test_human_decides_on_actions(
    monkeypatch: pytest.MonkeyPatch, typed: str, approved: bool
) -> None:
    feed(monkeypatch, typed)

    assert ask_human("дать нагрузку") is approved


def test_closed_stdin_means_no(monkeypatch: pytest.MonkeyPatch) -> None:
    feed(monkeypatch)

    assert ask_human("дать нагрузку") is False


def test_piped_input_cannot_confirm_answer_comes_from_terminal(keyboard: int) -> None:
    os.write(keyboard, "нет\n".encode())

    assert ask_human("дать нагрузку") is False
    assert "выполнить: дать нагрузку? [y/N]" in os.read(keyboard, 1000).decode()

    os.write(keyboard, "да\n".encode())
    assert ask_human("дать нагрузку") is True


def test_terminal_means_keyboard_and_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", Terminal())
    monkeypatch.setattr("sys.stdout", Terminal())
    assert cli.on_terminal()

    monkeypatch.setattr("sys.stdout", io.StringIO())
    assert not cli.on_terminal()


def test_closed_terminal_means_no(keyboard: int) -> None:
    os.write(keyboard, b"\x04")

    assert ask_human("дать нагрузку") is False


def test_without_terminal_actions_are_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "TTY", tmp_path / "tty")
    monkeypatch.setattr("sys.stdin", io.StringIO("да\n"))

    assert ask_human("дать нагрузку") is False
    assert "нет терминала для подтверждения, не выполнено: дать нагрузку" in (
        capsys.readouterr().out
    )


def test_ctrl_c_at_confirmation_refuses_and_interrupts_the_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interrupts: list[int] = []
    during: list[object] = []

    def runner_handler(signum: int, frame: object) -> None:
        interrupts.append(signum)

    def pressed_ctrl_c(prompt: str = "") -> str:
        during.append(signal.getsignal(signal.SIGINT))
        raise KeyboardInterrupt

    type_in(monkeypatch, pressed_ctrl_c)
    previous = signal.signal(signal.SIGINT, runner_handler)
    try:
        assert ask_human("дать нагрузку") is None
        assert signal.getsignal(signal.SIGINT) is runner_handler
    finally:
        signal.signal(signal.SIGINT, previous)

    assert during == [signal.default_int_handler]
    assert interrupts == [signal.SIGINT]


def test_ctrl_c_at_confirmation_with_ignored_sigint_still_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def pressed_ctrl_c(prompt: str = "") -> str:
        raise KeyboardInterrupt

    type_in(monkeypatch, pressed_ctrl_c)
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        assert ask_human("дать нагрузку") is None
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous)


def test_ctrl_c_at_confirmation_outside_runner_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def pressed_ctrl_c(prompt: str = "") -> str:
        raise KeyboardInterrupt

    type_in(monkeypatch, pressed_ctrl_c)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            ask_human("дать нагрузку")
    finally:
        signal.signal(signal.SIGINT, previous)


def test_image_command_from_piped_input_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG)
    lines = iter([f"/image {shot} что тут?", "какая нагрузка?"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr("sys.stdin", io.StringIO())

    assert read_question() == ("какая нагрузка?", [])
    assert "/image работает только с клавиатуры" in capsys.readouterr().out


def test_questions_are_read_until_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG)
    feed(monkeypatch, "", "  какая нагрузка?  ", "/image missing.png", f"/image {shot} что тут?")

    assert read_question() == ("какая нагрузка?", [])
    question = read_question()
    assert question is not None
    assert question[0] == "что тут?"
    assert question[1][0].media_type == "image/png"
    assert "ошибка: не удалось прочитать" in capsys.readouterr().out
    assert read_question() is None

    feed(monkeypatch, "/exit")
    assert read_question() is None


async def test_session_remembers_the_dialog(capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(len(messages))
        return ModelResponse(parts=[TextPart(f"ответ {len(seen)}")])

    settings = stand_settings()
    async with httpx.AsyncClient() as http:
        session = Session(
            agent=build_agent(FunctionModel(respond), settings),
            deps=AgentDeps(settings=settings, http=http, confirm=never),
        )
        assert await session.answer("первый")
        assert await session.answer("второй")

    assert seen == [1, 3]
    assert user_prompts(session.history) == ["первый", "второй"]
    assert "агент> ответ 2" in capsys.readouterr().out


async def test_session_explains_failures_and_forgets_them(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(429, "bonsai2-27b")

    settings = stand_settings()
    async with httpx.AsyncClient() as http:
        session = Session(
            agent=build_agent(FunctionModel(respond), settings),
            deps=AgentDeps(settings=settings, http=http, confirm=never),
        )
        assert not await session.answer("вопрос")

    assert session.history == []
    assert "агент> шлюз LLM ответил 429" in capsys.readouterr().out


async def test_session_survives_unexpected_bug(capsys: pytest.CaptureFixture[str]) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError("boom")

    settings = stand_settings()
    async with httpx.AsyncClient() as http:
        session = Session(
            agent=build_agent(FunctionModel(respond), settings),
            deps=AgentDeps(settings=settings, http=http, confirm=never),
        )
        assert not await session.answer("вопрос")

    assert "агент> сбой: RuntimeError: boom" in capsys.readouterr().out


async def test_done_action_stays_visible_when_gateway_fails_afterwards(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("submit_transaction", TRANSACTION)])
        raise ModelHTTPError(429, "bonsai2-27b")

    async def approve(text: str) -> bool:
        return True

    stand = FakeStand()
    settings = stand_settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(stand.handle)) as http:
        session = Session(
            agent=build_agent(FunctionModel(respond), settings),
            deps=AgentDeps(
                settings=settings, http=http, confirm=approve, report=cli.show_tool_call
            ),
        )
        assert not await session.answer("проверь транзакцию")

    task_id = next(iter(stand.tasks))
    out = capsys.readouterr().out
    assert f"  · API приняло задачу {task_id}" in out
    assert "агент> шлюз LLM ответил 429" in out


async def test_runaway_agent_is_stopped_by_request_limit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart("get_task", {"task_id": str(uuid.uuid4())})])

    settings = stand_settings()
    transport = httpx.MockTransport(FakeStand().handle)
    async with httpx.AsyncClient(transport=transport) as http:
        session = Session(
            agent=build_agent(FunctionModel(respond), settings),
            deps=AgentDeps(settings=settings, http=http, confirm=never),
        )
        assert not await session.answer("зациклись")

    assert "лимит 10 запросов" in capsys.readouterr().out


async def test_too_many_tool_calls_end_with_an_answer_not_an_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart("часть задач не проверил")])
        calls = [
            ToolCallPart("get_task", {"task_id": str(uuid.uuid4())}, tool_call_id=str(n))
            for n in range(MAX_TOOL_CALLS + 1)
        ]
        return ModelResponse(parts=calls)

    stand = FakeStand()
    settings = stand_settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(stand.handle)) as http:
        session = Session(
            agent=build_agent(FunctionModel(respond), settings),
            deps=AgentDeps(settings=settings, http=http, confirm=never),
        )
        assert await session.answer("проверь все задачи")

    assert len(stand.requests) == MAX_TOOL_CALLS
    assert "агент> часть задач не проверил" in capsys.readouterr().out


async def test_session_always_asks_human_before_actions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = await open_session(stand_settings(llm_api_key="sk-test"))
    feed(monkeypatch, "нет", "да")
    try:
        assert not await session.deps.confirm("дать нагрузку")
        assert await session.deps.confirm("дать нагрузку")
        session.deps.report("system_overview {}")
    finally:
        await session.close()

    assert "  · system_overview {}" in capsys.readouterr().out


async def test_ctrl_c_on_confirmation_refuses_the_rest_of_that_question_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies: Iterator[bool | None] = iter([None, False, False])
    asked: list[str] = []

    def human(text: str) -> bool | None:
        asked.append(text)
        return next(replies)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if not user_prompts(messages[-1:]):
            return ModelResponse(parts=[TextPart("готово")])
        calls = [ToolCallPart("generate_load", {"count": n}, tool_call_id=str(n)) for n in (1, 2)]
        return ModelResponse(parts=calls)

    monkeypatch.setattr(cli, "ask_human", human)
    operator = Operator()
    settings = stand_settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(FakeStand().handle)) as http:
        session = Session(
            agent=build_agent(FunctionModel(respond), settings),
            deps=AgentDeps(settings=settings, http=http, confirm=operator.confirm),
            operator=operator,
        )
        assert await session.answer("дай нагрузку дважды")
        assert asked == ["отправить в API 1 случайных транзакций, по 20 параллельно"]
        assert await session.answer("ещё раз")

    assert len(asked) == 3


async def test_session_close_releases_connections() -> None:
    session = await open_session(stand_settings(llm_api_key="sk-test"))
    model = session.agent.model
    assert isinstance(model, OpenAIChatModel)

    await session.close()

    assert session.deps.http.is_closed
    assert model.client.is_closed()


def test_chat_keeps_going_after_ctrl_c(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[object] = []

    async def answer(prompt: object) -> bool:
        asked.append(prompt)
        if prompt == "стоп":
            raise KeyboardInterrupt
        return True

    settings = stand_settings()
    session = Session(
        agent=build_agent(FunctionModel(answer_with("ок")), settings),
        deps=AgentDeps(settings=settings, http=httpx.AsyncClient(), confirm=never),
    )
    monkeypatch.setattr(session, "answer", answer)
    feed(monkeypatch, "стоп", "какая нагрузка?", "/exit")

    with asyncio.Runner() as runner:
        chat(runner, session)
        runner.run(session.close())

    assert asked == ["стоп", "какая нагрузка?"]
    assert "вопрос прерван" in capsys.readouterr().out


@pytest.fixture
def quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "setup_logging", lambda *args, **kwargs: None)


def use(monkeypatch: pytest.MonkeyPatch, respond: Respond, *, key: str | None = "sk-test") -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: stand_settings(llm_api_key=key))
    monkeypatch.setattr(cli, "build_model", lambda settings: FunctionModel(respond))


@pytest.mark.usefixtures("quiet")
def test_main_without_key_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, answer_with("ок"), key=None)

    with pytest.raises(SystemExit) as stop:
        cli.main(["вопрос"])

    assert stop.value.code == 2
    assert "LLM_API_KEY" in capsys.readouterr().err


@pytest.mark.usefixtures("quiet")
def test_main_rejects_bad_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, answer_with("ок"))
    notes = tmp_path / "notes.txt"
    notes.write_text("заметки")

    with pytest.raises(SystemExit) as stop:
        cli.main(["--image", str(notes)])

    assert stop.value.code == 2
    assert "нужна картинка" in capsys.readouterr().err


@pytest.mark.usefixtures("quiet")
def test_main_answers_one_question_with_picture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts: list[Any] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.extend(user_prompts(messages))
        return ModelResponse(parts=[TextPart("на графике пила, очередь упирается в лимит")])

    use(monkeypatch, respond)
    shot = tmp_path / "shot.png"
    shot.write_bytes(PNG)

    cli.main(["что на графике?", "--image", str(shot)])

    assert len(prompts) == 1
    text, image = prompts[0]
    assert text == "что на графике?"
    assert (image.data, image.media_type) == (PNG, "image/png")
    assert "агент> на графике пила" in capsys.readouterr().out


@pytest.mark.usefixtures("quiet")
def test_main_exits_with_error_when_agent_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(503, "bonsai2-27b")

    use(monkeypatch, respond)

    with pytest.raises(SystemExit) as stop:
        cli.main(["вопрос"])

    assert stop.value.code == 1


@pytest.mark.usefixtures("quiet")
def test_ctrl_c_during_one_question_exits_with_130(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def interrupted(self: Session, prompt: object) -> bool:
        raise KeyboardInterrupt

    use(monkeypatch, answer_with("ок"))
    monkeypatch.setattr(Session, "answer", interrupted)

    with pytest.raises(SystemExit) as stop:
        cli.main(["вопрос"])

    assert stop.value.code == 130


@pytest.mark.usefixtures("quiet")
def test_main_without_question_opens_dialog(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use(monkeypatch, answer_with("всё спокойно"))
    feed(monkeypatch, "как дела?")

    cli.main([])

    out = capsys.readouterr().out
    assert "агент дежурного fraud-detector" in out
    assert "агент> всё спокойно" in out


@pytest.mark.usefixtures("quiet")
def test_ctrl_c_at_prompt_leaves_quietly(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(prompt: str = "") -> str:
        raise KeyboardInterrupt

    use(monkeypatch, answer_with("ок"))
    monkeypatch.setattr("builtins.input", interrupted)

    cli.main([])


def test_arguments() -> None:
    args = cli.parse_args(["вопрос", "--image", "a.png", "--image", "b.png"])

    assert args.question == "вопрос"
    assert args.image == [Path("a.png"), Path("b.png")]
    assert cli.parse_args([]).question is None
    with pytest.raises(SystemExit):
        cli.parse_args(["вопрос", "--yes"])
