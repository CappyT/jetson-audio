"""OpenAI-compatible gateway between Home Assistant Assist, a fast hosted LLM and the speech services."""

import asyncio
import hmac
import json
import logging
import os
import re
import time
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout, FormData, TCPConnector, web

LOG = logging.getLogger("assist-gateway")
MODEL_ID = "assist"

EN_WORDS = frozenset(
    "a about all an and are at be been by can could currently degrees do does done don't for from has have"
    " hello how i i'm in is it it's its kitchen light lights living me my no not now of off office on open"
    " please room set sorry stop temperature that the there they this time timer to turn turned volume was"
    " what what's when where which who will with yes you your".split()
)
IT_WORDS = frozenset(
    "abbassa accendi accese acceso adesso ai al alla alle alza anche apri c'è che chi chiudi ciao come con"
    " cosa cucina da dal dalla dei del della delle di dove è e ed fatto gli gradi grazie ho i il imposta in"
    " la le lo luce luci ma metti mi nel nella no non o ora ore per più quale quali quando quanti quanto"
    " questo sei si sì soggiorno sono spegni spente spento stanza su sul sulla ti trovo tutte tutti tutto"
    " ufficio un una vuoi".split()
)
ITALIAN_ELISION = re.compile(r"\b(?:l|un|dell|nell|all|dall|sull|quell|c|d|cos|com|dov)['’]\w")

# Tools whose success needs no model-written answer. The prefix is the HA integration.
ACTION_TOOL = re.compile(
    r"(?:^|__)Hass(?:TurnOn|TurnOff|LightSet|ClimateSetTemperature|FanSetSpeed|Media\w+|SetVolume\w*"
    r"|Vacuum\w+|ListAddItem|ListCompleteItem|ListRemoveItem|CancelAllTimers)$"
)
MAX_CONFIRM_WORDS = 12
# Whisper invents words on noise: those score below -0.46, correct commands in noise above -0.13.
WHISPER_MIN_LOGPROB = -0.35
CONFIRMATIONS = {"it": "Fatto.", "en": "Done."}


def detect_language(text: str, default: str = "it") -> str:
    """Tell Italian from English; a tie, such as a bare device name, gives the default."""
    lowered = text.lower().replace("’", "'")
    words = re.findall(r"[a-zà-ÿ]+(?:'[a-z]+)?", lowered)
    english = sum(word in EN_WORDS for word in words)
    italian = sum(word in IT_WORDS for word in words)
    italian += len(ITALIAN_ELISION.findall(lowered)) + len(re.findall(r"[àèéìòù]", lowered))
    if english == italian:
        return default
    return "en" if english > italian else "it"


def _succeeded(content) -> bool:
    try:
        result = json.loads(content)
        data = result["data"]
        return (
            not result.get("error")
            and data.get("response_type") == "action_done"
            and not data["data"].get("failed")
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def confirmation(messages: list[dict]) -> str | None:
    """Return a fixed answer when the current turn only ran device commands and all of them worked.

    A question or a long request can hold a second part that the model did not handle yet, so those
    go back to it.
    """
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=None)
    if last_user is None:
        return None
    request, turn = messages[last_user].get("content"), messages[last_user + 1 :]
    if not isinstance(request, str) or "?" in request or len(request.split()) > MAX_CONFIRM_WORDS:
        return None
    calls = {
        call["id"]: call["function"]["name"]
        for message in turn
        for call in message.get("tool_calls") or []
    }
    results = [message for message in turn if message.get("role") == "tool"]
    if not results or {r.get("tool_call_id") for r in results} != set(calls):
        return None
    if not all(ACTION_TOOL.search(name) for name in calls.values()):
        return None
    if not all(_succeeded(result.get("content")) for result in results):
        return None
    return CONFIRMATIONS[detect_language(request)]


def with_language(messages: list[dict]) -> list[dict]:
    """Name the answer language: the home context is Italian and pulls answers to English requests."""
    request = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), None)
    if not isinstance(request, str) or messages[0].get("role") != "system":
        return messages
    language = {"it": "Italian", "en": "English"}[detect_language(request)]
    system = {**messages[0], "content": f"{messages[0]['content']}\n\nAnswer in {language}."}
    return [system, *messages[1:]]


def completion(text: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def is_usable(text: str) -> bool:
    """Reject what the recognizer returns for speech it did not understand: nothing, or a non-Latin script."""
    letters = [char for char in text if char.isalpha()]
    return bool(letters) and all(char <= "\u024f" for char in letters)


class Upstream:
    def __init__(self, prefix: str, model: str, extra: dict, start_after: float) -> None:
        self.url = os.environ[f"{prefix}_URL"].rstrip("/")
        self.key = os.environ[f"{prefix}_API_KEY"]
        self.model = os.environ[model]
        self.extra = extra
        self.start_after = start_after

    async def complete(self, session: ClientSession, body: dict) -> dict:
        async with session.post(
            f"{self.url}/chat/completions",
            json={**body, "model": self.model, **self.extra},
            headers={"Authorization": f"Bearer {self.key}"},
            timeout=ClientTimeout(total=20),
        ) as response:
            if response.status != 200:
                raise UpstreamError(f"HTTP {response.status}: {(await response.text())[:300]}")
            result = await response.json(content_type=None)
        if not isinstance(result, dict) or not result.get("choices"):
            raise UpstreamError("no choices in the answer")
        return result


class UpstreamError(Exception):
    pass


async def first_answer(upstreams: list[Upstream], session: ClientSession, body: dict) -> tuple[Upstream, dict]:
    """Return the first good answer.

    Hosted models have slow spells of many seconds. The next upstream starts when its `start_after`
    is over or when every running one failed, and the slower ones are cancelled.
    """
    start, waiting, running, error = time.monotonic(), list(upstreams), {}, ""
    try:
        while waiting or running:
            if waiting and (not running or time.monotonic() - start >= waiting[0].start_after):
                upstream = waiting.pop(0)
                running[asyncio.create_task(upstream.complete(session, body))] = upstream
            delay = max(0, waiting[0].start_after - (time.monotonic() - start)) if waiting else None
            done, _ = await asyncio.wait(running, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                upstream = running.pop(task)
                try:
                    return upstream, task.result()
                except (UpstreamError, ClientError, TimeoutError, ValueError) as err:
                    error = f"{upstream.model}: {err or type(err).__name__}"
                    LOG.warning("chat upstream failed after %.2fs: %s", time.monotonic() - start, error)
    finally:
        for task in running:
            task.cancel()
    raise UpstreamError(error)


SESSION = web.AppKey("session", ClientSession)
UPSTREAMS = web.AppKey("upstreams", list)


@web.middleware
async def authenticate(request: web.Request, handler):
    if request.path != "/healthz":
        expected = f"Bearer {os.environ['GATEWAY_API_KEY']}"
        if not hmac.compare_digest(request.headers.get("Authorization", "").encode(), expected.encode()):
            return web.json_response({"error": {"message": "invalid api key"}}, status=401)
    return await handler(request)


async def healthz(_: web.Request) -> web.Response:
    return web.Response(text="ok")


async def models(_: web.Request) -> web.Response:
    return web.json_response(
        {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}]}
    )


async def chat(request: web.Request) -> web.Response:
    body = await request.json()
    start = time.monotonic()
    if text := confirmation(body["messages"]):
        LOG.info("chat confirmation")
        return web.json_response(completion(text))

    forwarded = {key: body[key] for key in ("messages", "tools", "tool_choice") if key in body}
    forwarded["messages"] = with_language(body["messages"])
    try:
        upstream, result = await first_answer(request.app[UPSTREAMS], request.app[SESSION], forwarded)
    except UpstreamError as err:
        return web.json_response({"error": {"message": str(err)}}, status=502)
    message = result["choices"][0]["message"]
    LOG.info(
        "chat %s %.2fs tools=%s usage=%s",
        upstream.model,
        time.monotonic() - start,
        [call["function"]["name"] for call in message.get("tool_calls") or []],
        json.dumps(result.get("usage")),
    )
    return web.json_response(result)


async def recognize(session: ClientSession, prefix: str, audio: bytes, timeout: float, **fields: str) -> dict:
    form = FormData({"model": os.environ[f"{prefix}_MODEL"], "response_format": "verbose_json", **fields})
    form.add_field("file", audio, filename="audio.wav", content_type="audio/wav")
    async with session.post(
        f"{os.environ[f'{prefix}_URL'].rstrip('/')}/audio/transcriptions",
        data=form,
        timeout=ClientTimeout(total=timeout),
    ) as response:
        if response.status != 200:
            raise UpstreamError(f"HTTP {response.status}: {(await response.text())[:300]}")
        return await response.json(content_type=None)


async def transcribe(request: web.Request) -> web.Response:
    """Use the fast recognizer (~50 ms) and ask Whisper (~1.4 s) only when it understood nothing."""
    form = await request.post()
    audio = form["file"].file.read()
    session, start, text = request.app[SESSION], time.monotonic(), ""
    try:
        text = (await recognize(session, "STT", audio, 5, language=form.get("language", "it")))["text"].strip()
    except (UpstreamError, ClientError, TimeoutError, ValueError) as err:
        LOG.warning("stt failed: %s", err or type(err).__name__)
    source = "primary"
    if not is_usable(text):
        source, text = "none", ""
        try:
            result = await recognize(session, "STT_FALLBACK", audio, 10)
            segments = result.get("segments") or [{}]
            confident = segments[0].get("avg_logprob", -1) > WHISPER_MIN_LOGPROB
            if confident and result.get("language") in CONFIRMATIONS and is_usable(result["text"]):
                source, text = "whisper", result["text"].strip()
        except (UpstreamError, ClientError, TimeoutError, ValueError) as err:
            LOG.warning("stt fallback failed: %s", err or type(err).__name__)
    LOG.info("stt %s %.2fs", source, time.monotonic() - start)
    return web.json_response({"text": text})


async def speech(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    language = detect_language(body["input"])
    body["voice"] = os.environ["VOICE_EN" if language == "en" else "VOICE_IT"]
    LOG.info("tts %s", body["voice"])
    async with request.app[SESSION].post(
        f"{os.environ['KOKORO_URL'].rstrip('/')}/audio/speech", json=body, timeout=ClientTimeout(total=60)
    ) as upstream:
        response = web.StreamResponse(
            status=upstream.status, headers={"Content-Type": upstream.headers.get("Content-Type", "audio/pcm")}
        )
        await response.prepare(request)
        async for chunk in upstream.content.iter_any():
            await response.write(chunk)
        await response.write_eof()
        return response


async def keep_warm(app: web.Application) -> None:
    """Keep a TLS connection to the LLM open: a new one costs several round trips to the US."""
    primary = app[UPSTREAMS][0]
    while True:
        try:
            async with app[SESSION].head(f"{primary.url}/models", timeout=ClientTimeout(total=10)):
                pass
        except (ClientError, TimeoutError) as err:
            LOG.warning("keep-warm failed: %s", err or type(err).__name__)
        await asyncio.sleep(25)


async def resources(app: web.Application):
    async with ClientSession(connector=TCPConnector(keepalive_timeout=120)) as session:
        app[SESSION] = session
        warm = asyncio.create_task(keep_warm(app))
        yield
        warm.cancel()


def create_app() -> web.Application:
    app = web.Application(middlewares=[authenticate], client_max_size=16 * 1024**2)
    fast = {"reasoning_effort": "none", "max_tokens": 400, "temperature": 0}
    app[UPSTREAMS] = [
        Upstream("PRIMARY", "PRIMARY_MODEL", fast, 0),
        Upstream("PRIMARY", "HEDGE_MODEL", fast, 1.2),
        Upstream("FALLBACK", "FALLBACK_MODEL", {"max_tokens": 400}, 4),
    ]
    app.cleanup_ctx.append(resources)
    app.add_routes(
        [
            web.get("/healthz", healthz),
            web.get("/v1/models", models),
            web.post("/v1/chat/completions", chat),
            web.post("/v1/audio/speech", speech),
            web.post("/v1/audio/transcriptions", transcribe),
        ]
    )
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(create_app(), port=int(os.environ.get("PORT", "8020")), access_log=None)
