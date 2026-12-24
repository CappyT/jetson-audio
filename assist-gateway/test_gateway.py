import asyncio
import json
import time

import pytest
from aiohttp import FormData, web
from aiohttp.test_utils import TestClient, TestServer

import gateway

OK = {"data": {"response_type": "action_done", "data": {"success": [{"name": "x"}], "failed": []}}, "error": None}
AUTH = {"Authorization": "Bearer secret"}


def turn(text, *calls):
    """Build a turn from (tool name, tool result) pairs."""
    return [
        {"role": "system", "content": "s"},
        {"role": "user", "content": text},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": str(i), "type": "function", "function": {"name": name, "arguments": "{}"}}
                for i, (name, _) in enumerate(calls)
            ],
        },
        *({"role": "tool", "tool_call_id": str(i), "content": json.dumps(r)} for i, (_, r) in enumerate(calls)),
    ]


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Accendi Prusa Core One.", "it"),
        ("Accendi luci corridoio", "it"),
        ("Le luci dell'ufficio sono ora al cento per cento.", "it"),
        ("In camera ci sono 21 gradi.", "it"),
        ("La Living Room TV è accesa.", "it"),
        ("Prusa Core One", "it"),
        ("Turn on luci corridoio", "en"),
        ("The temperature in the bedroom is 21 degrees.", "en"),
        ("Turn off everything in the living room.", "en"),
        ("Canberra is the capital of Australia.", "en"),
        ("Done.", "en"),
        ("Fatto.", "it"),
    ],
)
def test_detect_language(text, language):
    assert gateway.detect_language(text) == language


def test_confirmation_follows_the_request_language():
    assert gateway.confirmation(turn("Accendi luci corridoio", ("intent__HassTurnOn", OK))) == "Fatto."
    assert gateway.confirmation(turn("Turn on the office lights", ("light__HassLightSet", OK))) == "Done."


FAILED = {"data": {"response_type": "action_done", "data": {"success": [], "failed": [{"name": "x"}]}}, "error": None}


@pytest.mark.parametrize(
    "messages",
    [
        turn("Accendi la luce", ("intent__HassTurnOn", FAILED)),
        turn("Accendi la luce", ("intent__HassTurnOn", {"data": None, "error": "MatchFailedError"})),
        turn("Accendi la luce", ("intent__HassTurnOn", OK), ("homeassistant__GetLiveContext", OK)),
        turn("Accendi la luce e quanti gradi ci sono?", ("intent__HassTurnOn", OK)),
        turn(" ".join(["parola"] * 13), ("intent__HassTurnOn", OK)),
        turn("Accendi la luce", ("intent__HassTurnOn", OK))[:2],
        [*turn("Accendi la luce", ("intent__HassTurnOn", OK)), {"role": "user", "content": "e la cucina"}],
    ],
)
def test_no_confirmation_when_the_model_must_answer(messages):
    assert gateway.confirmation(messages) is None


@pytest.fixture
async def client(monkeypatch):
    seen = {"chat": [], "speech": [], "stt": [], "down": set(), "delay": {}}

    async def upstream_chat(request):
        body = await request.json()
        seen["chat"].append(body)
        if body["model"] in seen["down"]:
            return web.Response(status=503, text="busy")
        await asyncio.sleep(seen["delay"].get(body["model"], 0))
        return web.json_response(gateway.completion(body["model"]))

    async def upstream_speech(request):
        seen["speech"].append(await request.json())
        return web.Response(body=b"pcm", content_type="audio/pcm")

    async def upstream_stt(request):
        form = await request.post()
        seen["stt"].append(form["model"])
        return web.json_response(seen[form["model"]])

    app = web.Application()
    app.add_routes([web.post("/audio/transcriptions", upstream_stt), web.post("/chat/completions", upstream_chat), web.post("/audio/speech", upstream_speech)])
    async with TestServer(app) as server:
        url = str(server.make_url("")).rstrip("/")
        for name, value in {
            "GATEWAY_API_KEY": "secret", "KOKORO_URL": url, "VOICE_IT": "im_nicola", "VOICE_EN": "am_michael",
            "STT_URL": url, "STT_MODEL": "parakeet", "STT_FALLBACK_URL": url, "STT_FALLBACK_MODEL": "whisper",
            "PRIMARY_URL": url, "PRIMARY_API_KEY": "a", "PRIMARY_MODEL": "fast", "HEDGE_MODEL": "hedge",
            "FALLBACK_URL": url, "FALLBACK_API_KEY": "b", "FALLBACK_MODEL": "slow",
        }.items():
            monkeypatch.setenv(name, value)
        async with TestClient(TestServer(gateway.create_app())) as test_client:
            test_client.seen = seen
            yield test_client


async def ask(client, messages):
    response = await client.post(
        "/v1/chat/completions", json={"model": "assist", "user": "id", "messages": messages}, headers=AUTH
    )
    return (await response.json())["choices"][0]["message"]["content"]


async def test_chat_turns_reasoning_off_and_falls_back(client):
    question = [{"role": "user", "content": "Che ore sono?"}]
    assert await ask(client, question) == "fast"
    assert client.seen["chat"][0]["reasoning_effort"] == "none"
    client.seen["down"] = {"fast"}
    assert await ask(client, question) == "hedge"
    client.seen["down"] = {"fast", "hedge"}
    assert await ask(client, question) == "slow"
    assert "reasoning_effort" not in client.seen["chat"][-1]


async def test_the_model_is_told_the_answer_language(client):
    for text in ("What's the weather like outside?", "Che tempo fa?"):
        await ask(client, [{"role": "system", "content": "s"}, {"role": "user", "content": text}])
    systems = [body["messages"][0]["content"] for body in client.seen["chat"]]
    assert [system.split()[-1] for system in systems] == ["English.", "Italian."]


async def test_a_slow_model_is_overtaken(client):
    client.seen["delay"] = {"fast": 5}
    start = time.monotonic()
    assert await ask(client, [{"role": "user", "content": "Che ore sono?"}]) == "hedge"
    assert 1.1 < time.monotonic() - start < 2


async def test_a_model_slower_than_the_hedge_delay_can_still_win(client):
    client.seen["delay"] = {"fast": 1.4, "hedge": 5}
    assert await ask(client, [{"role": "user", "content": "Che ore sono?"}]) == "fast"


async def test_all_models_down_gives_an_error(client):
    client.seen["down"] = {"fast", "hedge", "slow"}
    body = {"messages": [{"role": "user", "content": "Che ore sono?"}]}
    assert (await client.post("/v1/chat/completions", json=body, headers=AUTH)).status == 502


async def test_confirmation_does_not_call_the_model(client):
    assert await ask(client, turn("Accendi la luce", ("intent__HassTurnOn", OK))) == "Fatto."
    assert client.seen["chat"] == []


async def test_speech_picks_the_voice_from_the_text(client):
    for text in ("La luce è accesa.", "The light is on."):
        response = await client.post("/v1/audio/speech", json={"input": text, "voice": "x"}, headers=AUTH)
        assert await response.read() == b"pcm"
    assert [body["voice"] for body in client.seen["speech"]] == ["im_nicola", "am_michael"]


@pytest.mark.parametrize(
    ("parakeet", "whisper", "text", "models"),
    [
        ("Accendi la luce.", None, "Accendi la luce.", ["parakeet"]),
        ("Perché è così?", None, "Perché è così?", ["parakeet"]),
        ("", {"language": "it", "text": "Accendi la luce.", "segments": [{"avg_logprob": -0.1}]}, "Accendi la luce.", ["parakeet", "whisper"]),
        ("Το στ.", {"language": "en", "text": "Turn on", "segments": [{"avg_logprob": -0.1}]}, "Turn on", ["parakeet", "whisper"]),
        ("", {"language": "hu", "text": "Koszonom", "segments": [{"avg_logprob": -0.1}]}, "", ["parakeet", "whisper"]),
        ("", {"language": "en", "text": "you", "segments": [{"avg_logprob": -0.8}]}, "", ["parakeet", "whisper"]),
        ("", {"language": "it", "text": ""}, "", ["parakeet", "whisper"]),
    ],
)
async def test_transcription_falls_back_to_whisper(client, parakeet, whisper, text, models):
    client.seen.update(parakeet={"text": parakeet}, whisper=whisper)
    form = FormData({"model": "x", "language": "it"})
    form.add_field("file", b"RIFF", filename="a.wav")
    response = await client.post("/v1/audio/transcriptions", data=form, headers=AUTH)
    assert (await response.json())["text"] == text
    assert client.seen["stt"] == models


async def test_key_is_required(client):
    assert (await client.get("/v1/models")).status == 401
    assert (await client.get("/healthz")).status == 200
