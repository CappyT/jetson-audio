"""Voice commands for Gearslip in the car: Italian speech in, Gearslip's English commands out."""

import logging
import os
import time

from aiohttp import ClientError, web

import gateway
from gateway import LOG, SESSION, UPSTREAMS, UpstreamError

# tinyasr leans towards the rare words of this text: the names of the apps and places.
HINT = "Comandi in auto: portami a casa, naviga verso Brescia, metti i Pink Floyd, chiama Marco, apri Vela, apri Symfonium, che tempo fa."

RULES = """The driver speaks Italian. The text comes from speech recognition: fix a misheard artist, song or
app name when the intended one is clear. Keep place and contact names in Italian, as heard.
These command forms replace the ones above when they apply:
navigate to home (the driver wants to drive home)
navigate to work (the driver wants to drive to work)
home screen (the driver wants the main screen; never use "go home")
what time is it (always for the time or the date: you don't know them, never guess)
call <contact name> (without the article: "chiama la mamma" is "call mamma")
Never send a command with its name or place missing: ask for it in Italian instead.
Answer questions in Italian."""


async def transcribe(request: web.Request) -> web.Response:
    """Gearslip always asks for English: the router ignores the language and detects it."""
    audio = (await request.post())["file"].file.read()
    session, start = request.app[SESSION], time.monotonic()
    try:
        result = await gateway.recognize(session, "STT", audio, 10, prompt=HINT)
    except (UpstreamError, ClientError, TimeoutError, ValueError) as err:
        return web.json_response({"error": {"message": str(err) or type(err).__name__}}, status=502)
    LOG.info("car stt %s %.2fs", result.get("language"), time.monotonic() - start)
    return web.json_response({"text": result["text"].strip()})


async def chat(request: web.Request) -> web.Response:
    messages = (await request.json())["messages"]
    if messages[0].get("role") == "system":
        messages[0]["content"] += f"\n\n{RULES}"
    start = time.monotonic()
    try:
        upstream, result = await gateway.first_answer(
            request.app[UPSTREAMS], request.app[SESSION], {"messages": messages}
        )
    except UpstreamError as err:
        return web.json_response({"error": {"message": str(err)}}, status=502)
    LOG.info("car chat %s %.2fs", upstream.model, time.monotonic() - start)
    return web.json_response(result)


def create_app() -> web.Application:
    app = web.Application(middlewares=[gateway.authenticate], client_max_size=16 * 1024**2)
    app[UPSTREAMS] = [
        gateway.Upstream("PRIMARY", {"reasoning_effort": "none", "max_tokens": 120, "temperature": 0}, 0),
        gateway.Upstream("FALLBACK", {"max_tokens": 120}, 1.2),
    ]
    app.cleanup_ctx.append(gateway.resources)
    app.add_routes(
        [
            web.get("/healthz", gateway.healthz),
            web.post("/v1/chat/completions", chat),
            web.post("/v1/audio/transcriptions", transcribe),
        ]
    )
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(create_app(), port=int(os.environ.get("PORT", "8021")), access_log=None)
