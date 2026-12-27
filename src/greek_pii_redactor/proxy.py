"""Local OpenAI-compatible proxy: redacts the request, forwards it, restores the reply.

Only chat completions with text messages are supported. A request is forwarded only if it passes
an allowlist, otherwise it gets a 400 and is never forwarded:
- top-level fields: ALLOWED_FIELDS, with the types the OpenAI API documents (numbers, integers,
  a string `model`, a string or list of strings `stop`, a boolean `stream`, `stream_options` with
  only the booleans in STREAM_OPTIONS). null is accepted for any optional field and forwarded.
- every message has just a role and a content; a content is a string or a list of parts that have
  just a type "text" and a text.
Fields such as `user`, `metadata`, `prediction` or a message's `name` and `tool_calls` can carry
personal data that this module does not look at.

The message texts and the `stop` strings are redacted with one set of placeholders. A stop string
with the same full name as a message gets the same placeholder, so it still stops the model; a
part of a name (only the first name) gets a placeholder of its own and never matches. A stop
string that is only a name has no article, so when the messages use one surname for a man and a
woman (Παπαδόπουλος, Παπαδοπούλου), either form gets the placeholder of the one named first.

With `"stream": true` the text deltas are restored as they arrive. The end of a choice's text that
may still become a placeholder is held back until more text settles it, or sent with the choice's
finish_reason.

Limits: `model` is forwarded as sent, a model name is not redacted. An error body from the
upstream is returned as it is, not restored; it can only contain what the upstream received, so it
has placeholders, not personal data. The same goes for a line of a stream that is not a chat chunk.

The proxy never logs a request or a reply. Run uvicorn with the access log off (the `serve`
command does): it would print the request path and query string, which can hold personal data.
"""

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from greek_pii_redactor.names import Names
from greek_pii_redactor.redact import Placeholders, Redactor, Restorer, restore
from greek_pii_redactor.rules import Span

# Local models can take a while to answer; this only stops a hung upstream from holding a request.
UPSTREAM_TIMEOUT_SECONDS = 120
# Requests are redacted one at a time, so one huge body would hold up every request after it.
MAX_BODY_BYTES = 2_000_000
ALLOWED_FIELDS = (
    "model",
    "messages",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "seed",
    "stop",
    "n",
    "presence_penalty",
    "frequency_penalty",
    "stream",
    "stream_options",
)
NUMBER_FIELDS = ("temperature", "top_p", "presence_penalty", "frequency_penalty")
INTEGER_FIELDS = ("max_tokens", "max_completion_tokens", "seed", "n")
STREAM_OPTIONS = ("include_usage", "include_obfuscation")
ALLOWED_ROLES = ("system", "developer", "user", "assistant")
ALLOWED_MESSAGE_KEYS = ("role", "content")
ALLOWED_PART_KEYS = ("type", "text")


def error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message}}, status_code=status_code)


def reject_constant(name: str) -> None:
    # json.loads accepts NaN and Infinity by default; they are not JSON and the upstream may choke.
    raise ValueError(f"{name} is not valid JSON")


def check_fields(body: dict) -> None:
    """Raises ValueError for a top-level field that is not in the allowlist or has the wrong
    type. The messages list is checked by the caller."""
    for field, value in body.items():
        if field not in ALLOWED_FIELDS:
            raise ValueError(f"field '{field}' is not supported: it is not redacted")
        if value is None:
            continue
        if field == "stream":
            if not isinstance(value, bool):
                raise ValueError("field 'stream' must be true or false")
        elif field == "stream_options":
            if not isinstance(value, dict) or not all(
                option in STREAM_OPTIONS and isinstance(setting, bool)
                for option, setting in value.items()
            ):
                raise ValueError(
                    f"field 'stream_options' can only have {' and '.join(STREAM_OPTIONS)}, "
                    "each true or false"
                )
        elif field in NUMBER_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"field '{field}' must be a number")
        elif field in INTEGER_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"field '{field}' must be an integer")
        elif field == "model":
            if not isinstance(value, str):
                raise ValueError("field 'model' must be a string")
        elif field == "stop":
            if not isinstance(value, str) and not (
                isinstance(value, list) and all(isinstance(item, str) for item in value)
            ):
                raise ValueError("field 'stop' must be a string or a list of strings")


def redact_message(message: dict, redact_text: Callable[[object], str]) -> dict:
    """The message with its texts redacted. Raises ValueError for a key, role or content part
    that is not allowed."""
    if unsupported := [key for key in message if key not in ALLOWED_MESSAGE_KEYS]:
        raise ValueError(f"message key '{unsupported[0]}' is not supported: it is not redacted")
    if message.get("role") not in ALLOWED_ROLES:
        raise ValueError(f"message role must be one of {', '.join(ALLOWED_ROLES)}")
    content = message.get("content")
    if not isinstance(content, list):
        return {**message, "content": redact_text(content)}
    texts = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            raise ValueError("only text content parts are supported")
        if unsupported := [key for key in part if key not in ALLOWED_PART_KEYS]:
            raise ValueError(
                f"content part key '{unsupported[0]}' is not supported: it is not redacted"
            )
        text = part.get("text")
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        texts.append(text)
    # A name or email can span adjacent parts of the same message.
    parts = [{"type": "text", "text": redact_text("".join(texts))}] if texts else []
    return {**message, "content": parts}


def redact_request(
    body: dict, detect_names: Callable[[str], list[Span]] | None
) -> Placeholders:
    """Checks the request against the allowlist and redacts it in place. Raises ValueError for
    anything not allowed.

    The texts of one request share one set of placeholders, so a person named in the first
    message and the third is one placeholder.
    """
    redactor = Redactor(detect_names)

    def redact_text(text: object) -> str:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        return redactor.redact(text)

    check_fields(body)
    stop = body.get("stop")
    if isinstance(stop, str):
        body["stop"] = redact_text(stop)
    elif isinstance(stop, list):
        body["stop"] = [redact_text(item) for item in stop]

    messages = body.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("messages must be a list of objects")
    body["messages"] = [redact_message(message, redact_text) for message in messages]
    return redactor.placeholders


def restore_content(message: dict, restore_text: Callable[[str], str]) -> None:
    """Restores the text of a reply's message, or of a delta of a stream, in place."""
    content = message.get("content")
    if isinstance(content, str):
        message["content"] = restore_text(content)
    elif isinstance(content, list):
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                part["text"] = restore_text(part["text"])


def upstream_failure(error: httpx.HTTPError) -> str:
    # The exception message is not shown to the client, only its class.
    return f"could not get a reply from the upstream ({type(error).__name__})"


def restore_line(line: bytes, restorers: dict[int, Restorer]) -> bytes:
    """A line of an event stream, restored if it is a chat chunk. Any other line is returned as it
    is: it can only have placeholders."""
    if not line.startswith(b"data:"):
        return line
    try:
        chunk = json.loads(line.removeprefix(b"data:"), parse_constant=reject_constant)
    except ValueError:
        return line
    choices = chunk.get("choices") if isinstance(chunk, dict) else None
    if not isinstance(choices, list) or not all(
        isinstance(choice, dict)
        and isinstance(choice.get("index"), int)
        and isinstance(choice.get("delta"), dict)
        for choice in choices
    ):
        return line
    for choice in choices:
        restorer = restorers[choice["index"]]
        delta = choice["delta"]
        restore_content(delta, restorer.feed)
        if choice.get("finish_reason") is not None and (held := restorer.finish()):
            content = delta.get("content")
            if isinstance(content, list):
                content.append({"type": "text", "text": held})
            else:
                delta["content"] = content + held if isinstance(content, str) else held
    return b"data: " + json.dumps(chunk).encode()


async def restore_stream(
    upstream: httpx.Response, placeholders: Placeholders, names: Names | None
) -> AsyncIterator[bytes]:
    restorers: dict[int, Restorer] = defaultdict(lambda: Restorer(placeholders, names))
    unfinished_line = b""
    try:
        # Not aiter_lines: it also splits on U+2028 and U+0085, which JSON strings may contain.
        async for received in upstream.aiter_bytes():
            *lines, unfinished_line = (unfinished_line + received).split(b"\n")
            for line in lines:
                # All lines go out with \n. A rewritten line and then a blank \r\n one would mix the
                # two, and openai 2.0 doesn't take \n\r\n as the end of an event.
                yield restore_line(line.removesuffix(b"\r"), restorers) + b"\n"
    except httpx.HTTPError as error:
        # The status is already sent. The first \n ends an event the upstream may have left open.
        event = json.dumps({"error": {"message": upstream_failure(error)}})
        yield f"\ndata: {event}\n\n".encode()
        return
    yield restore_line(unfinished_line, restorers)


def create_app(
    upstream_url: str,
    detect_names: Callable[[str], list[Span]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    names: Names | None = None,
) -> FastAPI:
    """`transport` is for tests and measurements: it lets the upstream be an ASGI app in process.
    Raises ValueError if upstream_url isn't an http or https address."""
    try:
        upstream_endpoint = httpx.URL(f"{upstream_url.rstrip('/')}/chat/completions")
    except httpx.InvalidURL as error:
        raise ValueError(f"upstream {upstream_url}: {error}") from error
    if upstream_endpoint.scheme not in ("http", "https") or not upstream_endpoint.host:
        raise ValueError(f"upstream {upstream_url}: not an http:// or https:// address")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Made here, not at build time, so it belongs to the event loop the server runs on.
        # Reuse provider connections without carrying a provider session between callers.
        cookies = CookieJar(policy=DefaultCookiePolicy(allowed_domains=()))
        client = httpx.AsyncClient(
            transport=transport, timeout=UPSTREAM_TIMEOUT_SECONDS, cookies=cookies
        )
        async with client:
            app.state.client = client
            # Off the event loop, so a long text doesn't stop the other replies. One thread, because
            # the tagger is not known to be safe to call from several.
            with ThreadPoolExecutor(max_workers=1) as app.state.redact_thread:
                yield

    app = FastAPI(lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        # Counted while reading: a chunked request has no Content-Length.
        raw_body = bytearray()
        async for chunk in request.stream():
            raw_body += chunk
            if len(raw_body) > MAX_BODY_BYTES:
                return error_response(413, f"request body is over {MAX_BODY_BYTES} bytes")
        try:
            body = json.loads(raw_body, parse_constant=reject_constant)
        except ValueError:
            return error_response(400, "request body is not valid JSON")
        if not isinstance(body, dict):
            return error_response(400, "request body must be a JSON object")
        # A lone surrogate in any key or value would fail later when the request is encoded.
        try:
            json.dumps(body, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            return error_response(400, "request body is not valid UTF-8 (lone surrogate)")

        try:
            placeholders = await asyncio.get_running_loop().run_in_executor(
                app.state.redact_thread, redact_request, body, detect_names
            )
        except ValueError as error:
            return error_response(400, str(error))

        headers = {}
        if "authorization" in request.headers:
            headers["Authorization"] = request.headers["authorization"]
        client = app.state.client
        upstream_request = client.build_request(
            "POST", upstream_endpoint, json=body, headers=headers
        )
        try:
            upstream = await client.send(upstream_request, stream=True)
            content_type = upstream.headers.get("content-type", "")
            if (
                body.get("stream")
                and upstream.status_code < 400
                and content_type.startswith("text/event-stream")
            ):
                # The background task runs after the last event, or when the client goes away.
                return StreamingResponse(
                    restore_stream(upstream, placeholders, names),
                    status_code=upstream.status_code,
                    media_type="text/event-stream",
                    background=BackgroundTask(upstream.aclose),
                )
            try:
                await upstream.aread()
            finally:
                await upstream.aclose()
        except httpx.HTTPError as error:
            return error_response(502, upstream_failure(error))

        if upstream.status_code >= 400:
            return Response(
                upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type"),
            )
        try:
            reply = json.loads(upstream.content, parse_constant=reject_constant)
        except ValueError:
            return error_response(502, "the upstream reply is not valid JSON")
        choices = reply.get("choices") if isinstance(reply, dict) else None
        if not isinstance(choices, list) or not all(
            isinstance(choice, dict) and isinstance(choice.get("message"), dict)
            for choice in choices
        ):
            return error_response(502, "the upstream reply is not a chat completion")
        for choice in choices:
            restore_content(choice["message"], lambda text: restore(text, placeholders, names))
        # Not JSONResponse: it writes UTF-8, which fails on a lone surrogate the upstream may send.
        return Response(
            json.dumps(reply), status_code=upstream.status_code, media_type="application/json"
        )

    return app
