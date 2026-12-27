import json
import re
import threading
import time
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from greek_pii_redactor.proxy import MAX_BODY_BYTES, create_app
from greek_pii_redactor.rules import Span

NAME = "Νίκος Παπαδόπουλος"
AFM = "123456783"
EMAIL = "nikos@example.gr"
MESSAGE = f"Ο {NAME}, ΑΦΜ {AFM}, email {EMAIL}."
USER_HI = [{"role": "user", "content": "hi"}]


def find_name(text: str) -> list[Span]:
    return [Span(m.start(), m.end(), "PERSON") for m in re.finditer(NAME, text)]


def fake_upstream(status: int = 200) -> tuple[FastAPI, list[dict]]:
    """An upstream that records what it receives and answers with the last message it got."""
    app = FastAPI()
    received: list[dict] = []

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        body = await request.json()
        received.append({"authorization": request.headers.get("authorization"), "body": body})
        if status != 200:
            return JSONResponse({"error": {"message": "upstream failed"}}, status_code=status)
        reply = f"Noted: {body['messages'][-1]['content']}"
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": reply}}]})

    return app, received


@contextmanager
def proxy_to(transport: httpx.AsyncBaseTransport) -> Iterator[TestClient]:
    # The with block runs the app's lifespan, which opens the client for the upstream.
    with TestClient(create_app("http://upstream/v1", find_name, transport)) as client:
        yield client


def reply_with(content: bytes) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(200, content=content))


def test_upstream_sees_placeholders_and_client_gets_the_originals() -> None:
    upstream, received = fake_upstream()
    request = {"model": "m", "temperature": 0.2, "messages": [{"role": "user", "content": MESSAGE}]}
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        response = proxy.post("/v1/chat/completions", json=request)
    assert response.status_code == 200
    sent = received[0]["body"]
    for original in (NAME, AFM, EMAIL):
        assert original not in str(sent)
    assert sent["messages"][0]["content"] == "Ο [PERSON_1], ΑΦΜ [AFM_1], email [EMAIL_1]."
    assert (sent["model"], sent["temperature"]) == ("m", 0.2)
    assert response.json()["choices"][0]["message"]["content"] == f"Noted: {MESSAGE}"


@pytest.mark.parametrize("stop, sent_stop", [(NAME, "[PERSON_1]"), ([NAME], ["[PERSON_1]"])])
def test_stop_is_redacted_and_stream_false_and_null_are_forwarded(
    stop: str | list[str], sent_stop: str | list[str]
) -> None:
    upstream, received = fake_upstream()
    request = {"messages": USER_HI, "stop": stop, "stream": False, "temperature": None}
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        response = proxy.post("/v1/chat/completions", json=request)
    assert response.status_code == 200
    sent = received[0]["body"]
    assert (sent["stop"], sent["stream"], sent["temperature"]) == (sent_stop, False, None)


def test_messages_of_one_request_share_placeholders() -> None:
    upstream, received = fake_upstream()
    messages = [
        {"role": "user", "content": f"Mail {EMAIL}"},
        {"role": "assistant", "content": [{"type": "text", "text": "Mail maria@example.gr"}]},
        {"role": "user", "content": f"Again {EMAIL}"},
    ]
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        proxy.post("/v1/chat/completions", json={"messages": messages})
    sent = received[0]["body"]["messages"]
    assert sent[0]["content"] == "Mail [EMAIL_1]"
    assert sent[1]["content"] == [{"type": "text", "text": "Mail [EMAIL_2]"}]
    assert sent[2]["content"] == "Again [EMAIL_1]"


def test_redacts_names_and_ids_split_across_text_parts() -> None:
    upstream, received = fake_upstream()
    parts = [
        {"type": "text", "text": "Ο Νίκος "},
        {"type": "text", "text": "Παπαδόπουλος, email nikos@"},
        {"type": "text", "text": "example.gr."},
    ]
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        response = proxy.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": parts}]}
        )
    assert response.status_code == 200
    assert received[0]["body"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Ο [PERSON_1], email [EMAIL_1]."}]}
    ]
    reply = response.json()["choices"][0]["message"]["content"]
    assert f"Ο {NAME}, email {EMAIL}." in reply


def test_text_parts_of_a_reply_are_restored() -> None:
    # Mistral's reasoning models answer with a list of parts, mixing "thinking" and "text".
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "[PERSON_1]"}]},
        {"type": "text", "text": "Noted: [PERSON_1]."},
    ]
    reply = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]})
    request = {"messages": [{"role": "user", "content": MESSAGE}]}
    with proxy_to(reply_with(reply.encode())) as proxy:
        response = proxy.post("/v1/chat/completions", json=request)
    parts = response.json()["choices"][0]["message"]["content"]
    assert parts[1] == {"type": "text", "text": f"Noted: {NAME}."}


def stream_of(
    pieces: list[bytes], error: httpx.HTTPError | None = None
) -> tuple[httpx.MockTransport, list[dict]]:
    """An upstream that streams the pieces, one network read each, then breaks if given an error."""
    received: list[dict] = []

    async def body() -> AsyncIterator[bytes]:
        for piece in pieces:
            yield piece
        if error:
            raise error

    def answer(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body())

    return httpx.MockTransport(answer), received


def event(index: int, content: str, finish_reason: str | None = None) -> bytes:
    choice = {"index": index, "delta": {"content": content}, "finish_reason": finish_reason}
    return f"data: {json.dumps({'choices': [choice]})}\n\n".encode()


def test_streamed_reply_is_restored() -> None:
    usage = b'data: {"choices": [], "usage": {"total_tokens": 9}}'
    stream = b"".join(
        [
            event(0, "Ο [PER"),
            event(1, "ΑΦΜ AF"),
            event(0, "SON_1] ήρθε, ο PERSON"),
            event(1, "M_1", "stop"),
            event(0, "_1", "stop"),
            usage + b"\n\n",
            b"data: [DONE]\n\n",
        ]
    )
    # Cut inside an event, so a read holds one event and part of the next.
    transport, received = stream_of([stream[:90], stream[90:]])
    request = {
        "stream": True,
        "stream_options": {"include_usage": True, "include_obfuscation": False},
        "n": 2,
        "messages": [{"role": "user", "content": MESSAGE}],
    }
    with proxy_to(transport) as proxy:
        response = proxy.post("/v1/chat/completions", json=request)
    assert response.headers["content-type"].startswith("text/event-stream")
    *events, last_chunk, done, end = response.text.split("\n\n")
    texts = ["", ""]
    for line in events:
        choice = json.loads(line.removeprefix("data: "))["choices"][0]
        texts[choice["index"]] += choice["delta"]["content"]
    assert texts == [f"Ο {NAME} ήρθε, ο {NAME}", f"ΑΦΜ {AFM}"]
    assert (last_chunk, done, end) == (usage.decode(), "data: [DONE]", "")
    assert received[0]["stream"] is True
    assert received[0]["stream_options"] == request["stream_options"]
    assert received[0]["messages"][0]["content"] == "Ο [PERSON_1], ΑΦΜ [AFM_1], email [EMAIL_1]."


def test_upstream_breaking_mid_stream_gives_an_error_event() -> None:
    transport, _ = stream_of([event(0, "Γεια")], httpx.ReadError("secret detail"))
    with proxy_to(transport) as proxy:
        response = proxy.post("/v1/chat/completions", json={"stream": True, "messages": USER_HI})
    chunk, error = [json.loads(line[6:]) for line in response.text.splitlines() if line]
    assert chunk["choices"][0]["delta"]["content"] == "Γεια"
    assert error["error"]["message"] == "could not get a reply from the upstream (ReadError)"


def test_other_requests_are_answered_while_one_is_redacted() -> None:
    redacting, answered = threading.Event(), threading.Event()
    answered_in_time = []

    def slow_find_name(text: str) -> list[Span]:
        redacting.set()
        answered_in_time.append(answered.wait(timeout=5))
        return []

    upstream, _ = fake_upstream()
    app = create_app("http://upstream/v1", slow_find_name, httpx.ASGITransport(app=upstream))
    with TestClient(app) as proxy, ThreadPoolExecutor() as clients:
        slow = clients.submit(proxy.post, "/v1/chat/completions", json={"messages": USER_HI})
        assert redacting.wait(timeout=5)
        assert proxy.post("/v1/chat/completions", content=b"{").status_code == 400
        answered.set()
        assert slow.result().status_code == 200
    assert answered_in_time == [True]


def test_requests_are_redacted_one_at_a_time() -> None:
    running = threading.Lock()
    overlaps = []

    def find_name_alone(text: str) -> list[Span]:
        overlaps.append(not running.acquire(blocking=False))
        time.sleep(0.05)
        if not overlaps[-1]:
            running.release()
        return []

    upstream, _ = fake_upstream()
    app = create_app("http://upstream/v1", find_name_alone, httpx.ASGITransport(app=upstream))
    with TestClient(app) as proxy, ThreadPoolExecutor() as clients:
        requests = [
            clients.submit(proxy.post, "/v1/chat/completions", json={"messages": USER_HI})
            for _ in range(3)
        ]
        assert [request.result().status_code for request in requests] == [200] * 3
    assert overlaps == [False] * 3


def test_unreachable_upstream_gives_502_without_the_request_text() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with proxy_to(httpx.MockTransport(refuse)) as proxy:
        response = proxy.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": MESSAGE}]}
        )
    assert response.status_code == 502
    assert "message" in response.json()["error"]
    for original in (NAME, AFM, EMAIL):
        assert original not in response.text


@pytest.mark.parametrize(
    "extra, messages",
    [
        ({"stream": "true"}, USER_HI),
        ({"stream_options": {"include_usage": NAME}}, USER_HI),
        ({"stream_options": {"note": True}}, USER_HI),
        ({"stream_options": [NAME]}, USER_HI),
        ({"temperature": {"x": NAME}}, USER_HI),
        ({"n": True}, USER_HI),
        ({"stop": [NAME, 5]}, USER_HI),
        ({"model": 5}, USER_HI),
        ({}, [{"role": "user", "content": [{"type": "text", "text": "hi", "note": NAME}]}]),
        ({"tools": [{"type": "function"}]}, USER_HI),
        ({"prediction": {"type": "content", "content": NAME}}, USER_HI),
        ({"user": NAME}, USER_HI),
        ({}, [{"role": "user", "name": NAME, "content": "hi"}]),
        ({}, [{"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}]),
        ({}, [{"role": "tool", "content": "result"}]),
        ({}, [{"content": "no role"}]),
        ({}, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]),
        ({}, [{"role": "user", "content": "Send it to [PERSON_1]."}]),
    ],
)
def test_unsupported_requests_are_refused_and_not_forwarded(
    extra: dict, messages: list[dict]
) -> None:
    upstream, received = fake_upstream()
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        response = proxy.post("/v1/chat/completions", json={"messages": messages, **extra})
    assert response.status_code == 400
    assert "message" in response.json()["error"]
    assert received == []


@pytest.mark.parametrize(
    "raw_body",
    [
        b'{"messages": [{"role": "user", "content": [{"type": "text"}]}]}',
        rb'{"messages": [{"role": "user", "content": "x \ud800"}]}',
        b'{"messages": [{"role": "user", "content": "hi"}], "temperature": NaN}',
        rb'{"\ud800": 1, "messages": []}',
        rb'{"messages": [{"\ud800": 1, "role": "user", "content": "hi"}]}',
        rb'{"messages": [{"role": "user", "content": "hi"}], "model": "\ud800"}',
        b"[]",
        b"not json",
    ],
)
def test_malformed_requests_give_400_and_are_not_forwarded(raw_body: bytes) -> None:
    upstream, received = fake_upstream()
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        response = proxy.post(
            "/v1/chat/completions", content=raw_body, headers={"Content-Type": "application/json"}
        )
    assert response.status_code == 400
    assert received == []


@pytest.mark.parametrize(
    "size, status, forwarded", [(MAX_BODY_BYTES, 200, 1), (MAX_BODY_BYTES + 1, 413, 0)]
)
def test_body_up_to_the_size_limit_is_forwarded_and_over_it_gives_413(
    size: int, status: int, forwarded: int
) -> None:
    upstream, received = fake_upstream()
    empty = b'{"messages": [{"role": "user", "content": ""}]}'
    body = empty.replace(b'""', b'"' + b"a" * (size - len(empty)) + b'"')
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        response = proxy.post("/v1/chat/completions", content=body)
    assert response.status_code == status
    assert len(received) == forwarded


@pytest.mark.parametrize(
    "reply",
    [
        b"not json",
        b"[]",
        b'{"choices": null}',
        b'{"choices": [{"message": null}]}',
        b'{"choices": [{"message": {"content": NaN}}]}',
    ],
)
def test_malformed_upstream_reply_gives_502(reply: bytes) -> None:
    with proxy_to(reply_with(reply)) as proxy:
        response = proxy.post("/v1/chat/completions", json={"messages": USER_HI})
    assert response.status_code == 502


def test_upstream_reply_with_a_lone_surrogate_still_gives_200() -> None:
    with proxy_to(reply_with(rb'{"choices": [{"message": {"content": "x \ud800"}}]}')) as proxy:
        response = proxy.post("/v1/chat/completions", json={"messages": USER_HI})
    assert response.status_code == 200


def test_authorization_header_reaches_the_upstream() -> None:
    upstream, received = fake_upstream()
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        proxy.post(
            "/v1/chat/completions",
            json={"messages": USER_HI},
            headers={"Authorization": "Bearer sk-test"},
        )
    assert received[0]["authorization"] == "Bearer sk-test"


def test_provider_cookies_are_not_shared_between_requests() -> None:
    received = []

    def reply(request: httpx.Request) -> httpx.Response:
        received.append((request.headers.get("authorization"), request.headers.get("cookie")))
        return httpx.Response(
            200,
            headers={"Set-Cookie": "session=provider-session; Path=/"},
            json={"choices": [{"message": {"content": "hi"}}]},
        )

    with proxy_to(httpx.MockTransport(reply)) as proxy:
        for key in ("first", "second"):
            response = proxy.post(
                "/v1/chat/completions",
                json={"messages": USER_HI},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert response.status_code == 200

    assert received == [("Bearer first", None), ("Bearer second", None)]


@pytest.mark.parametrize("status", [429, 500])
def test_upstream_errors_keep_their_status(status: int) -> None:
    upstream, _ = fake_upstream(status)
    with proxy_to(httpx.ASGITransport(app=upstream)) as proxy:
        response = proxy.post(
            "/v1/chat/completions", json={"messages": [{"role": "user", "content": MESSAGE}]}
        )
    assert response.status_code == status
    assert response.json() == {"error": {"message": "upstream failed"}}


@pytest.mark.parametrize("address", ["localhost:11434/v1", "http://localhost:abc/v1", "http://"])
def test_an_address_no_request_can_go_to_is_refused_at_the_start(address: str) -> None:
    with pytest.raises(ValueError, match=re.escape(address)):
        create_app(address)
