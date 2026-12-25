"""The gateway served by uvicorn, end to end, with a provider on localhost that records its input.

The other gateway tests call the application directly; this one goes through a real server and
real sockets, the way a tool on the operator's machine does, with the calls masked in the
gateway's own process and in processes of their own, as ``--workers`` has them. It needs the
gateway extra.
"""

import functools
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest

httpx = pytest.importorskip("httpx")
uvicorn = pytest.importorskip("uvicorn")

from polanon import Anonymizer, default_guards  # noqa: E402
from polanon.gateway.app import Gateway, GatewayConfig  # noqa: E402

PESEL = "50810112354"
#: How each masking process builds its anonymizer: pickled, so a partial, never a lambda.
BUILD = functools.partial(Anonymizer, default_guards(with_ner=False))


class _Provider(BaseHTTPRequestHandler):
    """Echoes the last message back, streamed in three-character chunks when asked."""

    received: ClassVar[list[bytes]] = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["content-length"]))
        _Provider.received.append(raw)
        body = json.loads(raw)
        answer = f"Echo: {body['messages'][-1]['content']}"
        if not body.get("stream"):
            data = json.dumps({"choices": [{"index": 0, "message": {"content": answer}}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for start in range(0, len(answer), 3):
            chunk = {"choices": [{"index": 0, "delta": {"content": answer[start : start + 3]}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def upstream():
    provider = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
    threading.Thread(target=provider.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{provider.server_address[1]}/v1"
    provider.shutdown()


@contextmanager
def _served(app):
    """The application served by uvicorn on a free port, once its startup is complete."""
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 60
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


@pytest.fixture(params=[1, 2], ids=["in its own process", "in two workers"])
def gateway_url(request, upstream):
    config = GatewayConfig(upstream=upstream, workers=request.param)
    with _served(Gateway(BUILD(), config, build=BUILD)) as url:
        _Provider.received = []
        yield url


def test_a_real_server_masks_on_the_way_out_and_restores_on_the_way_back(gateway_url):
    question = {
        "model": "echo",
        "messages": [{"role": "user", "content": f"Jan Kowalski, PESEL {PESEL}."}],
    }
    plain = httpx.post(f"{gateway_url}/chat/completions", json=question, timeout=10)
    streamed = ""
    with httpx.stream(
        "POST", f"{gateway_url}/chat/completions", json={**question, "stream": True}, timeout=10
    ) as response:
        for line in response.iter_lines():
            if line.startswith("data: {"):
                streamed += json.loads(line[6:])["choices"][0]["delta"].get("content", "")
    expected = f"Echo: Jan Kowalski, PESEL {PESEL}."
    assert plain.json()["choices"][0]["message"]["content"] == expected
    assert streamed == expected
    sent = b" ".join(_Provider.received).decode()
    assert "Kowalski" not in sent
    assert PESEL not in sent
    assert "<OSOBA_1>" in sent
    assert httpx.get(gateway_url.removesuffix("/v1") + "/health").json() == {"status": "ok"}


def test_a_browser_calls_a_real_server_from_a_named_origin_and_reads_the_stream(upstream):
    """What Obsidian does: a preflight without the key, then the call with it, streamed."""
    origin = "app://obsidian.md"
    config = GatewayConfig(upstream=upstream, gateway_key="local-secret", cors_origins=(origin,))
    asked = "authorization,content-type,x-stainless-arch,x-stainless-os,x-stainless-retry-count"
    with _served(Gateway(BUILD(), config)) as url:
        _Provider.received = []
        preflight = httpx.options(
            f"{url}/chat/completions",
            headers={
                "origin": origin,
                "access-control-request-method": "POST",
                "access-control-request-headers": asked,
            },
            timeout=10,
        )
        question = {
            "model": "echo",
            "stream": True,
            "messages": [{"role": "user", "content": f"Jan Kowalski, PESEL {PESEL}."}],
        }
        headers = {"origin": origin, "authorization": "Bearer local-secret"}
        streamed = ""
        with httpx.stream(
            "POST", f"{url}/chat/completions", json=question, headers=headers, timeout=10
        ) as response:
            allowed = response.headers.get("access-control-allow-origin")
            for line in response.iter_lines():
                if line.startswith("data: {"):
                    streamed += json.loads(line[6:])["choices"][0]["delta"].get("content", "")
        other = httpx.options(
            f"{url}/chat/completions",
            headers={"origin": "https://example.com", "access-control-request-method": "POST"},
            timeout=10,
        )
    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == origin
    assert preflight.headers["access-control-allow-headers"] == asked
    assert allowed == origin
    assert streamed == f"Echo: Jan Kowalski, PESEL {PESEL}."
    assert other.status_code == 403
    sent = b" ".join(_Provider.received).decode()
    assert "Kowalski" not in sent
    assert PESEL not in sent


def test_an_extension_masks_and_restores_through_a_real_server_without_an_upstream():
    """What a browser extension does: a preflight from its origin, the user's message masked with
    its token, the chat's answer restored with the thread's mapping it keeps. The server has no
    provider, so nothing it gets can be sent anywhere."""
    origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    token = "t0ken-for-the-tests_only"
    config = GatewayConfig(cors_origins=(origin,), extension_token=token)
    headers = {"origin": origin, "authorization": f"Bearer {token}"}
    with _served(Gateway(BUILD(), config)) as url:
        root = url.removesuffix("/v1")
        preflight = httpx.options(
            f"{root}/polanon/mask",
            headers={
                "origin": origin,
                "access-control-request-method": "POST",
                "access-control-request-headers": "authorization,content-type",
            },
            timeout=10,
        )
        masked = httpx.post(
            f"{root}/polanon/mask",
            json={"text": f"Jan Kowalski, PESEL {PESEL}."},
            headers=headers,
            timeout=10,
        )
        shown = httpx.post(
            f"{root}/polanon/restore",
            json={"text": "Dzień dobry <OSOBA_1:wołacz>.", "mapping": masked.json()["mapping"]},
            headers=headers,
            timeout=10,
        )
        refused = httpx.post(
            f"{root}/polanon/restore",
            json={"text": "<OSOBA_1>", "mapping": masked.json()["mapping"]},
            timeout=10,
        )
        provider = httpx.post(f"{url}/chat/completions", json={"messages": []}, timeout=10)
    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == origin
    assert masked.headers["access-control-allow-origin"] == origin
    assert masked.json()["text"] == "<OSOBA_1>, PESEL <PESEL_1>."
    assert shown.json() == {"text": "Dzień dobry Janie Kowalski."}
    assert refused.status_code == 401
    assert (provider.status_code, provider.json()["error"]["code"]) == (404, "no_upstream")


_PEOPLE = ("Jan Kowalski", "Anna Nowak", "Piotr Wiśniewski", "Ewa Zielińska")
_PLACES = ("Gdańska", "Krakowa", "Poznania", "Lublina")


def _letter(n, size=20_000):
    """An invented letter of about `size` characters, a different one for every `n`."""
    lines = []
    for line in range(size // 100):
        lines.append(
            f"Pismo nr {n}/{line}: {_PEOPLE[line % 4]} z {_PLACES[line % 4]} prosi o kontakt "
            f"pod numerem 600 100 {line % 1000:03d} w sprawie umowy. "
        )
    return "".join(lines)


def _ask(url, n):
    letter = _letter(n)
    question = {"model": "echo", "messages": [{"role": "user", "content": letter}]}
    answer = httpx.post(f"{url}/chat/completions", json=question, timeout=120)
    assert answer.json()["choices"][0]["message"]["content"] == f"Echo: {letter}"


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="masking side by side needs two cores")
def test_calls_at_once_are_masked_side_by_side_in_the_workers(upstream):
    """With one worker the gateway masks one call at a time, and four calls at once took as long
    as four in a row. Two workers mask two at a time, so four at once must take clearly less:
    about half as long. A limit in seconds would fail on a slower machine, or under
    `pytest --cov`, which runs both alike, so the two are compared, each the faster of two runs."""
    calls = 4

    def fastest(run):
        times = []
        for _ in range(2):
            began = time.perf_counter()
            run()
            times.append(time.perf_counter() - began)
        return min(times)

    config = GatewayConfig(upstream=upstream, workers=2)
    with _served(Gateway(BUILD(), config, build=BUILD)) as url, ThreadPoolExecutor(calls) as tools:
        _ask(url, -1)

        def in_a_row():
            for n in range(calls):
                _ask(url, n)

        def at_once():
            list(tools.map(functools.partial(_ask, url), range(calls)))

        assert fastest(at_once) < 0.75 * fastest(in_a_row)
    sent = b" ".join(_Provider.received).decode()
    assert "Kowalski" not in sent
    assert "600 100" not in sent


@pytest.fixture
def limited():
    """The gateway as `polanon-gateway` serves it, with half a second to send a request."""
    from polanon.gateway._server import server_config

    config = GatewayConfig(request_timeout=0.5, max_calls=2)
    server = uvicorn.Server(server_config(Gateway(BUILD(), config), "127.0.0.1", 0))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    yield server.servers[0].sockets[0].getsockname()[1]
    server.should_exit = True
    thread.join(timeout=30)


def closed(connection):
    connection.settimeout(5)
    try:
        while connection.recv(4096):
            pass
    except ConnectionError:
        pass
    except TimeoutError:
        return False
    return True


@pytest.mark.parametrize(
    "begun",
    [
        b"",
        b"POST /polanon/mask HTTP/1.1\r\nHost: x\r\n",
        b"POST /polanon/mask HTTP/1.1\r\nHost: x\r\nContent-Length: 9\r\n\r\n{",
        b"GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /health HTTP/1.1\r\n",
    ],
    ids=["nothing", "half a head", "half a body", "half a second request"],
)
def test_a54_a_real_server_closes_a_connection_left_open(limited, begun):
    with socket.create_connection(("127.0.0.1", limited)) as connection:
        connection.sendall(begun)
        assert closed(connection)
    assert httpx.get(f"http://127.0.0.1:{limited}/health").status_code == 200


def test_a54_a_real_server_holds_a_limited_number_of_connections(limited):
    held = [socket.create_connection(("127.0.0.1", limited)) for _ in range(8)]
    try:
        with socket.create_connection(("127.0.0.1", limited)) as one_more:
            started = time.perf_counter()
            assert closed(one_more)
            assert time.perf_counter() - started < 0.4
    finally:
        for connection in held:
            connection.close()


def test_a58_the_health_check_says_whether_the_gateway_answers(limited, tmp_path, monkeypatch):
    from polanon.gateway import _health

    command = tmp_path / "cmdline"
    monkeypatch.setattr(_health, "_COMMAND", command)
    for port, status in ((limited, 0), (1, 1)):
        command.write_text(f"polanon-gateway\0--port\0{port}\0")
        assert _health.main() == status
