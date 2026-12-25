"""The gateway served over HTTP: a plain ASGI application in front of an OpenAI-compatible API.

It serves ``/v1/chat/completions``, ``/v1/responses``, ``/v1/embeddings`` and ``/v1/models``,
and refuses every other endpoint: a request the gateway cannot mask is never forwarded as it came.
Each call is masked by its own :class:`~polanon.MaskedTurn`, checked once more for any original
value, sent to the provider and restored on the way back, streamed or not.

It also serves the extension API, ``POST /polanon/mask`` and ``POST /polanon/restore``, which
``docs/EXTENSION_API.md`` describes: a browser extension masks what its user types into a web chat
and restores the chat's answers on the user's screen. The extension keeps the mapping of each
thread and sends it with every call, so the gateway keeps nothing here either. Started without an
upstream, the gateway serves that API and its health check only.

A browser calls it only from the origins the operator names, such as Obsidian's
``app://obsidian.md`` or an extension's ``chrome-extension://<id>``: their preflights are
answered, their answers name them, and a call from any other web page is refused before it is
read. Other programs on the machine send no origin, so the extension API takes a token of its own.

The application keeps nothing between calls and writes nothing to disk. It logs the path, the
status, the time taken and how many values of each type were masked, never a value. It masks one
call at a time in its own process, or, with ``workers`` above one, N calls at once in the
processes of :mod:`polanon.gateway.workers`.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import re
import time
from collections import Counter
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, Literal

import httpx

from polanon import Anonymizer, MaskedTurn, MaskingUnavailableError, token_instructions
from polanon._json import sendable
from polanon._matching import forget as forget_prepared_searches
from polanon._matching import held_type, type_of
from polanon.gateway.payloads import (
    ChatStream,
    GatewayRequestError,
    MessagesStream,
    ResponsesStream,
    leaked_tokens,
    restore_chat_response,
    restore_messages_response,
    restore_responses_response,
)
from polanon.gateway.workers import Build, Kind, MaskingPool, masked_request, new_turn
from polanon.stream_restore import restored, tokens_written

logger = logging.getLogger("polanon.gateway")

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]

#: Headers of the client's request that go on to the provider: those its API reads. A header is
#: not masked, and any other may name the user, as X-Forwarded-For and a chat's X-User-Email do.
_FORWARDED = frozenset(
    {"accept", "user-agent", "idempotency-key", "x-client-request-id"}
    | {"http-referer", "x-title", "x-app"}
)
_FORWARDED_PREFIXES = ("openai-", "anthropic-", "x-openrouter-", "x-stainless-")
#: Where the clients of the providers' APIs send their key.
_CLIENT_KEYS = ("authorization", "x-api-key", "api-key", "x-goog-api-key")
#: Headers of one connection, the client's or the provider's, which end at the gateway.
_CONNECTION = frozenset(
    {"connection", "keep-alive", "proxy-connection", "te", "trailer", "transfer-encoding"}
    | {"upgrade", "proxy-authenticate", "proxy-authorization"}
)
#: Headers the operator cannot pass on either: the connection's, the body's, which the gateway
#: writes anew, cookies, the client's keys, which the gateway handles itself, and the page a
#: browser calls from, which is the gateway's to answer, not the provider's.
_NEVER_FORWARDED = _CONNECTION.union(
    {"host", "content-length", "content-type", "content-encoding", "accept-encoding", "expect"},
    {"cookie", "origin", "referer"},
    _CLIENT_KEYS,
)
#: Headers of the provider's response that never go back: the connection's, those that describe a
#: body the gateway rewrites, and its cookies: a client's cookies never go on, so one it got back
#: would be of no use.
_NOT_RETURNED = _CONNECTION | {"content-length", "content-encoding", "set-cookie"}
#: The list of models, or one model by its id, which may hold slashes: ``meta-llama/Llama-3.1-8B``.
#: The path is part of an address at the provider, asked with the operator's key, so a segment
#: ``..``, an escape or a ``?`` in it, which would lead to another address, makes it no model's.
_MODELS = re.compile(r"/models(?:/(?!\.{1,2}(?:/|\Z))[A-Za-z0-9._:@~+-]+)*")
#: The status the log gives a stream whose client went away, as nginx does; nobody receives it.
_CLIENT_GONE = 499
#: A key shorter than this is no secret but a word a local model's client has to send.
_SHORTEST_KEY = 8
#: An error in an event of a stream, which has started with a 200; an answer without one may hold
#: ``"error": null``, and a quote in a text of the model is escaped.
_STREAMED_ERROR = re.compile(rb'"error":\s*[{"]|"type":\s*"error"')
#: What a browser's preflight learns of the gateway: the methods its endpoints take, and how many
#: seconds it may keep the answer before it asks again.
_CORS_METHODS = b"GET, POST"
_CORS_MAX_AGE = b"600"
#: The headers a preflight asks to send: HTTP's names, separated by commas.
_HEADER_NAME = r"[-!#$%&'*+.^_`|~0-9A-Za-z]+"
_HEADER_NAMES = re.compile(rf"{_HEADER_NAME}(?:[ \t]*,[ \t]*{_HEADER_NAME})*")
#: An origin as a browser sends it: a scheme, a host, and a port if there is one.
_ORIGIN = re.compile(r"[a-z][a-z0-9+.-]*://(?:[a-z0-9.-]+|\[[0-9a-f:.]+\])(?::[0-9]{1,5})?")

#: The extension API: a browser extension masks what its user types into a web chat with the
#: first, and restores the chat's answer on the user's screen with the second. docs/EXTENSION_API.md
#: is the contract, which a self-hosted server may serve too.
_EXTENSION = "/polanon"
_EXTENSION_MASK = "/polanon/mask"
_EXTENSION_RESTORE = "/polanon/restore"
#: The fields a request of the extension API has. Any other is refused, so a client never takes a
#: field it sent, one a later version may add, for one that took effect.
_EXTENSION_FIELDS = frozenset({"text", "mapping"})
#: A field's name as an API writes one, which a refusal may name; anything else it does not quote.
_FIELD_NAME = re.compile(r"[a-z_][a-z0-9_]{0,39}")
#: A bearer token as HTTP writes one (RFC 6750): letters, digits and ``-._~+/``, ``=`` at the end.
_BEARER_TOKEN = re.compile(r"[A-Za-z0-9\-._~+/]+=*")


@dataclass(frozen=True)
class GatewayConfig:
    """Where the gateway sends calls, and who may use it.

    Attributes:
        upstream: the provider's API root, such as ``https://api.openai.com/v1``. A user and a
            password in it are sent as basic authentication and never logged. None makes the
            gateway a masking service for a browser extension on this machine: it serves the
            extension API and ``/health``, sends nothing anywhere, and answers every endpoint of a
            provider with an error.
        upstream_key: a key sent to the provider in place of the client's own; None passes the
            client's key on, unless `gateway_key` is set.
        gateway_key: a key every client must send; the client's key then never reaches the
            provider, which gets `upstream_key` or no key at all, as a local model needs.
        instructions: the language of the note that tells the model what the tokens are, "pl" or
            "en", or None to leave the messages without it.
        unsupported: what to do with content that cannot be masked, such as an image: "refuse" the
            call, "drop" the content and send the rest, or "pass" it to the provider as it is,
            unmasked.
        max_body: the largest request accepted, in bytes.
        timeout: seconds to wait for the provider.
        pii_map: whether a client that sends ``"return_pii_map": true`` gets the call's mapping,
            token to original, with the answer. The mapping holds what the client sent, and with
            stable tokens it tells which token stands for which value, so it is off by default.
        workers: how many calls are masked at once. 1 masks one at a time in the gateway's own
            process; more mask in as many processes of their own, each with its own anonymizer
            and language model, which the gateway's `build` makes.
        cors_origins: the origins a browser may call the gateway from, such as
            ``app://obsidian.md``, the window of Obsidian's plugins. A preflight from one of them
            is answered without the gateway key, which the call that follows still needs, and
            every answer names it. A call from any other web page is refused, so by default, with
            none, no page can use the gateway or the key it holds. ``*`` and ``null`` are refused:
            any page can call from one. An extension calls from ``chrome-extension://<id>``, or
            in Firefox from ``moz-extension://<uuid>``.
        extension_token: a token every call of the extension API, ``/polanon/mask`` and
            ``/polanon/restore``, must send as ``Authorization: Bearer <token>``. It opens those
            two endpoints and nothing else. CORS keeps web pages out, not the other programs on
            the machine, which send no origin: the token does. None leaves the extension API to
            the gateway key when there is one, and open to every program that reaches the gateway
            when there is not.
        pass_headers: headers of the client's request to pass on to the provider, unmasked,
            besides those the providers' APIs read, such as ``Helicone-Auth``. Any other header
            stays at the gateway. The client's keys, cookies and the connection's own headers are
            refused.
    """

    upstream: str | None = field(default=None, repr=False)
    upstream_key: str | None = field(default=None, repr=False)
    gateway_key: str | None = field(default=None, repr=False)
    instructions: str | None = "pl"
    unsupported: Literal["refuse", "drop", "pass"] = "refuse"
    max_body: int = 10 * 1024 * 1024
    timeout: float = 600.0
    pii_map: bool = False
    workers: int = 1
    cors_origins: tuple[str, ...] = ()
    extension_token: str | None = field(default=None, repr=False)
    pass_headers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Refuse workers fewer than one, an origin no browser sends, a token no client can send.

        So is a header that may not be passed on. The origins are kept as a browser sends them: in
        lower case, without a slash at the end; the headers in lower case.
        """
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 1:
            raise ValueError(f"workers is 1 or more, not {self.workers!r}")
        origins: object = self.cors_origins
        if isinstance(origins, str):
            raise ValueError("cors_origins is a tuple of origins, such as ('app://obsidian.md',)")
        object.__setattr__(self, "cors_origins", tuple(map(cors_origin, self.cors_origins)))
        headers: object = self.pass_headers
        if isinstance(headers, str):
            raise ValueError("pass_headers is a tuple of names, such as ('Helicone-Auth',)")
        object.__setattr__(self, "pass_headers", tuple(map(_passed_header, self.pass_headers)))
        token = self.extension_token
        if token is not None and not (isinstance(token, str) and _BEARER_TOKEN.fullmatch(token)):
            # The token itself stays out of the message, as every key does.
            raise ValueError(
                "the extension token is what a bearer token may hold: letters, digits and "
                "- . _ ~ + /, such as the output of "
                'python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )


def cors_origin(value: str) -> str:
    """An origin a browser may call the gateway from, written as a browser sends it.

    Args:
        value: a scheme and a host, with a port if it has one, such as ``app://obsidian.md`` or
            ``http://localhost:3000``; case and a slash at the end do not matter.

    Returns:
        The origin in lower case, without the slash.

    Raises:
        ValueError: for ``*`` and ``null``, which would let any web page use the gateway, and for
            anything that is not an origin, such as an address with a path.
    """
    origin = value.strip().rstrip("/").lower()
    if origin in ("*", "null"):
        raise ValueError(
            "a CORS origin names the pages that may call the gateway, such as app://obsidian.md, "
            f"never {origin}: any web page could then use it and the key it holds"
        )
    if not _ORIGIN.fullmatch(origin):
        raise ValueError(
            f"{value!r} is not an origin: a CORS origin is a scheme and a host, with a port if it "
            "has one, such as app://obsidian.md or http://localhost:3000"
        )
    return origin


def _passed_header(name: str) -> str:
    """The name of a header the operator passes on, in lower case, if it may be passed on."""
    header = name.strip().lower()
    if not re.fullmatch(_HEADER_NAME, header):
        raise ValueError(f"{name!r} is not the name of a header, such as Helicone-Auth")
    if header in _NEVER_FORWARDED:
        raise ValueError(
            f"{name!r} cannot be passed on: the client's keys, cookies and the headers of its own "
            "connection end at the gateway"
        )
    return header


def without_login(upstream: str) -> tuple[str, tuple[str, str] | None]:
    """The provider's address without the user and password it may hold, and those two.

    httpx logs the address of every call it makes, so a password left in it is in the log as many
    times as there are calls.
    """
    url = httpx.URL(upstream)
    if not url.userinfo:
        return upstream, None
    return str(url.copy_with(userinfo=b"")), (url.username, url.password)


class _RefusalError(Exception):
    """A call the gateway answers itself, with an error in the shape the OpenAI API uses."""

    def __init__(self, status: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


class Gateway:
    """An ASGI application that masks calls to an OpenAI-compatible API and restores the answers.

    It serves the extension API as well, and with no upstream that API alone. Build it once per
    process, with the anonymizer that masks every call; serve it with any ASGI server, as
    ``polanon-gateway`` does with uvicorn. With ``config.workers`` above one, the server's
    lifespan events start the masking processes and stop them; without them the first call
    starts them, and :meth:`aclose` stops them.
    """

    def __init__(
        self,
        anonymizer: Anonymizer,
        config: GatewayConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        build: Build | None = None,
    ) -> None:
        """Set the gateway up.

        Args:
            anonymizer: the guards and the policy every call is masked with. It must have no
                stage-2 judge, which a turn cannot run. With more than one worker it masks
                nothing: the workers' anonymizers do, and the language model of this one is never
                loaded.
            config: where calls go and who may make them.
            transport: what carries calls to the provider; tests pass one that answers itself.
            build: with more than one worker, makes the anonymizer of each masking process, in
                that process, as `anonymizer` was made. It is pickled, so it is a function
                importable by its name or a :func:`functools.partial` of one, and it reads
                ``POLANON_KEY`` from the environment, never from its arguments: a
                :class:`~polanon.Pseudonyms` cannot be pickled, so the key never travels.

        Raises:
            ValueError: for more than one worker without `build`.
        """
        self._anonymizer = anonymizer
        self._config = config
        self._cors = frozenset(config.cors_origins)
        self._instructions = (
            token_instructions(config.instructions) if config.instructions else None
        )
        self._client: httpx.AsyncClient | None = None
        if config.upstream is not None:
            # One client serves every call, so it keeps no cookie: the provider's, set in the answer
            # to one client, went out with the calls of all the others.
            address, login = without_login(config.upstream)
            self._client = httpx.AsyncClient(
                base_url=address,
                auth=login,
                timeout=config.timeout,
                transport=transport,
                cookies=CookieJar(DefaultCookiePolicy(allowed_domains=())),
            )
        # With one worker, one call is masked at a time: the language model is not shared safely
        # between threads, and masking runs in a thread so the event loop keeps serving streams
        # meanwhile. With more, each process masks one call at a time.
        self._masking = asyncio.Lock()
        self._pool: MaskingPool | None = None
        if config.workers > 1:
            if build is None:
                raise ValueError(
                    "a gateway with more than one worker needs build, which makes the "
                    "anonymizer of each masking process"
                )
            self._pool = MaskingPool(build, config.workers)

    async def aclose(self) -> None:
        """Stop the masking processes and close the connections to the provider."""
        if self._pool is not None:
            await asyncio.to_thread(self._pool.close)
        if self._client is not None:
            await self._client.aclose()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve one ASGI connection."""
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope["type"] != "http":
            return
        started = time.perf_counter()
        method, path = scope["method"], _route(scope["path"])
        status = 200
        counts: dict[str, int] = {}
        # A browser names the page it calls from; other clients send no origin at all.
        origin = _header(scope, "origin")
        named = origin is not None and origin.lower() in self._cors
        if named:
            send = _naming_origin(send, str(origin))
        try:
            if origin is not None and not named:
                raise _RefusalError(
                    403,
                    "the gateway does not answer web pages of this origin: its operator can start "
                    "it with --cors-origin for them",
                    "origin_not_allowed",
                )
            if method == "OPTIONS" and named and _header(scope, "access-control-request-method"):
                status = await _preflight(scope, send)
            elif path == "/health" and method == "GET":
                await _send_json(send, 200, {"status": "ok"})
            elif not self._keyed(path) and not _local_name(_header(scope, "host") or ""):
                raise _RefusalError(
                    403,
                    "the gateway has no key, so it does not answer under a name anyone could "
                    "register: call it by its IP address or as localhost, or have its operator "
                    "set POLANON_GATEWAY_KEY",
                    "host_not_allowed",
                )
            elif path == _EXTENSION or path.startswith(f"{_EXTENSION}/"):
                status, counts = await self._extension(scope, receive, send)
            elif not self._authorised(scope):
                raise _RefusalError(401, "the gateway key is missing or wrong", "invalid_api_key")
            elif self._client is None:
                raise _RefusalError(
                    404,
                    "the gateway was started without --upstream, so it sends nothing to a model: "
                    "it serves POST /polanon/mask, POST /polanon/restore and GET /health only",
                    "no_upstream",
                )
            elif path == "/chat/completions" and method == "POST":
                status, counts = await self._chat(scope, receive, send)
            elif path == "/responses" and method == "POST":
                status, counts = await self._responses(scope, receive, send)
            elif path == "/embeddings" and method == "POST":
                status, counts = await self._embeddings(scope, receive, send)
            elif path == "/messages" and method == "POST":
                status, counts = await self._messages(scope, receive, send, "messages")
            elif path == "/messages/count_tokens" and method == "POST":
                status, counts = await self._messages(scope, receive, send, "messages/count_tokens")
            elif method == "GET" and _MODELS.fullmatch(path):
                status = await self._models(scope, send, path)
            else:
                raise _RefusalError(
                    404,
                    f"the polanon gateway does not serve {method} {scope['path']}: it masks "
                    "/v1/chat/completions, /v1/responses, /v1/embeddings and /v1/messages, and "
                    "serves /polanon/mask and /polanon/restore to extensions",
                    "unsupported_endpoint",
                )
        except _RefusalError as refusal:
            status = refusal.status
            await _send_error(send, refusal.status, refusal.message, refusal.code)
        logger.info(
            "%s %s -> %d in %.2fs, masked %s",
            method,
            path,
            status,
            time.perf_counter() - started,
            counts or "nothing",
        )
        # The search for known values is prepared once per call; it holds the call's values.
        forget_prepared_searches()

    async def _chat(self, scope: Scope, receive: Receive, send: Send) -> tuple[int, dict[str, int]]:
        body, wants_map = self._map_asked(await self._body(receive))
        turn, masked = await self._mask("chat", body)
        headers = self._upstream_headers(scope)
        if body.get("stream"):
            lines = _ChatLines(turn.mapping, _returned(turn) if wants_map else None)
            status = await self._stream("chat/completions", masked, headers, receive, send, lines)
            return status, turn.counts()
        response = await self._post("chat/completions", masked, headers)
        if response.is_success:
            restored = restore_chat_response(turn, _json_of(response))
            restored = _with_mapping(restored, turn) if wants_map else restored
            await _send_json(send, response.status_code, restored, response.headers)
        else:
            await self._pass_on(send, response)
        return response.status_code, turn.counts()

    async def _responses(
        self, scope: Scope, receive: Receive, send: Send
    ) -> tuple[int, dict[str, int]]:
        body, wants_map = self._map_asked(await self._body(receive))
        turn, masked = await self._mask("responses", body)
        headers = self._upstream_headers(scope)
        if body.get("stream"):
            lines = _ResponsesLines(turn.mapping, _returned(turn) if wants_map else None)
            status = await self._stream("responses", masked, headers, receive, send, lines)
            return status, turn.counts()
        response = await self._post("responses", masked, headers)
        if response.is_success:
            restored = restore_responses_response(turn, _json_of(response))
            restored = _with_mapping(restored, turn) if wants_map else restored
            await _send_json(send, response.status_code, restored, response.headers)
        else:
            await self._pass_on(send, response)
        return response.status_code, turn.counts()

    async def _embeddings(
        self, scope: Scope, receive: Receive, send: Send
    ) -> tuple[int, dict[str, int]]:
        body, wants_map = self._map_asked(await self._body(receive))
        turn, masked = await self._mask("embeddings", body)
        response = await self._post("embeddings", masked, self._upstream_headers(scope))
        if response.is_success and wants_map:
            answer = _with_mapping(_json_of(response), turn)
            await _send_json(send, response.status_code, answer, response.headers)
        else:
            await self._pass_on(send, response)
        return response.status_code, turn.counts()

    async def _messages(
        self, scope: Scope, receive: Receive, send: Send, endpoint: str
    ) -> tuple[int, dict[str, int]]:
        """Anthropic's Messages API, and the count of its tokens, which is asked masked too."""
        body, wants_map = self._map_asked(await self._body(receive))
        turn, masked = await self._mask("messages", body)
        headers = self._upstream_headers(scope, anthropic=True)
        if endpoint == "messages" and body.get("stream"):
            lines = _MessagesLines(turn.mapping, _returned(turn) if wants_map else None)
            status = await self._stream(endpoint, masked, headers, receive, send, lines)
            return status, turn.counts()
        response = await self._post(endpoint, masked, headers)
        if response.is_success and endpoint == "messages":
            restored = restore_messages_response(turn, _json_of(response))
            restored = _with_mapping(restored, turn) if wants_map else restored
            await _send_json(send, response.status_code, restored, response.headers)
        else:
            await self._pass_on(send, response)
        return response.status_code, turn.counts()

    async def _models(self, scope: Scope, send: Send, path: str) -> int:
        try:
            response = await self._provider.get(
                path.lstrip("/"), headers=self._upstream_headers(scope)
            )
        except httpx.HTTPError as exc:
            raise _unreachable(exc) from exc
        await self._pass_on(send, response)
        return response.status_code

    async def _stream(
        self,
        path: str,
        masked: dict[str, Any],
        headers: dict[str, str],
        receive: Receive,
        send: Send,
        lines: _ChatLines | _ResponsesLines,
    ) -> int:
        """Stream the answer back until it ends or the client goes away.

        The server drops what is sent to a client that left, and says nothing: read to its end, the
        answer would cost the operator all of it. Cancelled, it closes the provider's connection,
        before the first byte too, which is how a provider learns to stop.
        """
        whole = False

        async def sending(message: dict[str, Any]) -> None:
            nonlocal whole
            if message["type"] == "http.response.body" and not message.get("more_body"):
                whole = True  # the server reports a disconnect after a whole answer as well
            await send(message)

        answer = asyncio.create_task(self._streamed(path, masked, headers, sending, lines))
        gone = asyncio.create_task(_disconnected(receive))
        try:
            await asyncio.wait({answer, gone}, return_when=asyncio.FIRST_COMPLETED)
            if answer.done() or whole:
                return await answer
            return _CLIENT_GONE
        finally:
            answer.cancel()
            gone.cancel()
            await asyncio.gather(answer, gone, return_exceptions=True)

    async def _streamed(
        self,
        path: str,
        masked: dict[str, Any],
        headers: dict[str, str],
        send: Send,
        lines: _ChatLines | _ResponsesLines,
    ) -> int:
        """Stream the answer back, restored chunk by chunk.

        Once the answer has started, a provider that breaks off can no longer be reported with an
        error status: the stream simply ends, as the provider's own would, after the text it
        still held back.
        """
        started = False
        try:
            async with self._provider.stream("POST", path, **_asked(masked, headers)) as response:
                if not response.is_success:
                    await response.aread()
                    await self._pass_on(send, response)
                    return response.status_code
                started = True
                await send(
                    {
                        "type": "http.response.start",
                        "status": response.status_code,
                        "headers": [
                            (b"content-type", b"text/event-stream; charset=utf-8"),
                            (b"cache-control", b"no-cache"),
                        ],
                    }
                )
                async for line in _event_lines(response.aiter_bytes()):
                    for out in lines.line(line):
                        if _STREAMED_ERROR.search(out):
                            out = self._without_key(out)
                        await send({"type": "http.response.body", "body": out, "more_body": True})
                for out in lines.end():
                    await send({"type": "http.response.body", "body": out, "more_body": True})
                await send({"type": "http.response.body", "body": b""})
                return response.status_code
        except httpx.HTTPError as exc:
            if not started:
                raise _unreachable(exc) from exc
            logger.warning("the provider broke off a streamed answer: %s", type(exc).__name__)
            for out in lines.end():
                await send({"type": "http.response.body", "body": out, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
            return 502

    async def _post(
        self, path: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        try:
            return await self._provider.post(path, **_asked(payload, headers))
        except httpx.HTTPError as exc:
            raise _unreachable(exc) from exc

    async def _pass_on(self, send: Send, response: httpx.Response) -> None:
        """Pass the provider's answer on as it came: an error, a list of models or embeddings.

        An error may quote the key it was asked with, which is the operator's.
        """
        body, headers = response.content, _passed_back(response.headers)
        if not response.is_success:
            body = self._without_key(body)
            headers = [(name, self._without_key(value)) for name, value in headers]
        headers.append((b"content-length", str(len(body)).encode()))
        start = {"type": "http.response.start", "status": response.status_code, "headers": headers}
        await send(start)
        await send({"type": "http.response.body", "body": body})

    def _without_key(self, data: bytes) -> bytes:
        """An error of the provider's with the operator's key, where it quotes it, as asterisks.

        A key of a few characters is a placeholder a local model takes, such as ``ollama``, and
        its error may well hold that word.
        """
        key = (self._config.upstream_key or "").encode()
        return data.replace(key, b"***") if len(key) >= _SHORTEST_KEY else data

    @property
    def _provider(self) -> httpx.AsyncClient:
        """What calls the provider; a gateway without one refuses those calls before this."""
        if self._client is None:  # pragma: no cover - refused with no_upstream before
            raise _RefusalError(404, "the gateway has no upstream", "no_upstream")
        return self._client

    async def _extension(
        self, scope: Scope, receive: Receive, send: Send
    ) -> tuple[int, dict[str, int]]:
        """The extension API: ``POST /polanon/mask`` and ``POST /polanon/restore``.

        Both read ``{"text": ..., "mapping": {...}}``: the mapping of the chat thread, which the
        extension keeps and sends back with every call, so the gateway keeps nothing between them.
        The token is checked before anything is read.
        """
        if not self._extension_authorised(scope):
            what = "extension token" if self._config.extension_token else "gateway key"
            raise _RefusalError(
                401,
                f"the {what} is missing or wrong: send it as Authorization: Bearer <token>",
                "invalid_token",
            )
        method, path = scope["method"], _route(scope["path"])
        if method == "POST" and path == _EXTENSION_MASK:
            return await self._extension_mask(receive, send)
        if method == "POST" and path == _EXTENSION_RESTORE:
            return await self._extension_restore(receive, send)
        raise _RefusalError(
            404,
            f"the extension API has no {method} {scope['path']}: it serves POST /polanon/mask "
            "and POST /polanon/restore",
            "unsupported_endpoint",
        )

    async def _extension_mask(self, receive: Receive, send: Send) -> tuple[int, dict[str, int]]:
        """Mask one text with the thread's mapping; answer the text, the grown mapping and the note.

        The text is masked as the gateway masks every call, by a turn that starts from the
        thread's mapping, so a value keeps its token from one message of the thread to the next,
        and checked once more for every original value the mapping holds before it is answered.
        The note about tokens is the operator's, ``--instructions``: the extension puts it before
        the first message of a thread, so the model copies tokens and writes a person's case.
        """
        text, mapping = _text_and_mapping(await self._body(receive))
        turn, masked = await self._mask("text", {"text": text}, mapping)
        answer = {
            "text": masked["text"],
            "mapping": turn.mapping,
            "instructions": self._instructions,
        }
        await _send_json(send, 200, answer)
        return 200, _counted(masked["text"], turn.mapping)

    async def _extension_restore(self, receive: Receive, send: Send) -> tuple[int, dict[str, int]]:
        """Put the thread's values back into a text, as the chat's answer is shown to the user.

        A person's name is declined into the case the model wrote after a colon,
        ``<OSOBA_1:wołacz>``; a token the mapping lacks stays as it is.
        """
        text, mapping = _text_and_mapping(await self._body(receive))
        try:
            answer = {"text": restored(text, mapping)}
        except Exception as exc:
            # The server would log the error with its message, which may quote the text.
            logger.error("restoring failed with %s", type(exc).__name__)
            raise _RefusalError(
                500, "restoring the text failed; nothing was restored", "restore_failed"
            ) from None
        await _send_json(send, 200, answer)
        return 200, {}

    def _extension_authorised(self, scope: Scope) -> bool:
        """Whether a call of the extension API sent its token, or the gateway key without one."""
        token = self._config.extension_token
        if token is None:
            return self._authorised(scope)
        bearer = _header(scope, "authorization") or ""
        return hmac.compare_digest(bearer.encode(), f"Bearer {token}".encode())

    async def _body(self, receive: Receive) -> dict[str, Any]:
        """Read the request's JSON object, refusing one larger than the limit."""
        chunks: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                raise _RefusalError(
                    400, "the client went away before sending the request", "aborted"
                )
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > self._config.max_body:
                raise _RefusalError(
                    413, f"the request is larger than {self._config.max_body} bytes", "too_large"
                )
            chunks.append(chunk)
            if not message.get("more_body"):
                break
        try:
            body = json.loads(b"".join(chunks))
        except (ValueError, RecursionError):
            # Arrays nested deeper than the parser goes, "[[[[…", raise RecursionError.
            raise _RefusalError(400, "the request is not valid JSON", "invalid_json") from None
        if not isinstance(body, dict):
            raise _RefusalError(400, "the request is a JSON object", "invalid_json")
        return body

    def _map_asked(self, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Take ``return_pii_map`` off the request, and say whether the answer carries the mapping.

        The provider never sees the field. A value that is not true or false is refused before
        anything is sent, and so is true where the operator did not start the gateway with
        ``--pii-map``.
        """
        if "return_pii_map" not in body:
            return body, False
        wanted = body["return_pii_map"]
        if not isinstance(wanted, bool):
            raise _RefusalError(400, "return_pii_map is true or false", "invalid_request")
        if wanted and not self._config.pii_map:
            raise _RefusalError(
                400,
                "this gateway does not return mappings: its operator can start it with --pii-map",
                "pii_map_off",
            )
        return {key: value for key, value in body.items() if key != "return_pii_map"}, wanted

    async def _mask(
        self, kind: Kind, body: dict[str, Any], mapping: Mapping[str, str] | None = None
    ) -> tuple[MaskedTurn, dict[str, Any]]:
        """Mask one request, check it, and turn a refusal into an error for the client.

        With one worker the request is masked in a thread of this process, one call at a time;
        with more, in the next free masking process, which sends back the call's mapping, and the
        turn that restores the answer is made here from it. `mapping` is the mapping of the thread
        a call of the extension API continues, which the call's mapping starts from.
        """
        unsupported = self._config.unsupported
        try:
            if self._pool is None:
                turn = new_turn(self._anonymizer, unsupported, mapping)
                async with self._masking:
                    masked = await asyncio.to_thread(
                        masked_request,
                        turn,
                        kind,
                        body,
                        instructions=self._instructions,
                        unsupported=unsupported,
                    )
            else:
                masked, called = await self._pool.mask(
                    kind,
                    body,
                    instructions=self._instructions,
                    unsupported=unsupported,
                    mapping=mapping,
                )
                turn = new_turn(self._anonymizer, unsupported, called)
        except GatewayRequestError as exc:
            raise _RefusalError(400, str(exc), "invalid_request") from exc
        except MaskingUnavailableError as exc:
            if "cannot be masked" in str(exc):
                what = str(exc).split(";", 1)[0]
                raise _RefusalError(
                    400,
                    f"{what}, so the call was not sent; start the gateway with "
                    "--drop-unsupported to leave such content out, or with --pass-unsupported "
                    "to send it unmasked",
                    "unsupported_content",
                ) from exc
            raise _RefusalError(
                503, "masking failed, so nothing was sent", "masking_failed"
            ) from exc
        except TypeError as exc:
            raise _RefusalError(
                400, "the request has a field of the wrong type", "invalid_request"
            ) from exc
        except RecursionError:
            raise _too_deep() from None
        await self._check(masked, turn)
        return turn, masked

    async def _check(self, masked: dict[str, Any], turn: MaskedTurn) -> None:
        """The last check: refuse to send a payload that still holds an original value.

        It reads the whole payload, so it runs in a thread, as masking does: on the event loop a
        long request held up every stream meanwhile.
        """
        try:
            leaked = await asyncio.to_thread(leaked_tokens, masked, turn.mapping)
        except MaskingUnavailableError:
            raise _too_deep() from None
        if leaked:
            logger.error("refused to send: original values of %s still in the payload", leaked)
            raise _RefusalError(
                500,
                "the gateway found original values it would have sent, for "
                f"{', '.join(leaked)}; nothing was sent",
                "leak_prevented",
            )

    def _keyed(self, path: str) -> bool:
        """Whether a call of `path` needs a key, which no web page has."""
        if self._config.gateway_key is not None:
            return True
        extension = path == _EXTENSION or path.startswith(f"{_EXTENSION}/")
        return extension and self._config.extension_token is not None

    def _authorised(self, scope: Scope) -> bool:
        """Whether the client sent the gateway key, as a bearer token or as an x-api-key."""
        key = self._config.gateway_key
        if key is None:
            return True
        bearer = _header(scope, "authorization") or ""
        api_key = _header(scope, "x-api-key") or ""
        return hmac.compare_digest(bearer.encode(), f"Bearer {key}".encode()) or (
            bool(api_key) and hmac.compare_digest(api_key.encode(), key.encode())
        )

    def _upstream_headers(self, scope: Scope, *, anthropic: bool = False) -> dict[str, str]:
        """The client's headers to pass on, with the key the provider should get.

        Anthropic's API takes its key as ``x-api-key``, the OpenAI API as a bearer token. With a
        gateway key the client's own key is the gateway's, and never goes on. A header the client
        named in ``Connection`` is meant for the gateway alone.
        """
        ended = {
            name.strip().lower() for name in (_header(scope, "connection") or "").split(",")
        } | _NEVER_FORWARDED
        headers = {}
        for raw_name, value in scope.get("headers", []):
            name = raw_name.decode("latin-1").lower()
            known = name in _FORWARDED or name.startswith(_FORWARDED_PREFIXES)
            if (known or name in self._config.pass_headers) and name not in ended:
                headers[name] = value.decode("latin-1")
        if self._config.upstream_key:
            if anthropic:
                headers["x-api-key"] = self._config.upstream_key
            else:
                headers["authorization"] = f"Bearer {self._config.upstream_key}"
        elif self._config.gateway_key is None:
            for name in _CLIENT_KEYS:
                client_key = _header(scope, name)
                if client_key:
                    headers[name] = client_key
        return headers

    async def _start_workers(self) -> str | None:
        """Start the masking processes and wait until each has loaded its model.

        The server opens its port only after this, so a call never waits for a model to load,
        and a gateway whose workers cannot start does not start either, rather than refuse every
        call while it reports itself healthy.

        Returns:
            None once the workers are ready, or why they could not start.
        """
        if self._pool is None:
            return None
        try:
            processes = await asyncio.to_thread(self._pool.wait_ready)
        except Exception as exc:
            logger.error("the masking processes could not start: %s", type(exc).__name__)
            await asyncio.to_thread(self._pool.close)
            return f"the masking processes could not start ({type(exc).__name__})"
        logger.info("%d masking processes ready", len(processes))
        return None

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                failed = await self._start_workers()
                if failed:
                    await send({"type": "lifespan.startup.failed", "message": failed})
                    return
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await self.aclose()
                await send({"type": "lifespan.shutdown.complete"})
                return


def _route(path: str) -> str:
    """The path with the API's version taken off: clients set the base URL with or without it.

    Anthropic's SDKs add /v1 themselves, so one given the base URL an OpenAI client takes, ending
    in /v1, asks for /v1/v1/messages: the version comes off as many times as it is there.
    """
    path = path.rstrip("/") or "/"
    while path.startswith("/v1/"):
        path = path[3:]
    return path


def _header(scope: Scope, name: str) -> str | None:
    for key, value in scope.get("headers", []):
        if key.decode("latin-1").lower() == name:
            return str(value.decode("latin-1"))
    return None


async def _disconnected(receive: Receive) -> None:
    """Return once the client is gone; the request's body has been read."""
    while (await receive())["type"] != "http.disconnect":
        pass


def _local_name(host: str) -> bool:
    """Whether a call's ``Host`` is one that no web page can have been loaded from by a trick.

    A page can point its own domain at 127.0.0.1 once it is open (DNS rebinding): the browser then
    takes the gateway for the page's own server and sends no ``Origin`` with a GET. Its ``Host``
    still names the domain. An IP address, a name without a dot, such as ``localhost`` or a Compose
    service, and one in ``.localhost`` or ``.internal``, such as ``host.docker.internal``, belong
    to nobody's domain. Every browser sends a ``Host``, so a call without one is no page's.
    """
    host = host.strip().lower()
    name = host[1:].partition("]")[0] if host.startswith("[") else host.partition(":")[0]
    name = name.removesuffix(".")
    if "." not in name or name.endswith((".localhost", ".internal")):
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def _naming_origin(send: Send, origin: str) -> Send:
    """`send`, with every answer naming the origin a browser may read it from.

    The error the gateway answers with too, a 401 for a missing key say, so the page can tell
    what went wrong rather than that the browser blocked the answer.
    """
    names = [(b"access-control-allow-origin", origin.encode("latin-1")), (b"vary", b"Origin")]

    async def send_naming(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            message = {**message, "headers": [*message.get("headers", []), *names]}
        await send(message)

    return send_naming


async def _preflight(scope: Scope, send: Send) -> int:
    """Answer a browser's preflight from an origin the operator named.

    A browser asks first, before a call that sends a key or JSON, and sends no key with the
    question. The answer lets through the methods the gateway serves and the headers the browser
    asked about; :func:`_naming_origin` names the origin. The call that follows needs the gateway
    key all the same.
    """
    headers = [
        (b"access-control-allow-methods", _CORS_METHODS),
        (b"access-control-max-age", _CORS_MAX_AGE),
        (b"vary", b"Access-Control-Request-Method, Access-Control-Request-Headers"),
        (b"content-length", b"0"),
    ]
    asked = (_header(scope, "access-control-request-headers") or "").strip()
    if _HEADER_NAMES.fullmatch(asked):
        headers.append((b"access-control-allow-headers", asked.encode("latin-1")))
    await send({"type": "http.response.start", "status": 204, "headers": headers})
    await send({"type": "http.response.body", "body": b""})
    return 204


def _passed_back(headers: httpx.Headers) -> list[tuple[bytes, bytes]]:
    """The headers of the provider's answer that go back to the client.

    The provider's CORS headers never do: which web pages may read the gateway's answers is the
    operator's to say, with ``--cors-origin``, and a provider's ``*`` would let any page read them.
    """
    ended = {name.strip().lower() for name in headers.get("connection", "").split(",")}
    return [
        (name.encode("latin-1"), value.encode("latin-1"))
        for name, value in headers.items()
        if name not in _NOT_RETURNED | ended and not name.startswith("access-control-")
    ]


def _json_of(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise _RefusalError(
            502, "the provider answered with something that is not JSON", "bad_upstream"
        ) from None


def _unreachable(exc: httpx.HTTPError) -> _RefusalError:
    logger.warning("the provider could not be reached: %s", type(exc).__name__)
    return _RefusalError(
        502, f"the provider could not be reached ({type(exc).__name__})", "bad_upstream"
    )


def _text_and_mapping(body: dict[str, Any]) -> tuple[str, dict[str, str]]:
    """The text and the thread's mapping of a request of the extension API.

    A missing or null mapping is an empty one, the start of a thread. A refusal names what is
    wrong and never quotes a value, which may be personal data.

    Raises:
        _RefusalError: for a field the API does not take, a text that is not a string, or a
            mapping that is not one of tokens to the non-empty values they stand for.
    """
    unknown = sorted(set(body) - _EXTENSION_FIELDS)
    if unknown:
        message = "the extension API takes text and mapping only"
        if all(_FIELD_NAME.fullmatch(name) for name in unknown):
            message += f", not {', '.join(unknown)}"
        raise _RefusalError(400, message, "invalid_request")
    text = body.get("text")
    if not isinstance(text, str):
        raise _RefusalError(400, "text is a string, the text to mask or restore", "invalid_request")
    mapping = body.get("mapping")
    if mapping is None:
        return text, {}
    if not isinstance(mapping, dict):
        raise _RefusalError(
            400,
            "mapping is an object of tokens and the values they stand for, as the last mask of "
            "the thread answered it",
            "invalid_request",
        )
    for token, value in mapping.items():
        # As a mapping holds them: <OSOBA_1>, with no case, and a surname written alone under its
        # person's token, <OSOBA_1:nazwisko> or <OSOBA_1:nazwisko:celownik>.
        if held_type(token) is None:
            raise _RefusalError(
                400,
                "every key of mapping is a token such as <OSOBA_1> or <OSOBA_1:nazwisko>",
                "invalid_request",
            )
        if not isinstance(value, str) or not value.strip():
            raise _RefusalError(
                400,
                "every value of mapping is the text its token stands for, never empty",
                "invalid_request",
            )
    return text, mapping


def _counted(text: str, mapping: Mapping[str, str]) -> dict[str, int]:
    """How many values of each type a masked text holds tokens of, as the log names them."""
    held = {token for token in tokens_written(text) if mapping.get(token, token) != token}
    return dict(Counter(type_of(token) or token for token in held))


def _returned(turn: MaskedTurn) -> dict[str, str]:
    """The call's mapping as a client gets it back: a token the client wrote itself is left out."""
    return {token: value for token, value in turn.mapping.items() if value != token}


def _with_mapping(answer: Any, turn: MaskedTurn) -> Any:
    """The provider's answer with the call's mapping under ``return_pii_map``."""
    return {**answer, "return_pii_map": _returned(turn)} if isinstance(answer, dict) else answer


#: What ends a line of an event stream, and nothing else does.
_LINE_END = re.compile(rb"\r\n|\n|\r")


async def _event_lines(chunks: AsyncIterable[bytes]) -> AsyncIterator[str]:
    """The lines of an event stream, however its bytes were cut into chunks.

    httpx's ``aiter_lines`` also ends a line at U+2028, U+2029 and U+0085, which JSON may hold as
    they are: an event with one was cut in two, and neither half was JSON to restore.
    """
    held: list[bytes] = []
    after_return = False
    async for chunk in chunks:
        if not chunk:
            continue
        if after_return and chunk.startswith(b"\n"):
            chunk = chunk[1:]  # the second half of a "\r\n" cut between two chunks
        after_return = chunk.endswith(b"\r")
        *lines, rest = _LINE_END.split(chunk)
        for line in lines:
            yield b"".join([*held, line]).decode("utf-8", "replace")
            held.clear()
        if rest:
            held.append(rest)
    if held:
        yield b"".join(held).decode("utf-8", "replace")


class _ChatLines:
    """The event stream of a chat completion, restored line by line.

    A mapping asked for goes last, before ``[DONE]``, in a chunk of its own with no choices, as
    the usage of a stream does: every event stays one JSON object.
    """

    def __init__(self, mapping: Mapping[str, str], returned: dict[str, str] | None = None) -> None:
        self._chat = ChatStream(mapping)
        self._returned = returned
        self._last: dict[str, Any] = {}

    def line(self, line: str) -> list[bytes]:
        """One line of the provider's stream, as the lines to send for it."""
        if not line.startswith("data:"):
            return [f"{line}\n".encode()]
        data = line[5:].strip()
        if data == "[DONE]":
            return [*self.end(), b"data: [DONE]\n"]
        try:
            chunk = json.loads(data)
        except ValueError:
            return [f"{line}\n".encode()]
        if isinstance(chunk, dict):
            self._last = {key: chunk[key] for key in _CHUNK_HEAD if key in chunk}
        return [f"data: {_dumps(self._chat.chunk(chunk))}\n".encode()]

    def end(self) -> list[bytes]:
        """What the stream still holds back, as one more event, and the mapping if asked for."""
        rest = self._chat.rest()
        out = [] if rest is None else [f"data: {_dumps(rest)}\n\n".encode()]
        if self._returned is not None:
            chunk = {**self._last, "choices": [], "return_pii_map": self._returned}
            out.append(f"data: {_dumps(chunk)}\n\n".encode())
            self._returned = None
        return out


#: What a chunk of the mapping repeats of the provider's chunks, so a client that reads each as a
#: chat completion chunk finds its fields.
_CHUNK_HEAD = ("id", "object", "created", "model")


class _ResponsesLines:
    """The event stream of a Responses API answer, restored event by event.

    An ``event:`` line waits for the ``data:`` line under it, since the restored event may have
    to be preceded by a delta of what was held back, which needs lines of its own.
    """

    #: The event that ends an answer, where a mapping asked for goes.
    _LAST = frozenset({"response.completed", "response.incomplete"})

    def __init__(self, mapping: Mapping[str, str], returned: dict[str, str] | None = None) -> None:
        self._stream = ResponsesStream(mapping)
        self._returned = returned
        self._name: str | None = None
        self._named = False

    def line(self, line: str) -> list[bytes]:
        """One line of the provider's stream, as the lines to send for it."""
        if line.startswith("event:"):
            self._name, self._named = line[6:].strip(), True
            return []
        event: Any = None
        if line.startswith("data:"):
            try:
                event = json.loads(line[5:].strip())
            except ValueError:
                event = None
        if event is None:
            pending, self._name = self._name, None
            head = [] if pending is None else [f"event: {pending}\n".encode()]
            return [*head, f"{line}\n".encode()]
        events = self._stream.events(event)
        self._name = None
        last = events[-1]
        if self._returned is not None and isinstance(last, dict) and last.get("type") in self._LAST:
            events[-1] = {**last, "return_pii_map": self._returned}
            self._returned = None
        return [*(self._event(item) + b"\n" for item in events[:-1]), self._event(events[-1])]

    def end(self) -> list[bytes]:
        """What the stream still holds back, as one more delta for each text cut short."""
        return [self._event(item) + b"\n" for item in self._stream.rest()]

    def _event(self, event: Any) -> bytes:
        name = event.get("type") if isinstance(event, dict) else None
        head = f"event: {name}\n" if self._named and name else ""
        return f"{head}data: {_dumps(event)}\n".encode()


class _MessagesLines(_ResponsesLines):
    """The event stream of an Anthropic Messages answer, restored event by event."""

    _LAST = frozenset({"message_stop"})

    def __init__(self, mapping: Mapping[str, str], returned: dict[str, str] | None = None) -> None:
        super().__init__(mapping, returned)
        self._stream = MessagesStream(mapping)  # type: ignore[assignment]


#: Characters some clients end a line at, written as escapes in an event, where only JSON's
#: strings can hold them.
_LINE_SEPARATORS = str.maketrans({char: f"\\u{ord(char):04x}" for char in "\u0085\u2028\u2029"})


def _too_deep() -> _RefusalError:
    return _RefusalError(400, "the request is nested too deeply; nothing was sent", "invalid_json")


def _dumps(value: Any) -> str:
    """A value as the JSON of one event of a stream, on one line for every client."""
    return sendable(json.dumps(value, ensure_ascii=False)).translate(_LINE_SEPARATORS)


def _asked(payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    """The body and headers of a call to the provider, for the HTTP client.

    Written here, since the client's own writer fails on the half of an emoji a tool cut.
    """
    try:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError:
        raise _RefusalError(
            400, "the request holds a number JSON does not have, such as 1e999", "invalid_json"
        ) from None
    return {
        "content": sendable(body).encode(),
        "headers": {**headers, "content-type": "application/json"},
    }


async def _send_json(
    send: Send, status: int, payload: Any, upstream: httpx.Headers | None = None
) -> None:
    body = sendable(json.dumps(payload, ensure_ascii=False)).encode()
    headers = [(b"content-type", b"application/json")]
    if upstream is not None:
        headers += [item for item in _passed_back(upstream) if item[0] != b"content-type"]
    headers.append((b"content-length", str(len(body)).encode()))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def _send_error(send: Send, status: int, message: str, code: str) -> None:
    error = {"error": {"message": message, "type": "polanon_gateway_error", "code": code}}
    await _send_json(send, status, error)
