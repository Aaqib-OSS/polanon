"""How the gateway is served by uvicorn: with limits on what a client may keep open.

uvicorn waits for a request for as long as its client takes, and holds any number of connections.
A few hundred opened and left so would keep the gateway from its clients. The gateway itself limits
the time a request's body takes; here a connection that has not sent the head of a request in the
same time is closed, and so is one past the most the gateway holds.

uvicorn's access log is off: it writes the address of every call with its parameters, where a key or
an e-mail address may stand. The gateway logs the path of each call itself.
"""

from __future__ import annotations

import asyncio
from typing import Any

import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol

#: Connections held for each call served at once: clients keep some open between calls.
_CONNECTIONS_PER_CALL = 4


class LimitedProtocol(H11Protocol):
    """uvicorn's HTTP/1.1 protocol with a limit on waiting for a request and on connections."""

    #: Set by :func:`server_config`, in a class of its own for each server.
    seconds = 60.0
    most = 400

    _late: asyncio.TimerHandle | None = None

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        """Take a connection, or close it when there are too many."""
        super().connection_made(transport)
        if len(self.connections) > self.most:
            transport.abort()
        else:
            self._wait()

    def data_received(self, data: bytes) -> None:
        """Read what came, and give a request that has begun its time to come."""
        super().data_received(data)
        if self._idle():
            self._wait()
        else:
            self._came()

    def on_response_complete(self) -> None:
        """Give the next request on the connection its own time to come.

        Counted from the opening of the connection, the time ran out between two calls of a client
        that kept using it, and the next call was sent into a connection being closed.
        """
        super().on_response_complete()
        if self._idle() and not self.transport.is_closing():
            self._came()
            self._wait()

    def connection_lost(self, exc: Exception | None) -> None:
        """Forget the connection."""
        self._came()
        super().connection_lost(exc)

    def _idle(self) -> bool:
        """Whether no call is being answered: the client is to send the head of one."""
        return self.cycle is None or self.cycle.response_complete

    def _wait(self) -> None:
        if self._late is None:
            self._late = asyncio.get_running_loop().call_later(self.seconds, self._too_late)

    def _came(self) -> None:
        if self._late is not None:
            self._late.cancel()
            self._late = None

    def _too_late(self) -> None:
        self._late = None
        if self._idle():
            self.transport.close()


def server_config(app: Any, host: str, port: int, **settings: Any) -> uvicorn.Config:
    """How uvicorn serves the gateway `app`, with the limits of its configuration."""
    limits = {
        "seconds": app.config.request_timeout,
        "most": app.config.max_calls * _CONNECTIONS_PER_CALL,
    }
    protocol = type("GatewayProtocol", (LimitedProtocol,), limits)
    given = {"access_log": False, "server_header": False, "proxy_headers": False, **settings}
    return uvicorn.Config(app, host=host, port=port, http=protocol, **given)
