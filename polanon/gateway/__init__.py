"""A masking gateway compatible with the OpenAI API, for whoever runs it on their own machine.

Tools that talk to an OpenAI-compatible API, such as Hermes Agent, n8n, Open WebUI or LibreChat,
point their base URL at the gateway instead of the provider. The gateway masks every message
before it leaves the machine, forwards the call to the provider the operator chose, and puts the
original values back into the answer, streamed or not, tool calls included. It keeps nothing on
disk: a client sends the whole conversation with every call, so each call is masked and restored
on its own.

A web chat in the browser cannot be pointed at a base URL, so the gateway also serves a browser
extension: ``POST /polanon/mask`` and ``POST /polanon/restore``, the extension API that
``docs/EXTENSION_API.md`` describes, mask what the user types and restore the chat's answer with
the mapping of each thread, which the extension keeps. Started without ``--upstream``, the gateway
serves that API alone and sends nothing anywhere.

Nothing here is a hosted service. Install it with ``pip install "polanon[gateway]"`` and start it
with ``polanon-gateway --upstream https://api.openai.com/v1``; the machine it runs on, its keys
and its logs are the operator's. :mod:`polanon.gateway.payloads` holds the masking of the payloads
and needs nothing beyond the standard library; :mod:`polanon.gateway.app` serves them over HTTP,
and :mod:`polanon.gateway.workers` masks several calls at once, in processes of their own, for
``--workers N``.
"""
