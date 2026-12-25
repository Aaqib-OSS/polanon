"""The gateway against hostile clients and failing providers; each test names its audit finding."""

import json

import pytest

httpx = pytest.importorskip("httpx")

from polanon import Anonymizer, MaskedTurn, default_guards  # noqa: E402
from polanon.gateway.app import Gateway, GatewayConfig  # noqa: E402

ANONYMIZER = Anonymizer(default_guards(with_ner=False))
EMAIL = "jan.testowy@example.com"
FIRM = 'Zakład "Iskra" Sp. z o.o.'
KEY = "sk-operator/atrapa-0123456789"
CHAT = "/v1/chat/completions"
SSE = {"content-type": "text/event-stream"}


def gateway(provider, **config):
    config.setdefault("upstream", "https://provider.test/v1")
    transport = httpx.MockTransport(provider)
    return Gateway(ANONYMIZER, GatewayConfig(**config), transport=transport)


async def call(
    provider, body=None, path=CHAT, *, method="POST", headers=None, content=None, **conf
):
    """One call through a gateway: what the client gets, and every request the provider got."""
    sent = []

    def recording(request):
        sent.append(request)
        return provider(request) if callable(provider) else provider

    transport = httpx.ASGITransport(app=gateway(recording, **conf))
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        given = {"content": content} if content is not None else {"json": body}
        return await client.request(method, path, headers=headers, **given), sent


def chat(content="Hej.", **fields):
    return {"model": "m", "messages": [{"role": "user", "content": content}], **fields}


def answer(content="ok"):
    return httpx.Response(200, json={"choices": [{"index": 0, "message": {"content": content}}]})


def events(*chunks, end="data: [DONE]\n\n"):
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + end
    return httpx.Response(200, headers=SSE, content=body.encode())


def delta(**fields):
    return {"id": "s", "choices": [{"index": 0, "delta": fields}]}


def data_of(response):
    lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: {")]
    return [json.loads(line) for line in lines]


# --- A42, A43: what leaves in clear ---------------------------------------------------------------


@pytest.mark.parametrize("unsupported", ["refuse", "pass"])
@pytest.mark.parametrize(
    "body",
    [
        {"input": [{"type": "function_call", "name": "f", "arguments": {"a": EMAIL}}]},
        {"input": [{"type": "function_call_output", "call_id": "1", "output": {"a": EMAIL}}]},
        {"input": [{"role": "user", "content": {"type": "input_text", "text": EMAIL}}]},
        {"input": [{"type": "reasoning", "content": EMAIL}]},
        {"input": [{"type": "reasoning", "summary": {"text": EMAIL}}]},
        {"input": [{"type": "function_call", "arguments": "{}", "output": EMAIL}]},
        {"input": "ok", "instructions": [{"role": "developer", "content": EMAIL}]},
        {"input": "ok", "prompt": EMAIL},
        {"input": "ok", "tools": [EMAIL]},
    ],
)
async def test_a42_a_responses_field_is_masked_in_any_shape(body, unsupported):
    response, [sent] = await call(answer(), body, "/v1/responses", unsupported=unsupported)
    assert response.status_code == 200
    assert EMAIL not in sent.content.decode()
    assert "<EMAIL_1>" in sent.content.decode()


async def test_a42_the_note_joins_instructions_given_as_a_list():
    told = [{"role": "developer", "content": "Bądź zwięzły."}]
    _, [sent] = await call(answer(), {"input": "ok", "instructions": told}, "/v1/responses")
    first, note = json.loads(sent.content)["instructions"]
    assert first == told[0]
    assert note["role"] == "developer"
    refused, sent = await call(answer(), {"input": "ok", "instructions": 5}, "/v1/responses")
    assert (refused.status_code, sent) == (400, [])


async def test_a42_a_single_image_as_content_is_refused_or_left_out():
    body = {"input": [{"role": "user", "content": {"type": "input_image", "image_url": "u"}}]}
    refused, sent = await call(answer(), body, "/v1/responses")
    assert (refused.status_code, sent) == (400, [])
    _, [sent] = await call(answer(), body, "/v1/responses", unsupported="drop")
    assert json.loads(sent.content)["input"] == [{"role": "user", "content": ""}]


@pytest.mark.parametrize("path", [CHAT, "/v1/messages"])
@pytest.mark.parametrize(
    "message",
    [
        {"content": [{"type": "text", "text": "x", "output": EMAIL}]},
        {"content": [{"type": "tool_use", "input": {}, "content": EMAIL}]},
        {"content": "ok", "reasoning": {"text": EMAIL}},
        {"content": "ok", "reasoning_details": [EMAIL]},
        {"content": "ok", "reasoning_details": {"text": EMAIL}},
        {"content": "ok", "refusal": [EMAIL]},
        {"content": "ok", "function_call": EMAIL},
        {"content": "ok", "audio": {"id": "audio_1", "transcript": EMAIL}},
    ],
)
async def test_a42_a_known_name_in_a_place_that_lacks_it_is_masked(path, message):
    body = {"messages": [{"role": "assistant", **message}]}
    response, [sent] = await call(answer(), body, path)
    assert response.status_code == 200
    assert EMAIL not in sent.content.decode()


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/messages",
            chat([{"type": "document", "source": {"type": "text", "data": f"Pisze {EMAIL}"}}]),
        ),
        ("/v1/messages", chat([{"type": "document", "source": {"type": "text", "data": EMAIL}}])),
        (
            "/v1/messages",
            chat([{"type": "search_result", "content": [{"type": "text", "text": EMAIL}]}]),
        ),
        ("/v1/responses", {"input": [{"type": "mcp_call", "name": "f", "output": EMAIL}]}),
        (
            "/v1/responses",
            {"input": [{"type": "mcp_call", "name": "f", "arguments": json.dumps({"a": EMAIL})}]},
        ),
        (
            CHAT,
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"type": "custom", "custom": {"name": "f", "input": EMAIL}}],
                    }
                ]
            },
        ),
        (CHAT, chat([{"type": "file", "file": {"file_data": f"data:text/plain,{EMAIL}"}}])),
    ],
)
async def test_a43_text_is_masked_in_what_the_gateway_passes(path, body):
    _, [sent] = await call(answer(), body, path, unsupported="pass")
    assert EMAIL not in sent.content.decode()
    assert "<EMAIL_1>" in sent.content.decode()


def test_a43_a_file_passes_as_it_is_with_its_address_and_name():
    pdf = {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"}
    blocks = [
        {"type": "document", "source": pdf},
        {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "high"},
        {
            "type": "file",
            "file": {"filename": "umowa nr 5.pdf", "file_data": "data:a/b;base64,AA="},
        },
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
    ]
    turn = MaskedTurn(ANONYMIZER, unknown_blocks="keep")
    [masked] = turn.mask_messages([{"role": "user", "content": blocks}])
    assert masked["content"] == blocks
    assert turn.mapping == {}
