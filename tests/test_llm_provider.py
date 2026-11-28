"""Provider construction and wire payloads, using local SDK doubles."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from bodyup_cloud.engine.llm_provider import create_provider


@pytest.mark.parametrize(("name", "model", "base_url"), [
    ("openai", "gpt-4o", None),
    ("openrouter", "anthropic/claude-sonnet-4", "https://openrouter.ai/api/v1"),
])
def test_chat_completions_providers(monkeypatch, name, model, base_url):
    factory = MagicMock()
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=factory))
    completion = factory.return_value.chat.completions.create
    completion.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content="answer"))]
    provider = create_provider(name, "sample")
    assert provider.generate("system", "question") == "answer"
    settings = {"api_key": "sample"}
    if base_url:
        settings["base_url"] = base_url
    factory.assert_called_once_with(**settings)
    completion.assert_called_once_with(model=model, max_tokens=1024, messages=[
        {"role": "system", "content": "system"}, {"role": "user", "content": "question"},
    ])


@pytest.mark.parametrize(("name", "model", "token_limit", "opts"), [
    ("claude", "claude-sonnet-4-20250514", 1024, {}),
    ("mimo", "mimo-v2.5", 2048, {"base_url": "https://example.org/custom"}),
])
def test_anthropic_messages_providers(monkeypatch, name, model, token_limit, opts):
    factory = MagicMock()
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=factory))
    messages = factory.return_value.messages.create
    messages.return_value.content = [SimpleNamespace(text="answer")]
    provider = create_provider(name, "sample", **opts)
    assert provider.generate("system", "question") == "answer"
    factory.assert_called_once_with(api_key="sample", **opts)
    messages.assert_called_once_with(model=model, max_tokens=token_limit, system="system",
                                     messages=[{"role": "user", "content": "question"}])
