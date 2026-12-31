import json

import pytest

from openagi.models import OpenAICompatibleModel, model_from_env


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_openai_compatible_adapter_sends_chat_messages(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["authorization"] = request.get_header("Authorization")
        captured["timeout"] = timeout
        return FakeResponse({"choices": [{"message": {"content": "Reasoned answer"}}]})

    monkeypatch.setattr("openagi.models.urlopen", fake_urlopen)
    model = OpenAICompatibleModel("test-token", "test-model", "http://localhost:8000/v1")
    result = model.generate("system rules", "solve this")

    assert result.text == "Reasoned answer"
    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["authorization"] == "Bearer test-token"
    assert captured["body"]["model"] == "test-model"
    assert captured["body"]["messages"][0]["content"] == "system rules"
    assert captured["body"]["messages"][1]["content"] == "solve this"
    assert captured["timeout"] == 60.0


def test_openai_compatible_adapter_rejects_empty_response(monkeypatch):
    monkeypatch.setattr(
        "openagi.models.urlopen",
        lambda *args, **kwargs: FakeResponse({"choices": [{"message": {"content": ""}}]}),
    )
    model = OpenAICompatibleModel("token", "model")
    with pytest.raises(RuntimeError, match="empty"):
        model.generate("system", "prompt")


def test_model_from_env_uses_offline_without_configuration(monkeypatch):
    monkeypatch.delenv("OPENAGI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAGI_MODEL", raising=False)
    assert type(model_from_env()).__name__ == "OfflineModel"


def test_model_from_env_uses_configured_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAGI_API_KEY", "secret")
    monkeypatch.setenv("OPENAGI_MODEL", "local-model")
    monkeypatch.setenv("OPENAGI_BASE_URL", "http://localhost:1234/v1")
    model = model_from_env()
    assert isinstance(model, OpenAICompatibleModel)
    assert model.base_url == "http://localhost:1234/v1"


@pytest.mark.parametrize("base_url", [
    "file:///tmp/model",
    "https:///missing-host",
    "http://user:pass@localhost/v1",
    "http://localhost/v1?token=secret",
    "http://localhost/v1#fragment",
])
def test_model_adapter_rejects_unsafe_or_malformed_base_urls(base_url):
    with pytest.raises(ValueError, match="Base URL"):
        OpenAICompatibleModel("token", "model", base_url)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_model_adapter_rejects_non_finite_or_non_positive_timeout(timeout):
    with pytest.raises(ValueError, match="finite positive"):
        OpenAICompatibleModel("token", "model", timeout=timeout)
