"""LLM provider clients, the factory that picks one, and the admin assignment lookup.

Every outgoing call goes through a patched `requests`; nothing reaches a provider.
"""

import pytest

import assignment_config_client as acc
import llm_client
from llm_client import (
    AnthropicLLMClient,
    OllamaLLMClient,
    OpenAICompatLLMClient,
    _host_of,
    _robust_json_parse,
    is_in_cluster_url,
)
from llm_client_factory import create_llm_client

MESSAGES = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hi"},
]


@pytest.fixture
def post(monkeypatch, fake_response):
    """Patch llm_client.requests.post; `post.reply` is the JSON body it answers with."""

    class Post:
        reply: dict = {}
        calls: list = []

    Post.calls = []

    def fake(url, **kw):
        Post.calls.append((url, kw))
        return fake_response(Post.reply)

    monkeypatch.setattr(llm_client.requests, "post", fake)
    return Post


class TestHelpers:
    def test_unparseable_urls(self):
        assert is_in_cluster_url("http://[::1") is False
        assert _host_of("http://[::1") == "(unparseable)"
        assert _host_of("no-scheme") == "(unparseable)"

    @pytest.mark.parametrize(
        "content, parsed",
        [
            ("```\n[1, 2]\n```", [1, 2]),
            ("noise {bad json} more [3]", [3]),
            ("[not json] {also: not}", "[not json] {also: not}"),
        ],
    )
    def test_robust_json_parse_fallbacks(self, content, parsed):
        assert _robust_json_parse(content) == parsed


class TestOllama:
    def test_plain_text_with_usage(self, post):
        post.reply = {"message": {"content": "hello"}, "prompt_eval_count": 7, "eval_count": 3}
        client = OllamaLLMClient({"api_endpoint": "http://o", "model": "m"})
        assert client.chat(MESSAGES) == ("hello", {"prompt_tokens": 7, "completion_tokens": 3})
        url, kw = post.calls[0]
        assert url == "http://o/api/chat"
        assert kw["json"]["model"] == "m" and "format" not in kw["json"]

    def test_json_mode(self, post):
        post.reply = {"message": {"content": '{"a": 1}'}}
        result, usage = OllamaLLMClient({"api_endpoint": "http://o"}).chat(
            MESSAGES, json_mode=True, think=True
        )
        assert result == {"a": 1}
        assert usage == {"prompt_tokens": 0, "completion_tokens": 0}
        assert post.calls[0][1]["json"]["format"] == "json"
        assert post.calls[0][1]["json"]["think"] is True


class TestOpenAICompat:
    def config(self, **over):
        return {"api_endpoint": "https://api.x/v1/", "model": "gpt-4o", "api_key": "sk", **over}

    def test_bearer_auth_and_usage(self, post):
        post.reply = {
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        }
        result = OpenAICompatLLMClient(self.config()).chat(MESSAGES)
        assert result == ("hi", {"prompt_tokens": 4, "completion_tokens": 2})
        url, kw = post.calls[0]
        assert url == "https://api.x/v1/chat/completions"
        assert kw["headers"]["Authorization"] == "Bearer sk"
        assert "response_format" not in kw["json"]

    def test_azure_key_header_json_mode_and_reasoning(self, post):
        post.reply = {"choices": [{"message": {"content": None}}]}
        client = OpenAICompatLLMClient(self.config(provider="azure", model="o3-mini"))
        result, usage = client.chat(MESSAGES, json_mode=True, think=True)
        assert result == ""
        assert usage == {"prompt_tokens": 0, "completion_tokens": 0}
        kw = post.calls[0][1]
        assert kw["headers"]["api-key"] == "sk" and "Authorization" not in kw["headers"]
        assert kw["json"]["response_format"] == {"type": "json_object"}
        assert kw["json"]["reasoning_effort"] == "high"

    def test_no_reasoning_effort_for_other_models(self, post):
        post.reply = {"choices": [{"message": {"content": "x"}}]}
        OpenAICompatLLMClient(self.config(api_key=None)).chat(MESSAGES, think=True)
        kw = post.calls[0][1]
        assert "reasoning_effort" not in kw["json"]
        assert kw["headers"]["Authorization"] == "Bearer "


class TestAnthropic:
    def config(self, **over):
        return {
            "api_endpoint": "https://api.anthropic.test/",
            "model": "claude",
            "api_key": "k",
            **over,
        }

    def test_system_field_text_blocks_and_usage(self, post):
        post.reply = {
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "Hel"},
                {"type": "text", "text": "lo"},
            ],
            "usage": {"input_tokens": 9, "output_tokens": 4},
        }
        result = AnthropicLLMClient(self.config()).chat(MESSAGES, think=True)
        assert result == ("Hello", {"prompt_tokens": 9, "completion_tokens": 4})
        url, kw = post.calls[0]
        assert url == "https://api.anthropic.test/v1/messages"
        assert kw["json"]["system"] == "be brief"
        assert kw["json"]["messages"] == [{"role": "user", "content": "hi"}]
        assert "thinking" not in kw["json"]
        assert kw["headers"]["x-api-key"] == "k"

    def test_json_prefill_and_extended_thinking(self, post):
        post.reply = {"content": [{"type": "text", "text": '"a": 1}'}]}
        client = AnthropicLLMClient(self.config(enable_reasoning=True, api_key=None))
        result, _ = client.chat([{"role": "user", "content": "hi"}], json_mode=True, think=True)
        assert result == {"a": 1}
        body = post.calls[0][1]["json"]
        assert body["messages"][-1] == {"role": "assistant", "content": "{"}
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 8000}
        assert "system" not in body


class TestFactory:
    BASE = {"api_endpoint": "https://e", "model": "m"}

    @pytest.mark.parametrize(
        "provider, cls",
        [
            ("anthropic", AnthropicLLMClient),
            ("openai", OpenAICompatLLMClient),
            ("azure", OpenAICompatLLMClient),
            ("google", OpenAICompatLLMClient),
            ("custom", OpenAICompatLLMClient),
            ("boucio", OllamaLLMClient),
            ("mystery", OllamaLLMClient),
        ],
    )
    def test_routes_by_provider(self, provider, cls):
        assert isinstance(create_llm_client({**self.BASE, "provider": provider}), cls)

    def test_ollama_by_default_and_keeps_the_auth_header(self):
        client = create_llm_client(self.BASE, auth_header="Bearer t")
        assert isinstance(client, OllamaLLMClient) and client.auth_header == "Bearer t"

    def test_from_config_falls_back_to_env_ollama(self):
        client = acc.create_llm_client_from_config(None, auth_header="Bearer t")
        assert isinstance(client, OllamaLLMClient) and client.auth_header == "Bearer t"
        assert isinstance(
            acc.create_llm_client_from_config({**self.BASE, "provider": "openai"}),
            OpenAICompatLLMClient,
        )


class TestFetchAssignmentConfig:
    @pytest.fixture
    def get(self, monkeypatch, fake_response):
        class Get:
            reply = None
            calls: list = []

        Get.calls = []

        def fake(url, **kw):
            Get.calls.append((url, kw))
            if isinstance(Get.reply, Exception):
                raise Get.reply
            return Get.reply

        monkeypatch.setattr(acc.requests, "get", fake)
        return Get

    def test_skips_without_admin_url_or_token(self, get):
        assert acc.fetch_assignment_config("memory_distiller", "Bearer t", None) is None
        assert acc.fetch_assignment_config("memory_distiller", None, "http://admin") is None
        assert get.calls == []

    def test_flattens_the_admin_answer(self, get, fake_response):
        get.reply = fake_response(
            {
                "model": "gpt-x",
                "enable_reasoning": True,
                "provider": {"provider": "openai", "api_endpoint": None, "api_key": "sk"},
            }
        )
        config = acc.fetch_assignment_config("memory_distiller", "Bearer t", "http://admin/")
        assert config == {
            "provider": "openai",
            "api_endpoint": "",
            "api_key": "sk",
            "model": "gpt-x",
            "enable_reasoning": True,
        }
        url, kw = get.calls[0]
        assert url == "http://admin/v1/config/internal/llm-assignment/memory_distiller"
        assert kw["headers"] == {"Authorization": "Bearer t"}

    @pytest.mark.parametrize(
        "reply",
        [
            "404",
            "no-provider",
            "500",
            "raises",
        ],
    )
    def test_falls_back_to_none(self, get, fake_response, reply):
        get.reply = {
            "404": fake_response(status_code=404),
            "no-provider": fake_response({"model": "m"}),
            "500": fake_response(status_code=500),
            "raises": ConnectionError("refused"),
        }[reply]
        assert acc.fetch_assignment_config("memory_distiller", "Bearer t", "http://admin") is None
