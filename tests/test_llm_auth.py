"""Phase 11 and 12 regression tests for memory-distiller.

Phase 11: the caller's token (the USER's JWT relayed from agent-api) is sent to an
LLM endpoint only when its host ends with `.svc.cluster.local`. Before, a provider
row of type boucio / ollama / unknown pointing at an external host would have
received every distilled user's JWT. The withholding is logged (host only).

Phase 12: the background task runs as a child span of the request that queued it,
and the log format carries the trace id with a default when tracing is off.
"""

import logging
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import telemetry  # noqa: E402
from llm_client import OllamaLLMClient, is_in_cluster_url  # noqa: E402

USER_TOKEN = "Bearer eyJ.user.token"


class TestIsInClusterUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "http://ollama-chart.default.svc.cluster.local",
            "http://ollama-chart.default.svc.cluster.local:11434/api/chat",
            "https://OLLAMA-CHART.default.svc.cluster.local./api/chat",
        ],
    )
    def test_in_cluster(self, url):
        assert is_in_cluster_url(url)

    @pytest.mark.parametrize(
        "url",
        [
            "https://api.example.com/api/chat",
            "http://ollama-chart.default/api/chat",  # short form: no token
            "http://svc.cluster.local.evil.example/api/chat",
            "not a url",
            "",
        ],
    )
    def test_not_in_cluster(self, url):
        assert not is_in_cluster_url(url)


def _post_ok():
    response = MagicMock()
    response.json.return_value = {"message": {"content": "ok"}}
    response.raise_for_status.return_value = None
    return response


class TestOllamaClientToken:
    def _sent_headers(self, endpoint):
        client = OllamaLLMClient({"api_endpoint": endpoint}, auth_header=USER_TOKEN)
        with patch("llm_client.requests.post", return_value=_post_ok()) as post:
            client.chat([{"role": "user", "content": "hi"}])
        return post.call_args.kwargs["headers"]

    def test_sends_the_token_in_cluster(self):
        headers = self._sent_headers("http://ollama-chart.default.svc.cluster.local")
        assert headers["Authorization"] == USER_TOKEN

    def test_withholds_the_token_outside_and_logs_the_host(self, caplog):
        with caplog.at_level(logging.INFO, logger="llm_client"):
            headers = self._sent_headers("https://llm.example.com")
        assert "Authorization" not in headers
        withheld = [r for r in caplog.records if "llm_auth_withheld" in r.getMessage()]
        assert len(withheld) == 1
        assert "llm.example.com" in withheld[0].getMessage()
        assert "eyJ" not in withheld[0].getMessage()

    def test_withholds_from_the_env_default_too(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_BASE_URL", "https://external.example")
        client = OllamaLLMClient(None, auth_header=USER_TOKEN)
        with patch("llm_client.requests.post", return_value=_post_ok()) as post:
            client.chat([{"role": "user", "content": "hi"}])
        assert "Authorization" not in post.call_args.kwargs["headers"]


class TestBackgroundTrace:
    def test_span_in_context_is_a_noop_without_tracing(self):
        ran = []
        with telemetry.span_in_context(None, "distill.background"):
            ran.append(True)
        assert ran == [True]

    def test_capture_context_is_none_without_tracing(self):
        assert telemetry.capture_context() is None

    def test_task_accepts_the_context_and_stays_compatible(self):
        import main

        request = MagicMock()
        with (
            patch.object(main, "_run_distillation") as inner,
            patch.object(telemetry, "span_in_context", wraps=telemetry.span_in_context) as span,
        ):
            main.run_distillation_task(request, USER_TOKEN, None)
            main.run_distillation_task(request, USER_TOKEN)
        assert inner.call_count == 2
        assert span.call_args.args[1] == "distill.background"

    def test_log_format_has_a_trace_id_default(self):
        import main

        # The service's own handler (pytest installs its capture handler on the
        # root logger first, so basicConfig does not attach it there in tests).
        handler = main._log_handler
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello", None, None)
        assert "trace_id=0" in handler.format(record)
