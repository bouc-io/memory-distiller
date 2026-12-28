"""The API module: transcript fetch, memory and neuralese uploads, the background task
across every MEMORY_MODE, and the HTTP endpoints (auth dependencies overridden).
"""

import threading

import pytest
import requests
from conftest import StubLLM
from fastapi import HTTPException

import main
from models import DistillRequest, MemoryObject

AUTH = "Bearer user-tok"
LONG = "Assistant: noted that you like oat milk in your coffee every morning. " * 3


@pytest.fixture
def urls(monkeypatch):
    monkeypatch.setattr(main, "AGENT_API_URL", "http://agent")
    monkeypatch.setattr(main, "MEMORY_API_URL", "http://memory")


def request(**over):
    body = {"source": {"type": "agent", "id": "a1"}, "metadata": {"run_id": "r1"}}
    body.update(over)
    return DistillRequest(**body)


# ── fetch_transcript ───────────────────────────────────────────────────────────


class TestFetchTranscript:
    @pytest.mark.parametrize(
        "source, path",
        [("chat", "/v1/chats/c1/messages"), ("agent", "/v1/assignments/c1/messages")],
    )
    def test_builds_the_transcript(self, monkeypatch, urls, fake_response, source, path):
        get = []

        def fake_get(url, **kw):
            get.append((url, kw))
            return fake_response(
                {
                    "data": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"function": {"name": "web_search", "arguments": '{"q":1}'}},
                                {"function": {"arguments": "nameless"}},
                                "not-a-dict",
                            ],
                        },
                        {"content": "orphan"},
                    ]
                }
            )

        monkeypatch.setattr(main.requests, "get", fake_get)
        text = main.fetch_transcript(source, "c1", AUTH)

        assert text == 'User: hi\nAssistant [tool_call]: web_search({"q":1})\nUnknown: orphan'
        url, kw = get[0]
        assert url == f"http://agent{path}"
        assert kw["headers"] == {"Authorization": AUTH}
        assert kw["params"] == {"limit": 100}

    def test_sends_no_auth_header_without_a_token(self, monkeypatch, urls, fake_response):
        seen = {}
        monkeypatch.setattr(
            main.requests, "get", lambda url, **kw: seen.update(kw) or fake_response({})
        )
        assert main.fetch_transcript("chat", "c1") == ""
        assert seen["headers"] == {}

    @pytest.mark.parametrize(
        "error, status, code",
        [
            (requests.exceptions.ReadTimeout(), 504, "SOURCE_TIMEOUT"),
            (requests.exceptions.ConnectTimeout(), 504, "SOURCE_TIMEOUT"),
            (requests.exceptions.ConnectionError("refused"), 502, "SOURCE_ERROR"),
            (ValueError("bad json"), 500, "INTERNAL_ERROR"),
        ],
    )
    def test_maps_failures(self, monkeypatch, urls, error, status, code):
        def boom(*a, **kw):
            raise error

        monkeypatch.setattr(main.requests, "get", boom)
        with pytest.raises(HTTPException) as exc:
            main.fetch_transcript("agent", "a1")
        assert exc.value.status_code == status
        assert exc.value.detail["error_code"] == code

    @pytest.mark.parametrize("source", ["chat", "agent"])
    def test_requires_agent_api_url(self, monkeypatch, source):
        monkeypatch.setattr(main, "AGENT_API_URL", None)
        with pytest.raises(HTTPException) as exc:
            main.fetch_transcript(source, "x")
        assert exc.value.status_code == 500

    def test_rejects_an_unknown_source(self, urls):
        with pytest.raises(HTTPException) as exc:
            main.fetch_transcript("email", "x")
        assert "Unknown source type" in exc.value.detail["message"]


# ── uploads ────────────────────────────────────────────────────────────────────


class TestPostMemories:
    MEM = MemoryObject(
        type="procedural", content="Run tests first", confidence=0.8, importance=0.75, tags=["dev"]
    )

    def test_skips_without_memory_api_url(self, monkeypatch):
        monkeypatch.setattr(main, "MEMORY_API_URL", None)
        monkeypatch.setattr(main.requests, "post", pytest.fail)
        main.post_memories_to_api([self.MEM], {}, "m")

    def test_posts_each_memory_mapped_to_the_memory_api(self, monkeypatch, urls, fake_response):
        posts, stored = [], []
        monkeypatch.setattr(
            main.requests, "post", lambda url, **kw: posts.append((url, kw)) or fake_response()
        )
        monkeypatch.setattr(main.telemetry, "record_memories_stored", stored.append)

        main.post_memories_to_api([self.MEM], {"run_id": "r1"}, "ministral", AUTH)

        url, kw = posts[0]
        assert url == "http://memory/v1/memories"
        assert kw["headers"] == {"Authorization": AUTH}
        assert kw["json"] == {
            "content": "Run tests first",
            "category": "instruction",
            "importance": "high",
            "tags": ["dev"],
            "source": "inferred",
            "distillation_model": "ministral",
            "metadata": {
                "source_type": "inferred",
                "distilled_from_source": True,
                "confidence": 0.8,
                "justification": None,
                "run_id": "r1",
            },
        }
        assert stored == ["instruction"]

    def test_a_failed_post_does_not_stop_the_others(self, monkeypatch, urls, fake_response):
        replies = [fake_response(status_code=500), fake_response()]
        monkeypatch.setattr(main.requests, "post", lambda url, **kw: replies.pop(0))
        assert main.post_memories_to_api([self.MEM, self.MEM], {}, "m") == (1, 1)
        assert replies == []


class TestNeuralese:
    def test_segment_transcript_packs_sentences_and_drops_short_chunks(self):
        sentence = "This sentence is exactly long enough to matter here."
        text = " ".join([sentence] * 30) + " Tiny."
        chunks = main.segment_transcript(text, chunk_size=200)
        assert all(len(c) <= 200 for c in chunks)
        assert all(len(c) >= 50 for c in chunks)
        assert len(chunks) > 1
        assert main.segment_transcript("Short. Too.") == []

    def test_skips_without_memory_api_url(self, monkeypatch):
        monkeypatch.setattr(main, "MEMORY_API_URL", None)
        monkeypatch.setattr(main.requests, "post", pytest.fail)
        main.post_neuralese_chunks_to_api(["c"], {})

    def test_posts_raw_segments(self, monkeypatch, urls, fake_response):
        posts = []
        replies = [fake_response(status_code=503), fake_response()]
        monkeypatch.setattr(
            main.requests, "post", lambda url, **kw: posts.append(kw) or replies.pop(0)
        )
        assert main.post_neuralese_chunks_to_api(["one", "two"], {"run_id": "r1"}, AUTH) == (
            1,
            1,
        )
        assert [p["json"]["content"] for p in posts] == ["one", "two"]
        assert posts[0]["json"]["memory_type"] == "neuralese"
        assert posts[0]["json"]["metadata"] == {
            "neuralese": True,
            "raw_segment": True,
            "run_id": "r1",
        }
        assert posts[0]["headers"] == {"Authorization": AUTH}


# ── background task ────────────────────────────────────────────────────────────


@pytest.fixture
def pipeline(monkeypatch, urls):
    """Patch everything the background task calls; record what reaches each step."""

    class P:
        config = None
        llm = StubLLM()
        memories = None
        model = None
        chunks = None
        outcomes = []
        transcript = LONG
        failed = 0

    P.outcomes = []
    monkeypatch.setattr(main, "fetch_assignment_config", lambda *a: P.config)
    monkeypatch.setattr(main, "create_llm_client_from_config", lambda cfg, auth_header: P.llm)
    monkeypatch.setattr(main, "fetch_transcript", lambda *a: P.transcript)

    def fake_distill(self, text, metadata):
        return [
            {"type": "semantic", "content": f"m{i}", "confidence": 0.9, "importance": 0.5}
            for i in range(3)
        ], {"llm_calls": 4}

    monkeypatch.setattr(main.MemoryDistiller, "distill", fake_distill)

    def fake_post(memories, meta, model, auth):
        P.memories, P.model = memories, model
        return len(memories) - P.failed, P.failed

    def fake_chunks(chunks, meta, auth):
        P.chunks = chunks
        return len(chunks), 0

    monkeypatch.setattr(main, "post_memories_to_api", fake_post)
    monkeypatch.setattr(main, "post_neuralese_chunks_to_api", fake_chunks)
    monkeypatch.setattr(main.telemetry, "record_request", P.outcomes.append)
    return P


class TestDistill:
    def test_off_does_nothing(self, monkeypatch, pipeline):
        monkeypatch.setattr(main, "MEMORY_MODE", "off")
        assert main._distill(request(), AUTH) == {
            "status": "skipped",
            "reason": "memory_mode_off",
        }
        assert pipeline.memories is None

    def test_distiller_mode_with_inline_context(self, monkeypatch, pipeline):
        monkeypatch.setattr(main, "MEMORY_MODE", "distiller")
        monkeypatch.setenv("OLLAMA_MODEL", "env-model")
        result = main._distill(
            request(context={"text": "inline"}, options={"max_memories": 2}), AUTH
        )
        assert [m.content for m in pipeline.memories] == ["m0", "m1"]
        assert pipeline.model == "env-model"
        assert pipeline.chunks is None
        assert result == {"status": "completed", "memories_stored": 2, "segments_stored": 0}

    def test_uses_the_assigned_model_name(self, monkeypatch, pipeline):
        monkeypatch.setattr(main, "MEMORY_MODE", "distiller")
        pipeline.config = {"provider": "openai", "model": "gpt-x"}
        main._distill(request(context={"text": "inline"}), AUTH)
        assert pipeline.model == "gpt-x"

    def test_neuralese_mode_fetches_and_uploads_segments_only(self, monkeypatch, pipeline):
        monkeypatch.setattr(main, "MEMORY_MODE", "neuralese")
        result = main._distill(request(), AUTH)
        assert pipeline.memories is None
        assert pipeline.chunks and result["segments_stored"] == len(pipeline.chunks)

    def test_both_paths_in_neuralese_distiller_mode(self, monkeypatch, pipeline):
        monkeypatch.setattr(main, "MEMORY_MODE", "neuralese-distiller")
        result = main._distill(request(), AUTH)
        assert pipeline.memories and pipeline.chunks
        assert result["status"] == "completed"
        assert result["memories_stored"] == 3
        assert result["segments_stored"] == len(pipeline.chunks)

    def test_skips_a_transcript_with_no_agent_response(self, monkeypatch, pipeline):
        pipeline.transcript = "User: hello\nUser: anyone?"
        assert main._distill(request(), AUTH) == {
            "status": "skipped",
            "reason": "no_agent_response",
        }
        assert pipeline.memories is None

    def test_skips_an_empty_transcript(self, monkeypatch, pipeline):
        pipeline.transcript = ""
        assert main._distill(request(), AUTH)["status"] == "skipped"
        assert pipeline.memories is None

    def test_raises_when_a_step_fails(self, monkeypatch, pipeline):
        def boom(*a):
            raise HTTPException(status_code=502)

        monkeypatch.setattr(main, "fetch_transcript", boom)
        with pytest.raises(HTTPException):
            main._distill(request(), AUTH)

    def test_raises_when_a_memory_was_not_stored(self, monkeypatch, pipeline):
        monkeypatch.setattr(main, "MEMORY_MODE", "distiller")
        pipeline.failed = 1
        with pytest.raises(main.DistillationIncomplete):
            main._distill(request(context={"text": "inline"}), AUTH)


def test_startup_refuses_without_token_verification(monkeypatch):
    # Through the app itself, so this also proves the lifespan handler is wired in:
    # entering TestClient runs startup, as uvicorn does before serving.
    from fastapi.testclient import TestClient

    def unconfigured():
        raise RuntimeError("OIDC_ISSUER is required")

    monkeypatch.setattr(main, "assert_verification_configured", unconfigured)
    with pytest.raises(RuntimeError, match="OIDC_ISSUER"):
        with TestClient(main.app):
            pass

    monkeypatch.setattr(main, "assert_verification_configured", lambda: None)
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200


# ── HTTP endpoints ─────────────────────────────────────────────────────────────


class TestEndpoints:
    def test_sync_distill_answers_with_the_outcome(self, api, monkeypatch):
        seen = []

        def fake_distill(req, auth):
            seen.append((req.source.id, auth))
            return {"status": "completed", "memories_stored": 2, "segments_stored": 0}

        monkeypatch.setattr(api.main, "_distill", fake_distill)
        res = api.client.post(
            "/v1/distill/sync",
            json={"source": {"type": "chat", "id": "c1"}},
            headers={"Authorization": AUTH},
        )
        assert res.status_code == 200
        assert res.json() == {
            "source_id": "c1",
            "status": "completed",
            "memories_stored": 2,
            "segments_stored": 0,
        }
        assert seen == [("c1", AUTH)]

    def test_sync_distill_answers_502_when_a_step_fails(self, api, monkeypatch):
        def boom(req, auth):
            raise main.DistillationIncomplete("1 memories and 0 segments could not be stored")

        monkeypatch.setattr(api.main, "_distill", boom)
        res = api.client.post("/v1/distill/sync", json={"source": {"type": "chat", "id": "c1"}})
        assert res.status_code == 502
        # The slot is released after a failure.
        assert api.main._sync_slots.acquire(blocking=False)
        api.main._sync_slots.release()

    def test_sync_distill_answers_503_when_busy(self, api, monkeypatch):
        monkeypatch.setattr(api.main, "_sync_slots", threading.BoundedSemaphore(1))
        api.main._sync_slots.acquire()
        res = api.client.post("/v1/distill/sync", json={"source": {"type": "chat", "id": "c1"}})
        assert res.status_code == 503
        assert res.headers["retry-after"] == "30"

    def test_distill_validates_the_body(self, api):
        res = api.client.post("/v1/distill/sync", json={"source": {"type": "email", "id": "x"}})
        assert res.status_code == 422

    def test_the_202_endpoint_is_gone(self, api):
        res = api.client.post("/v1/distill", json={"source": {"type": "chat", "id": "c1"}})
        assert res.status_code in (404, 405)

    def test_health_and_metrics(self, api):
        assert api.client.get("/health").json() == {"status": "healthy"}
        metrics = api.client.get("/metrics")
        assert metrics.status_code == 200
        assert "distiller_requests_total" in metrics.text

    def test_prompt_registry(self, api):
        listing = api.client.get("/v1/distill/prompts").json()
        assert listing["count"] == len(listing["prompts"]) > 0
        assert api.client.get("/v1/distill/promptset").json()["service"] == "memory-distiller"

        one = api.client.get("/v1/distill/prompts/scoring").json()
        assert one["id"] == "scoring" and one["template"]

        preamble = api.client.get("/v1/distill/prompts/system_preamble/rendered").json()
        scoring = api.client.get("/v1/distill/prompts/scoring/rendered").json()
        assert scoring["rendered"].startswith(preamble["rendered"] + "\n\n")
        assert scoring["rendered_length"] == len(scoring["rendered"])

    @pytest.mark.parametrize(
        "path", ["/v1/distill/prompts/nope", "/v1/distill/prompts/nope/rendered"]
    )
    def test_unknown_prompt_is_404(self, api, path):
        res = api.client.get(path)
        assert res.status_code == 404
        assert res.json()["detail"]["error_code"] == "NOT_FOUND"

    def test_prompt_registry_needs_a_staff_role(self, api):
        api.staff = False
        assert api.client.get("/v1/distill/prompts").status_code == 403
