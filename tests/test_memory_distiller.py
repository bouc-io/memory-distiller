"""The distillation pipeline, driven by a scripted LLM.

Segmentation first; then each event is evaluated in one call (combined mode) or in
three (sequential: worthiness, synthesis, scoring). Results are deduplicated and
filtered by the confidence threshold, and token usage is summed across calls.
"""

import pytest
from conftest import USAGE

from memory_distiller import MemoryDistiller
from prompts import PROMPTSET_HASH, get_prompt

LONG = "User: I always drink oat milk in my coffee. " * 5  # past the 150-char guard


def make(stub, **config):
    return MemoryDistiller(stub, config)


def combined(memory, confidence=0.9, **over):
    return {
        "worthy": True,
        "memory": memory,
        "type": "preference",
        "tags": ["coffee"],
        "confidence": confidence,
        "importance": 0.8,
        "justification": "stated",
        **over,
    }


class TestConfig:
    def test_defaults_and_promptset(self, stub_llm):
        d = make(stub_llm())
        assert d.pipeline_mode == "combined"
        assert d.confidence_threshold == 0.5
        assert d.promptset_hash == PROMPTSET_HASH
        assert d.system_preamble == get_prompt("system_preamble")

    def test_llm_messages_carry_preamble_prompt_and_context(self, stub_llm):
        stub = stub_llm([{"text": "e"}])
        make(stub).segment_events("ctx")
        call = stub.calls[0]
        assert call["json_mode"] is True and call["think"] is False
        system, user = call["messages"]
        assert system["content"].startswith(get_prompt("system_preamble"))
        assert system["content"].endswith(get_prompt("segmentation"))
        assert user == {"role": "user", "content": "Context:\nctx"}

    def test_llm_failure_propagates(self, stub_llm):
        with pytest.raises(RuntimeError):
            make(stub_llm(RuntimeError("down"))).segment_events("ctx")


class TestDistill:
    def test_skips_short_context_without_calling_the_llm(self, stub_llm):
        stub = stub_llm()
        memories, stats = make(stub).distill("too short")
        assert memories == []
        assert stats["llm_calls"] == 0 and stats["events_analyzed"] == 0
        assert stub.calls == []

    def test_combined_mode(self, stub_llm):
        stub = stub_llm(
            [{"text": "oat milk"}, {"text": "weather"}, {"text": "oat milk again"}, {"text": "x"}],
            combined("Prefers oat milk"),
            {"worthy": False},
            combined("Prefers oat milk"),  # duplicate content: dropped
            combined("Maybe tea", confidence=0.2),  # below threshold: filtered
        )
        memories, stats = make(stub).distill(LONG, {"run": "r1"})

        assert [m["content"] for m in memories] == ["Prefers oat milk"]
        assert memories[0]["metadata"] == {"run": "r1"}
        assert stats == {
            "events_analyzed": 4,
            "memories_emitted": 1,
            "memories_filtered_low_confidence": 1,
            "prompt_tokens": 50,
            "completion_tokens": 25,
            "total_tokens": 75,
            "llm_calls": 5,
        }

    def test_sequential_mode(self, stub_llm):
        stub = stub_llm(
            {"events": [{"text": "oat milk"}, {"text": "weather"}]},
            {"worthy": True},
            {"memory": "Prefers oat milk", "type": "preference", "tags": ["coffee"]},
            {"confidence": 0.8, "importance": 0.6, "justification": "stated"},
            {"worthy": False},
        )
        memories, stats = make(
            stub, PIPELINE_MODE="sequential", CONFIDENCE_THRESHOLD="0.7"
        ).distill(LONG)

        assert memories == [
            {
                "type": "preference",
                "content": "Prefers oat milk",
                "tags": ["coffee"],
                "metadata": {},
                "confidence": 0.8,
                "importance": 0.6,
                "justification": "stated",
            }
        ]
        assert stats["llm_calls"] == 5
        assert stats["memories_filtered_low_confidence"] == 0

    def test_debug_logging_path(self, stub_llm, caplog):
        caplog.set_level("DEBUG", logger="memory_distiller")
        stub = stub_llm([{"text": "e1"}], {"worthy": False})
        make(stub).distill(LONG)
        assert "Event 1: e1" in caplog.text


class TestSegmentEvents:
    @pytest.mark.parametrize(
        "result, events",
        [
            ([{"text": "a"}], [{"text": "a"}]),
            ({"text": "single"}, [{"text": "single"}]),
            ({"event_type": "x"}, [{"event_type": "x"}]),
            ({"meta": 1, "segments": [{"text": "b"}]}, [{"text": "b"}]),
            ({"meta": 1}, []),
            ("not json", []),
        ],
    )
    def test_shapes(self, stub_llm, result, events):
        got, usage = make(stub_llm(result)).segment_events("ctx")
        assert got == events
        assert usage == USAGE


class TestIsMemoryWorthy:
    def test_empty_text_skips_the_llm(self, stub_llm):
        stub = stub_llm()
        assert make(stub).is_memory_worthy({}) == (
            False,
            {"prompt_tokens": 0, "completion_tokens": 0},
        )
        assert stub.calls == []

    @pytest.mark.parametrize(
        "result, worthy", [({"worthy": True}, True), ({}, False), (["x"], False)]
    )
    def test_answers(self, stub_llm, result, worthy):
        assert make(stub_llm(result)).is_memory_worthy({"text": 42})[0] is worthy


class TestSynthesizeAndScore:
    def test_synthesis_falls_back_to_the_event_text_on_bad_output(self, stub_llm):
        memory, _ = make(stub_llm(["junk"])).synthesize_memory({"text": 7}, None)
        assert memory == {"type": "semantic", "content": "7", "tags": [], "metadata": {}}

    def test_synthesis_coerces_content_and_drops_bad_tags(self, stub_llm):
        memory, _ = make(stub_llm({"memory": 123, "tags": "x"})).synthesize_memory({"text": "t"})
        assert memory["content"] == "123" and memory["tags"] == []

    @pytest.mark.parametrize(
        "result, expected",
        [
            ({"confidence": "0.9", "importance": 0.4, "justification": 5}, (0.9, 0.4, "5")),
            ({"confidence": "high", "importance": None}, (0.5, 0.5, "")),
            ("junk", (0.5, 0.5, "")),
        ],
    )
    def test_scoring(self, stub_llm, result, expected):
        memory, _ = make(stub_llm(result)).score_memory({"content": 99}, {})
        assert (memory["confidence"], memory["importance"], memory["justification"]) == expected


class TestEvaluateEvent:
    def test_empty_text_skips_the_llm(self, stub_llm):
        assert make(stub_llm()).evaluate_event({"text": ""})[0] is None

    @pytest.mark.parametrize("result", [["x"], {"worthy": False}])
    def test_not_a_memory(self, stub_llm, result):
        assert make(stub_llm(result)).evaluate_event({"text": 1})[0] is None

    def test_coerces_every_field(self, stub_llm):
        memory, _ = make(
            stub_llm(
                {
                    "worthy": True,
                    "memory": 5,
                    "tags": "x",
                    "confidence": "bad",
                    "importance": [],
                    "justification": 3,
                }
            )
        ).evaluate_event({"text": "t"}, {"k": "v"})
        assert memory == {
            "type": "semantic",
            "content": "5",
            "tags": [],
            "metadata": {"k": "v"},
            "confidence": 0.5,
            "importance": 0.5,
            "justification": "3",
        }


def test_deduplicate_ignores_surrounding_whitespace(stub_llm):
    d = make(stub_llm())
    out = d.deduplicate([{"content": "a"}, {"content": " a "}, {"content": "b"}, {}])
    assert [m.get("content") for m in out] == ["a", "b", None]
