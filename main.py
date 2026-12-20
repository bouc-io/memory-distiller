import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from typing import Any

import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from requests.exceptions import ConnectTimeout, ReadTimeout, RequestException

import telemetry
from assignment_config_client import create_llm_client_from_config, fetch_assignment_config
from auth import (
    assert_verification_configured,
    require_authenticated,
    require_bouc_staff,
)
from memory_distiller import MemoryDistiller
from models import DistillRequest, MemoryObject
from prompts import (
    PROMPTS,
    PROMPTSET_HASH,
    PROMPTSET_VERSION,
    get_prompt,
    list_prompts,
    promptset_summary,
)

# Load environment variables
load_dotenv()

# Configure OpenTelemetry (OTLP traces + metrics) before the app handles traffic.
# No-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set. See telemetry.py.
telemetry.setup_otlp()

# Configure Logging
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
VERIFY_SSL = os.getenv("VERIFY_SSL", "true").lower() == "true"
# Concurrent POST /v1/distill/sync runs. Each holds a threadpool worker and an LLM call
# for its whole duration; past this the endpoint answers 503 + Retry-After and the
# caller (agent-api-server's distill job) retries with backoff.
DISTILL_SYNC_CONCURRENCY = max(1, int(os.getenv("DISTILL_SYNC_CONCURRENCY", "2")))

# trace_id comes from the OTel logging instrumentation (telemetry.instrument_libraries);
# the defaults keep the format valid when tracing is off (local dev, tests).
_log_handler = logging.StreamHandler()
_log_handler.setFormatter(
    logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - trace_id=%(otelTraceID)s - %(message)s",
        defaults={"otelTraceID": "0", "otelSpanID": "0"},
    )
)
logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    handlers=[_log_handler],
)
logger = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup checks and logging before the app serves; nothing to do at shutdown."""
    # Fail fast rather than serving with a verifier that cannot verify. The only
    # alternatives for an unconfigured verifier are rejecting every request or
    # trusting every request, and the second one is the hole this closes.
    assert_verification_configured()
    logger.info("Starting Memory Distiller Service V1.5")
    logger.info(f"Debug Mode: {DEBUG}")
    logger.info(f"Memory Mode: {MEMORY_MODE}")
    logger.info(f"Pipeline Mode: {DISTILLER_CONFIG['PIPELINE_MODE']}")
    logger.info(f"Admin API URL: {ADMIN_API_URL or '(not set — using env-var Ollama fallback)'}")
    logger.info(f"Memory API URL: {MEMORY_API_URL}")
    logger.info(f"Agent API URL: {AGENT_API_URL}")
    yield


app = FastAPI(title="Memory Distiller API", lifespan=lifespan)
# Auto-instrument FastAPI request handling for traces (no-op unless OTLP enabled).
telemetry.instrument_app(app)
# Outgoing requests calls and log trace ids (Phase 12, no-op unless OTLP enabled).
telemetry.instrument_libraries()

# Initialize Distiller
GLOBAL_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "60"))

# Non-LLM distiller configuration (pipeline behaviour, prompts, thresholds).
# LLM client is resolved per-request from the assignment config endpoint.
DISTILLER_CONFIG = {
    "CONFIDENCE_THRESHOLD": os.getenv("CONFIDENCE_THRESHOLD", "0.5"),
    "PIPELINE_MODE": os.getenv("PIPELINE_MODE", "combined"),
}

# Admin API URL for LLM assignment config resolution (GAP 6)
ADMIN_API_URL = os.getenv("ADMIN_API_URL")

# Prompt text is not configurable at runtime: it comes from prompts/*.md via the registry,
# so the reported hash always describes what actually ran. The PROMPT_* env overrides that
# used to be honoured here were removed for that reason.
logger.info(f"Promptset {PROMPTSET_VERSION} ({PROMPTSET_HASH[:12]}) — {len(PROMPTS)} units")

MEMORY_API_URL = os.getenv("MEMORY_API_URL")
AGENT_API_URL = os.getenv("AGENT_API_URL")

# Memory processing mode:
#   off                — skip everything; no memories written
#   distiller          — LLM distillation only (default, existing behaviour)
#   neuralese          — raw segment embedding only; no LLM distillation call
#   neuralese-distiller — both paths run in sequence
MEMORY_MODE = os.getenv("MEMORY_MODE", "distiller")


def map_importance(score: float) -> str:
    """Maps 0.0-1.0 score to critical|high|medium|low"""
    if score >= 0.9:
        return "critical"
    if score >= 0.7:
        return "high"
    if score >= 0.4:
        return "medium"
    return "low"


def map_category(mem_type: str) -> str:
    """Maps distiller type to Memory API category"""
    # Distiller types: semantic, episodic, procedural, personal, preference
    # Memory API categories: persona, preference, fact, context, instruction
    mapping = {
        "semantic": "fact",
        "episodic": "context",
        "procedural": "instruction",
        "personal": "persona",
        "preference": "preference",
    }
    return mapping.get(mem_type, "fact")  # Default to fact


def fetch_transcript(source_type: str, source_id: str, auth_token: str | None = None) -> str:
    try:
        url = ""
        # Both source types are served by agent-api-server: it took over /v1/chats when
        # chatbot-api-server was retired, so one base URL covers both.
        if source_type == "chat":
            if not AGENT_API_URL:
                raise ValueError("AGENT_API_URL is not configured.")
            url = f"{AGENT_API_URL}/v1/chats/{source_id}/messages"
        elif source_type == "agent":
            if not AGENT_API_URL:
                raise ValueError("AGENT_API_URL is not configured.")
            url = f"{AGENT_API_URL}/v1/assignments/{source_id}/messages"
        else:
            raise ValueError(f"Unknown source type: {source_type}")

        logger.info(f"Fetching transcript from {url}")

        headers = {}
        if auth_token:
            headers["Authorization"] = auth_token

        response = requests.get(
            url, params={"limit": 100}, headers=headers, timeout=GLOBAL_TIMEOUT, verify=VERIFY_SSL
        )  # limit 100 as reasonable default
        response.raise_for_status()
        data = response.json()

        messages = data.get("data", [])
        # Sort by creation time if not sorted
        # messages.sort(key=lambda x: x['created_at'])

        transcript_lines = []
        for msg in messages:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []

            if content:
                transcript_lines.append(f"{role}: {content}")
            for tc in tool_calls:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                name = fn.get("name", "")
                args = fn.get("arguments", "")
                if name:
                    transcript_lines.append(f"{role} [tool_call]: {name}({args})")

        return "\n".join(transcript_lines)

    except ReadTimeout as e:
        logger.error("Source API request timed out")
        raise HTTPException(
            status_code=504,
            detail={
                "error_code": "SOURCE_TIMEOUT",
                "message": "Timed out fetching transcript from source API.",
            },
        ) from e
    except ConnectTimeout as e:
        logger.error("Source API connection timed out")
        raise HTTPException(
            status_code=504,
            detail={
                "error_code": "SOURCE_TIMEOUT",
                "message": "Timed out connecting to source API.",
            },
        ) from e
    except RequestException as e:
        logger.error(f"Source API request failed: {e}")
        raise HTTPException(
            status_code=502,
            detail={
                "error_code": "SOURCE_ERROR",
                "message": f"Failed to fetch transcript from source API: {str(e)}",
            },
        ) from e
    except Exception as e:
        logger.error(f"Failed to fetch transcript: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error_code": "INTERNAL_ERROR",
                "message": f"Unexpected error fetching transcript: {str(e)}",
            },
        ) from e


def post_memories_to_api(
    memories: list[MemoryObject],
    source_metadata: dict[str, Any],
    distillation_model: str,
    auth_token: str | None = None,
):
    """
    Synchronous (requests library). Returns (stored, failed): a failed post is logged
    and the rest still go out, and the sync endpoint fails the run on any failure so
    the caller retries (memory-api's write-time dedup absorbs the ones already stored).
    """
    if not MEMORY_API_URL:
        logger.info("No MEMORY_API_URL configured. Skipping post to API.")
        return 0, 0
    stored = failed = 0

    target_url = f"{MEMORY_API_URL}/v1/memories"

    headers = {}
    if auth_token:
        headers["Authorization"] = auth_token

    for mem in memories:
        payload = {
            "content": mem.content,
            "category": map_category(mem.type),
            "importance": map_importance(mem.importance),
            "tags": mem.tags,
            "source": "inferred",
            "distillation_model": distillation_model,
            "metadata": {
                "source_type": "inferred",
                "distilled_from_source": True,
                "confidence": mem.confidence,
                "justification": mem.justification,
                **source_metadata,
            },
        }

        try:
            logger.debug(f"Posting memory to {target_url}: {payload}")
            response = requests.post(
                target_url, json=payload, headers=headers, timeout=GLOBAL_TIMEOUT, verify=VERIFY_SSL
            )
            response.raise_for_status()
            logger.info("Successfully posted memory to API.")
            telemetry.record_memories_stored(map_category(mem.type))
            stored += 1
        except Exception as e:
            logger.error(f"Failed to post memory to API: {e}")
            failed += 1
    return stored, failed


def segment_transcript(transcript: str, chunk_size: int = 600) -> list[str]:
    """
    Split a raw transcript into ~150-token semantic chunks (approx 600 chars)
    by sentence boundaries. Used by the neuralese path.
    Filters out chunks shorter than 50 chars (too small to embed meaningfully).
    """
    sentences = re.split(r"(?<=[.!?])\s+", transcript.strip())
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 <= chunk_size:
            current = (current + " " + sentence).strip() if current else sentence
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) >= 50]


def post_neuralese_chunks_to_api(
    chunks: list[str], source_metadata: dict[str, Any], auth_token: str | None = None
):
    """
    Posts raw transcript segments (neuralese memories) to the Memory API.
    The memory-api-server generates embeddings from the raw text, storing them
    as memory_type='neuralese' with session_shared=True so they are available
    across sessions for the same user/org.
    """
    if not MEMORY_API_URL:
        logger.info("No MEMORY_API_URL configured. Skipping neuralese chunk upload.")
        return 0, 0
    stored = failed = 0

    target_url = f"{MEMORY_API_URL}/v1/memories"
    headers = {}
    if auth_token:
        headers["Authorization"] = auth_token

    for chunk in chunks:
        payload = {
            "content": chunk,
            "category": "context",
            "importance": "low",
            "tags": ["neuralese", "raw-segment"],
            "source": "inferred",
            "memory_type": "neuralese",
            "session_shared": True,
            "metadata": {"neuralese": True, "raw_segment": True, **source_metadata},
        }
        try:
            response = requests.post(
                target_url, json=payload, headers=headers, timeout=GLOBAL_TIMEOUT, verify=VERIFY_SSL
            )
            response.raise_for_status()
            logger.info("Successfully posted neuralese chunk to API.")
            stored += 1
        except Exception as e:
            logger.error(f"Failed to post neuralese chunk to API: {e}")
            failed += 1
    return stored, failed


class DistillationIncomplete(Exception):
    """Some memories or segments could not be stored; the run should be retried."""


def _distill(request: DistillRequest, authorization: str | None) -> dict[str, Any]:
    """
    The pipeline, raising on failure. Branches on MEMORY_MODE:
      off                — return immediately, no memories written
      distiller          — LLM distillation pipeline only (existing behaviour)
      neuralese          — raw segment embedding only (no LLM distillation call)
      neuralese-distiller — both paths run in sequence

    Returns {"status": "completed" | "skipped", ...counts}. Raises when the context
    cannot be fetched, the LLM fails, or any memory/segment could not be stored.
    Both callers run it in FastAPI's threadpool, so it never blocks the event loop.
    """
    stored = failed = chunks_stored = chunks_failed = 0
    # ── Short-circuit for "off" mode ──────────────────────────────────────
    if MEMORY_MODE == "off":
        logger.info(f"MEMORY_MODE=off — skipping distillation for source {request.source.id}")
        return {"status": "skipped", "reason": "memory_mode_off"}

    # ── Fetch / validate context ──────────────────────────────────────────
    context_text = ""
    if request.context and request.context.text:
        context_text = request.context.text
    else:
        logger.info("Context text missing, fetching from source...")
        context_text = fetch_transcript(request.source.type, request.source.id, authorization)
        logger.info(f"Fetched {len(context_text)} chars of context.")

        # Skip if only the user's initial request was fetched (no agent response present)
        non_user_lines = [
            line for line in context_text.splitlines() if not line.startswith("User:")
        ]
        if not non_user_lines:
            logger.warning(
                f"Context for {request.source.id} has no agent response — skipping distillation."
            )
            return {"status": "skipped", "reason": "no_agent_response"}

    if not context_text:
        logger.error(f"No context available for distillation of source {request.source.id}")
        return {"status": "skipped", "reason": "no_context"}

    # ── Distiller path ────────────────────────────────────────────────────
    if MEMORY_MODE in ("distiller", "neuralese-distiller"):
        # Resolve LLM provider from admin assignment config (org → global override chain).
        # Falls back to env-var OllamaLLMClient (internal bouc.io Ollama) on any failure.
        llm_config = fetch_assignment_config("memory_distiller", authorization, ADMIN_API_URL)
        llm_client = create_llm_client_from_config(llm_config, auth_header=authorization)
        logger.info(
            f"LLM client resolved: provider={getattr(llm_client, 'provider', type(llm_client).__name__)}"
        )

        distiller = MemoryDistiller(llm_client, DISTILLER_CONFIG)
        raw_memories, raw_stats = distiller.distill(context_text, request.metadata)

        memories = [
            MemoryObject(
                type=m.get("type", "semantic"),
                content=m.get("content", ""),
                confidence=m.get("confidence", 0.0),
                importance=m.get("importance", 0.0),
                tags=m.get("tags", []),
                justification=m.get("justification"),
            )
            for m in raw_memories
        ]

        if request.options and request.options.max_memories:
            memories = memories[: request.options.max_memories]

        logger.info(
            f"Distillation complete for source {request.source.id}: "
            f"{len(memories)} memories emitted, {raw_stats.get('llm_calls', 0)} LLM calls"
        )

        model_name = (
            llm_config.get("model") if llm_config else os.getenv("OLLAMA_MODEL", "ministral-3:3b")
        )
        stored, failed = post_memories_to_api(memories, request.metadata, model_name, authorization)

    # ── Neuralese path (new) ──────────────────────────────────────────────
    if MEMORY_MODE in ("neuralese", "neuralese-distiller"):
        chunks = segment_transcript(context_text)
        logger.info(
            f"Neuralese segmentation for source {request.source.id}: "
            f"{len(chunks)} chunks from {len(context_text)} chars"
        )
        chunks_stored, chunks_failed = post_neuralese_chunks_to_api(
            chunks, request.metadata, authorization
        )

    if failed or chunks_failed:
        raise DistillationIncomplete(
            f"{failed} memories and {chunks_failed} segments could not be stored"
        )
    return {
        "status": "completed",
        "memories_stored": stored,
        "segments_stored": chunks_stored,
    }


_sync_slots = threading.BoundedSemaphore(DISTILL_SYNC_CONCURRENCY)


@app.post("/v1/distill/sync")
def distill_sync_endpoint(
    request: DistillRequest,
    authorization: str | None = Header(None),
    caller: str = Depends(require_authenticated),
):
    """
    The only distill endpoint. agent-api-server calls it from a durable job (BullMQ,
    retried with backoff); the fire-and-forget POST /v1/distill that answered 202 is
    gone, because a restart lost what it had accepted and no one knew.

    Runs the pipeline inside the request and answers with its outcome, so the caller
    knows whether to retry: 200 completed (or skipped, nothing to store), 503 with
    Retry-After when every slot is busy, 502 when a step failed. A plain `def`, so
    FastAPI runs it in its threadpool and the event loop keeps serving /health.
    """
    if not _sync_slots.acquire(blocking=False):
        telemetry.record_request("rejected_busy")
        raise HTTPException(
            status_code=503,
            detail="Distillation capacity exhausted, retry later",
            headers={"Retry-After": "30"},
        )
    try:
        logger.info(f"Running sync distillation from {caller} for source {request.source.id}")
        result = _distill(request, authorization)
    except Exception as exc:
        logger.exception(f"Sync distillation failed for source {request.source.id}")
        telemetry.record_request("failed")
        detail = exc.detail if isinstance(exc, HTTPException) else "Distillation failed"
        raise HTTPException(status_code=502, detail=detail) from exc
    finally:
        _sync_slots.release()

    if result["status"] == "completed":
        telemetry.record_request("completed")
    return {"source_id": str(request.source.id), **result}


@app.get("/health")
async def health_check():
    # async on purpose: a sync handler would queue behind long distillations in the
    # threadpool, and the probes would then fail a pod that is only busy.
    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# Prompt registry (read-only, bouc.io staff roles only).
#
# Paths nest under /v1/distill, which the api.* host already routes to this service, so
# exposing them needs no Istio or oauth2-proxy change. No conflict with the distill
# endpoint: that is POST /v1/distill/sync, these are GETs on other paths.
#
# Git is the only write path: prompt text comes from prompts/*.md, so a promptset hash
# always maps to exactly one commit. Nothing here can change a prompt.
# ---------------------------------------------------------------------------


@app.get("/v1/distill/prompts")
def list_prompts_endpoint(_user: str = Depends(require_bouc_staff)) -> dict:
    """Every prompt with its version and hash."""
    prompts = list_prompts()
    return {
        "promptset_version": PROMPTSET_VERSION,
        "promptset_hash": PROMPTSET_HASH,
        "count": len(prompts),
        "prompts": prompts,
    }


@app.get("/v1/distill/promptset")
def promptset_endpoint(_user: str = Depends(require_bouc_staff)) -> dict:
    """Version handle to record alongside eval results."""
    return promptset_summary({"service": "memory-distiller"})


@app.get("/v1/distill/prompts/{prompt_id}")
def get_prompt_endpoint(prompt_id: str, _user: str = Depends(require_bouc_staff)) -> dict:
    """One prompt's template and metadata."""
    if prompt_id not in PROMPTS:
        raise HTTPException(
            status_code=404,
            detail={
                "error_code": "NOT_FOUND",
                "message": f"Unknown prompt id: {prompt_id}",
            },
        )
    entry = PROMPTS[prompt_id]
    return {
        "id": prompt_id,
        "title": entry["meta"]["title"],
        "version": entry["meta"]["version"],
        "stage": entry["meta"]["stage"],
        "role": entry["meta"]["role"],
        "hash": entry["hash"],
        "note": entry["meta"].get("note"),
        "template": entry["template"],
        "promptset_version": PROMPTSET_VERSION,
        "promptset_hash": PROMPTSET_HASH,
    }


@app.get("/v1/distill/prompts/{prompt_id}/rendered")
def rendered_prompt_endpoint(prompt_id: str, _user: str = Depends(require_bouc_staff)) -> dict:
    """
    The system message this stage actually sends: the shared preamble plus the stage prompt,
    joined exactly as MemoryDistiller._call_llm does.
    """
    if prompt_id not in PROMPTS:
        raise HTTPException(
            status_code=404,
            detail={
                "error_code": "NOT_FOUND",
                "message": f"Unknown prompt id: {prompt_id}",
            },
        )
    if prompt_id == "system_preamble":
        rendered = get_prompt("system_preamble")
    else:
        rendered = f"{get_prompt('system_preamble')}\n\n{get_prompt(prompt_id)}"
    return {
        "id": prompt_id,
        "promptset_version": PROMPTSET_VERSION,
        "promptset_hash": PROMPTSET_HASH,
        "rendered": rendered,
        "rendered_length": len(rendered),
    }


@app.get("/metrics")
def metrics():
    """Prometheus scrape endpoint (direct-scrape path; see telemetry.py)."""
    body, content_type = telemetry.metrics_response()
    return Response(content=body, media_type=content_type)
