"""Telemetry: the always-on Prometheus counters, and the OTLP path when it is enabled.

The enabled path is exercised with the exporters, processors and instrumentors
replaced, so nothing is exported and no global instrumentation is left behind.
"""

import sys
import types

import pytest

import telemetry


def sample(name, **labels):
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(name, {**telemetry._LABELS, **labels}) or 0


class TestCounters:
    def test_record_request_and_memories(self):
        before = sample("distiller_requests_total", status="accepted")
        telemetry.record_request("accepted")
        assert sample("distiller_requests_total", status="accepted") == before + 1

        stored = sample("distiller_memories_stored_total", category="fact")
        telemetry.record_memories_stored("fact", 3)
        telemetry.record_memories_stored("fact", 0)
        assert sample("distiller_memories_stored_total", category="fact") == stored + 3

    def test_metrics_response(self):
        body, content_type = telemetry.metrics_response()
        assert b"distiller_requests_total" in body
        assert content_type.startswith("text/plain")


class TestDisabled:
    def test_everything_is_a_noop(self, monkeypatch):
        monkeypatch.setattr(telemetry, "_OTEL_ENABLED", False)
        telemetry.setup_otlp()
        telemetry.instrument_app(object())
        telemetry.instrument_libraries()


@pytest.fixture
def enabled(monkeypatch):
    """OTLP on, with every SDK component that would export or instrument stubbed."""
    monkeypatch.setattr(telemetry, "_OTEL_ENABLED", True)
    calls = []

    def stub(name):
        class Stub:
            def __init__(self, *a, **kw):
                calls.append((name, kw))

            def add_span_processor(self, p):
                calls.append(("add_span_processor", {}))

            def instrument(self, **kw):
                calls.append((f"{name}.instrument", kw))

            @staticmethod
            def instrument_app(app, **kw):
                calls.append((f"{name}.instrument_app", kw))

        return Stub

    from opentelemetry import metrics, trace
    from opentelemetry.exporter.otlp.proto.http import metric_exporter, trace_exporter
    from opentelemetry.instrumentation import fastapi as otel_fastapi
    from opentelemetry.instrumentation import logging as otel_logging
    from opentelemetry.instrumentation import requests as otel_requests
    from opentelemetry.sdk import metrics as sdk_metrics
    from opentelemetry.sdk import trace as sdk_trace
    from opentelemetry.sdk.metrics import export as metrics_export
    from opentelemetry.sdk.trace import export as trace_export

    for module, name in [
        (trace_exporter, "OTLPSpanExporter"),
        (metric_exporter, "OTLPMetricExporter"),
        (sdk_trace, "TracerProvider"),
        (trace_export, "BatchSpanProcessor"),
        (sdk_metrics, "MeterProvider"),
        (metrics_export, "PeriodicExportingMetricReader"),
        (otel_fastapi, "FastAPIInstrumentor"),
        (otel_requests, "RequestsInstrumentor"),
        (otel_logging, "LoggingInstrumentor"),
    ]:
        monkeypatch.setattr(module, name, stub(name))
    monkeypatch.setattr(trace, "set_tracer_provider", lambda p: calls.append(("set_tracer", {})))
    monkeypatch.setattr(metrics, "set_meter_provider", lambda p: calls.append(("set_meter", {})))
    return calls


class TestEnabled:
    def test_setup_otlp_wires_traces_and_metrics(self, enabled):
        telemetry.setup_otlp()
        names = [n for n, _ in enabled]
        for expected in ("OTLPSpanExporter", "add_span_processor", "set_tracer", "set_meter"):
            assert expected in names

    def test_instrument_app_skips_probe_and_scrape_urls(self, enabled):
        telemetry.instrument_app(object())
        assert (
            "FastAPIInstrumentor.instrument_app",
            {"excluded_urls": telemetry.UNTRACED_URLS},
        ) in enabled

    def test_instrument_libraries_keeps_the_log_format(self, enabled):
        telemetry.instrument_libraries()
        assert ("RequestsInstrumentor.instrument", {}) in enabled
        assert (
            "LoggingInstrumentor.instrument",
            {
                "set_logging_format": False,
                "inject_trace_context": True,
                "enable_log_auto_instrumentation": False,
            },
        ) in enabled


class TestRealFastAPIInstrumentation:
    """The real instrumentor on a real app, unstubbed: FastAPI floats while the OTel
    instrumentation stays pinned, so this is what shows an upgrade broke tracing.
    It goes through FastAPI's own TestClient, which the old FastAPI pin broke with
    httpx 0.28. The tracer provider is local and the app is uninstrumented after,
    so no global state is touched.
    """

    def test_traces_routes_and_skips_probe_and_scrape_urls(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        app = FastAPI()

        @app.get("/v1/distill/prompts")
        def prompts():
            return {"ok": True}

        @app.get("/health")
        def health():
            return {"ok": True}

        @app.get("/metrics")
        def metrics():
            return {"ok": True}

        FastAPIInstrumentor.instrument_app(
            app, tracer_provider=provider, excluded_urls=telemetry.UNTRACED_URLS
        )
        try:
            client = TestClient(app)
            for path in ("/v1/distill/prompts", "/health", "/metrics"):
                assert client.get(path).status_code == 200
        finally:
            FastAPIInstrumentor.uninstrument_app(app)

        routes = {
            span.attributes.get("http.route")
            for span in exporter.get_finished_spans()
            if span.attributes
        }
        assert "/v1/distill/prompts" in routes
        assert not routes & {"/health", "/metrics"}


class TestRealLogCorrelation:
    """The real LoggingInstrumentor, through instrument_libraries: log records carry
    the ids main.py's format prints, and no OTel log handler is added. Its defaults
    changed between releases (ids became opt-in, a handler became opt-out), and the
    stubbed tests above cannot see that. Everything instrumented is undone after.
    """

    def test_log_records_carry_the_trace_ids(self, monkeypatch):
        import logging

        from opentelemetry.instrumentation.logging import LoggingInstrumentor
        from opentelemetry.instrumentation.requests import RequestsInstrumentor
        from opentelemetry.sdk.trace import TracerProvider

        monkeypatch.setattr(telemetry, "_OTEL_ENABLED", True)
        records = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record)

        log = logging.getLogger("test-log-correlation")
        log.addHandler(Capture())
        root_handlers = list(logging.getLogger().handlers)
        telemetry.instrument_libraries()
        try:
            assert logging.getLogger().handlers == root_handlers
            with TracerProvider().get_tracer("t").start_as_current_span("s") as span:
                log.warning("inside a span")
            log.warning("outside any span")
        finally:
            LoggingInstrumentor().uninstrument()
            RequestsInstrumentor().uninstrument()

        ctx = span.get_span_context()
        inside, outside = records
        assert inside.otelTraceID == format(ctx.trace_id, "032x")
        assert inside.otelSpanID == format(ctx.span_id, "016x")
        assert outside.otelTraceID == "0"


def test_module_not_shadowed():
    # Guard: the stubs above must not leak a fake `telemetry` into sys.modules.
    assert isinstance(sys.modules["telemetry"], types.ModuleType)
