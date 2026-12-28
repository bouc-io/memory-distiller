"""Shared fixtures for the memory-distiller unit tests.

Nothing here reaches the network: the LLM is a scripted stub, outgoing `requests` calls
are patched per test, and the API's auth dependencies are overridden.
"""

import os
import sys
from typing import Any

import pytest

# The package is the flat repo root; make it importable however pytest is invoked.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

USAGE = {"prompt_tokens": 10, "completion_tokens": 5}


class StubLLM:
    """An LLMClient whose chat() replays scripted results in order.

    Each entry is returned as the result (with USAGE), or raised when it is an
    exception. Every call's messages and keyword arguments are recorded.
    """

    provider = "stub"

    def __init__(self, *results: Any):
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, json_mode=False, think=False):
        self.calls.append({"messages": messages, "json_mode": json_mode, "think": think})
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result, dict(USAGE)


@pytest.fixture
def stub_llm():
    return StubLLM


class FakeResponse:
    """A minimal `requests.Response`: a status code, a JSON body, raise_for_status()."""

    def __init__(self, body: Any = None, status_code: int = 200):
        self._body = body if body is not None else {}
        self.status_code = status_code

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"HTTP {self.status_code}")


@pytest.fixture
def fake_response():
    return FakeResponse


@pytest.fixture
def api(monkeypatch):
    """The FastAPI app with its auth dependencies replaced, and its globals isolated.

    `api.staff` decides whether the caller passes the staff-role gate.
    """
    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    import main

    class Api:
        staff = True

    def staff_gate():
        if not Api.staff:
            raise HTTPException(status_code=403, detail={"error_code": "FORBIDDEN"})
        return "bouc-staff"

    main.app.dependency_overrides[main.require_authenticated] = lambda: "piuser-1"
    main.app.dependency_overrides[main.require_bouc_staff] = staff_gate
    for name, value in {
        "MEMORY_MODE": "distiller",
        "MEMORY_API_URL": "http://memory",
        "AGENT_API_URL": "http://agent",
        "ADMIN_API_URL": None,
    }.items():
        monkeypatch.setattr(main, name, value)

    Api.main = main
    # Not entered as a context manager, so the startup handler (which fails fast on an
    # unconfigured JWT verifier) does not run. Background tasks still finish before
    # each call returns.
    Api.client = TestClient(main.app)
    yield Api
    main.app.dependency_overrides.clear()
