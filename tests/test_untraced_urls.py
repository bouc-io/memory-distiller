"""Probe and scrape paths are excluded from FastAPI tracing; real routes are not."""

import pytest
from opentelemetry.util.http import parse_excluded_urls

from telemetry import UNTRACED_URLS

EXCLUDED = parse_excluded_urls(UNTRACED_URLS)


@pytest.mark.parametrize(
    "url",
    ["http://d:8000/health", "http://d:8000/health/", "http://d:8000/metrics"],
)
def test_probe_and_scrape_paths_are_not_traced(url):
    assert EXCLUDED.url_disabled(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://d:8000/v1/distill",
        "http://d:8000/v1/distill/prompts",
        "http://d:8000/healthcheck",
        "http://d:8000/metrics.json",
    ],
)
def test_other_paths_are_traced(url):
    assert not EXCLUDED.url_disabled(url)
