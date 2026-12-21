"""BenchmarkTracker: aggregation, optional cost estimates, and Markdown rendering."""

from __future__ import annotations

import threading

import pytest

from pool_manager.benchmark import BenchmarkTracker, CallRecord, get_tracker, render_markdown, reset_tracker

PRICING = """\
# Prices in USD — the em dash here guards the UTF-8 read (it breaks under a cp1252 default)
priced-model:
  input_per_1m: 1.0
  output_per_1m: 2.0
half-priced-model:
  input_per_1m: 1.0
"""


def rec(**overrides) -> CallRecord:
    fields = {
        "phase": "extract",
        "provider": "google",
        "model": "priced-model",
        "latency_s": 1.0,
        "input_tokens": 1_000_000,
        "output_tokens": 500_000,
        "endpoint_id": "google:priced-model:KEY_1",
    }
    fields.update(overrides)
    return CallRecord(**fields)


@pytest.fixture
def pricing_file(tmp_path):
    path = tmp_path / "pricing.yaml"
    path.write_text(PRICING, encoding="utf-8")
    return path


def test_empty_tracker_summary(tmp_path):
    summary = BenchmarkTracker(tmp_path / "missing.yaml").summary()
    assert summary == {
        "total_calls": 0,
        "total_estimated_cost_usd": None,
        "by_phase": {},
        "by_endpoint": {},
        "by_key": {},
    }


def test_calls_are_grouped_by_phase_endpoint_and_key(tmp_path):
    tracker = BenchmarkTracker(tmp_path / "missing.yaml")
    tracker.record(rec(phase="a", latency_s=1.0))
    tracker.record(rec(phase="a", latency_s=3.0))
    tracker.record(rec(phase="b", model="other", endpoint_id="google:other:KEY_2", latency_s=2.0))

    summary = tracker.summary()
    assert summary["total_calls"] == 3
    assert summary["by_phase"]["a"]["call_count"] == 2
    assert summary["by_phase"]["a"]["avg_latency_s"] == 2.0
    assert summary["by_phase"]["a"]["total_input_tokens"] == 2_000_000
    assert set(summary["by_endpoint"]) == {"google:priced-model", "google:other"}
    assert set(summary["by_key"]) == {"google:priced-model:KEY_1", "google:other:KEY_2"}


def test_records_without_an_endpoint_id_are_not_listed_by_key(tmp_path):
    tracker = BenchmarkTracker(tmp_path / "missing.yaml")
    tracker.record(rec(endpoint_id=None))
    assert tracker.summary()["by_key"] == {}


def test_token_totals_are_unknown_until_a_call_reports_usage(tmp_path):
    tracker = BenchmarkTracker(tmp_path / "missing.yaml")
    tracker.record(rec(input_tokens=None, output_tokens=None))
    phase = tracker.summary()["by_phase"]["extract"]
    assert phase["total_input_tokens"] is None
    assert phase["total_output_tokens"] is None

    tracker.record(rec(input_tokens=10, output_tokens=5))
    phase = tracker.summary()["by_phase"]["extract"]
    assert (phase["call_count"], phase["total_input_tokens"], phase["total_output_tokens"]) == (2, 10, 5)


def test_cost_is_estimated_from_the_pricing_file(pricing_file):
    tracker = BenchmarkTracker(pricing_file)
    tracker.record(rec())  # 1M in * $1 + 0.5M out * $2 = $2

    summary = tracker.summary()
    assert summary["by_endpoint"]["google:priced-model"]["estimated_cost_usd"] == 2.0
    assert summary["total_estimated_cost_usd"] == 2.0


def test_cost_is_unknown_without_complete_pricing(pricing_file):
    tracker = BenchmarkTracker(pricing_file)
    tracker.record(rec(model="half-priced-model"))  # missing output_per_1m
    tracker.record(rec(model="unpriced-model"))  # not in the file

    summary = tracker.summary()
    assert summary["by_endpoint"]["google:half-priced-model"]["estimated_cost_usd"] is None
    assert summary["by_endpoint"]["google:unpriced-model"]["estimated_cost_usd"] is None
    assert summary["total_estimated_cost_usd"] is None


def test_cost_is_unknown_when_no_tokens_were_reported(pricing_file):
    tracker = BenchmarkTracker(pricing_file)
    tracker.record(rec(input_tokens=None, output_tokens=None))
    assert tracker.summary()["total_estimated_cost_usd"] is None


@pytest.mark.parametrize("content", [": : not yaml [", "- just\n- a list\n", ""])
def test_malformed_or_empty_pricing_never_breaks_tracking(tmp_path, content):
    path = tmp_path / "pricing.yaml"
    path.write_text(content, encoding="utf-8")
    tracker = BenchmarkTracker(path)
    tracker.record(rec())
    assert tracker.summary()["total_estimated_cost_usd"] is None


@pytest.mark.parametrize(
    "entry",
    ["priced-model: 5", "priced-model: [1, 2]", "priced-model: {input_per_1m: cheap, output_per_1m: 2}"],
)
def test_unusable_model_pricing_entries_report_unknown_cost(tmp_path, entry):
    path = tmp_path / "pricing.yaml"
    path.write_text(entry + "\n", encoding="utf-8")
    tracker = BenchmarkTracker(path)
    tracker.record(rec())
    assert tracker.summary()["total_estimated_cost_usd"] is None


def test_recording_is_thread_safe(tmp_path):
    tracker = BenchmarkTracker(tmp_path / "missing.yaml")

    def worker():
        for _ in range(200):
            tracker.record(rec(input_tokens=1, output_tokens=1))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = tracker.summary()
    assert summary["total_calls"] == 1600
    assert summary["by_phase"]["extract"]["total_input_tokens"] == 1600


def test_render_markdown_with_costs(pricing_file):
    tracker = BenchmarkTracker(pricing_file)
    tracker.record(rec(phase="extract"))
    text = render_markdown(tracker.summary())

    assert text.startswith("# Benchmark Report\n")
    assert "Total LLM calls: 1" in text
    assert "Total estimated cost: $2.0" in text
    assert "**extract** — 1 calls" in text
    assert "1000000 in / 500000 out tokens" in text
    assert "**google:priced-model** — 1 calls" in text
    assert "cost $2.0" in text
    assert "## By API Key (endpoint)" in text
    assert text.endswith("\n")


def test_render_markdown_without_pricing_or_keys(tmp_path):
    tracker = BenchmarkTracker(tmp_path / "missing.yaml")
    tracker.record(rec(endpoint_id=None, input_tokens=None, output_tokens=None))
    text = render_markdown(tracker.summary())

    assert "Total estimated cost: n/a" in text
    assert "cost n/a" in text
    assert "tokens" not in text.split("## By Endpoint")[0]
    assert "By API Key" not in text


def test_global_tracker_is_shared_until_reset(tmp_path):
    first = reset_tracker(tmp_path / "missing.yaml")
    assert get_tracker() is first
    first.record(rec())

    second = reset_tracker(tmp_path / "missing.yaml")
    assert second is not first
    assert get_tracker() is second
    assert second.summary()["total_calls"] == 0
