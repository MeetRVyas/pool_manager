# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-18

First release as an installable package on PyPI (`pip install llm-pool-manager`).

### Added

- Pool of LLM endpoints (provider × model × API key) exposed as a single LangChain
  chat model, `MultiProviderChatLLM`, built with `get_llm()`. Gemini and
  OpenAI-compatible providers are supported, with sync and async invocation,
  `bind_tools()` and `with_structured_output()`.
- Proactive rate limiting from a YAML limits catalogue (RPM, TPM and RPD, with
  `rolling`, `midnight_pt` or `midnight_utc` daily resets and an optional safety margin),
  plus reactive cooldowns when a provider answers 429 or a quota error.
- Bounded failover: retryable failures move to another eligible endpoint, non-retryable
  errors are raised untouched, and `max_attempts` / `max_wait_seconds` bound the work.
- Fair, first-in-first-out waiting when every endpoint is busy; `AllEndpointsExhausted`
  when capacity cannot open within the budget.
- Optional `caller_timeout` (`CallerDeadlineExceeded`) as a total budget independent of
  provider health.
- Observability: `usage_report()`, `stats()` and a benchmark tracker with token and
  cost accounting.
- Top-level public API (`from pool_manager import get_llm, ...`) resolved lazily, and a
  `pool_manager.__version__` attribute.
- PEP 561 type information (`py.typed`); the package passes `mypy --strict`.

### Changed

- Moved to a `src/` layout and a `pyproject.toml` build (Hatchling) in place of
  `requirements.txt`. Requires Python 3.11 or newer.
- The offline evaluation harness (`evals/`) stays in the repository and in the source
  distribution but is not installed with the wheel.

## [Unreleased]

## [1.0.1] - 2026-12-22

### Fixed

- Made asynchronous evaluation timing robust across platforms by using deadline-based waits instead of relying on the precision of short `asyncio.sleep()` calls.
- Fixed early dispatch of simulated requests when event-loop timers fire before their scheduled arrival deadlines.
- Fixed mocked HTTP response delays in the asynchronous concurrency audit to respect their configured minimum duration.

## [Unreleased]

## [1.0.2] - 2026-12-22

### Packaging

- Rebuilt and republished the package with fresh distribution artifacts.
- No changes to the public API or library runtime behavior compared with 1.0.1.

[Unreleased]: https://github.com/MeetRVyas/pool_manager/compare/v1.0.2...HEAD
[1.0.2]: https://github.com/MeetRVyas/pool_manager/compare/v1.0.0...v1.0.2
[1.0.1]: https://github.com/MeetRVyas/pool_manager/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/MeetRVyas/pool_manager/releases/tag/v1.0.0
