# LLM Pool Manager

[![PyPI](https://img.shields.io/pypi/v/llm-pool-manager.svg)](https://pypi.org/project/llm-pool-manager/)
[![Python versions](https://img.shields.io/pypi/pyversions/llm-pool-manager.svg)](https://pypi.org/project/llm-pool-manager/)
[![CI](https://github.com/MeetRVyas/pool_manager/actions/workflows/ci.yml/badge.svg)](https://github.com/MeetRVyas/pool_manager/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/pypi/l/llm-pool-manager.svg)](https://github.com/MeetRVyas/pool_manager/blob/main/LICENSE)

### Hit a rate limit? Stop swapping API keys by hand.

Give your app **one LangChain model** backed by multiple models and API keys. The pool picks an available endpoint, tracks configured quotas, and tries another eligible endpoint when a retryable call fails.

**Gemini + OpenAI-compatible APIs · Sync + async · Tools + structured output · Fully typed**

## What happens when you call it?

1. Your app calls `invoke` / `ainvoke` on the pool.
2. The pool selects an eligible model and API key.
3. If an endpoint is available, it calls the provider. On success, you get the normal LangChain response.
4. On a retryable error with budget remaining, the pool goes back to step 2 and prefers endpoints this call has not tried yet.
5. If no endpoint is available, the call waits for capacity within your budget. When capacity reopens, back to step 2. When the budget runs out, you get an error.
6. A non-retryable error, or running out of attempts, is raised to your code.

You choose the model order. The pool handles key selection, cooldowns, and bounded retries. When everything is busy, callers wait fairly within your configured budget—or receive an exhaustion error. A [flow diagram](https://github.com/MeetRVyas/pool_manager/blob/main/docs/architecture.md) is available too.

This is the LLM layer for your project. It does not include web scrapers or acquire API keys for you.

## Get running

Requires Python 3.11 or newer.

```shell
pip install llm-pool-manager
```

**1. Put your keys in the environment** (for example in a `.env` file loaded with [python-dotenv](https://pypi.org/project/python-dotenv/), which is optional and not installed with this package).

```dotenv
GEMINI_API_KEY1=your_first_key
GEMINI_API_KEY2=your_second_key
```

**2. Create `configs/local.yaml`.** Models are tried in preference order; use models enabled for your project.

```yaml
google:
  models: [gemini-3.5-flash-lite, gemini-3.1-flash-lite]
  keys: [GEMINI_API_KEY1, GEMINI_API_KEY2]
```

Key entries are the *names* of environment variables, so no secret ever lives in the config file.

**3. (Recommended) Describe your quotas** in `configs/model_limits.yaml`, so the pool stops sending to an endpoint *before* the provider answers 429. Start from the [example file](https://github.com/MeetRVyas/pool_manager/blob/main/configs/model_limits.yaml) and check it against your actual RPM, TPM, and daily quotas: the checked-in values are example project settings, not universal free-tier limits.

By default (`limits_path="auto"`) the pool reads `configs/model_limits.yaml` **relative to the current working directory**. If it is missing, the pool logs a warning and runs with reactive handling only. Pass `limits_path="path/to/limits.yaml"` to use another file, or `limits_path=None` to disable proactive limits.

**4. Use the pool as your chat model.**

```python
from dotenv import load_dotenv
from pool_manager import get_llm

load_dotenv()
llm = get_llm("configs/local.yaml", max_wait_seconds=10, caller_timeout=45)

response = llm.invoke("Explain this error in one sentence: HTTP 429")
print(response.content)
```

Build the pool once and reuse it. In async code, use `await llm.ainvoke(prompt)`.

## Add another provider

Keep Gemini and Groq in the same `configs/local.yaml`:

```yaml
google:
  models: [gemini-3.5-flash-lite, gemini-3.1-flash-lite]
  keys: [GEMINI_API_KEY1, GEMINI_API_KEY2]

groq:
  base_url: https://api.groq.com/openai/v1
  models: [openai/gpt-oss-20b]
  keys: [GROQ_API_KEY]
```

Add `GROQ_API_KEY=your_groq_key` to your environment. Your Python code stays the same.

With default priority selection, provider blocks and their model lists define preference: Gemini first, then Groq when earlier endpoints are unavailable. Retryable failures prefer eligible endpoints not yet tried.

For Groq and other OpenAI-compatible services, set the provider's `base_url`; omit it for OpenAI's default endpoint. Gemini uses its own client and needs no custom URL. See [Groq's API setup](https://console.groq.com/docs/openai) and choose a [model available to your account](https://console.groq.com/docs/models). Add your actual Groq quotas to `configs/model_limits.yaml` under `groq`; without configured limits, that endpoint relies on reactive rate-limit handling.

## Keep the workflow you already have

| Need | Use |
| --- | --- |
| Tool-calling agents | `llm.bind_tools(tools)` |
| Typed responses | `llm.with_structured_output(schema)` |
| See which endpoints get traffic | `print(llm.usage_report())` |
| More providers or keys | Add provider blocks or key names—[example configuration](https://github.com/MeetRVyas/pool_manager/blob/main/configs/llm_config.example.yaml) |
| Bound waiting and retries | Set `max_wait_seconds`, `max_attempts`, and optional `caller_timeout` |

Model order controls preference. During retries, eligible endpoints the call has not tried get priority over revisiting failed ones.

## Public API

Everything below is importable from `pool_manager` and is covered by the project's [semantic versioning](https://semver.org/):

| Name | Purpose |
| --- | --- |
| `get_llm(config, ...)` | Build the pool from a YAML config and return a chat model |
| `MultiProviderChatLLM` | The LangChain chat model that `get_llm` returns |
| `AllEndpointsExhausted`, `AllAttemptsFailed` | Raised when no endpoint can serve the call in time, or every attempt failed |
| `CallerDeadlineExceeded` | Raised when `caller_timeout` expires |
| `LimitsCatalogue`, `Limits` | Build or inspect rate-limit catalogues in code instead of YAML |
| `CooldownPolicy` | Tune how long an endpoint sits out after each kind of failure |
| `build_endpoints`, `describe_endpoints` | Lower-level construction and inspection |

The library logs under the `pool_manager` logger name. `pool_manager.__version__` holds the installed version.

## Know the boundaries

- **More keys do not always mean more quota.** Use independent project quotas where permitted; the pool does not bypass provider limits.
- **Capacity is finite.** If nothing can become available in time, catch `AllEndpointsExhausted`.
- **Counters live in one pool instance.** They are not persisted or shared across processes. Token accounting uses completed response usage.

## Want to look closer?

The offline test suite needs no API calls and covers sync/async failover and scheduler regressions.

[Evaluation guide](https://github.com/MeetRVyas/pool_manager/blob/main/evals/README.md) · [Caller deadline behavior](https://github.com/MeetRVyas/pool_manager/blob/main/docs/caller_deadlines.md) · [Changelog](https://github.com/MeetRVyas/pool_manager/blob/main/CHANGELOG.md) · [Contributing](https://github.com/MeetRVyas/pool_manager/blob/main/CONTRIBUTING.md)

## License

[MIT](https://github.com/MeetRVyas/pool_manager/blob/main/LICENSE)
