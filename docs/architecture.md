# How a call flows through the pool

```mermaid
flowchart TD
    App["Your app: invoke / ainvoke"] --> Pool["Select an eligible model and API key"]
    Pool -->|Endpoint available| Call["Call provider"]
    Call -->|Success| Response["Return LangChain response"]
    Call -->|Retryable error, budget remaining| Pool
    Pool -->|No endpoint available| Wait["Wait for capacity within budget"]
    Wait -->|Capacity reopens| Pool
    Wait -->|Budget exhausted| Error["Return error"]
    Call -->|Non-retryable error or attempts exhausted| Error
```

You choose the model order. The pool handles key selection, cooldowns, and bounded retries.
When everything is busy, callers wait fairly within your configured budget (`max_wait_seconds`),
or receive `AllEndpointsExhausted`. `max_attempts` bounds how many endpoints one call tries
(`AllAttemptsFailed`), and the optional `caller_timeout` bounds the caller's total time
(`CallerDeadlineExceeded`; see [caller_deadlines.md](caller_deadlines.md)).

Module map (all under `src/pool_manager/`):

| Module | Responsibility |
| --- | --- |
| `llm.py` | Endpoint construction, the LangChain integration, sync/async failover |
| `scheduler.py` | Select and reserve eligible endpoints, fair bounded waiting, statistics |
| `endpoint_state.py` | Sliding windows, daily counters, cooldowns and per-endpoint health |
| `limits.py` | YAML model-limit catalogue and calendar resets |
| `errors.py` | Classification of wrapped provider errors (retryable or not) |
| `deadline.py` | Optional caller-side total budget |
| `benchmark.py` | Latency, token and cost tracking |
