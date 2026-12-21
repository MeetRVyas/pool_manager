"""LLM Pool Manager: one LangChain chat model backed by many models and API keys.

The pool picks an available endpoint (provider, model, API key), tracks configured
quotas, and fails over to another eligible endpoint when a retryable call fails.

Quick start::

    from pool_manager import get_llm

    llm = get_llm("configs/local.yaml", max_wait_seconds=10)
    print(llm.invoke("Hello").content)

The names below are the supported public API. They are imported lazily, so
``import pool_manager`` stays cheap and does not load the provider SDKs until you
actually use the pool. The submodule paths (``pool_manager.llm``,
``pool_manager.scheduler``, ...) remain importable as well.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import TYPE_CHECKING, Any

try:
    __version__: str = _dist_version("llm-pool-manager")
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled source tree
    __version__ = "0.0.0+unknown"

if TYPE_CHECKING:
    from pool_manager.deadline import CallerDeadlineExceeded
    from pool_manager.endpoint_state import CooldownPolicy
    from pool_manager.limits import Limits, LimitsCatalogue
    from pool_manager.llm import MultiProviderChatLLM, build_endpoints, describe_endpoints, get_llm
    from pool_manager.scheduler import AllAttemptsFailed, AllEndpointsExhausted

# public name -> module that defines it
_EXPORTS: dict[str, str] = {
    "AllAttemptsFailed": "pool_manager.scheduler",
    "AllEndpointsExhausted": "pool_manager.scheduler",
    "CallerDeadlineExceeded": "pool_manager.deadline",
    "CooldownPolicy": "pool_manager.endpoint_state",
    "Limits": "pool_manager.limits",
    "LimitsCatalogue": "pool_manager.limits",
    "MultiProviderChatLLM": "pool_manager.llm",
    "build_endpoints": "pool_manager.llm",
    "describe_endpoints": "pool_manager.llm",
    "get_llm": "pool_manager.llm",
}

# Kept as a literal (not computed from _EXPORTS) so type checkers and IDEs can read it;
# tests/test_public_api.py asserts the two stay in sync.
__all__ = [
    "AllAttemptsFailed",
    "AllEndpointsExhausted",
    "CallerDeadlineExceeded",
    "CooldownPolicy",
    "Limits",
    "LimitsCatalogue",
    "MultiProviderChatLLM",
    "__version__",
    "build_endpoints",
    "describe_endpoints",
    "get_llm",
]


def __getattr__(name: str) -> Any:
    """Resolve public names on first access (PEP 562) and cache them on the module."""
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
