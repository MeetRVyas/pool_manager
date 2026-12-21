"""Cross-platform timing helpers for evaluation workloads."""

from __future__ import annotations

import asyncio


async def wait_until(deadline: float) -> None:
    """Wait until an absolute event-loop deadline without dispatching early."""
    loop = asyncio.get_running_loop()
    wake = asyncio.Event()

    while loop.time() < deadline:
        timer = loop.call_at(deadline, wake.set)

        try:
            await wake.wait()
        finally:
            timer.cancel()

        wake.clear()
