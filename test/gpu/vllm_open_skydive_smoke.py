"""Explicit hardware qualification, separate from portable CI."""

import asyncio

from examples.open_skydive.backends import open_backend
from examples.open_skydive.sensors import window
from examples.open_skydive.telemetry import VramMonitor


async def run() -> None:
    monitor = VramMonitor()
    with monitor.sampling():
        async with open_backend("vllm") as backend:
            async with backend.sequence("probe") as seq:
                for i in range(3):
                    prepared = await backend.prepare_media(window(0, i, video=i > 0))
                    assert 0 < prepared.visual_tokens < prepared.media_positions
                    if i:
                        await seq.rebase(anchor=prepared, preserve_route_state=i == 1)
                    else:
                        await seq.append_prepared(prepared)
                    unit = await seq.advance(max_new_tokens=2)
                    print(unit, flush=True)
                    assert (await seq.trajectory())[0] == int(i == 1)
                    assert monitor.check_vram_budget() > 0
    print(f"Peak {monitor.peak_mib} MiB")


if __name__ == "__main__":
    asyncio.run(run())
