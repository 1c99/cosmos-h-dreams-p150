"""Open the p150 as a 1x1 mesh (tt-metal models/tt_dit modules take a MeshDevice). Worker dispatch: the pinned
18b718f8 tree does not open a p150 with ETH dispatch."""

from __future__ import annotations

import contextlib


@contextlib.contextmanager
def open_p150(l1_small_size: int = 32768, trace_region_size: int = 0):
    import ttnn

    device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=l1_small_size,
                                   trace_region_size=trace_region_size)
    try:
        yield device
    finally:
        ttnn.close_mesh_device(device)
