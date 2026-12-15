"""Cosmos-H-Dreams (NVIDIA, 2B action-conditioned surgical world model) on a Tenstorrent Blackhole p150."""

__version__ = "0.1.0"
PACKAGE_REPO = "1c99/cosmos-h-dreams-p150"


def __getattr__(name):
    if name == "CosmosHDreams":
        from .api import CosmosHDreams

        return CosmosHDreams
    raise AttributeError(name)
