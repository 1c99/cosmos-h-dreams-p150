"""Precision profiles of the DiT on the p150 (COSMOS_DREAMS_PROFILE). The decoders run bf16 in both."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    weights: str = "bfloat16"       # DiT block matmul weights
    activations: str = "bfloat16"
    fidelity: str = "HiFi4"         # weight matmuls (fp32 accumulation in both); attention, norms and RoPE always HiFi4


PROFILES = {"accurate": Profile(), "fast": Profile(weights="bfloat8_b", fidelity="HiFi2")}
