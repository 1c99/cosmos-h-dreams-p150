"""Accuracy metrics shared by the reference check, the device tests and the gate freezer."""

from __future__ import annotations

import math

import torch


def compare(x: torch.Tensor, golden: torch.Tensor) -> dict:
    """PCC, NRMSE (rmse / std of the golden) and max abs error of `x` against `golden`, in float64."""
    a = x.detach().double().flatten()
    b = golden.detach().double().flatten()
    if a.shape != b.shape:
        raise ValueError(f"shape {tuple(x.shape)} vs golden {tuple(golden.shape)}")
    da, db = a - a.mean(), b - b.mean()
    den = (da.norm() * db.norm()).item()
    pcc = (da @ db).item() / den if den > 0 else math.nan
    rmse = (a - b).pow(2).mean().sqrt().item()
    std = b.std().item()
    return {"pcc": pcc, "nrmse": rmse / std if std > 0 else math.nan, "max_abs": (a - b).abs().max().item()}


def psnr(x: torch.Tensor, golden: torch.Tensor, peak: float = 2.0) -> float:
    """PSNR in dB for pixels in [-1, 1] (peak-to-peak 2)."""
    mse = (x.double() - golden.double()).pow(2).mean().item()
    return math.inf if mse == 0 else 10 * math.log10(peak * peak / mse)
