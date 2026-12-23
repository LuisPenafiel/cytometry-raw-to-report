"""SIMULATED comparison of conventional compensation and spectral unmixing.

Conventional: one detector per dye. Spectral: every detector reads every dye, and we
solve for the amounts. The spectra are invented bell curves, not real dyes.
"""
from __future__ import annotations

import numpy as np

DETECTORS = 32
CENTRES = {"Dye 1": 5, "Dye 2": 9, "Dye 3": 10.5, "Dye 4": 20}


def spectra() -> dict[str, np.ndarray]:
    """Relative light per detector, with a tail towards the red. Peak = 1."""
    x = np.arange(DETECTORS)
    out = {}
    for name, centre in CENTRES.items():
        s = np.exp(-0.5 * ((x - centre) / 1.6) ** 2) + 0.35 * np.exp(-0.5 * ((x - centre - 4) / 3.0) ** 2)
        out[name] = s / s.max()
    auto = np.exp(-0.5 * ((x - 7) / 6.0) ** 2)
    out["Autofluorescence"] = auto / auto.max()
    return out


def simulate_cells(n: int = 4000, auto_level: float = 600.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Each cell carries a random set of dyes plus autofluorescence."""
    rng = np.random.default_rng(seed)
    s = spectra()
    dyes = np.array([s[k] for k in CENTRES])
    amount = np.where(rng.random((n, len(CENTRES))) < 0.5, 10 ** rng.normal(3.7, 0.15, (n, len(CENTRES))), 0.0)
    auto = auto_level * rng.lognormal(0, 0.4, n)
    light = amount @ dyes + auto[:, None] * s["Autofluorescence"]
    measured = light + rng.normal(0, 1, light.shape) * np.sqrt(4 * light + 100)
    return amount, measured


def unmix(measured: np.ndarray, with_autofluorescence: bool = True) -> np.ndarray:
    """Least squares over all detectors. Autofluorescence is treated as one more dye."""
    s = spectra()
    names = list(CENTRES) + (["Autofluorescence"] if with_autofluorescence else [])
    matrix = np.array([s[k] for k in names])
    solution, *_ = np.linalg.lstsq(matrix.T, measured.T, rcond=None)
    return solution.T[:, : len(CENTRES)]


def conventional(measured: np.ndarray) -> np.ndarray:
    """Only the peak detector of each dye, then ordinary compensation."""
    s = spectra()
    peak = [int(np.argmax(s[k])) for k in CENTRES]
    spill = np.array([s[k][peak] for k in CENTRES])
    return np.linalg.solve(spill.T, measured[:, peak].T).T


def similarity() -> np.ndarray:
    """Cosine similarity between dyes. Near 1 means they are hard to tell apart."""
    s = np.array([spectra()[k] for k in CENTRES])
    s = s / np.linalg.norm(s, axis=1, keepdims=True)
    return s @ s.T


def error(amount: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """Root mean square error per dye."""
    return np.sqrt(((estimate - amount) ** 2).mean(axis=0))
