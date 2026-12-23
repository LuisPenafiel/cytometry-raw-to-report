"""SIMULATED lymphoid screening tube, to practise gating of a suspected B-cell clone.

The marker/dye layout follows the published EuroFlow LST (van Dongen et al.,
Leukemia 2012, doi:10.1038/leu.2012.120), where several dyes carry two markers.
The cells are invented: intensities are plausible, not measured. Do not use them, or the
limits below, to judge a patient.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .gating import valley
from .io import Tube, prepare

DYES = {
    "PacB": "CD20 / CD4",
    "PacO": "CD45",
    "FITC": "CD8 / Lambda",
    "PE": "CD56 / Kappa",
    "PerCP": "CD5",
    "PECy7": "CD19 / TCRgd",
    "APC": "CD3",
    "APCH7": "CD38",
}

# Typical signal per dye: 0 negative, 1 dim, 2 positive, 3 bright; then FSC and SSC.
#                  PacB PacO FITC PE  PerCP PECy7 APC APCH7   FSC   SSC
PROFILES = {
    "T CD4":       (2.0, 3.0, 0.0, 0.0, 2.6, 0.0, 2.5, 0.8, 0.36, 0.12),
    "T CD8":       (0.0, 3.0, 2.6, 0.0, 2.5, 0.0, 2.5, 0.8, 0.36, 0.13),
    "T gamma-delta": (0.0, 3.0, 0.3, 0.0, 2.0, 1.8, 2.9, 0.8, 0.36, 0.13),
    "NK":          (0.0, 2.9, 0.6, 1.9, 0.0, 0.0, 0.0, 1.6, 0.38, 0.14),
    "B kappa":     (2.9, 2.8, 0.0, 2.0, 0.0, 2.1, 0.0, 1.0, 0.35, 0.12),
    "B lambda":    (2.9, 2.8, 2.0, 0.0, 0.0, 2.1, 0.0, 1.0, 0.35, 0.12),
    "B CD5+ kappa":  (2.8, 2.8, 0.0, 1.9, 1.5, 2.1, 0.0, 1.0, 0.35, 0.12),
    "B CD5+ lambda": (2.8, 2.8, 1.9, 0.0, 1.5, 2.1, 0.0, 1.0, 0.35, 0.12),
    "Clone kappa":   (1.4, 2.7, 0.0, 1.2, 1.9, 1.9, 0.0, 0.7, 0.33, 0.11),
    "Clone lambda":  (1.4, 2.7, 1.2, 0.0, 1.9, 1.9, 0.0, 0.7, 0.33, 0.11),
    "Monocytes":   (0.9, 2.5, 0.2, 0.2, 0.0, 0.2, 0.0, 1.8, 0.50, 0.32),
    "Granulocytes": (0.1, 1.7, 0.2, 0.2, 0.0, 0.1, 0.0, 0.7, 0.55, 0.62),
}
LEVEL = {0: 60.0, 1: 900.0, 2: 9000.0, 3: 60000.0}

SPILL = np.array(
    [  # PacB  PacO  FITC   PE   PerCP PECy7  APC  APCH7     (rows: dye, columns: detector)
        [1.00, 0.18, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.03, 1.00, 0.04, 0.03, 0.01, 0.00, 0.00, 0.00],
        [0.00, 0.02, 1.00, 0.20, 0.03, 0.00, 0.00, 0.00],
        [0.00, 0.01, 0.01, 1.00, 0.16, 0.02, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.00, 1.00, 0.12, 0.05, 0.03],
        [0.00, 0.00, 0.00, 0.02, 0.01, 1.00, 0.00, 0.10],
        [0.00, 0.00, 0.00, 0.00, 0.01, 0.00, 1.00, 0.12],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.02, 0.04, 1.00],
    ]
)

# Illustrative limits. A real laboratory sets and validates its own.
RATIO_LOW, RATIO_HIGH, MIN_EVENTS = 0.5, 3.0, 50


def simulate(clone_share: float = 0.0, light_chain: str = "kappa", events: int = 50_000, seed: int = 0) -> tuple[Tube, np.ndarray]:
    """Make one tube. clone_share is the part of all B cells that belongs to the clone."""
    if not 0 <= clone_share <= 1:
        raise ValueError("clone_share must be between 0 and 1")
    rng = np.random.default_rng(seed)
    mix = {"T CD4": 0.17, "T CD8": 0.10, "T gamma-delta": 0.01, "NK": 0.04, "Monocytes": 0.07, "Granulocytes": 0.57}
    normal_b = 0.04
    kappa = rng.normal(0.60, 0.02)  # healthy B cells: roughly 1.5 kappa per lambda
    mix |= {
        "B kappa": normal_b * 0.88 * kappa,
        "B lambda": normal_b * 0.88 * (1 - kappa),
        "B CD5+ kappa": normal_b * 0.12 * kappa,
        "B CD5+ lambda": normal_b * 0.12 * (1 - kappa),
    }
    # Clone cells come on top of the normal ones.
    mix[f"Clone {light_chain}"] = normal_b * clone_share / max(1 - clone_share, 0.02)
    names = list(mix)
    share = np.array([mix[n] for n in names])
    truth = rng.choice(names, size=events, p=share / share.sum())

    levels = np.log10([LEVEL[i] for i in range(4)])
    profile = np.array([PROFILES[n] for n in truth])
    log_signal = np.interp(profile[:, :8], range(4), levels) + rng.normal(0, 0.16, (events, 8))
    true = 10**log_signal
    # Photon counting: the noise grows with the light that reaches each detector.
    measured = true @ SPILL
    measured += rng.normal(0, 1, measured.shape) * np.sqrt(12 * measured) + rng.normal(0, 25, measured.shape)
    raw = pd.DataFrame(measured, columns=list(DYES))
    width = np.where(np.isin(truth, ["Granulocytes", "Monocytes"]), 0.05, 0.022)
    raw.insert(0, "FSC-A", np.clip(rng.normal(profile[:, 8], 0.03), 0.02, 1) * 262144)
    raw.insert(1, "SSC-A", np.clip(rng.normal(profile[:, 9], width), 0.01, 1) * 262144)
    return Tube(f"simulated_lst_{light_chain}_{clone_share:g}", raw, list(DYES), SPILL), truth


def ratio(kappa: int, lambda_: int) -> float:
    return kappa / lambda_ if lambda_ else float("inf")


def analyse(tube: Tube) -> dict:
    """Gate the B cells and look for light-chain restriction.

    Cells of the same tube work as internal negative control: NK cells show where CD5 is
    negative, and CD4 T cells show where the kappa and lambda channels are negative.
    """
    d = prepare(tube)
    lymph = (d["SSC-A"] < 0.21) & (d["PacO"] > valley(d["PacO"]))
    cut_cd3 = valley(d.loc[lymph, "APC"])
    t_cells = lymph & (d["APC"] > cut_cd3)
    cut_cd19 = valley(d.loc[lymph, "PECy7"])
    b_cells = lymph & (d["APC"] <= cut_cd3) & (d["PECy7"] > cut_cd19)
    nk_cells = lymph & (d["APC"] <= cut_cd3) & (d["PECy7"] <= cut_cd19)
    cut_cd5 = float(d.loc[nk_cells, "PerCP"].quantile(0.99))
    cut_cd4 = valley(d.loc[t_cells, "PacB"])
    cd4_t = t_cells & (d["PacB"] > cut_cd4)
    negative = {c: float(d.loc[cd4_t, c].quantile(0.99)) for c in ("PE", "FITC")}

    # A cell counts as kappa or lambda if it is above the negative limit; the stronger one wins.
    k = d["PE"] - negative["PE"]
    lam = d["FITC"] - negative["FITC"]
    is_kappa = b_cells & (k > 0) & (k >= lam)
    is_lambda = b_cells & (lam > 0) & (lam > k)
    cd5_b = b_cells & (d["PerCP"] > cut_cd5)

    out = {
        "lymphocytes": int(lymph.sum()),
        "b_cells": int(b_cells.sum()),
        "b_percent": 100 * b_cells.sum() / lymph.sum(),
        "kappa": int(is_kappa.sum()),
        "lambda": int(is_lambda.sum()),
        "cd5_b_cells": int(cd5_b.sum()),
        "cd5_b_percent": 100 * cd5_b.sum() / max(b_cells.sum(), 1),
        "cd5_kappa": int((cd5_b & is_kappa).sum()),
        "cd5_lambda": int((cd5_b & is_lambda).sum()),
    }
    out["ratio"] = ratio(out["kappa"], out["lambda"])
    out["cd5_ratio"] = ratio(out["cd5_kappa"], out["cd5_lambda"])
    out["flag_all_b"] = _restricted(out["kappa"], out["lambda"])
    out["flag_cd5_b"] = _restricted(out["cd5_kappa"], out["cd5_lambda"])
    out["display"], out["b_mask"], out["cd5_mask"] = d, b_cells, cd5_b
    out["cutoffs"] = {"CD3": cut_cd3, "CD19": cut_cd19, "CD5": cut_cd5, "Kappa": negative["PE"], "Lambda": negative["FITC"]}
    return out


def _restricted(kappa: int, lambda_: int) -> bool:
    """True if one light chain clearly dominates. Too few events never raise a flag."""
    if kappa + lambda_ < MIN_EVENTS:
        return False
    return not RATIO_LOW <= ratio(kappa, lambda_) <= RATIO_HIGH
