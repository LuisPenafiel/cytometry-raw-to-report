"""A transparent, rule-based gating strategy for a T-cell tube.

Order matters and follows what a person does by hand:
singlets -> live lymphocytes (Aqua low, SSC low) -> CD3+ -> CD4+ or CD8+.
Every cut-off is found in the data of the tube itself, so it moves with the sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

POPULATIONS = ["CD4 T", "CD8 T", "Other T", "CD3- lymphocytes", "Excluded"]


def valley(values: np.ndarray, bins: int = 256, smooth: float = 4.0) -> float:
    """Cut-off at the lowest point between the two main peaks of a histogram."""
    values = np.asarray(values, dtype=float)
    low, high = np.percentile(values, [0.1, 99.9])
    counts, edges = np.histogram(values, bins=bins, range=(low, high))
    density = gaussian_filter1d(counts.astype(float), smooth)
    centres = (edges[:-1] + edges[1:]) / 2
    # Padding lets a peak at the very edge be found too.
    peaks, info = find_peaks(np.pad(density, 1), prominence=density.max() * 0.02)
    if len(peaks) < 2:
        raise ValueError("Only one peak found: this marker does not separate two populations here")
    first, second = np.sort(peaks[np.argsort(info["prominences"])[-2:]] - 1)
    lowest = first + int(np.argmin(density[first : second + 1]))
    if density[lowest] > 0.7 * min(density[first], density[second]):
        raise ValueError("The two peaks are not clearly separated, so a cut-off would be a guess")
    return float(centres[lowest])


def upper_edge(values: np.ndarray, n_sd: float) -> float:
    """Upper limit of the main peak.

    Debris, doublets and dead cells sit to the right of the peak. Its left side is
    clean, so we measure the width there and mirror it to the right.
    """
    values = np.asarray(values, dtype=float)
    counts, edges = np.histogram(values, bins=512, range=tuple(np.percentile(values, [0.1, 99.9])))
    top = int(np.argmax(gaussian_filter1d(counts.astype(float), 3)))
    mode = (edges[top] + edges[top + 1]) / 2
    sd = 1.4826 * np.median(mode - values[values < mode])
    return float(mode + n_sd * sd)


def find_cutoffs(d: pd.DataFrame) -> dict[str, float]:
    cut = {"FSC-W": upper_edge(d["FSC-W"], 4)}
    singlet = d["FSC-W"] < cut["FSC-W"]
    cut["Aqua"] = upper_edge(d.loc[singlet, "Aqua"], 4)
    aqua_low = singlet & (d["Aqua"] < cut["Aqua"])
    cut["SSC-A"] = upper_edge(d.loc[aqua_low, "SSC-A"], 4)
    live = aqua_low & (d["SSC-A"] < cut["SSC-A"])
    cut["CD3"] = valley(d.loc[live, "CD3"])
    t_cells = live & (d["CD3"] > cut["CD3"])
    cut["CD4"] = valley(d.loc[t_cells, "CD4"])
    cut["CD8"] = valley(d.loc[t_cells, "CD8"])
    return cut


def apply_cutoffs(d: pd.DataFrame, cut: dict[str, float]) -> pd.DataFrame:
    """One boolean column per gate. Each gate already includes its parent."""
    gates = pd.DataFrame(index=d.index)
    gates["singlet"] = d["FSC-W"] < cut["FSC-W"]
    gates["live"] = gates["singlet"] & (d["Aqua"] < cut["Aqua"]) & (d["SSC-A"] < cut["SSC-A"])
    gates["CD3"] = gates["live"] & (d["CD3"] > cut["CD3"])
    gates["CD4"] = gates["CD3"] & (d["CD4"] > cut["CD4"]) & (d["CD8"] <= cut["CD8"])
    gates["CD8"] = gates["CD3"] & (d["CD8"] > cut["CD8"]) & (d["CD4"] <= cut["CD4"])
    return gates


def to_labels(gates: pd.DataFrame) -> np.ndarray:
    """Turn nested gates into one name per event."""
    g = gates.astype(bool)
    return np.select(
        [g["CD4"], g["CD8"], g["CD3"], g["live"]], POPULATIONS[:4], default=POPULATIONS[4]
    ).astype(object)


def percentages(labels: np.ndarray) -> pd.Series:
    """The numbers a report shows: CD3 of live cells, CD4 and CD8 of CD3."""
    n = pd.Series(labels).value_counts().reindex(POPULATIONS, fill_value=0)
    t_cells = n["CD4 T"] + n["CD8 T"] + n["Other T"]
    live = t_cells + n["CD3- lymphocytes"]
    return pd.Series(
        {
            "CD3+ (% of lymphocytes)": 100 * t_cells / live if live else np.nan,
            "CD4+ (% of CD3+)": 100 * n["CD4 T"] / t_cells if t_cells else np.nan,
            "CD8+ (% of CD3+)": 100 * n["CD8 T"] / t_cells if t_cells else np.nan,
            "CD4/CD8 ratio": n["CD4 T"] / n["CD8 T"] if n["CD8 T"] else np.nan,
        }
    )
