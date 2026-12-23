"""Figures shared by the notebooks, the app and the report."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#b9bdc3"
INK, MUTED = "#191919", "#666666"
STYLE = {
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9ccd1",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": "white",
}
WORDS = {
    "en": {"titles": ["1  Singlets", "2  Live lymphocytes", "3  T cells", "4  CD4 and CD8"], "in": "in the gate", "out": "out",
           "other": "other T", "neg": "B cells CD5-", "pos": "B cells CD5+"},
    "es": {"titles": ["1  Singletes", "2  Linfocitos vivos", "3  Linfocitos T", "4  CD4 y CD8"], "in": "dentro del gate", "out": "fuera",
           "other": "otros T", "neg": "Linfocitos B CD5-", "pos": "Linfocitos B CD5+"},
}


def _thin(d: pd.DataFrame, n: int) -> pd.DataFrame:
    return d.sample(n, random_state=0) if len(d) > n else d


def _dots(ax, d: pd.DataFrame, x: str, y: str, color: str, label: str) -> None:
    ax.scatter(d[x], d[y], s=2.5, c=color, alpha=0.45, linewidths=0, label=label, rasterized=True)


def _legend(ax, **kw) -> None:
    legend = ax.legend(markerscale=4, handletextpad=0.2, fontsize=8, frameon=True, framealpha=0.9, edgecolor="none", **kw)
    for handle in legend.legend_handles:
        handle.set_alpha(1)


def gating_strategy(d: pd.DataFrame, gates: pd.DataFrame, cut: dict[str, float], n: int = 9000, lang: str = "en") -> Figure:
    """The four steps, each one drawn on the cells that survived the step before."""
    w = WORDS[lang]
    s = _thin(d, n)
    g = gates.loc[s.index].astype(bool)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), layout="constrained")
        steps = [
            (s.index == s.index, "FSC-W", "FSC-H", "singlet", w["titles"][0], "FSC-W", None),
            (g["singlet"], "Aqua", "SSC-A", "live", w["titles"][1], "Aqua", "SSC-A"),
            (g["live"], "CD3", "SSC-A", "CD3", w["titles"][2], "CD3", None),
        ]
        for ax, (parent, x, y, gate, title, vline, hline) in zip(axes, steps):
            _dots(ax, s[parent & ~g[gate]], x, y, GREY, w["out"])
            _dots(ax, s[parent & g[gate]], x, y, BLUE, w["in"])
            ax.axvline(cut[vline], color=INK, lw=1)
            if hline:
                ax.axhline(cut[hline], color=INK, lw=1)
            ax.set(title=title, xlabel=x, ylabel=y)
            _legend(ax, loc="upper right")
        t_cells = g["CD3"]
        other = t_cells & ~g["CD4"] & ~g["CD8"]
        ax = axes[3]
        for mask, color, label in ((g["CD4"], BLUE, "CD4+"), (g["CD8"], ORANGE, "CD8+"), (other, AQUA, w["other"])):
            _dots(ax, s[mask], "CD4", "CD8", color, label)
        ax.axvline(cut["CD4"], color=INK, lw=1)
        ax.axhline(cut["CD8"], color=INK, lw=1)
        ax.set(title=w["titles"][3], xlabel="CD4", ylabel="CD8")
        _legend(ax, loc="upper right")
    return fig


def light_chains(results: list[dict], titles: list[str], lang: str = "en") -> Figure:
    """Kappa against lambda for B cells. CD5+ B cells are highlighted."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(results), figsize=(4.1 * len(results), 3.6), layout="constrained", squeeze=False)
        for ax, r, title in zip(axes[0], results, titles):
            d, cut = r["display"], r["cutoffs"]
            _dots(ax, _thin(d[r["b_mask"] & ~r["cd5_mask"]], 2500), "PE", "FITC", GREY, WORDS[lang]["neg"])
            _dots(ax, _thin(d[r["cd5_mask"]], 2500), "PE", "FITC", BLUE, WORDS[lang]["pos"])
            ax.axvline(cut["Kappa"], color=INK, lw=0.8)
            ax.axhline(cut["Lambda"], color=INK, lw=0.8)
            ax.set(title=title, xlabel="Kappa (PE)", ylabel="Lambda (FITC)", xlim=(0.1, 0.85), ylim=(0.1, 0.85))
            _legend(ax, loc="upper right")
    return fig


def lines(x, series: dict[str, np.ndarray], xlabel: str, ylabel: str, log: bool = False, title: str = "") -> Figure:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
        for (name, y), color, marker in zip(series.items(), (BLUE, ORANGE, AQUA), "osD"):
            ax.plot(x, y, color=color, lw=2, marker=marker, ms=5, label=name)
        if log:
            ax.set_xscale("log")
            ax.set_xticks(x, [f"{v:g}" for v in x])
            ax.minorticks_off()
        ax.grid(axis="y", color="#ececef", lw=0.8)
        ax.set_axisbelow(True)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        ax.legend(fontsize=8)
    return fig


def grouped_bars(table: pd.DataFrame, ylabel: str, title: str = "") -> Figure:
    """One group per row, one bar per column (three at most)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.6, 3.4), layout="constrained")
        width = 0.8 / len(table.columns)
        for i, (col, color) in enumerate(zip(table.columns, (BLUE, ORANGE, AQUA))):
            pos = np.arange(len(table)) + (i - (len(table.columns) - 1) / 2) * width
            bars = ax.bar(pos, table[col], width * 0.92, color=color, label=col)
            ax.bar_label(bars, fmt="{:,.0f}", fontsize=7.5, color=MUTED, padding=2)
        ax.set_xticks(range(len(table)), table.index)
        ax.set(ylabel=ylabel, title=title)
        ax.grid(axis="y", color="#ececef", lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
    return fig
