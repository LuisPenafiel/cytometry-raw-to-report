"""Read an FCS file, compensate it and put it on a scale that can be gated."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import flowio
import flowkit as fk
import numpy as np
import pandas as pd

# Same logicle settings that the FlowJo workspace of the real data uses.
LOGICLE = dict(param_t=262144.0, param_w=1.0, param_m=4.418539922, param_a=0.0)
SCATTER_MAX = 262144.0


@dataclass
class Tube:
    """One acquired tube: raw events plus what is needed to compensate them."""

    name: str
    raw: pd.DataFrame  # columns are short marker names, e.g. "CD4"
    fluor: list[str]  # the fluorescence columns, in spillover-matrix order
    spill: np.ndarray  # rows: dye, columns: detector, diagonal = 1

    @property
    def scatter(self) -> list[str]:
        return [c for c in self.raw if c.startswith(("FSC", "SSC"))]


def short_name(channel: str) -> str:
    """'CD8 PerCP-Cy55 FLR-A' -> 'CD8'. Scatter and time keep their name."""
    if channel.startswith(("FSC", "SSC", "Time")):
        return channel
    return channel.split()[0]


def parse_spill(text: str) -> tuple[list[str], np.ndarray]:
    """Read the $SPILLOVER keyword: n, n channel names, n*n values."""
    parts = [p.strip() for p in text.split(",")]
    n = int(parts[0])
    if len(parts) != 1 + n + n * n:
        raise ValueError(f"Spillover keyword announces {n} channels but has {len(parts)} fields")
    return parts[1 : n + 1], np.array(parts[n + 1 :], dtype=float).reshape(n, n)


def read_fcs(path: str | Path) -> Tube:
    flow = flowio.FlowData(str(path))
    events = np.reshape(flow.events, (-1, flow.channel_count))
    names = [short_name(n) for n in flow.pnn_labels]
    if len(set(names)) != len(names):
        raise ValueError(f"Two channels share a short name: {names}")
    text = flow.text.get("spillover") or flow.text.get("spill")
    if not text:
        raise ValueError(f"{Path(path).name} has no spillover matrix, so it cannot be compensated")
    channels, matrix = parse_spill(text)
    raw = pd.DataFrame(np.asarray(events, dtype=float), columns=names)
    return Tube(Path(path).stem, raw, [short_name(c) for c in channels], matrix)


def write_fcs(tube: Tube, path: str | Path) -> None:
    n = len(tube.fluor)
    values = ",".join(f"{v:.8g}" for v in tube.spill.ravel())
    spill = f"{n},{','.join(tube.fluor)},{values}"
    with open(path, "wb") as handle:
        flowio.create_fcs(
            handle,
            tube.raw.to_numpy(dtype=np.float32).ravel(),
            channel_names=list(tube.raw.columns),
            metadata_dict={"spillover": spill},
        )


def compensate(tube: Tube) -> pd.DataFrame:
    """Undo spillover.

    Each detector sees its own dye plus a bit of the others:
    measured = true @ spill. We solve that system for `true`.
    """
    out = tube.raw.copy()
    measured = tube.raw[tube.fluor].to_numpy()
    out[tube.fluor] = np.linalg.solve(tube.spill.T, measured.T).T
    return out


def to_display(events: pd.DataFrame, fluor: list[str]) -> pd.DataFrame:
    """Logicle for fluorescence, 0-1 for scatter. Time is left as it is."""
    logicle = fk.transforms.LogicleTransform(**LOGICLE)
    out = events.copy()
    for col in fluor:
        out[col] = logicle.apply(out[col].to_numpy(dtype=float))
    for col in out:
        if col.startswith(("FSC", "SSC")):
            out[col] = out[col] / SCATTER_MAX
    return out


def prepare(tube: Tube) -> pd.DataFrame:
    """Compensate and transform: the table every later step works on."""
    return to_display(compensate(tube), tube.fluor)
