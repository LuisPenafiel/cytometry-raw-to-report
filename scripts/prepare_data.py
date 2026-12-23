"""Download the public FCS files and keep a random sample of each with its expert gates.

The full files are 50 MB. The repository ships the small result, so you only need
this script to check where data/real comes from.
"""
from __future__ import annotations

import sys
import tempfile
import urllib.request
import warnings
from pathlib import Path

import flowkit as fk
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cytolab.io import read_fcs, write_fcs  # noqa: E402

COMMIT = "f2159043b6a56e527d4baacf97490caf8354618e"
BASE = f"https://raw.githubusercontent.com/whitews/FlowKit/{COMMIT}/data/8_color_data_set"
FILES = {
    "tube_1": "101_DEN084Y5_15_E01_008_clean.fcs",
    "tube_2": "101_DEN084Y5_15_E03_009_clean.fcs",
    "tube_3": "101_DEN084Y5_15_E05_010_clean.fcs",
}
GATES = {"Time": "time", "Singlets": "singlet", "aAmine-": "live", "CD3+": "CD3", "CD4+": "CD4", "CD8+": "CD8"}
N_EVENTS = 40_000


def main(cache: Path) -> None:
    (cache / "fcs_files").mkdir(parents=True, exist_ok=True)
    for remote in ["8_color_ICS.wsp"] + [f"fcs_files/{f}" for f in FILES.values()]:
        if not (cache / remote).exists():
            print("downloading", remote)
            urllib.request.urlretrieve(f"{BASE}/{remote}", cache / remote)
    warnings.filterwarnings("ignore")
    workspace = fk.Workspace(str(cache / "8_color_ICS.wsp"), fcs_samples=str(cache / "fcs_files"))
    workspace.analyze_samples(group_name="DEN")
    out = ROOT / "data" / "real"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for i, (name, remote) in enumerate(FILES.items()):
        tube = read_fcs(cache / "fcs_files" / remote)
        gates = pd.DataFrame({new: workspace.get_gate_membership(remote, old) for old, new in GATES.items()})
        for col, share in gates.mean().items():
            summary.append({"tube": name, "gate": col, "events": int(gates[col].sum()), "share_of_all": share})
        keep = np.sort(np.random.default_rng(i).choice(len(gates), N_EVENTS, replace=False))
        tube.raw = tube.raw.iloc[keep].reset_index(drop=True)
        write_fcs(tube, out / f"{name}.fcs")
        gates.iloc[keep].astype(np.uint8).to_csv(out / f"{name}_expert_gates.csv.gz", index=False)
    pd.DataFrame(summary).to_csv(out / "expert_counts_full_files.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "cytolab_data")
