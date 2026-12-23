"""Recompute every number and figure of the README."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cytolab import classify, gating, lst, plots, spectral  # noqa: E402
from cytolab.io import compensate, prepare, read_fcs, to_display  # noqa: E402

IMG, DATA = ROOT / "docs" / "img", ROOT / "data" / "real"
GAINS = [0.1, 0.15, 0.25, 0.5, 1, 2, 4, 10]
CLONES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
REPEATS = 40


def main() -> None:
    raw = {i: read_fcs(DATA / f"tube_{i}.fcs") for i in (1, 2, 3)}
    show = {i: prepare(t) for i, t in raw.items()}
    expert = {i: gating.to_labels(pd.read_csv(DATA / f"tube_{i}_expert_gates.csv.gz")) for i in raw}
    models = {a: classify.CellClassifier(align=a).fit([show[1]], [expert[1]]) for a in (False, True)}
    out: dict = {"agreement": {}}

    for i in (2, 3):
        cut = gating.find_cutoffs(show[i])
        gates = gating.apply_cutoffs(show[i], cut)
        labels, sure = models[False].predict(show[i])
        rules = gating.to_labels(gates)
        out["agreement"][f"tube_{i}"] = {
            "model_f1": classify.agreement(expert[i], labels)["f1"].round(3).to_dict(),
            "rules_f1": classify.agreement(expert[i], rules)["f1"].round(3).to_dict(),
            "model_difference": classify.compare_results(expert[i], labels)["difference"].round(2).to_dict(),
            "rules_difference": classify.compare_results(expert[i], rules)["difference"].round(2).to_dict(),
            "unsure_percent": round(100 * float((sure < 0.7).mean()), 2),
            "correct_when_sure": round(100 * float((labels == expert[i])[sure >= 0.7].mean()), 1),
            "correct_when_unsure": round(100 * float((labels == expert[i])[sure < 0.7].mean()), 1),
        }
        if i == 2:
            plots.gating_strategy(show[i], gates, cut).savefig(IMG / "gating.png", dpi=150)

    base = compensate(raw[2])
    f1 = {"Model, fixed scale": [], "Model, aligned to each tube": [], "Rules, no training": []}
    for gain in GAINS:
        changed = base.copy()
        changed["CD4"] *= gain
        d = to_display(changed, raw[2].fluor)
        for name, labels in (
            ("Model, fixed scale", models[False].predict(d)[0]),
            ("Model, aligned to each tube", models[True].predict(d)[0]),
            ("Rules, no training", gating.to_labels(gating.apply_cutoffs(d, gating.find_cutoffs(d)))),
        ):
            f1[name].append(float(classify.agreement(expert[2], labels).loc["CD4 T", "f1"]))
    out["detector_gain"] = {"gain": GAINS} | {k: [round(v, 3) for v in y] for k, y in f1.items()}
    plots.lines(GAINS, f1, "CD4 signal, compared with the training tube (1 = same)", "Agreement with the expert on CD4 T cells (F1)", log=True).savefig(IMG / "detector_gain.png", dpi=150)

    found = {"Ratio in CD5+ B cells": [], "Ratio in all B cells": []}
    for share in CLONES:
        runs = [lst.analyse(lst.simulate(share, seed=s)[0]) for s in range(REPEATS)]
        found["Ratio in CD5+ B cells"].append(100 * float(np.mean([r["flag_cd5_b"] for r in runs])))
        found["Ratio in all B cells"].append(100 * float(np.mean([r["flag_all_b"] for r in runs])))
    out["simulated_clone"] = {"clone_percent_of_b": [100 * c for c in CLONES], "tubes_per_point": REPEATS} | found
    plots.lines([100 * c for c in CLONES], found, "Clone (% of all B cells), simulated", "Tubes flagged (%)").savefig(IMG / "clone_detection.png", dpi=150)
    pair = [lst.analyse(lst.simulate(s, seed=1)[0]) for s in (0, 0.2)]
    plots.light_chains(pair, ["Simulated, no clone", "Simulated, clone = 20% of B cells"]).savefig(IMG / "light_chains.png", dpi=150)

    amount, light = spectral.simulate_cells()
    table = pd.DataFrame(
        {
            "Conventional": spectral.error(amount, spectral.conventional(light)),
            "Spectral, no autofluorescence": spectral.error(amount, spectral.unmix(light, False)),
            "Spectral, with autofluorescence": spectral.error(amount, spectral.unmix(light)),
        },
        index=list(spectral.CENTRES),
    )
    out["spectral_error"] = table.round(0).to_dict()
    plots.grouped_bars(table, "Error per cell (RMSE, simulated units)").savefig(IMG / "spectral.png", dpi=150)
    (ROOT / "docs" / "results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
