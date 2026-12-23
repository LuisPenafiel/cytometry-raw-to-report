"""Learn the expert's gates with a model, and measure how well both agree."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from .gating import POPULATIONS, find_cutoffs, percentages

# Cytokines are left out on purpose: they change with stimulation, identity does not.
FEATURES = ["FSC-A", "FSC-H", "FSC-W", "SSC-A", "SSC-H", "SSC-W", "Aqua", "CD3", "CD4", "CD8"]
ALIGNED = ["Aqua", "CD3", "CD4", "CD8"]


def features(d: pd.DataFrame, align: bool) -> pd.DataFrame:
    """With align=True, markers are measured from the tube's own cut-off.

    "CD4 is 0.1 above this tube's cut-off" still holds when a laboratory uses another
    detector voltage. "CD4 is 0.55" does not.
    """
    x = d[FEATURES].copy()
    if align:
        cut = find_cutoffs(d)
        for col in ALIGNED:
            x[col] = x[col] - cut[col]
    return x


class CellClassifier:
    def __init__(self, align: bool = False, seed: int = 0):
        self.align = align
        self.model = HistGradientBoostingClassifier(max_iter=150, random_state=seed)

    def fit(self, tubes: list[pd.DataFrame], labels: list[np.ndarray]) -> "CellClassifier":
        x = pd.concat([features(d, self.align) for d in tubes], ignore_index=True)
        self.model.fit(x, np.concatenate(labels).astype(str))
        return self

    def predict(self, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return the population of each event and how sure the model is (0-1)."""
        p = self.model.predict_proba(features(d, self.align))
        return self.model.classes_[p.argmax(axis=1)].astype(object), p.max(axis=1)


def agreement(expert: np.ndarray, other: np.ndarray) -> pd.DataFrame:
    """Cell-level agreement. F1 = 1 means both picked exactly the same cells."""
    expert, other = np.asarray(expert, dtype=str), np.asarray(other, dtype=str)
    return pd.DataFrame(
        {
            "expert_events": [int((expert == p).sum()) for p in POPULATIONS],
            "other_events": [int((other == p).sum()) for p in POPULATIONS],
            "f1": f1_score(expert, other, labels=POPULATIONS, average=None, zero_division=0),
        },
        index=pd.Index(POPULATIONS, name="population"),
    )


def compare_results(expert: np.ndarray, other: np.ndarray) -> pd.DataFrame:
    """Report-level agreement: the numbers a clinician would read."""
    table = pd.DataFrame({"expert": percentages(expert), "other": percentages(other)})
    table["difference"] = table["other"] - table["expert"]
    return table
