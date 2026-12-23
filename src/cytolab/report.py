"""Quality checks and a one-page draft report in English or Spanish."""
from __future__ import annotations

import base64
import html
import io

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .gating import percentages

TEXT = {
    "en": {
        "title": "T-cell panel: draft report", "sample": "Sample", "status": "Status",
        "draft": "DRAFT, needs expert review", "final": "Reviewed by {name}", "result": "Result", "value": "Value",
        "checks": "Quality checks", "ok": "All checks passed", "note": "Training and research use only. Not for diagnosis.",
        "few": "Only {n} lymphocytes were collected (at least {limit} expected)",
        "sum": "CD4+ and CD8+ add up to {v:.0f}% of T cells (90 to 105% expected)",
        "unsure": "The model is unsure about {v:.1f}% of the events (limit {limit}%)",
        "differ": "{name}: this gating and the model differ by {v:.1f} points (limit {limit})",
    },
    "es": {
        "title": "Panel de linfocitos T: borrador de informe", "sample": "Muestra", "status": "Estado",
        "draft": "BORRADOR, falta la revisión de una persona experta", "final": "Revisado por {name}", "result": "Resultado",
        "value": "Valor", "checks": "Controles de calidad", "ok": "Todos los controles son correctos",
        "note": "Solo para formación e investigación. No apto para diagnóstico.",
        "few": "Solo se adquirieron {n} linfocitos (se esperan al menos {limit})",
        "sum": "CD4+ y CD8+ suman el {v:.0f} % de los linfocitos T (se espera entre 90 y 105 %)",
        "unsure": "El modelo duda en el {v:.1f} % de los eventos (límite {limit} %)",
        "differ": "{name}: este gating y el modelo difieren en {v:.1f} puntos (límite {limit})",
    },
}
NAMES_ES = {
    "CD3+ (% of lymphocytes)": "CD3+ (% de linfocitos)", "CD4+ (% of CD3+)": "CD4+ (% de CD3+)",
    "CD8+ (% of CD3+)": "CD8+ (% de CD3+)", "CD4/CD8 ratio": "Cociente CD4/CD8",
}
MIN_LYMPHOCYTES, MAX_UNSURE, MAX_DIFFERENCE = 2500, 5.0, 3.0  # illustrative limits


def quality_checks(
    labels: np.ndarray, confidence: np.ndarray | None = None, lang: str = "en", second_opinion: np.ndarray | None = None
) -> list[str]:
    """Return one sentence per problem. An empty list means nothing was found.

    `confidence` and `second_opinion` come from the model: how sure it is of each event,
    and the population it would have chosen.
    """
    t, warnings = TEXT[lang], []
    lymphocytes = int((labels != "Excluded").sum())
    if lymphocytes < MIN_LYMPHOCYTES:
        warnings.append(t["few"].format(n=lymphocytes, limit=MIN_LYMPHOCYTES))
    r = percentages(labels)
    total = r["CD4+ (% of CD3+)"] + r["CD8+ (% of CD3+)"]
    if not 90 <= total <= 105:
        warnings.append(t["sum"].format(v=total))
    if confidence is not None:
        unsure = 100 * float((confidence < 0.7).mean())
        if unsure > MAX_UNSURE:
            warnings.append(t["unsure"].format(v=unsure, limit=MAX_UNSURE))
    if second_opinion is not None:
        difference = (r - percentages(second_opinion)).drop("CD4/CD8 ratio").abs()
        for name, value in difference[difference > MAX_DIFFERENCE].items():
            shown = NAMES_ES[name] if lang == "es" else name
            warnings.append(t["differ"].format(name=shown, v=value, limit=MAX_DIFFERENCE))
    return warnings


def build_report(sample: str, results: pd.Series, warnings: list[str], figure: Figure, reviewer: str = "", lang: str = "en") -> str:
    t = TEXT[lang]
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=130)
    image = base64.b64encode(buffer.getvalue()).decode()
    names = NAMES_ES if lang == "es" else {}
    rows = "".join(
        f"<tr><td>{html.escape(names.get(k, k))}</td><td>{v:.2f}{'' if 'ratio' in k else ' %'}</td></tr>" for k, v in results.items()
    )
    checks = "".join(f"<li>{html.escape(w)}</li>" for w in warnings) or f"<li>{t['ok']}</li>"
    reviewer = reviewer.strip()
    status = t["final"].format(name=html.escape(reviewer)) if reviewer else t["draft"]
    return f"""<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>{t['title']}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#191919}}
h1{{font-size:22px}}h2{{font-size:16px;margin-top:24px}}td{{padding:4px 24px 4px 0;border-bottom:1px solid #e4e4e7}}
img{{max-width:100%}}.s{{font-weight:600}}.n{{color:#666;margin-top:24px}}</style></head><body>
<h1>{t['title']}</h1><p>{t['sample']}: <b>{html.escape(sample)}</b><br>{t['status']}: <span class="s">{status}</span></p>
<h2>{t['result']}</h2><table>{rows}</table><h2>{t['checks']}</h2><ul>{checks}</ul>
<img alt="Gating" src="data:image/png;base64,{image}"><p class="n">{t['note']}</p></body></html>"""
