"""Training app: gate a real tube, challenge the model, find a simulated clone, release a result.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from cytolab import classify, gating, lis, lst, plots, report  # noqa: E402
from cytolab.io import compensate, prepare, read_fcs, to_display  # noqa: E402

TEXT = {
    "English": {
        "lang": "en", "title": "Cytometry, from raw data to report",
        "note": "Training and research use only. Not for diagnosis. The T-cell tubes are real public data; the clone cases are simulated.",
        "tabs": ["1 · Gate it yourself", "2 · Challenge the AI", "3 · Find the clone", "4 · Report and LIS"],
        "tube": "Tube", "gate_help": "The sliders start at the automatic cut-offs. Move them and see how your agreement with the expert changes.",
        "reset": "Back to automatic", "population": "Population", "f1": "Agreement (F1)", "you": "You", "expert": "Expert", "diff": "Difference",
        "ai_help": "The model learned from tube 1 only. Change the CD4 signal, as if a laboratory used another detector voltage.",
        "gain": "CD4 signal compared with training", "align": "Align markers to each tube",
        "model": "Model", "agree_cd4": "Agreement on CD4 T cells", "unsure": "Events the model is unsure about",
        "good": "The model agrees with the expert.", "bad": "The model no longer agrees with the expert. Try aligning the markers.",
        "case_help": "Each case is simulated. Look at the light chains, above all in the CD5+ B cells, and decide.",
        "new": "New case", "b": "B cells (% of lymphocytes)", "cd5": "CD5+ (% of B cells)", "ratio": "Kappa/lambda, all B cells", "ratio5": "Kappa/lambda, CD5+ B cells",
        "options": ["No clone", "Kappa clone", "Lambda clone"], "answer": "Your answer", "check": "Check", "right": "Correct.", "wrong": "Not this time. The answer is: {x}.",
        "size": "The clone was {v:.0f}% of the B cells.", "score": "Score: {a} of {b}",
        "tip": "A small clone barely moves the ratio of all B cells. It shows up when you look only at the CD5+ ones.",
        "sample": "Sample ID", "reviewer": "Reviewed by (leave empty for a draft)", "download": "Download report", "hl7": "Message for the LIS (HL7)",
        "status": "Status P means preliminary. Only a named reviewer can release it as final (F).", "need": "Enter a sample ID first.",
        "checks_ok": "All quality checks passed.",
        "report_help": "The report uses your gating from tab 1. The model gives a second opinion and warns you if you differ.",
        "empty": "At least one population is empty with this gating, so there is nothing to report.",
        "populations": {},
    },
    "Español": {
        "lang": "es", "title": "Citometría, del dato sin procesar al informe",
        "note": "Solo para formación e investigación. No apto para diagnóstico. Los tubos de linfocitos T son datos públicos reales; los casos con clon son simulados.",
        "tabs": ["1 · Haz tú el gating", "2 · Pon a prueba la IA", "3 · Encuentra el clon", "4 · Informe y LIS"],
        "tube": "Tubo", "gate_help": "Los controles empiezan en los cortes automáticos. Muévelos y mira cómo cambia tu concordancia con la persona experta.",
        "reset": "Volver al automático", "population": "Población", "f1": "Concordancia (F1)", "you": "Tú", "expert": "Experto", "diff": "Diferencia",
        "ai_help": "El modelo solo aprendió del tubo 1. Cambia la señal de CD4, como si un laboratorio usara otro voltaje en el detector.",
        "gain": "Señal de CD4 respecto al entrenamiento", "align": "Alinear los marcadores con cada tubo",
        "model": "Modelo", "agree_cd4": "Concordancia en linfocitos T CD4", "unsure": "Eventos en los que el modelo duda",
        "good": "El modelo coincide con la persona experta.", "bad": "El modelo ya no coincide con la persona experta. Prueba a alinear los marcadores.",
        "case_help": "Cada caso es simulado. Mira las cadenas ligeras, sobre todo en los linfocitos B CD5+, y decide.",
        "new": "Caso nuevo", "b": "Linfocitos B (% de linfocitos)", "cd5": "CD5+ (% de linfocitos B)", "ratio": "Kappa/lambda, todos los B", "ratio5": "Kappa/lambda, B CD5+",
        "options": ["Sin clon", "Clon kappa", "Clon lambda"], "answer": "Tu respuesta", "check": "Comprobar", "right": "Correcto.", "wrong": "Esta vez no. La respuesta es: {x}.",
        "size": "El clon era el {v:.0f} % de los linfocitos B.", "score": "Aciertos: {a} de {b}",
        "tip": "Un clon pequeño apenas mueve el cociente de todos los linfocitos B. Se ve al mirar solo los CD5+.",
        "sample": "ID de la muestra", "reviewer": "Revisado por (vacío = borrador)", "download": "Descargar informe", "hl7": "Mensaje para el LIS (HL7)",
        "status": "El estado P significa preliminar. Solo una persona con nombre puede liberarlo como final (F).", "need": "Escribe primero el ID de la muestra.",
        "checks_ok": "Todos los controles de calidad son correctos.",
        "report_help": "El informe usa tu gating de la pestaña 1. El modelo da una segunda opinión y avisa si no coincidís.",
        "empty": "Con este gating hay al menos una población vacía, así que no hay nada que informar.",
        "populations": {"CD4 T": "T CD4", "CD8 T": "T CD8", "Other T": "Otros T", "CD3- lymphocytes": "Linfocitos CD3-", "Excluded": "Excluidos"},
    },
}


@st.cache_data
def load(number: int):
    tube = read_fcs(ROOT / f"data/real/tube_{number}.fcs")
    expert = gating.to_labels(pd.read_csv(ROOT / f"data/real/tube_{number}_expert_gates.csv.gz"))
    return tube.fluor, compensate(tube), prepare(tube), expert


@st.cache_resource
def model(align: bool) -> classify.CellClassifier:
    _, _, shown, expert = load(1)
    return classify.CellClassifier(align=align).fit([shown], [expert])


def show(figure) -> None:
    st.pyplot(figure)
    plt.close(figure)


def results_table(expert, other, name: str) -> pd.DataFrame:
    table = classify.compare_results(expert, other)
    if t["lang"] == "es":
        table = table.rename(index=report.NAMES_ES)
    return table.rename(columns={"expert": t["expert"], "other": name, "difference": t["diff"]}).round(2)


st.set_page_config(page_title="cytolab", layout="wide")
t = TEXT[st.sidebar.radio("Language / Idioma", list(TEXT))]
number = st.sidebar.selectbox(t["tube"], [2, 3, 1])
st.title(t["title"])
st.caption(t["note"])
fluor, compensated, shown, expert = load(number)
gate_tab, ai_tab, clone_tab, report_tab = st.tabs(t["tabs"])

with gate_tab:
    st.write(t["gate_help"])
    auto = gating.find_cutoffs(shown)
    if st.button(t["reset"]):
        for marker in auto:
            st.session_state.pop(f"{marker}{number}", None)
    cut = {}
    for column, (marker, value) in zip(st.columns(len(auto)), auto.items()):
        cut[marker] = column.slider(marker, 0.15, 0.75, round(value, 3), 0.005, key=f"{marker}{number}")
    gates = gating.apply_cutoffs(shown, cut)
    mine = gating.to_labels(gates)
    show(plots.gating_strategy(shown, gates, cut, lang=t["lang"]))
    left, right = st.columns(2)
    left.dataframe(results_table(expert, mine, t["you"]))
    f1 = classify.agreement(expert, mine)[["f1"]].round(3)
    right.dataframe(f1.rename(index=t["populations"], columns={"f1": t["f1"]}).rename_axis(t["population"]))

with ai_tab:
    st.write(t["ai_help"])
    left, right = st.columns(2)
    gain = left.select_slider(t["gain"], [0.1, 0.15, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0], 1.0)
    align = right.toggle(t["align"])
    changed = compensated.copy()
    changed["CD4"] *= gain
    labels, sure = model(align).predict(to_display(changed, fluor))
    score = classify.agreement(expert, labels).loc["CD4 T", "f1"]
    left.metric(t["agree_cd4"], f"{score:.3f}")
    right.metric(t["unsure"], f"{100 * (sure < 0.7).mean():.1f} %")
    (st.success if score > 0.95 else st.error)(t["good"] if score > 0.95 else t["bad"])
    st.dataframe(results_table(expert, labels, t["model"]))

with clone_tab:
    st.write(t["case_help"])
    state = st.session_state
    if st.button(t["new"]) or "case" not in state:
        state.case = {"answer": random.choice([0, 1, 2]), "share": random.choice([0.15, 0.25, 0.5, 0.8]), "seed": random.randrange(10**6)}
        state.checked = False
    state.setdefault("points", [0, 0])
    case = state.case
    share = case["share"] if case["answer"] else 0.0
    found = lst.analyse(lst.simulate(share, ["kappa", "kappa", "lambda"][case["answer"]], seed=case["seed"])[0])
    left, right = st.columns([1, 1])
    with left:
        show(plots.light_chains([found], [""], t["lang"]))
    values = {t["b"]: found["b_percent"], t["cd5"]: found["cd5_b_percent"], t["ratio"]: found["ratio"], t["ratio5"]: found["cd5_ratio"]}
    right.table(pd.Series({k: "∞" if v == float("inf") else f"{v:.2f}" for k, v in values.items()}, name=""))
    choice = right.radio(t["answer"], t["options"], index=None, key=f"choice{case['seed']}")
    if right.button(t["check"], disabled=choice is None or state.checked):
        state.checked = True
        state.points[0] += choice == t["options"][case["answer"]]
        state.points[1] += 1
        state.verdict = choice == t["options"][case["answer"]]
    if state.checked:
        (right.success if state.verdict else right.error)(t["right"] if state.verdict else t["wrong"].format(x=t["options"][case["answer"]]))
        if case["answer"]:
            right.write(t["size"].format(v=100 * share))
        right.write(t["tip"])
    right.caption(t["score"].format(a=state.points[0], b=state.points[1]))

with report_tab:
    left, right = st.columns(2)
    sample = left.text_input(t["sample"], f"TRAINING-{number:03d}")
    reviewer = right.text_input(t["reviewer"])
    st.write(t["report_help"])
    opinion, sure = model(False).predict(shown)
    results = gating.percentages(mine)
    complete = bool(results.notna().all())
    problems = report.quality_checks(mine, sure, t["lang"], opinion) if complete else [t["empty"]]
    for problem in problems:
        st.warning(problem)
    if not problems:
        st.success(t["checks_ok"])
    if sample.strip() and complete:
        figure = plots.gating_strategy(shown, gates, cut, lang=t["lang"])
        page = report.build_report(sample, results, problems, figure, reviewer, t["lang"])
        plt.close(figure)
        st.download_button(t["download"], page, "report.html", "text/html")
        st.subheader(t["hl7"])
        st.code(lis.build_oru(sample, results.to_dict(), reviewer).replace("\r", "\n"), language=None)
        st.caption(t["status"])
    elif complete:
        st.info(t["need"])
