from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cytolab import classify, gating, lis, lst, plots, report, spectral
from cytolab.io import Tube, compensate, parse_spill, prepare, read_fcs, write_fcs

DATA = Path(__file__).resolve().parents[1] / "data" / "real"


@pytest.fixture(scope="module")
def tubes():
    shown = {i: prepare(read_fcs(DATA / f"tube_{i}.fcs")) for i in (1, 2)}
    expert = {i: gating.to_labels(pd.read_csv(DATA / f"tube_{i}_expert_gates.csv.gz")) for i in (1, 2)}
    return shown, expert


# --- reading and compensation -------------------------------------------------
def test_compensation_recovers_the_true_signal():
    true = pd.DataFrame({"A": [1000.0, 0.0], "B": [0.0, 500.0]})
    spill = np.array([[1.0, 0.2], [0.05, 1.0]])
    tube = Tube("t", pd.DataFrame(true.to_numpy() @ spill, columns=["A", "B"]), ["A", "B"], spill)
    np.testing.assert_allclose(compensate(tube), true, atol=1e-9)


def test_fcs_survives_writing_and_reading(tmp_path):
    tube, _ = lst.simulate(events=500)
    write_fcs(tube, tmp_path / "x.fcs")
    back = read_fcs(tmp_path / "x.fcs")
    np.testing.assert_allclose(back.raw, tube.raw, rtol=1e-5)
    np.testing.assert_allclose(back.spill, tube.spill)


def test_broken_spillover_keyword_is_rejected():
    with pytest.raises(ValueError):
        parse_spill("2,A,B,1,0,0")


# --- gating ---------------------------------------------------------------------
def test_valley_lies_between_two_peaks():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.2, 0.03, 3000), rng.normal(0.6, 0.03, 3000)])
    assert 0.3 < gating.valley(x) < 0.5


@pytest.mark.parametrize("seed", range(10))
def test_valley_refuses_a_single_peak(seed):
    with pytest.raises(ValueError):
        gating.valley(np.random.default_rng(seed).normal(0.5, 0.05, 5000))


def test_rules_are_close_to_the_expert(tubes):
    shown, expert = tubes
    labels = gating.to_labels(gating.apply_cutoffs(shown[2], gating.find_cutoffs(shown[2])))
    assert classify.compare_results(expert[2], labels)["difference"].abs().max() < 3


def test_every_gate_lies_inside_its_parent(tubes):
    d = tubes[0][1]
    g = gating.apply_cutoffs(d, gating.find_cutoffs(d))
    for child, parent in (("live", "singlet"), ("CD3", "live"), ("CD4", "CD3"), ("CD8", "CD3")):
        assert not (g[child] & ~g[parent]).any()


# --- model ----------------------------------------------------------------------
def test_model_agrees_with_the_expert_on_an_unseen_tube(tubes):
    shown, expert = tubes
    labels, sure = classify.CellClassifier().fit([shown[1]], [expert[1]]).predict(shown[2])
    f1 = classify.agreement(expert[2], labels)["f1"]
    assert f1["CD4 T"] > 0.98 and f1["CD8 T"] > 0.98
    assert ((0 <= sure) & (sure <= 1)).all()


# --- simulated clone --------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_healthy_tube_raises_no_flag(seed):
    r = lst.analyse(lst.simulate(0, seed=seed)[0])
    assert not r["flag_all_b"] and not r["flag_cd5_b"]


@pytest.mark.parametrize("chain,share", [("kappa", 0.2), ("lambda", 0.2), ("kappa", 0.9), ("lambda", 0.9)])
def test_clone_is_found_with_the_right_light_chain(chain, share):
    r = lst.analyse(lst.simulate(share, chain, seed=1)[0])
    assert r["flag_cd5_b"]
    assert (r["cd5_kappa"] > r["cd5_lambda"]) == (chain == "kappa")


def test_large_clone_is_counted_as_cd5_positive():
    assert lst.analyse(lst.simulate(0.9, seed=0)[0])["cd5_b_percent"] > 80


def test_too_few_events_never_raise_a_flag():
    assert not lst._restricted(20, 0)


# --- spectral -----------------------------------------------------------------------
def test_modelling_autofluorescence_reduces_the_error():
    amount, light = spectral.simulate_cells()
    best = spectral.error(amount, spectral.unmix(light))
    assert (best < spectral.error(amount, spectral.unmix(light, False))).all()
    assert (best < spectral.error(amount, spectral.conventional(light))).all()


# --- LIS and report ------------------------------------------------------------------
RESULTS = {"CD4+ (% of CD3+)": 61.86, "CD4/CD8 ratio": 1.75}


def test_result_is_preliminary_until_somebody_signs():
    assert lis.parse_oru(lis.build_oru("S1", RESULTS))["status"] == "P"
    assert lis.parse_oru(lis.build_oru("S1", RESULTS, reviewer="  "))["status"] == "P"
    signed = lis.parse_oru(lis.build_oru("S1", RESULTS, reviewer="Dr. Example"))
    assert signed["status"] == "F" and signed["results"]["CD4/CD8 ratio"]["value"] == 1.75


@pytest.mark.parametrize("text", ["A|1", "a^b&c~d", "\\F\\", "\\", "plain"])
def test_special_characters_survive(text):
    assert lis.unescape(lis.escape(text)) == text
    assert lis.parse_oru(lis.build_oru(text, RESULTS))["sample_id"] == text


def test_missing_sample_id_is_refused():
    with pytest.raises(ValueError):
        lis.build_oru("  ", RESULTS)


def test_report_shows_draft_and_warnings(tubes):
    d = tubes[0][1]
    cut = gating.find_cutoffs(d)
    gates = gating.apply_cutoffs(d, cut)
    figure = plots.gating_strategy(d, gates, cut, n=500)
    few = gating.to_labels(gates)[:1000]
    warnings = report.quality_checks(few, lang="es")
    assert warnings
    page = report.build_report("<b>S1</b>", gating.percentages(few), warnings, figure, lang="es")
    assert "BORRADOR" in page and "<b>S1</b>" not in page.replace("&lt;", "<!")


def test_empty_result_is_never_sent():
    with pytest.raises(ValueError):
        lis.build_oru("S1", {"CD4/CD8 ratio": float("nan")})


def test_disagreement_with_the_model_is_reported(tubes):
    expert = tubes[1][1]
    other = expert.copy()
    other[np.flatnonzero(expert == "CD4 T")[:3000]] = "Other T"
    assert not report.quality_checks(expert, second_opinion=expert)
    assert any("differ" in w for w in report.quality_checks(expert, second_opinion=other))
