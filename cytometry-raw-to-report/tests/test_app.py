from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_in_both_languages_and_reacts():
    app = AppTest.from_file(APP, default_timeout=180).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Español").run()
    assert not app.exception and "informe" in app.title[0].value
    app.select_slider[0].set_value(0.1).run()
    assert app.error, "a tenfold loss of CD4 signal should be reported"
    app.toggle[0].set_value(True).run()
    assert not app.exception and not app.error


def test_report_follows_the_gating_of_the_user():
    app = AppTest.from_file(APP, default_timeout=180).run()
    before = len(app.warning)
    next(x for x in app.slider if x.label == "CD3").set_value(0.45).run()
    assert not app.exception and len(app.warning) > before
    next(x for x in app.slider if x.label == "CD3").set_value(0.75).run()
    assert not app.exception and app.warning
    app.button[0].click().run()
    assert not app.exception and len(app.warning) == before
