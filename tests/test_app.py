"""Smoke test: the dashboard runs end-to-end on the trained artifacts for every policy x condition."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_artifacts = pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "artifacts", "detector.pt")),
                                     reason="train the detector first")


def _by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


@needs_artifacts
def test_dashboard_runs_for_every_policy_and_condition():
    cwd = os.getcwd()
    os.chdir(ROOT)                     # app uses relative artifacts/ and results/ paths
    try:
        at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
        assert not at.exception, at.exception
        assert [t.label for t in at.tabs] == ["Overview", "Scenario walkthrough", "Policy comparison",
                                              "Detector diagnostics", "Flow inspector"]
        for cond in ("drift", "stealth50", "noisy", "normal"):
            _by_label(at.selectbox, "Network conditions").select(cond).run()
            assert not at.exception, (cond, at.exception)
        for pol in _by_label(at.selectbox, "Policy to inspect").options:
            _by_label(at.selectbox, "Policy to inspect").select(pol).run()
            assert not at.exception, (pol, at.exception)
            _by_label(at.slider, "Decision number").set_value(3).run()      # decision inspector
            assert not at.exception, (pol, at.exception)
        _by_label(at.number_input, "Scenario seed").set_value(20_007).run()
        assert not at.exception, at.exception
        for cls in ("normal", "dos", "u2r"):                                  # flow inspector
            _by_label(at.selectbox, "True class").select(cls).run()
            assert not at.exception, (cls, at.exception)
    finally:
        os.chdir(cwd)
