"""Çözücü için duman testi. TensorFlow gerektirmez.

Çalıştırma (depo kökünden):  python -m pytest tests
Bu testler doğruluğu değil, sözleşmeyi (çıktı alanları, sınırlar, ICR = ISF/CS) denetler.
"""
import glob
import os

import pandas as pd
import pytest

from tipai.preprocessing import preprocess_base
from tipai.solver import CONF_THRESHOLDS, ParameterSolver
from tipai.time_context import TimeContext

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = sorted(glob.glob(os.path.join(ROOT, "data", "*train*.csv")))
SLOTS = ["Morning", "Afternoon", "Evening", "Night"]
KEYS = {"ISF", "CS", "ICR", "tau_min", "Drift", "Conf", "phase",
        "data_tier", "n_correction", "n_mixed", "visible"}


def test_hour_to_slot():
    assert TimeContext.hour_to_slot(6) == "Morning"
    assert TimeContext.hour_to_slot(11) == "Afternoon"
    assert TimeContext.hour_to_slot(16) == "Evening"
    assert TimeContext.hour_to_slot(23) == "Night"
    assert TimeContext.hour_to_slot(3) == "Night"


@pytest.mark.skipif(not TRAIN, reason="data/ klasöründe eğitim dosyası yok")
def test_solver_output_contract():
    df = preprocess_base(pd.read_csv(TRAIN[0]))
    res = ParameterSolver().analyze(df)
    assert set(res) == set(SLOTS)
    for slot, r in res.items():
        assert KEYS <= set(r), slot
        assert 0.0 <= r["Conf"] <= 1.0
        assert r["visible"] == (r["Conf"] >= CONF_THRESHOLDS["phase2_entry"])
        if r["ISF"] is not None and r["CS"]:
            assert r["ICR"] == pytest.approx(r["ISF"] / r["CS"], abs=0.02)


def test_simulator_runs_and_solver_accepts_it():
    import numpy as np
    from tipai.validation import draw_truth, evaluate, simulate

    truth = draw_truth(np.random.default_rng(0))
    raw = simulate(truth, days=14, scenario="ideal", seed=0)
    out = evaluate(truth, raw)
    assert list(out["slot"]) == SLOTS
