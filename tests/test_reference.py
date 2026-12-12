"""Doktor referansı, büzülme ve yeniden kalibrasyon için testler (TensorFlow gerektirmez)."""
import numpy as np
import pytest

from tipai.calibration import CalibrationManager, UserProfile
from tipai.preprocessing import preprocess_base
from tipai.reference import conf_from_se, shrink, walsh_reference
from tipai.solver import ParameterSolver
from tipai.validation import SLOTS, draw_truth, simulate


def test_shrink_moves_toward_data_as_data_gets_precise():
    prior, data = 30.0, 45.0
    m_wide, se_wide = shrink(data, 0.5, prior, 0.2)    # veri belirsiz -> referansa yakın
    m_tight, se_tight = shrink(data, 0.03, prior, 0.2)  # veri kesin -> veriye yakın
    assert abs(m_wide - prior) < abs(m_wide - data)
    assert abs(m_tight - data) < abs(m_tight - prior)
    assert se_tight < se_wide


def test_shrink_without_data_returns_prior_and_prior_uncertainty():
    m, se = shrink(None, None, 30.0, 0.25)
    assert m == 30.0 and se == 0.25
    assert shrink(40.0, 0.1, None, 0.25) == (40.0, 0.1)


def test_conf_decreases_with_uncertainty():
    assert conf_from_se(0.05) > conf_from_se(0.2) > conf_from_se(0.5)
    assert 0.0 <= conf_from_se(10.0) <= 1.0


def test_walsh_reference_formula():
    r = walsh_reference(tdd_units=40.0, weight_kg=70.0)
    assert r["ISF"] == pytest.approx(1960 / 40)
    assert r["ICR"] == pytest.approx(5.7 * 70 / 40)
    assert r["CS"] == pytest.approx(r["ISF"] / r["ICR"])
    with pytest.raises(ValueError):
        walsh_reference(0, 70)


def _df(days=30, k=3):
    tr = draw_truth(np.random.default_rng(k))
    return tr, preprocess_base(simulate(tr, days, "noisy", k, "regular"))


def test_reference_only_slot_keeps_reference_and_stays_hidden():
    ref = {s: {"ISF": 40.0, "CS": 3.0} for s in SLOTS}
    res = ParameterSolver(initial_params=ref).analyze(_df(days=1)[1])  # neredeyse veri yok
    for s in SLOTS:
        assert res[s]["ISF"] == pytest.approx(40.0, rel=0.2)
        assert res[s]["visible"] is False  # referans tek başına Faz 2'ye yetmez


def test_recalibration_marks_slots_and_clears_request():
    tr, df = _df()
    ref = {s: {"ISF": tr[s]["ISF"], "CS": tr[s]["CS"]} for s in SLOTS}
    sv = ParameterSolver(initial_params=ref)
    sv.analyze(df)
    sv.request_recalibration(slots=["Morning"], keep_days=7)
    res = sv.analyze(df)
    assert res["Morning"]["recalibrated"] is True
    assert res["Evening"]["recalibrated"] is False
    assert sv.analyze(df)["Morning"]["recalibrated"] is False  # istek tek seferlik


def test_recalibration_with_new_reference_uses_it():
    tr, df = _df()
    sv = ParameterSolver(initial_params={s: {"ISF": 10.0, "CS": 1.0} for s in SLOTS})
    new = {s: {"ISF": tr[s]["ISF"], "CS": tr[s]["CS"]} for s in SLOTS}
    sv.request_recalibration(keep_days=14, new_reference=new, new_source="doctor_monitored")
    assert sv.initial_params["Morning"]["ISF"] == pytest.approx(tr["Morning"]["ISF"])
    sv.analyze(df)


def test_recalibration_rejects_unknown_slot():
    with pytest.raises(ValueError):
        ParameterSolver().request_recalibration(slots=["Noon"])


def test_manager_message_on_recalibration_and_no_dose_text():
    sv = ParameterSolver()
    mgr = CalibrationManager(UserProfile(user_id="u1"))
    mgr.request_recalibration(sv, slots=["Night"], keep_days=14)
    msgs = mgr.get_user_messages()
    assert any(m["type"] == "recalibration_requested" for m in msgs)
    assert not any("ünite" in m["message"].lower() for m in msgs)  # doz dili yok


def test_legacy_mode_still_works():
    res = ParameterSolver(conf_mode="legacy").analyze(_df()[1])
    assert set(res) == set(SLOTS)
