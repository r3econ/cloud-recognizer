import numpy as np

from cloudrec.config import RecognizerConfig
from cloudrec.decision import Decision, Smoother, decide
from cloudrec.labels import ALL_LABELS

L, CFG = list(ALL_LABELS), RecognizerConfig()


def probs(**kw):
    v = np.zeros(len(L), np.float32)
    for k, x in kw.items():
        v[L.index(k)] = x
    return v


def test_cloud_top3_sorted():
    d = decide(probs(cumulus=.6, stratocumulus=.2, altocumulus=.1, not_sky=.1), L, 120, CFG)
    assert d.state == "cloud"
    assert [(p.label, round(p.confidence, 2)) for p in d.predictions] == [("cumulus", .6), ("stratocumulus", .2), ("altocumulus", .1)]


def test_low_confidence_sky_is_uncertain_with_guesses():
    d = decide(probs(cumulus=.35, stratus=.33, cirrus=.32), L, 120, CFG)
    assert d.state == "uncertain"
    assert [(p.label, round(p.confidence, 2)) for p in d.predictions] == [("cumulus", .35), ("stratus", .33), ("cirrus", .32)]


def test_low_confidence_clear_sky_is_still_clear_sky():
    assert decide(probs(clear_sky=.3, cirrus=.25, stratus=.25, cumulus=.2), L, 120, CFG) == Decision("clear_sky", ())


def test_threshold_is_inclusive():
    assert decide(probs(cumulus=.4, stratus=.3, cirrus=.3), L, 120, CFG).state == "cloud"


def test_not_sky_on_top():
    assert decide(probs(not_sky=.5, cumulus=.45, stratus=.05), L, 120, CFG) == Decision("not_sky", ())


def test_clear_sky():
    assert decide(probs(clear_sky=.7, cirrus=.3), L, 120, CFG) == Decision("clear_sky", ())


def test_dark_frame_is_not_sky():
    p = probs(cumulus=.9, stratus=.1)
    assert decide(p, L, 11.9, CFG).state == "not_sky"
    assert decide(p, L, 12.0, CFG).state == "cloud"


def test_ties_prefer_lower_index():
    d = decide(probs(cirrus=.45, altocumulus=.45, stratus=.1), L, 120, CFG)
    assert [p.label for p in d.predictions] == ["altocumulus", "cirrus", "stratus"]


def test_special_labels_excluded_from_predictions():
    d = decide(probs(cumulus=.5, clear_sky=.3, not_sky=.15, stratus=.05), L, 120, CFG)
    assert [p.label for p in d.predictions][:2] == ["cumulus", "stratus"] and len(d.predictions) == 3


def test_smoother_mean_within_window():
    s, a, b, c = Smoother(1.0), probs(cumulus=1), probs(stratus=1), probs(cirrus=1)
    s.add(0.0, a)
    s.add(0.5, b)
    assert np.allclose(s.add(0.9, c), (a + b + c) / 3)


def test_smoother_drops_frames_at_window_edge():
    s = Smoother(1.0)
    s.add(0.0, probs(cumulus=1))
    assert np.allclose(s.add(1.0, probs(stratus=1)), probs(stratus=1))


def test_smoother_resets_when_time_goes_backwards():
    s = Smoother(1.0)
    s.add(5.0, probs(cumulus=1))
    assert np.allclose(s.add(1.0, probs(stratus=1)), probs(stratus=1))


def test_smoother_reset_clears_history():
    s = Smoother(1.0)
    s.add(0.0, probs(cumulus=1))
    s.reset()
    assert np.allclose(s.add(0.5, probs(stratus=1)), probs(stratus=1))
