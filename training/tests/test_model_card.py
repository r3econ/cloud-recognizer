from cloudrec.config import RecognizerConfig
from cloudrec.labels import ALL_LABELS
from cloudrec.model_card import render_model_card

REPORT = {"counts": {"cumulus": {"ccsn": 182, "imgw": 120}, "not_sky": {"openimages": 1000},
                     "contrail": {"ccsn": 200}, "stratus": {"extra": 5}}, "skipped": []}
METRICS = {"n": 692, "top1": 0.71, "top3": 0.9,
           "per_class": {"cumulus": {"count": 40, "top1": 0.7}, "contrail": {"count": 30, "top1": 0.9}}}
GLOBE = {"n": 480, "failed": 20, "hit_rate": 0.42, "not_sky_answers": 50, "per_group": {}, "per_direction": {}}


def test_model_card_lists_sources_and_licenses():
    card = render_model_card(REPORT, METRICS, GLOBE, list(ALL_LABELS), RecognizerConfig(), "1.0.0")
    for s in ("CC BY 4.0", "CC0", "CC BY 2.0", "Apache 2.0", "10.1002/qj.4865", "10.1029/2018GL077787", "ImageNet",
              "1.0.0", "71.0%", "42.0%"):
        assert s in card, s


def test_model_card_flags_extra_data_license():
    card = render_model_card(REPORT, METRICS, None, list(ALL_LABELS), RecognizerConfig(), "1.0.0")
    assert "record before release" in card
