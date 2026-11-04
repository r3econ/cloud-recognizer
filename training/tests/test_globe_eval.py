from pathlib import Path

from cloudrec.decision import Decision, Prediction
from cloudrec.globe_eval import GLOBE_GROUP_TO_LABELS, GlobeItem, is_hit, load_globe_items, usable


def cloud(label):
    return Decision("cloud", (Prediction(label, .7),))


def test_hit_when_top_in_merged_group():
    assert is_hit(cloud("cirrostratus"), frozenset({"cirrus/cirrostratus"}))


def test_any_selected_group_counts():
    assert is_hit(cloud("stratocumulus"), frozenset({"cumulus", "stratocumulus"}))


def test_wrong_type_is_miss():
    assert not is_hit(cloud("cumulonimbus"), frozenset({"cumulus"}))


def test_not_sky_is_miss():
    assert not is_hit(Decision("not_sky", ()), frozenset({"cumulus"}))


def test_clear_sky_hit():
    assert is_hit(Decision("clear_sky", ()), frozenset({"clearsky"}))


def test_nimbostratus_cannot_hit():  # documents the known gap: GLOBE has no nimbostratus group
    assert not any(is_hit(cloud("nimbostratus"), frozenset({g})) for g in GLOBE_GROUP_TO_LABELS)


def test_smoke_only_items_unusable():
    assert not usable(GlobeItem("u", frozenset({"smoke/haze", "dust"})))
    assert not usable(GlobeItem("u", frozenset()))
    assert usable(GlobeItem("u", frozenset({"dust", "cumulus"})))


def test_load_globe_items_parses_sample():
    items = load_globe_items(Path(__file__).parent / "data/globe_sample.csv")
    assert len(items) == 15  # 3 observations × 5 directions (N, E, S, W, Up)
    assert all(i.photo_url.startswith("https://") for i in items)
    assert all(i.groups <= set(GLOBE_GROUP_TO_LABELS) for i in items)
    assert items[0].groups == frozenset({"cirrocumulus/altocumulus"})
