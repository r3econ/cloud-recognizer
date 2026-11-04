import json

import pytest

from cloudrec.labels import ALL_LABELS, ordered_labels, read_labels, write_labels


def test_all_labels_sorted_and_complete():
    assert ALL_LABELS == ("altocumulus", "altostratus", "cirrocumulus", "cirrostratus", "cirrus",
                          "clear_sky", "contrail", "cumulonimbus", "cumulus", "nimbostratus",
                          "not_sky", "stratocumulus", "stratus")


def test_ordered_labels_without_contrail():
    assert ordered_labels(set(ALL_LABELS) - {"contrail"}) == [l for l in ALL_LABELS if l != "contrail"]


def test_ordered_labels_rejects_unknown():
    with pytest.raises(ValueError):
        ordered_labels(set(ALL_LABELS) | {"fog"})


def test_ordered_labels_requires_special_classes():
    with pytest.raises(ValueError):
        ordered_labels(set(ALL_LABELS) - {"not_sky"})


def test_labels_round_trip(tmp_path):
    write_labels(list(ALL_LABELS), tmp_path / "labels.json")
    assert json.loads((tmp_path / "labels.json").read_text()) == {"modelVersion": "1.0.0", "labels": list(ALL_LABELS)}
    assert read_labels(tmp_path / "labels.json") == list(ALL_LABELS)
