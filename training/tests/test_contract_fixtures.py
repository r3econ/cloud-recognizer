import json

import numpy as np
import pytest

from cloudrec.config import RecognizerConfig
from cloudrec.decision import Smoother, decide
from cloudrec.fixtures import write_contract_fixtures
from cloudrec.labels import ALL_LABELS

L, CFG = list(ALL_LABELS), RecognizerConfig()


def test_decision_fixture_matches_reference(tmp_path):
    write_contract_fixtures(tmp_path, L, CFG)
    data = json.loads((tmp_path / "fixtures/decision_cases.json").read_text())
    assert len(data["cases"]) >= 8 and data["labels"] == L
    assert data["config"] == CFG.to_json_dict()
    for case in data["cases"]:
        d = decide(case["probabilities"], L, case["meanBrightness"], CFG)
        assert case["expected"] == {"state": d.state,
                                    "predictions": [{"label": p.label, "confidence": p.confidence} for p in d.predictions]}


def test_smoothing_fixture_matches_reference(tmp_path):
    write_contract_fixtures(tmp_path, L, CFG)
    data = json.loads((tmp_path / "fixtures/smoothing_cases.json").read_text())
    assert len(data["cases"]) >= 3 and data["labels"] == L
    for case in data["cases"]:
        s = Smoother(data["windowSeconds"])
        out = None
        for f in case["frames"]:
            out = s.add(f["t"], f["probabilities"])
        assert np.allclose(out, case["expectedSmoothed"], atol=1e-6)


def test_decision_cases_follow_config_threshold():
    from cloudrec.fixtures import make_decision_cases
    cfg = RecognizerConfig(min_confidence=0.3)
    cases = {c["name"]: c for c in make_decision_cases(L, cfg)["cases"]}
    assert cases["low_confidence_is_uncertain"]["expected"]["state"] == "uncertain"
    assert cases["low_confidence_clear_sky"]["expected"]["state"] == "clear_sky"
    inclusive = cases["threshold_is_inclusive"]
    assert max(inclusive["probabilities"]) == pytest.approx(0.3) and inclusive["expected"]["state"] == "cloud"


def test_contract_fixtures_without_contrail(tmp_path):
    labels = [l for l in L if l != "contrail"]
    write_contract_fixtures(tmp_path, labels, CFG)
    for name in ("decision_cases.json", "smoothing_cases.json"):
        data = json.loads((tmp_path / "fixtures" / name).read_text())
        assert data["labels"] == labels and "contrail" not in json.dumps(data["labels"])
        frames = data["cases"][0].get("frames") or [data["cases"][0]]
        assert len(frames[0]["probabilities"]) == 12


def test_provisional_contract_keeps_existing_files(tmp_path):
    from cloudrec.config import load_config, save_config
    from cloudrec.fixtures import write_provisional_contract
    from cloudrec.labels import read_labels, write_labels
    labels = [l for l in L if l != "contrail"]
    write_labels(labels, tmp_path / "labels.json")
    save_config(RecognizerConfig(min_confidence=0.3), tmp_path / "recognizer_config.json")
    write_provisional_contract(tmp_path)
    assert read_labels(tmp_path / "labels.json") == labels
    assert load_config(tmp_path / "recognizer_config.json").min_confidence == 0.3
    assert json.loads((tmp_path / "fixtures/decision_cases.json").read_text())["labels"] == labels


def test_provisional_contract_creates_missing_files(tmp_path):
    from cloudrec.config import load_config
    from cloudrec.fixtures import write_provisional_contract
    from cloudrec.labels import read_labels
    write_provisional_contract(tmp_path)
    assert read_labels(tmp_path / "labels.json") == L
    assert load_config(tmp_path / "recognizer_config.json") == RecognizerConfig()
