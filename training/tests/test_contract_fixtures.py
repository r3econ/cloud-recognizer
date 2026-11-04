import json

import numpy as np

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
