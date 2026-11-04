import json

from cloudrec.config import RecognizerConfig, load_config, save_config


def test_config_json_uses_camel_case(tmp_path):
    save_config(RecognizerConfig(), tmp_path / "c.json")
    assert json.loads((tmp_path / "c.json").read_text()) == {
        "inputSize": 224, "minConfidence": 0.4, "minMeanBrightness": 12.0,
        "smoothingWindowSeconds": 1.0, "maxFramesPerSecond": 5.0, "topK": 3}
    assert load_config(tmp_path / "c.json") == RecognizerConfig()
