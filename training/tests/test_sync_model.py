import os
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "sync_model.sh"


def make_repo(tmp_path, with_model=True):
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "sync_model.sh")
    model = tmp_path / "model"
    (model / "fixtures" / "tensors").mkdir(parents=True)
    (model / "labels.json").write_text('{"labels": []}')
    (model / "recognizer_config.json").write_text("{}")
    (model / "fixtures" / "decision_cases.json").write_text("{}")
    (model / "fixtures" / "tensors" / "a.png").write_bytes(b"png")
    (model / "MODEL_CARD.md").write_text("# card")
    (tmp_path / "NOTICE").write_text("notice")
    if with_model:
        (model / "cloud_classifier.tflite").write_bytes(b"tflite")
    return tmp_path


def run(repo, *args):
    return subprocess.run(["bash", str(repo / "scripts" / "sync_model.sh"), *args],
                          env={**os.environ, "REPO_ROOT": str(repo)}, capture_output=True, text=True)


def test_sync_check_detects_stale(tmp_path):
    repo = make_repo(tmp_path)
    assert run(repo, "--check").returncode == 1
    assert run(repo).returncode == 0
    assert run(repo, "--check").returncode == 0
    assert (repo / "ios/Sources/CloudRecognizer/ModelFiles/cloud_classifier.tflite").read_bytes() == b"tflite"
    assert (repo / "android/cloudrecognizer/src/main/assets/cloudrecognizer/labels.json").exists()
    assert (repo / "ios/Tests/CloudRecognizerTests/Fixtures/tensors/a.png").exists()
    assert (repo / "android/cloudrecognizer/src/test/resources/fixtures/decision_cases.json").exists()
    assert (repo / "android/cloudrecognizer/src/androidTest/assets/fixtures/tensors/a.png").exists()
    (repo / "model/labels.json").write_text('{"labels": ["x"]}')
    assert run(repo, "--check").returncode == 1


def test_sync_tolerates_missing_model_file(tmp_path):
    repo = make_repo(tmp_path, with_model=False)
    assert run(repo).returncode == 0
    assert not (repo / "ios/Sources/CloudRecognizer/ModelFiles/cloud_classifier.tflite").exists()
    assert run(repo, "--check").returncode == 0


def test_sync_ships_model_card_and_notice(tmp_path):
    repo = make_repo(tmp_path)
    assert run(repo).returncode == 0
    for dest in ("ios/Sources/CloudRecognizer/ModelFiles", "android/cloudrecognizer/src/main/assets/cloudrecognizer"):
        assert (repo / dest / "MODEL_CARD.md").read_text() == "# card"
        assert (repo / dest / "NOTICE").read_text() == "notice"
    (repo / "NOTICE").write_text("changed")
    assert run(repo, "--check").returncode == 1
