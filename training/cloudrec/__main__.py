"""Command line entry point: `python -m cloudrec <command>`."""
import argparse
import logging
from pathlib import Path

from .config import save_config
from .fixtures import write_provisional_contract

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "model"
DATA_DIR = REPO_ROOT / "training" / "data"
RAW_DIR = DATA_DIR / "raw"


PREPARED_DIR = DATA_DIR / "prepared"


def cmd_download(args) -> None:
    from .download import download_ccsn, download_imgw, download_openimages_negatives
    for step in (download_imgw, download_ccsn, download_openimages_negatives):
        print(f"{step.__name__}: {step(RAW_DIR)}")


def cmd_prepare(args) -> None:
    from .prepare import prepare
    embed = None
    if not args.no_embed:
        from .embeddings import mobilenet_embedder
        embed = mobilenet_embedder()
    rows = prepare(RAW_DIR, PREPARED_DIR, use_ccsn=not args.no_ccsn, embed=embed)
    print(f"prepared {len(rows)} images into {PREPARED_DIR}")


ARTIFACTS_DIR = REPO_ROOT / "training" / "artifacts"


def cmd_train(args) -> None:
    from .train import train
    result = train(PREPARED_DIR / "manifest.csv", PREPARED_DIR, ARTIFACTS_DIR)
    print(f"saved model to {result.saved_model_dir} ({len(result.labels)} labels)")


def cmd_export(args) -> None:
    import shutil
    from .export import export_tflite
    path = export_tflite(ARTIFACTS_DIR / "saved_model", MODEL_DIR / "cloud_classifier.tflite")
    shutil.copy(ARTIFACTS_DIR / "labels.json", MODEL_DIR / "labels.json")
    print(f"wrote {path} ({path.stat().st_size / 1024 / 1024:.2f} MiB)")


def cmd_evaluate(args) -> None:
    from dataclasses import replace
    from .config import load_config
    from .evaluate import evaluate, metrics, pick_threshold, threshold_table, write_report
    config_path = MODEL_DIR / "recognizer_config.json"
    sources = (MODEL_DIR / "cloud_classifier.tflite", MODEL_DIR / "labels.json", PREPARED_DIR / "manifest.csv",
               PREPARED_DIR)
    # pick the threshold on val, report on test, so the test numbers stay unbiased
    threshold = pick_threshold(threshold_table(evaluate(*sources, split="val"), load_config(config_path)))
    config = replace(load_config(config_path), min_confidence=threshold)
    save_config(config, config_path)
    test = evaluate(*sources, split="test")
    m = metrics(test)
    write_report(m, threshold_table(test, config), MODEL_DIR / "eval", chosen_threshold=threshold)
    print(f"test top-1 {m['top1']:.1%}, top-3 {m['top3']:.1%}; minConfidence = {threshold}")


def cmd_fixtures(args) -> None:
    from .config import load_config
    from .fixtures import make_image_fixtures, write_contract_fixtures
    from .labels import read_labels
    from .prepare import read_manifest
    from .tflite_runner import TFLiteClassifier
    labels, config = read_labels(MODEL_DIR / "labels.json"), load_config(MODEL_DIR / "recognizer_config.json")
    write_contract_fixtures(MODEL_DIR, labels, config)
    make_image_fixtures(read_manifest(PREPARED_DIR / "manifest.csv"), PREPARED_DIR,
                        TFLiteClassifier(MODEL_DIR / "cloud_classifier.tflite"), labels, config,
                        MODEL_DIR / "fixtures", raw_dir=RAW_DIR)
    print(f"wrote decision, smoothing, image and tensor fixtures to {MODEL_DIR / 'fixtures'}")


def cmd_card(args) -> None:
    import json
    from .config import load_config
    from .model_card import render_model_card
    labels_doc = json.loads((MODEL_DIR / "labels.json").read_text())
    globe_path = MODEL_DIR / "eval" / "globe.json"
    card = render_model_card(json.loads((PREPARED_DIR / "prepare_report.json").read_text()),
                             json.loads((MODEL_DIR / "eval" / "metrics.json").read_text()),
                             json.loads(globe_path.read_text()) if globe_path.exists() else None,
                             labels_doc["labels"], load_config(MODEL_DIR / "recognizer_config.json"),
                             labels_doc["modelVersion"])
    (MODEL_DIR / "MODEL_CARD.md").write_text(card)
    print(f"wrote {MODEL_DIR / 'MODEL_CARD.md'}")


def cmd_globe_eval(args) -> None:
    from .globe_eval import run_globe_eval, write_globe_report
    result = run_globe_eval(MODEL_DIR, DATA_DIR / "globe")
    write_globe_report(result, MODEL_DIR / "eval")
    print(f"GLOBE: {result['n']} photos, hit rate {result['hit_rate']:.1%}")


def cmd_contract(args) -> None:
    write_provisional_contract(MODEL_DIR)
    print(f"wrote decision/smoothing fixtures to {MODEL_DIR / 'fixtures'} (labels and config kept if present)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="cloudrec")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("contract", help="write provisional labels, config and decision/smoothing fixtures") \
        .set_defaults(func=cmd_contract)
    commands.add_parser("download", help="download CCSN, the IMGW sample and Open Images negatives") \
        .set_defaults(func=cmd_download)
    prepare_parser = commands.add_parser("prepare", help="normalize raw data into training/data/prepared")
    prepare_parser.add_argument("--no-ccsn", action="store_true", help="leave CCSN out (drops the contrail class)")
    prepare_parser.add_argument("--no-embed", action="store_true",
                                help="skip look-alike neighbour detection (faster, weaker duplicate grouping)")
    prepare_parser.set_defaults(func=cmd_prepare)
    commands.add_parser("train", help="fine-tune the model into training/artifacts").set_defaults(func=cmd_train)
    commands.add_parser("export", help="convert the trained model to model/cloud_classifier.tflite") \
        .set_defaults(func=cmd_export)
    commands.add_parser("evaluate", help="pick minConfidence on val, report on test") \
        .set_defaults(func=cmd_evaluate)
    commands.add_parser("globe-eval", help="check the model on NASA GLOBE phone photos") \
        .set_defaults(func=cmd_globe_eval)
    commands.add_parser("fixtures", help="write image and tensor parity fixtures") \
        .set_defaults(func=cmd_fixtures)
    commands.add_parser("card", help="write model/MODEL_CARD.md").set_defaults(func=cmd_card)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
