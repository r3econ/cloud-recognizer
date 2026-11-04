"""Command line entry point: `python -m cloudrec <command>`."""
import argparse
import logging
from pathlib import Path

from .config import RecognizerConfig, save_config
from .fixtures import write_contract_fixtures
from .labels import ALL_LABELS, write_labels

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
    rows = prepare(RAW_DIR, PREPARED_DIR, use_ccsn=not args.no_ccsn)
    print(f"prepared {len(rows)} images into {PREPARED_DIR}")


def cmd_contract(args) -> None:
    labels, config = list(ALL_LABELS), RecognizerConfig()
    write_labels(labels, MODEL_DIR / "labels.json")
    save_config(config, MODEL_DIR / "recognizer_config.json")
    write_contract_fixtures(MODEL_DIR, labels, config)
    print(f"wrote contract files to {MODEL_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="cloudrec")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("contract", help="write provisional labels, config and decision/smoothing fixtures") \
        .set_defaults(func=cmd_contract)
    commands.add_parser("download", help="download CCSN, the IMGW sample and Open Images negatives") \
        .set_defaults(func=cmd_download)
    prepare_parser = commands.add_parser("prepare", help="normalize raw data into training/data/prepared")
    prepare_parser.add_argument("--no-ccsn", action="store_true", help="leave CCSN out (drops the contrail class)")
    prepare_parser.set_defaults(func=cmd_prepare)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
