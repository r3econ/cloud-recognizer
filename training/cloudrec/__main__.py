"""Command line entry point: `python -m cloudrec <command>`."""
import argparse
from pathlib import Path

from .config import RecognizerConfig, save_config
from .fixtures import write_contract_fixtures
from .labels import ALL_LABELS, write_labels

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "model"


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
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
