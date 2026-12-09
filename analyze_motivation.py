"""Regenerate motivation figures, tables, and the report from saved checkpoints."""

import argparse
from pathlib import Path

from motivation.report import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if not (args.run / "config.json").is_file():
        parser.error("Expected an experiment directory with config.json")
    generate(args.run)


if __name__ == "__main__":
    main()
