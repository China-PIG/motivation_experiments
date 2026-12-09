"""Files required by a frozen ALFWorld panel."""

from pathlib import Path, PurePosixPath
import re

from .storage import file_digest


SPLITS = {"bootstrap": "train", "stream": "train", "heldout": "valid_unseen"}
LOGIC_FILES = ("alfred.pddl", "alfred.twl2")


def panel_files(plan):
    """Return allowed asset paths and hashes and the two ordered environment lists."""
    if not isinstance(plan, dict):
        raise ValueError("Expected an ALFWorld task plan object")
    hashes = {}
    games = {split: [] for split in SPLITS.values()}
    instances = set()
    for stage, split in SPLITS.items():
        tasks = plan.get(stage)
        if not isinstance(tasks, list):
            raise ValueError(f"Task plan has no {stage} list")
        for task in tasks:
            value = task.get("path") if isinstance(task, dict) else None
            relative = PurePosixPath(value if isinstance(value, str) else "")
            parts = relative.parts
            if (len(parts) != 5 or parts[:2] != ("json_2.1.1", split)
                    or parts[-1] != "game.tw-pddl" or ".." in parts
                    or relative.as_posix() != value or task.get("split") != split):
                raise ValueError(f"Invalid {stage} game path: {value!r}")
            instance = parts[2:4]
            if instance in instances:
                raise ValueError(f"Repeated frozen game instance: {value}")
            instances.add(instance)
            games[split].append(relative)
            for path, key in ((relative, "game_sha256"),
                              (relative.with_name("traj_data.json"), "trajectory_metadata_sha256")):
                expected = task.get(key)
                if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                    raise ValueError(f"Missing or invalid SHA256 for {path}")
                hashes[path] = expected
    if not plan["bootstrap"]:
        raise ValueError("The frozen task plan has no Bootstrap tasks")
    return hashes, games


def verify_panel(data, plan):
    """Check selected files directly, without consulting unselected paths."""
    data = Path(data).resolve()
    hashes, games = panel_files(plan)
    for relative, expected in hashes.items():
        path = (data / relative).resolve()
        if not path.is_relative_to(data) or not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Frozen task is missing or has changed: {relative} (SHA256 mismatch or missing file)")
    return {split: [str(data / path) for path in paths] for split, paths in games.items()}


def require_logic(data):
    for name in LOGIC_FILES:
        path = data / "logic" / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing ALFWorld logic file: {path}")
