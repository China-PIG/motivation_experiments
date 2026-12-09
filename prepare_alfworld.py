"""Prepare or verify the text assets for an ALFWorld experiment."""

import argparse
from contextlib import ExitStack
from importlib.resources import files
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from motivation.dataset import LOGIC_FILES, SPLITS, panel_files, require_logic, verify_panel
from motivation.storage import read
from run_alfworld import ROOT


DEFAULT_PLAN = ROOT / "plans/alfworld-targeted-seed42.json"
GAME_URL = "https://github.com/alfworld/alfworld/releases/download/0.4.0/json_2.1.2_tw-pddl.zip"
TRAJECTORY_URL = "https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip"


def write_asset(root, relative, content):
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)


def copy_logic(destination, source):
    for name in LOGIC_FILES:
        asset = source.joinpath(name)
        write_asset(destination, Path("logic") / name, asset.read_bytes())


def extract_panel(plan, output, *, source=None, games_zip=None, trajectories_zip=None, logic_dir=None):
    if output.exists() or output.is_symlink():
        raise ValueError(f"Choose a new output directory: {output}")
    hashes, _ = panel_files(plan)
    if source is not None:
        verify_panel(source, plan)
    logic = logic_dir if logic_dir is not None else (
        source / "logic" if source is not None else files("alfworld").joinpath("data"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".alfworld-", dir=output.parent) as scratch, ExitStack() as stack:
        staging = Path(scratch) / "dataset"
        if source is None:
            archives = {
                "game.tw-pddl": stack.enter_context(ZipFile(games_zip)),
                "traj_data.json": stack.enter_context(ZipFile(trajectories_zip)),
            }
        for relative in hashes:
            if source is not None:
                content = (source / relative).read_bytes()
            else:
                try:
                    content = archives[relative.name].read(relative.as_posix())
                except KeyError as exc:
                    raise ValueError(f"Archive is missing frozen task file: {relative}") from exc
            write_asset(staging, relative, content)
        copy_logic(staging, logic)
        require_logic(staging)
        verify_panel(staging, plan)
        staging.rename(output)


def install_full(output):
    """Download all official text instances, with no visual dependencies."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".alfworld-", dir=output.parent) as scratch:
        archive_path = Path(scratch) / "asset.zip"
        for url, filename in ((TRAJECTORY_URL, "traj_data.json"), (GAME_URL, "game.tw-pddl")):
            print(f"Downloading {url}", flush=True)
            with urlopen(url, timeout=120) as response, archive_path.open("wb") as dest:
                copyfileobj(response, dest)
            with ZipFile(archive_path) as archive:
                for entry in archive.infolist():
                    path = PurePosixPath(entry.filename)
                    if (len(path.parts) == 5 and path.parts[0] == "json_2.1.1"
                            and path.name == filename and ".." not in path.parts):
                        write_asset(output, path, archive.read(entry))
    copy_logic(output, files("alfworld").joinpath("data"))


def verify_environment(data, plan, games):
    from motivation.protocol import first_state
    from run_alfworld import load_environments

    train, unseen = load_environments(data, 20, game_files=games)
    for stage, split in SPLITS.items():
        if plan[stage]:
            first_state(train if split == "train" else unseen, data / plan[stage][0]["path"])
            print(f"{stage}: reset succeeded", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)

    extract = modes.add_parser("extract", help="Build a minimal panel locally, without any downloads")
    extract.add_argument("--out", type=Path, required=True)
    extract.add_argument("--task-plan", type=Path, default=DEFAULT_PLAN)
    extract.add_argument("--from-data", type=Path, help="Existing full ALFWorld data directory")
    extract.add_argument("--games-zip", type=Path)
    extract.add_argument("--trajectories-zip", type=Path)
    extract.add_argument("--logic-dir", type=Path, help="Directory containing alfred.pddl and alfred.twl2")

    verify = modes.add_parser("verify", help="Check the frozen panel hashes without scanning the dataset")
    verify.add_argument("--task-plan", type=Path, default=DEFAULT_PLAN)
    verify.add_argument("--data", type=Path, required=True)
    verify.add_argument("--check-environment", action="store_true", help="Reset one instance from each stage")

    full = modes.add_parser("full", help="Download all official text instances")
    full.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.mode == "extract":
            if args.from_data is not None:
                if args.games_zip is not None or args.trajectories_zip is not None:
                    parser.error("Choose --from-data or the two ZIP arguments")
            elif args.games_zip is None or args.trajectories_zip is None:
                parser.error("Supply --from-data or both --games-zip and --trajectories-zip")
            plan = read(args.task_plan)
            extract_panel(plan, args.out, source=args.from_data, games_zip=args.games_zip,
                          trajectories_zip=args.trajectories_zip, logic_dir=args.logic_dir)
            print(f"Prepared and verified minimal ALFWorld data at {args.out}")
        elif args.mode == "verify":
            plan = read(args.task_plan)
            data = args.data.resolve()
            require_logic(data)
            games = verify_panel(data, plan)
            print(f"Verified {sum(map(len, games.values()))} frozen ALFWorld instances")
            if args.check_environment:
                verify_environment(data, plan, games)
        else:
            install_full(args.out)
    except (BadZipFile, ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
