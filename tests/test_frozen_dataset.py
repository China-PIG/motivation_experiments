from io import BytesIO
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from motivation.dataset import LOGIC_FILES, SPLITS, verify_panel
from motivation.protocol import EpisodeDataset, prepare_run_data
from motivation.storage import file_digest, read
from prepare_alfworld import DEFAULT_PLAN, GAME_URL, TRAJECTORY_URL, extract_panel, install_full
from run_alfworld import ROOT, play
from run_motivation import config_from, main


class TestFrozenData(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.plan = {stage: [] for stage in SPLITS}
        for stage, split in SPLITS.items():
            game = Path("json_2.1.1") / split / "pick_clean_then_place_fixture" / stage / "game.tw-pddl"
            path = self.source / game
            path.parent.mkdir(parents=True)
            path.write_text(stage)
            traj = path.with_name("traj_data.json")
            traj.write_text("{}")
            self.plan[stage].append({"path": game.as_posix(), "split": split, "game_sha256": file_digest(path),
                                     "trajectory_metadata_sha256": file_digest(traj)})
        (self.source / "logic").mkdir()
        for name in LOGIC_FILES:
            (self.source / "logic" / name).write_text(name)

    def test_extracts_only_selected_files_from_directory_and_zips(self):
        self.source.joinpath("unselected").write_text("omit")
        from_directory = self.root / "directory"
        extract_panel(self.plan, from_directory, source=self.source)
        games, trajectories = self.root / "games.zip", self.root / "trajectories.zip"
        with ZipFile(games, "w") as game_zip, ZipFile(trajectories, "w") as traj_zip:
            for stage in SPLITS:
                game = Path(self.plan[stage][0]["path"])
                game_zip.write(self.source / game, game.as_posix())
                traj = game.with_name("traj_data.json")
                traj_zip.write(self.source / traj, traj.as_posix())
            game_zip.writestr("extra/unselected", "omit")
        from_zips = self.root / "zips"
        extract_panel(self.plan, from_zips, games_zip=games, trajectories_zip=trajectories,
                      logic_dir=self.source / "logic")

        def files_under(root):
            return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}

        contents = files_under(from_directory)
        self.assertEqual(files_under(from_zips), contents)
        self.assertEqual(len(contents), 8)
        self.assertEqual([Path(path).parent.name for path in verify_panel(from_zips, self.plan)["train"]],
                         ["bootstrap", "stream"])

    def test_verify_rejects_modified_games_and_missing_metadata(self):
        for name in ("game.tw-pddl", "traj_data.json"):
            with self.subTest(name=name):
                output = self.root / name
                extract_panel(self.plan, output, source=self.source)
                target = (output / self.plan["stream"][0]["path"]).with_name(name)
                if name == "game.tw-pddl":
                    target.write_text("tampered")
                else:
                    target.unlink()
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    verify_panel(output, self.plan)

    def test_full_installer_requests_only_the_two_text_archives(self):
        def archive_bytes(filename):
            output = BytesIO()
            with ZipFile(output, "w") as zip_file:
                for stage in SPLITS:
                    path = Path(self.plan[stage][0]["path"]).with_name(filename)
                    zip_file.write(self.source / path, path.as_posix())
                zip_file.writestr("detectors/model.pth", "unused")
            output.seek(0)
            return output

        output = self.root / "full"
        with patch("prepare_alfworld.urlopen", side_effect=[
            archive_bytes("traj_data.json"), archive_bytes("game.tw-pddl"),
        ]) as fetch, patch("prepare_alfworld.files", return_value=self.root):
            (self.root / "data").symlink_to(self.source / "logic", target_is_directory=True)
            install_full(output)

        self.assertEqual([call.args[0] for call in fetch.call_args_list], [TRAJECTORY_URL, GAME_URL])
        self.assertFalse((output / "detectors").exists())
        self.assertEqual(len(verify_panel(output, self.plan)["valid_unseen"]), 1)

    def test_rejects_invalid_plan_path(self):
        self.plan["stream"][0]["path"] = "json_2.1.1/train/../../outside/game.tw-pddl"
        with self.assertRaisesRegex(ValueError, "Invalid stream game path"):
            extract_panel(self.plan, self.root / "bad", source=self.source)


@unittest.skipUnless(os.environ.get("ALFWORLD_FROZEN_DATA"), "Set ALFWORLD_FROZEN_DATA to the real minimal data root")
class TestOfficialFrozenPanel(unittest.TestCase):
    def test_offline_runs_all_games_without_scanning_or_resampling(self):
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

        # Official held-out walkthroughs use PDDL IDs. Reuse the live environment's
        # names when issuing those commands through the production action parser.
        names = {}
        load = AlfredDemangler.load

        def capture_names(env, *args, **kwargs):
            load(env, *args, **kwargs)
            names.clear()
            names.update((item.id, item.name.strip()) for item in env._entity_infos.values())

        data = Path(os.environ["ALFWORLD_FROZEN_DATA"]).resolve()
        config_path = ROOT / "configs/alfworld-maas-targeted.yaml"
        cfg = config_from(config_path)
        with TemporaryDirectory() as directory, patch.object(
            AlfredDemangler, "load", capture_names,
        ), patch(
            "alfworld.agents.environment.alfred_tw_env.AlfredTWEnv.collect_game_files",
            side_effect=AssertionError("Directory scan during frozen loading"),
        ), patch("motivation.sampling.task_plan", side_effect=AssertionError("Resampled a frozen panel")), patch(
            "run_motivation.settings", side_effect=AssertionError("Requested model credentials"),
        ):
            run = Path(directory) / "run"
            self.assertEqual(main(["--plan-only", "--config", str(config_path), "--data", str(data),
                                   "--task-plan", str(DEFAULT_PLAN), "--out", str(run)]), 0)
            self.assertEqual((run / "task_plan.json").read_bytes(), DEFAULT_PLAN.read_bytes())
            plan, train, unseen = prepare_run_data(run, data, cfg)
            self.assertEqual([len(plan[stage]) for stage in SPLITS], [18, 24, 12])
            self.assertEqual([len(train.game_files), len(unseen.game_files)], [42, 12])
            for stage, split in SPLITS.items():
                dataset = train if split == "train" else unseen
                for task in plan[stage]:
                    with self.subTest(task=task["id"]):
                        game = data / task["path"]
                        actions = iter(read(game)["walkthrough"])
                        def ask(prompt, max_tokens):
                            action = next(actions, None)
                            self.assertIsNotNone(action, "Game did not terminate after its official walkthrough")
                            return re.sub(r"\S+_bar_\S+", lambda match: names[match[0]], action)

                        result = play(EpisodeDataset(dataset), game, split, 1, ask, cfg["max_steps"],
                                      {task["group"]: []})
                        self.assertTrue(result["success"], result["steps"][-1]["observation"])
