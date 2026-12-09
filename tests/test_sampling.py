from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from motivation.sampling import FOCUS, SPLITS, freeze_task_plan, task_plan
from motivation.storage import read, save
from run_alfworld import ROOT, TASK_GROUPS, choose_games
from run_motivation import DEFAULT_CONFIG, config_from, main


TARGETED_CONFIG = ROOT / "configs/alfworld-maas-targeted.yaml"


def game(data, split, group, name, object_name, dest, floor, official_id=None):
    path = data / "json_2.1.1" / split / f"{group}-{object_name}-None-{dest}-{floor}" / name / "game.tw-pddl"
    save(path, {"pddl_problem": name, "solvable": True})
    save(path.with_name("traj_data.json"), {
        "task_id": official_id or name, "task_type": group,
        "pddl_params": {"object_target": object_name, "parent_target": dest, "object_sliced": False},
        "scene": {"floor_plan": f"FloorPlan{floor}", "random_seed": name},
    })
    return path


class TestTargetedSampling(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.cfg = config_from(TARGETED_CONFIG)
        self.train = [
            game(self.root, "train", group, f"t-{group}-{i}", "Apple" if i < 10 else "Spoon",
                 "Cabinet" if i % 2 else "CounterTop", i % 8)
            for group in TASK_GROUPS for i in range(18)
        ]
        self.unseen = [
            game(self.root, "valid_unseen", group, f"u-{group}-{i}", "Apple" if i < 5 else "Potato",
                 "Cabinet" if i % 2 else "CounterTop", 100 + i)
            for group in TASK_GROUPS for i in range(6)
        ]

    def plan(self, train=None, unseen=None):
        return task_plan(self.root, self.train if train is None else train,
                         self.unseen if unseen is None else unseen, self.cfg)

    def test_targeted_panel_has_fixed_sizes_type_order_and_metadata_audit(self):
        duplicate = game(self.root, "valid_unseen", FOCUS[0], "another-path", "Apple", "Cabinet", 199,
                         official_id=f"t-{FOCUS[0]}-0")
        data = self.unseen + [duplicate]
        plan = self.plan(unseen=data)
        self.assertEqual(plan["sampling"]["mode"], "targeted")
        self.assertEqual(plan, self.plan(train=self.train[::-1], unseen=data[::-1]))
        self.assertEqual({stage: len(plan[stage]) for stage in SPLITS},
                         {"bootstrap": 18, "stream": 24, "heldout": 12})
        self.assertEqual([r["group"] for r in plan["stream"][:6]], list(FOCUS) * 2)
        ids = [row["official_task_id"] for stage in SPLITS for row in plan[stage]]
        self.assertEqual(len(set(ids)), 54)
        self.assertTrue(all(row["path"].startswith("json_2.1.1/valid_unseen/") for row in plan["heldout"]))
        self.assertEqual(plan["sampling_seeds"], {"bootstrap": 42, "stream": 43, "heldout": 44})
        self.assertEqual(set(plan["distribution"]["bootstrap"].values()), {0, 6})
        self.assertEqual(set(plan["distribution"]["stream"].values()), {0, 8})
        self.assertEqual(set(plan["distribution"]["heldout"].values()), {0, 4})
        variants = plan["similarity"]["nearest_prior_same_type_goal_variant_to_stream"]
        self.assertEqual(variants["pair_count"], 24)
        self.assertGreater(variants["metrics"]["compatible_object"]["mean"], 0.75)
        self.assertTrue(all(row["selection"]["same_type_reference"] for row in plan["stream"]))
        self.assertTrue(all(len(row["goal"]["subtasks"]) == 4 for row in plan["stream"]))
        for stage, limit in plan["sampling"]["preferred_max_per_type_and_object"].items():
            for group in FOCUS:
                selected = [row for row in plan[stage] if row["group"] == group]
                counts = Counter(row["goal"]["object"] for row in selected)
                self.assertGreater(len(counts), 1)
                for row in selected:
                    if row["selection"]["previous_type_object_count"] >= limit:
                        self.assertTrue(row["selection"]["object_diversity_fallback"])

    def test_selection_ignores_outcomes_and_heldout_cannot_steer_training(self):
        previous = self.plan()
        for idx, path in enumerate(self.train):
            save(path, {**read(path), "outcome": "failure" if idx % 2 else "success",
                        "walkthrough": ["ignored"], "benefit_after_deletion": idx})
            metadata_path = path.with_name("traj_data.json")
            save(metadata_path, {**read(metadata_path), "plan": {"low_actions": ["ignored"]},
                                 "memory_harm": idx})
        changed = self.plan(unseen=self.unseen[::2])
        for stage in ("bootstrap", "stream"):
            self.assertEqual([r["id"] for r in previous[stage]], [r["id"] for r in changed[stage]])
            self.assertEqual([r["selection"] for r in previous[stage]], [r["selection"] for r in changed[stage]])

    def test_small_pool_reports_shortfall_and_keeps_focus(self):
        train = [self.train[0], *[path for path in self.train if FOCUS[0] in str(path)][:4]]
        plan = self.plan(train=train, unseen=[])
        self.assertEqual([len(plan[stage]) for stage in SPLITS], [4, 0, 0])
        self.assertEqual(plan["shortfall"], {"bootstrap": 14, "stream": 24, "heldout": 12})
        self.assertTrue(plan["bootstrap"][-1]["selection"]["object_diversity_fallback"])

    def test_uniform_still_uses_original_scheduler(self):
        config = config_from(DEFAULT_CONFIG)
        uniform = task_plan(self.root, self.train, self.unseen, config)
        bootstrap = choose_games(self.train, 18, 42)
        stream = choose_games(set(self.train) - set(bootstrap), 24, 43)
        heldout = choose_games(self.unseen, 12, 44)
        for stage, expected in zip(SPLITS, (bootstrap, stream, heldout)):
            self.assertEqual([self.root / row["path"] for row in uniform[stage]], expected)
        targeted = self.plan()
        pair = "nearest_prior_same_type_goal_variant_to_stream"
        metric = "compatible_object"
        self.assertGreater(targeted["similarity"][pair]["metrics"][metric]["mean"],
                           uniform["similarity"][pair]["metrics"][metric]["mean"])

    def test_plan_only_is_offline_and_resumes_using_frozen_order(self):
        run = self.root / "run"
        datasets = SimpleNamespace(game_files=self.train), SimpleNamespace(game_files=self.unseen)
        with patch.dict(os.environ, {}, clear=True), patch(
                "motivation.protocol.load_task_environment", return_value=datasets), patch(
                "run_motivation.settings", side_effect=AssertionError("API lookup during planning")):
            code = main(["--plan-only", "--config", str(TARGETED_CONFIG), "--data", str(self.root), "--out", str(run)])
        self.assertEqual(code, 0)
        self.assertFalse((run / "api_checkpoint.sqlite").exists())
        recorded = read(run / "task_plan.json")
        self.assertEqual(recorded, self.plan())
        with patch("motivation.sampling.task_plan", side_effect=AssertionError("Resampled a frozen panel")):
            self.assertEqual(
                recorded, freeze_task_plan(run, self.root, self.train[::-1], self.unseen[::-1], self.cfg))
        target = self.root / recorded["stream"][0]["path"]
        save(target, {"pddl_problem": "changed"})
        with self.assertRaisesRegex(ValueError, "Frozen task is missing or has changed"):
            freeze_task_plan(run, self.root, self.train, self.unseen, self.cfg)

    def test_editing_frozen_order_is_rejected(self):
        run = self.root / "run"
        plan = freeze_task_plan(run, self.root, self.train, self.unseen, self.cfg)
        plan["stream"].reverse()
        save(run / "task_plan.json", plan)
        with self.assertRaisesRegex(ValueError, "Frozen task plan"):
            freeze_task_plan(run, self.root, self.train, self.unseen, self.cfg)
