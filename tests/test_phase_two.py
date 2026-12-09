from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from motivation.diagnostics import observed_failure
from motivation.protocol import Experiment, freeze_screening_rule
from motivation.replay import co_delivered_groups, replay_plan
from motivation.storage import read
from run_alfworld import action_from, expel_sources, parse_expel_output


class TestFormatCompatibility(unittest.TestCase):
    def test_observed_deepseek_wrappers_have_native_operation_semantics(self):
        native = expel_sources()[0]
        proposals, details = parse_expel_output(
            "<ADD 1>: First rule.\n<ADD> 2: Second rule.</ADD>\n<ADD 3: Third rule.\n"
            "AGREE 1: Existing rule.\nEDIT 0: Invalid index.\nUnstructured ADD: Ignore this.\n"
            "ADD: Incomplete line", native["parse_rules"],
        )
        canonical = native["parse_rules"](
            "ADD: First rule.\nADD: Second rule.\nADD: Third rule.\nAGREE 1: Existing rule."
        )
        self.assertEqual(proposals, canonical)
        self.assertEqual(details["parsed_operations"], len(canonical))
        self.assertEqual(native["update_rules"]([("Existing rule.", 2)], proposals),
                         [("Existing rule.", 3), ("First rule.", 2), ("Second rule.", 2), ("Third rule.", 2)])
        self.assertTrue(parse_expel_output("NO_OP", native["parse_rules"])[1]["explicit_noop"])

    def test_numbered_commands_only_repair_clear_actions(self):
        choices = ["go to cabinet 1", "open microwave 1"]
        self.assertEqual(action_from("42. open microwave 1", choices), choices[1])
        self.assertEqual(action_from("2)", choices), choices[1])
        self.assertEqual(action_from("Action: 2. open fridge 1", choices), "2. open fridge 1")
        self.assertEqual(action_from("I should open microwave 1.", choices), "i should open microwave 1.")
        self.assertEqual(action_from("2. open microwave 1", choices, legacy=True), "2. open microwave 1")


class TestFailureDiagnostics(unittest.TestCase):
    def test_overlapping_observations_are_reported_without_causal_attribution(self):
        task = {"id": "task", "goal": {"object": "Egg"}}
        trial = {
            "trial_id": "task/first", "task": "put a clean egg in microwave",
            "steps": [
                {"action": "42. open fridge 1", "admissible_actions": ["go to fridge 1"]},
                {"action": "42. open fridge 1", "admissible_actions": ["go to fridge 1"]},
                {"action": "go to fridge 1", "admissible_actions": ["go to fridge 1"]},
                {"action": "take potato 1 from fridge 1", "admissible_actions": ["take potato 1 from fridge 1"]},
            ],
        }
        observed = observed_failure(task, trial, 4)
        self.assertEqual(observed["step_counts"], {
            "invalid_action": 2, "invalid_numbered_action": 2, "repeated_action": 1, "different_object_type": 1,
        })
        self.assertIn("search_budget_exhausted_without_target_take", observed["observations"])
        self.assertIn("step_budget_exhausted", observed["observations"])


class TestGroupReplay(unittest.TestCase):
    def test_group_removes_only_exact_members_and_preserves_archived_context(self):
        delivery = {"task_id": "task-1", "success": False}
        candidate = {
            "memory_id": "a", "content_version": 1, "source_trajectory_ids": ["t0"],
            "created_in_phase": "bootstrap", "first_attempt_deliveries": [delivery],
        }
        group, = co_delivered_groups([candidate, dict(candidate, memory_id="b"),
                                     dict(candidate, memory_id="c", source_trajectory_ids=["other"])])
        blocks = [{"id": i, "content_version": 1, "text": i * 10, "category": "reasoning_item"} for i in "abcde"]
        archived = {"memory_blocks": blocks, "prompt_layout": {"instruction": "original"}}
        row = {"task": {"id": "task-1"}, "index": 1, "attempts": [archived], "before_version": "M0"}
        settings = {"seed": 42, "max_replay_tasks_per_memory": 1, "replay_repetitions": 1}
        job, = replay_plan("reasoningbank", [group], [row], settings)
        job["estimated_group_seconds"] = 0
        self.assertEqual(job["target_members"], [["a", 1], ["b", 1]])
        self.assertEqual(len(job["random_members"]), 2)
        self.assertTrue(set(m[0] for m in job["random_members"]).isdisjoint("ab"))

        def run_trial(scope, task, *, replay, blocks, pair_seed):
            self.assertIs(replay, archived)
            return {"success": False, "blocks": [block["id"] for block in blocks], "seed": pair_seed}

        with TemporaryDirectory() as directory:
            engine = object.__new__(Experiment)
            engine.root = Path(directory)
            engine.cfg = settings
            engine.budget = SimpleNamespace(require=lambda _: None, flush=lambda: None)
            with patch.object(engine, "execute_trial", side_effect=run_trial):
                engine.replay_group("reasoningbank", job, row)
            result = read(engine.root / "reasoningbank/replay/groups" / (job["id"] + ".json"))
        self.assertEqual(result["arms"]["original"]["blocks"], list("abcde"))
        self.assertEqual(result["arms"]["remove_target"]["blocks"], list("cde"))
        self.assertEqual(result["arms"]["remove_random"]["blocks"],
                         [i for i in "abcde" if i not in {m[0] for m in job["random_members"]}])
        self.assertEqual(len({arm["seed"] for arm in result["arms"].values()}), 1)
        self.assertEqual(archived["memory_blocks"], blocks)

    def test_formal_screening_rule_cannot_change_in_the_same_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = {"min_candidate_deliveries": 3, "max_harmful_candidates_per_system": 2}
            frozen = freeze_screening_rule(root, settings)
            self.assertEqual(frozen["origins"], ["bootstrap", "stream"])
            self.assertEqual(frozen["min_first_failures"], 2)
            with self.assertRaisesRegex(ValueError, "screening rule changed"):
                freeze_screening_rule(root, {**settings, "min_candidate_deliveries": 4})
