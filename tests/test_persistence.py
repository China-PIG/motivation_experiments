"""Offline regression and evaluation of persistent harm."""
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from motivation.diagnostics import parsing_summary
from motivation.memory import without_blocks
from motivation.replay import persistence, replay_deliveries, summarize_replay
from motivation.storage import file_digest, read
from replay_motivation_history import audit_expel, main, read_archive
from run_alfworld import expel_sources, parse_expel_output


class TestExpeLNativeOperations(unittest.TestCase):
    def test_native_effects_and_full_body(self):
        native = expel_sources()[0]
        rules = [("Check the shelf: find a cup.", 2), ("Go to the fridge.", 2)]
        operations, evidence = parse_expel_output(
            "<ADD 1>: Goal: put the cup away. Units: one cup.</ADD>\n"
            "<EDIT 1>: Shelf: find a spoon.\n"
            "AGREE 2: Go to the fridge.\n", native["parse_rules"],
        )
        self.assertEqual(evidence["parsed_operations"], 3)
        self.assertEqual(native["update_rules"](rules, operations),
                         [("Shelf: find a spoon.", 3), ("Go to the fridge.", 3),
                          ("Goal: put the cup away. Units: one cup.", 2)])
        operations, _ = parse_expel_output("<REMOVE 1>: Shelf: find a spoon.", native["parse_rules"])
        self.assertEqual(native["update_rules"]([("Shelf: find a spoon.", 1)], operations), [])

    def test_distinguish_failures_noop_unchanged_and_changed(self):
        native = expel_sources()[0]
        before = [("Look around.", 2)]
        updates = []
        for raw in ("NO_OP", "text ADD: one.\nEDIT: Two.\nEDIT 0: Three.\n<REMOVE 1> 2: Four.",
                    "ADD: Look around.", "AGREE 1: Look around."):
            proposals, parsing = parse_expel_output(raw, native["parse_rules"])
            after = native["update_rules"](before.copy(), proposals.copy())
            updates.append({"proposals": proposals, "parsing": parsing, "effective_update": before != after})
        self.assertEqual([len(row["proposals"]) for row in updates], [0, 0, 1, 1])
        summary = parsing_summary(updates)
        self.assertEqual(summary["parse_success_rate"], 0.5)
        self.assertEqual(summary["explicit_noop"], 1)
        self.assertEqual(summary["parse_failures"], 1)
        self.assertEqual(summary["parsed_without_effect"], 1)
        self.assertEqual(summary["effective_update_rounds"], 1)


def delivery(index, success=False):
    return {"task_id": f"task-{index}", "task_index": index, "success": success}


class TestReplaySelection(unittest.TestCase):
    def test_prioritizes_earliest_latest_then_first_success(self):
        deliveries = [delivery(5), delivery(2, True), delivery(3), delivery(1), delivery(4, True), delivery(5)]
        self.assertEqual([d["task_index"] for d in replay_deliveries(deliveries, 3)], [1, 5, 2])
        self.assertEqual([d["task_index"] for d in replay_deliveries(deliveries, 2)], [1, 5])
        self.assertEqual([d["task_index"] for d in replay_deliveries(deliveries, 1)], [1])
        self.assertEqual([d["task_index"] for d in replay_deliveries(deliveries, 5)], [1, 2, 3, 4, 5])

    def test_no_success_and_only_one_distinct_failure(self):
        self.assertEqual(replay_deliveries([delivery(5), delivery(2), delivery(1), delivery(4)], 3),
                         [delivery(1), delivery(5), delivery(2)])
        self.assertEqual(replay_deliveries([delivery(2), delivery(2), delivery(1, True)], 1), [delivery(2)])
        self.assertEqual(replay_deliveries([], 3), [])


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.candidate = {"memory_id": "memory-one", "content_version": 1,
                          "first_attempt_deliveries": [delivery(1), delivery(3)]}
        self.entry = {"id": "memory-one", "content_version": 1, "category": "example"}
        self.bank = {"contents": {"memory-one": self.entry}}

    def job(self, task, rep, arms):
        return {"id": f"{task}-{rep}", "target": ["memory-one", 1], "task": {"id": f"task-{task}"},
                "stream_index": task, "arms": {arm: {"success": won} for arm, won in arms.items()}}

    def test_task_weighting_and_specificity_use_different_sets(self):
        groups = [self.job(1, 1, {"original": False, "remove_target": True, "remove_random": False}),
                  *(self.job(3, rep, {"original": True, "remove_target": False}) for rep in range(1, 4))]
        result = summarize_replay(self.candidate, groups, groups, 42)
        self.assertEqual(result["harm"], 0)
        self.assertEqual(result["harm_adjusted"], 1)
        self.assertEqual(result["tasks"][1]["specificity_status"], "unavailable")
        self.assertEqual(result["paired_repetitions"], 4)
        self.assertEqual(result["three_arm_repetitions"], 1)
        self.assertEqual(result["improved_tasks"], 1)
        self.assertEqual(result["regressed_tasks"], 1)
        self.assertIsNotNone(result["harm_interval"])
        self.assertFalse(result["strict_harm_evidence"])

    def test_survival_and_exposure_do_not_imply_persistence_and_update_timing(self):
        earlier = self.job(1, 1, {"original": False, "remove_target": True})
        later = self.job(3, 1, {"original": False, "remove_target": True})
        prior = summarize_replay(self.candidate, [earlier], [earlier], 42)
        current = summarize_replay(self.candidate, [later], [later], 42)
        example = {"event": "create", "memory_id": "example-two", "native_update_index": 1,
                   "after": {"category": "example"}}
        rule = {"event": "weight_change", "memory_id": "rule-one", "native_update_index": 2,
                "after": {"category": "rule"}, "before_weight": 2, "after_weight": 3}
        rows = [{"index": 1, "events": [example], "updates": [{"update_index": 1, "proposals": []}], "bank": self.bank},
                {"index": 2, "events": [], "updates": [{"update_index": 2, "proposals": [("AGREE", "rule", 1)]}],
                 "bank": self.bank},
                {"index": 3, "events": [rule], "updates": [{"update_index": 2}], "bank": self.bank}]
        no_update = persistence(self.candidate, rows, current, self.bank, prior["tasks"])
        self.assertTrue(no_update["lifecycle"]["same_version_in_final_bank"])
        self.assertTrue(no_update["lifecycle"]["repeated_exposure"])
        self.assertEqual(no_update["exploratory_labels"], ["positive_harm_signal", "inconclusive"])
        interval, = no_update["intervals"]
        self.assertEqual((interval["native_update_attempts"], interval["effective_native_updates"],
                          interval["example_insertions"]), (2, 0, 1))
        rows[2]["events"] = [{"event": "delete", "before": self.entry}]
        rows[2]["updates"] = []
        rows[1]["events"] = [rule]
        measured = persistence(self.candidate, rows, current, {"contents": {}}, prior["tasks"])
        self.assertEqual(measured["intervals"][0]["effective_native_updates"], 1)
        self.assertEqual([task["stream_index"] for task in measured["positive_tasks"]], [1, 3])
        self.assertEqual(measured["exploratory_labels"], ["positive_harm_signal", "persistent_harm_signal"])
        self.assertTrue(measured["lifecycle"]["deleted"])
        self.assertFalse(measured["lifecycle"]["same_version_in_final_bank"])

    def test_incomplete_task_cannot_create_positive_signal(self):
        first = self.job(1, 1, {"original": False, "remove_target": True})
        second = self.job(1, 2, {"original": False, "remove_target": False})
        result = summarize_replay(self.candidate, [first, second], [first], 42)
        self.assertEqual(result["harm"], 1)
        self.assertEqual(result["specificity_status"], "unavailable")
        self.assertEqual(persistence(self.candidate, [], result)["exploratory_labels"], ["inconclusive"])


@unittest.skipUnless(os.environ.get("MOTIVATION_ARCHIVE"), "Set MOTIVATION_ARCHIVE for the real archived outputs")
class TestHistoricalArchive(unittest.TestCase):
    def setUp(self):
        self.source = Path(os.environ["MOTIVATION_ARCHIVE"]).resolve()

    def test_regression_on_all_twelve_real_responses(self):
        *_, systems, _ = read_archive(self.source)
        rounds, summary = audit_expel(systems["expel"])
        self.assertEqual(summary["missing_output_update_indices"], [])
        self.assertEqual((summary["rounds"], summary["with_operations"], summary["parse_failures"],
                          summary["explicit_noop"], summary["effective_update_rounds"]), (12, 2, 10, 0, 2))
        self.assertTrue(all(row["archived_native_effect_verified"] for row in rounds))
        self.assertEqual(summary["offline_reparse_against_archived_rules"]["with_operations"], 12)
        self.assertEqual(summary["offline_reparse_against_archived_rules"]["effective_update_rounds"], 12)

    @unittest.skipUnless(os.environ.get("MOTIVATION_PRIOR_REPLAY"), "Set MOTIVATION_PRIOR_REPLAY to the prior replay tar")
    def test_late_replays_freeze_and_leave_every_historical_file_intact(self):
        prior = Path(os.environ["MOTIVATION_PRIOR_REPLAY"]).resolve()
        source_files = sorted(p for p in self.source.rglob("*") if p.is_file())
        before = {p: file_digest(p) for p in [*source_files, prior]}
        with open_tar(prior, "r:*") as archive:
            self.assertEqual(sum(m.name.endswith(".json") and "/replay/arms/" in m.name
                                 for m in archive.getmembers()), 207)
        *_, systems, _ = read_archive(self.source)
        with TemporaryDirectory() as directory, patch(
            "replay_motivation_history.settings", side_effect=AssertionError("Offline plan asked for live API")
        ):
            out = Path(directory) / "plan"
            args = ["--source", str(self.source), "--out", str(out), "--system", "expel",
                    "--memory-id", "example-00004", "--content-version", "1", "--task-id", "13",
                    "--task-id", "19", "--replay-repetitions", "5", "--prior-replay", str(prior)]
            self.assertEqual(main(args), 0)
            frozen = (out / "replay_plan.json").read_bytes()
            plan = read(out / "replay_plan.json")
            self.assertEqual(set(plan), {"expel"})
            jobs = plan["expel"]["jobs"]
            self.assertEqual(len(jobs), 10)
            for index in (13, 19):
                chosen = [job for job in jobs if job["stream_index"] == index]
                self.assertEqual([j["repetition"] for j in chosen], list(range(1, 6)))
                self.assertTrue(all(j["random_control"] for j in chosen))
                archive_trial = systems["expel"]["stream"][index - 1]["attempts"][0]
                blocks = archive_trial["memory_blocks"]
                target, = [block for block in blocks if (block["id"], block["content_version"]) == ("example-00004", 1)]
                self.assertEqual(without_blocks(blocks, [("example-00004", 1)]),
                                 [block for block in blocks if block is not target])
            result, = read(out / "report.json")["systems"]["expel"]["replay_results"]
            self.assertEqual(result["persistence"]["positive_tasks"][0]["stream_index"], 1)
            self.assertEqual(result["persistence"]["exploratory_labels"], ["positive_harm_signal", "inconclusive"])
            self.assertEqual([(d["earlier_task"], d["later_task"], d["native_update_attempts"],
                               d["effective_native_updates"]) for d in result["persistence"]["planned_intervals"]],
                             [(1, 13, 3, 0), (1, 19, 4, 0), (13, 19, 1, 0)])
            with patch("replay_motivation_history.choose_replays", side_effect=AssertionError("Replanned")):
                self.assertEqual(main(args), 0)
            self.assertEqual((out / "replay_plan.json").read_bytes(), frozen)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main([*args[:-3], "4", *args[-2:]])
            missing = self.source / "expel/memory_versions" / (jobs[0]["bank_version"] + ".json")
            incomplete = Path(directory) / "incomplete"
            with patch("replay_motivation_history.read", side_effect=lambda p, *a: None if p == missing else read(p, *a)):
                with redirect_stderr(StringIO()) as failure, self.assertRaises(SystemExit):
                    main([*args[:3], str(incomplete), *args[4:]])
            self.assertIn("Missing archived snapshot or prompt", failure.getvalue())
            self.assertFalse((incomplete / "replay_plan.json").exists())
        self.assertEqual({p: file_digest(p) for p in [*source_files, prior]}, before)
