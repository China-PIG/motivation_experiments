from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Barrier, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from motivation.api import APIError, MaaS, ROLES, settings
from motivation.memory import empty_bank, learn, lifecycle, retrieve, screen, version_key, without_bank, without_blocks
from motivation.protocol import Experiment, task_plan
from motivation.replay import match_random, summarize_replay
from motivation.report import generate
from motivation.storage import Budget, BudgetStop, checkpoints, read, save
from run_alfworld import ROOT, TASK_GROUPS, expel_sources, prompt_layout, reasoningbank_prompts, render_context
from run_motivation import DEFAULT_CONFIG, config_from, main


class HTTPFailure(Exception):
    def __init__(self, status, message="test-key", headers=None):
        super().__init__(message)
        self.status_code = status
        self.response = SimpleNamespace(headers=headers or {})


def completion(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5))


def endpoint(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def make_game(data, split, group, name):
    game = data / "json_2.1.1" / split / f"{group}-fixture" / name / "game.tw-pddl"
    game.parent.mkdir(parents=True, exist_ok=True)
    game.write_text(name)
    game.with_name("traj_data.json").write_text("{}")
    return game


def trajectory(index, success=True):
    return {"trial_id": f"train/{index}/{success}", "task": f"task {index}", "initial_observation": "start",
            "group": TASK_GROUPS[0], "steps": [{"action": "look", "observation": "room"}],
            "success": success, "memory_blocks": []}


class TestSampling(unittest.TestCase):
    def test_stratification_reproducibility_and_isolation(self):
        cfg = config_from(DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            train = [make_game(data, "train", group, f"train-{i}") for group in TASK_GROUPS for i in range(9)]
            valid = [make_game(data, "valid_unseen", group, f"unseen-{i}")
                     for group in TASK_GROUPS for i in range(3)]
            valid += [make_game(data, "valid_unseen", TASK_GROUPS[0], f"train-{i}") for i in range(9)]
            sampled = task_plan(data, train + train, valid, cfg)
            self.assertEqual(sampled, task_plan(data, train[::-1], valid[::-1], cfg))
        identities = [{t["id"].split("/", 1)[1] for t in sampled[stage]}
                      for stage in ("bootstrap", "stream", "heldout")]
        self.assertEqual([len(ids) for ids in identities], [18, 24, 12])
        self.assertEqual(len(set.union(*identities)), 54)
        for stage, per_group in (("bootstrap", 3), ("stream", 4), ("heldout", 2)):
            self.assertEqual(set(sampled["distribution"][stage].values()), {per_group})

    def test_exhausted_types_and_splits_are_recorded(self):
        cfg = config_from(DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            game = make_game(data, "train", TASK_GROUPS[0], "one")
            sampled = task_plan(data, [game, game], [], cfg)
            self.assertEqual(sum(sampled["distribution"]["bootstrap"].values()), 1)
            self.assertEqual(sampled["stream"], [])
            self.assertEqual(sampled["heldout"], [])


class TestNativeLearning(unittest.TestCase):
    def test_reasoningbank_uses_won_for_both_inductions_and_appends(self):
        prompts = reasoningbank_prompts()
        calls = []
        before = empty_bank("reasoningbank")

        def ask(prompt, **kwargs):
            calls.append((prompt, kwargs["system"]))
            return "First separate item.\n\nSecond separate item."

        after, events, updates = learn(before, [trajectory(1, False), trajectory(1)], ask, prompts, "stream", 1, "M1")
        self.assertNotEqual(calls[0][1], calls[1][1])
        self.assertTrue(calls[0][0].endswith("STATUS: FAIL"))
        self.assertEqual([row["environment_won"] for row in updates], [False, True])
        self.assertEqual(len({event["memory_id"] for event in events}), 4)
        self.assertEqual(before["contents"], {})
        self.assertEqual(len(retrieve(after, "task 1", TASK_GROUPS[0])), 2)
        self.assertEqual(after["native_updates"], 2)

    def test_expel_content_version_weight_and_deletion(self):
        sources = expel_sources()
        bank = empty_bank("expel")
        rows = []
        actions = ["ADD: Start at the corner.", "AGREE 1: Start at the corner.",
                   "EDIT 1: Visit the cabinet first."] + ["REMOVE 1: Visit the cabinet first."] * 4
        for index, output in enumerate(actions, 1):
            attempts = [trajectory(index, False), trajectory(index)]
            prior = bank["native_updates"]
            bank, events, updates = learn(bank, attempts, lambda *a, **k: output, sources, "stream", index, f"M{index}")
            rows.append({"index": index, "task": {"id": str(index)}, "native_updates_before": prior,
                         "before_version": f"M{index-1}", "attempts": attempts, "events": events})
            if index == 1:
                original = bank["contents"]["rule-00001"].copy()
            if index == 2:
                self.assertEqual(original, bank["contents"]["rule-00001"])
            if index == 3:
                edited = bank["contents"]["rule-00001"]
                self.assertEqual(edited["content_version"], 2)
                self.assertNotEqual(original["content_hash"], edited["content_hash"])
                self.assertEqual(updates[0]["proposals"], [("EDIT 1", "Visit the cabinet first.")])
        self.assertEqual(bank["rules"], [])
        rules = [row for row in lifecycle([], rows) if row["memory_id"] == "rule-00001"]
        self.assertEqual(rules[0]["modified_at_tasks"], [3])
        self.assertEqual(len(rules[0]["weight_changes"]), 1)
        self.assertEqual(rules[1]["deleted_at_task"], 7)
        self.assertFalse(rules[1]["active"])

    def test_expel_saves_examples_and_waits_for_eight_successes(self):
        bank = empty_bank("expel")
        sources = expel_sources()
        for index in range(1, 9):
            bank, _, updates = learn(bank, [trajectory(index)], lambda *a, **k: "ADD: Open doors carefully.",
                                     sources, "stream", index, f"M{index}")
            self.assertEqual(len(updates), int(index == 8))
            self.assertEqual(len(bank["examples"]), index)
            self.assertEqual(len(bank["pending_successes"]), index % 8)
        self.assertEqual(updates[0]["kind"], "success_batch")

    def test_screen_counts_distinct_first_attempts_and_keeps_versions_separate(self):
        def observed(task, success, attempt=1):
            return {"task_id": task, "attempt": attempt, "success": success}

        base = {"memory_id": "rule-1", "source_trajectory_ids": ["source"], "created_in_phase": "stream",
                "associated_failed_task_ids": ["a", "b"]}
        rows = [
            dict(base, content_version=1, deliveries=[observed("a", False), observed("b", False),
                                                       observed("b", False, 2)]),
            dict(base, content_version=2, deliveries=[observed("a", False), observed("b", False),
                                                       observed("c", True)]),
            dict(base, content_version=3, created_in_phase="bootstrap",
                 deliveries=[observed("a", False), observed("b", False), observed("c", True)]),
        ]
        self.assertEqual([result["content_version"] for result in screen(rows, 3)], [2, 3])


class TestInterventions(unittest.TestCase):
    def setUp(self):
        self.target = {"id": "item-1", "category": "example", "content_version": 1, "text": "Open the right door."}
        self.sibling = dict(self.target, id="item-2", text="Open the other door.")
        self.rule = dict(self.target, id="rule-1", category="insight_rule", text="7. Look around.")

    def test_text_removal_preserves_other_blocks_and_static_fallback_is_frozen(self):
        blocks = [self.rule, self.target]
        layout = prompt_layout("Initial observation", blocks, ["Fallback example"], "")
        expected = render_context(layout, blocks)
        survivors = without_blocks(blocks, {version_key(self.target)})
        self.assertEqual(survivors, [self.rule])
        self.assertEqual(render_context(layout, survivors), [value.replace(self.target["text"], "") for value in expected])
        self.assertEqual(blocks, [self.rule, self.target])

    def test_random_control_excludes_target_preserves_type_and_filters_length(self):
        self.assertIsNone(match_random([self.target], [self.target, self.rule, dict(self.sibling, text="x")], 42))
        blocks = [self.target, self.sibling, self.rule]
        self.assertEqual(match_random([self.target], blocks, 42), (self.sibling,))
        self.assertEqual(match_random([self.target], blocks, 42), match_random([self.target], blocks, 42))
        self.assertIsNone(match_random([self.target, self.sibling], blocks, 42))

    def test_bank_deletion_is_copy_and_version_specific(self):
        bank = empty_bank("expel")
        bank["contents"] = {self.target["id"]: self.target, self.sibling["id"]: self.sibling}
        bank["examples"] = [self.target, self.sibling]
        self.assertEqual(without_bank(bank, {("item-1", 2)}), bank)
        changed = without_bank(bank, {version_key(self.target)})
        self.assertEqual(changed["examples"], [self.sibling])
        self.assertEqual(bank["examples"], [self.target, self.sibling])

    def test_unavailable_random_cannot_confirm_harm(self):
        candidate = {"memory_id": "item-1", "content_version": 1}
        jobs = [{"id": i, "target": ["item-1", 1], "task": {"id": str(i)}} for i in range(3)]
        groups = [{**j, "arms": {"original": {"success": False}, "remove_target": {"success": True}}}
                  for j in jobs]
        report = summarize_replay(candidate, jobs, groups, 42)
        self.assertEqual(report["harm"], 1)
        self.assertIsNone(report["harm_adjusted"])
        self.assertEqual(report["status"], "inconclusive")


class TestAPI(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.budget = Budget(self.root, 1)
        self.config = {"concurrency": 2, "timeout_seconds": 10, "max_retries": 1, "max_requests": None}
        self.connection = ("https://localhost.test", "test-key", {
            r: "configured-model" for r in ("task_agent", "experience_writer", "reflection")})

    def api(self, create):
        return MaaS(self.root, self.connection, self.config, self.budget, client=endpoint(create))

    def test_maas_environment_precedes_legacy_per_field(self):
        values = {"MAAS_BASE_URL": "https://example.test/v1", "MAAS_API_KEY": "test-key",
                  "OPENAI_API_KEY": "legacy-key", "MEMORY_MODEL": "default-model"}
        with patch.dict(os.environ, values, clear=True):
            url, key, models = settings({"reflection": "override-model"})
        self.assertEqual((url, key), (values["MAAS_BASE_URL"], values["MAAS_API_KEY"]))
        self.assertEqual(models["task_agent"], "default-model")
        self.assertEqual(models["reflection"], "override-model")

    def test_deepseek_v2_uses_one_model_and_disables_thinking_on_the_wire(self):
        import httpx
        from openai import OpenAI

        target = config_from(ROOT / "configs/alfworld-maas-targeted.yaml")["api"]
        base = "https://api.modelarts-maas.com/v2"
        with patch.dict(os.environ, {"MAAS_BASE_URL": base, "MAAS_API_KEY": "test-key"}, clear=True):
            connection = settings(target["models"])
        requests = []

        def respond(request):
            requests.append((str(request.url), json.loads(request.content)))
            return httpx.Response(200, json={
                "id": "mock-completion", "object": "chat.completion", "created": 0,
                "model": "deepseek-v4.1-flash-1017",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "1"},
                             "finish_reason": "stop"}],
            })

        http = httpx.Client(transport=httpx.MockTransport(respond))
        with OpenAI(base_url=base, api_key="test-key", http_client=http, max_retries=0) as client:
            api = MaaS(self.root, connection, target, self.budget, client=client)
            for role, limit in zip(ROLES, (48, 600, 160)):
                self.assertEqual(api.ask(role, role, "Prompt", limit, temperature=1, seed=42), "1")
        self.assertEqual(len(requests), 3)
        for (url, payload), limit in zip(requests, (48, 600, 160)):
            self.assertEqual(url, base + "/chat/completions")
            self.assertEqual(payload, {
                "model": "deepseek-v4.1-flash-1017", "messages": [{"role": "user", "content": "Prompt"}],
                "max_tokens": limit, "temperature": 0, "thinking": {"type": "disabled"},
            })

    def test_thinking_mode_changes_the_checkpoint_fingerprint(self):
        self.config["thinking"] = {"type": "disabled"}
        self.assertEqual(self.api(lambda **values: completion("1")).ask("action", "task_agent", "Prompt", 48), "1")
        restored = self.api(lambda **values: self.fail("Cached request called the provider"))
        self.assertEqual(restored.ask("action", "task_agent", "Prompt", 48), "1")
        self.config["thinking"] = {"type": "enabled"}
        with self.assertRaisesRegex(APIError, "settings changed"):
            restored.ask("action", "task_agent", "Prompt", 48)

    def test_invalid_thinking_and_temperature_are_rejected(self):
        path = self.root / "config.yaml"
        for config, error in (("thinking: {type: auto}", "api.thinking"),
                              ("temperature: 2.01", "api.temperature")):
            with self.subTest(config=config):
                path.write_text(f"api:\n  {config}\n")
                with self.assertRaisesRegex(ValueError, error):
                    config_from(path)

    def test_429_retry_backoff_and_checkpoint(self):
        calls = []
        delays = []
        tick = [100]

        def now():
            return tick[0]

        def sleep(seconds):
            delays.append(seconds)
            tick[0] += seconds

        def request(**values):
            calls.append(values)
            if len(calls) == 1:
                raise HTTPFailure(429, headers={"retry-after": "3"})
            return completion("Echo test-key")

        api = self.api(request)
        api.sleep = sleep
        with patch("motivation.api.time.monotonic", now):
            self.assertEqual(api.ask("test/1", "task_agent", "Prompt", 20), "Echo [REDACTED]")
        self.assertEqual(delays, [3])
        self.assertNotIn("extra_body", calls[-1])
        self.assertEqual(calls[-1]["timeout"], 10)
        recovered = self.api(lambda **value: self.fail("Cached inference repeated"))
        self.assertEqual(recovered.ask("test/1", "task_agent", "Prompt", 20), "Echo [REDACTED]")
        self.assertEqual(recovered.usage()["task_agent"]["statuses"], {"429": 1, "ok": 1})
        with self.assertRaisesRegex(APIError, "settings changed"):
            recovered.ask("test/1", "task_agent", "Different prompt", 20)

    def test_nonretryable_error_redaction_and_uncached_invalid_preflight(self):
        def reject(**values):
            raise HTTPFailure(401)
        api = self.api(reject)
        with self.assertRaises(APIError) as result:
            api.ask("auth", "task_agent", "Prompt", 20)
        self.assertNotIn("test-key", str(result.exception))
        api = self.api(lambda **values: completion("bad"))
        with self.assertRaisesRegex(APIError, "invalid_action"):
            api.ask("preflight", "task_agent", "Prompt", 20, validate=lambda text: text == "1")
        recovered = self.api(lambda **values: completion("1"))
        self.assertEqual(recovered.ask("preflight", "task_agent", "Prompt", 20, validate=lambda text: text == "1"), "1")

    def test_global_concurrency_caps_requests_across_roles(self):
        calls_active, peaks = 0, []
        lock, pair = Lock(), Barrier(2, timeout=5)

        def request(**values):
            nonlocal calls_active
            with lock:
                calls_active += 1
                peaks.append(calls_active)
            pair.wait()
            with lock:
                calls_active -= 1
            return completion("1")

        api = self.api(request)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(api.ask, f"scope-{i}", role, "Prompt", 20)
                       for i, role in enumerate(["task_agent", "reflection"] * 2)]
            self.assertEqual([f.result() for f in futures], ["1"] * 4)
        self.assertEqual(max(peaks), 2)

    def test_budget_and_request_cap_survive_restart(self):
        self.config["max_requests"] = 1
        api = self.api(lambda **values: completion("1"))
        api.ask("test/1", "task_agent", "Prompt", 20)
        with self.assertRaisesRegex(BudgetStop, "request cap"):
            self.api(lambda **values: completion("1")).ask("test/2", "task_agent", "Prompt", 20)
        tick = [0]
        budget = Budget(self.root, 1, clock=lambda: tick[0])
        tick[0] = 3595
        budget.flush()
        recovered = Budget(self.root, 1, clock=lambda: tick[0])
        with self.assertRaises(BudgetStop):
            recovered.require()


class FixtureEnv:
    def __init__(self, game):
        self.game = game

    def reset(self):
        return [f"Room description.\nYour task is to: {self.game.parent.name}"], self.info(False)

    def info(self, won):
        return {"won": [won], "admissible_commands": [["look", "open cabinet"]]}

    def step(self, commands):
        won = commands == ["open cabinet"]
        return ["Goal reached." if won else "Task ended."], [int(won)], [True], self.info(won)

    def close(self):
        pass


class FixtureDataset:
    def __init__(self, games):
        self.game_files = list(map(str, games))

    def init_env(self, batch_size):
        return FixtureEnv(Path(self.game_files[0]))


class TestFullProtocol(unittest.TestCase):
    def test_stream_checkpoint_replay_and_heldout_without_live_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            for name in ("alfred.pddl", "alfred.twl2"):
                (data / "logic").mkdir(parents=True, exist_ok=True)
                (data / "logic" / name).write_text(name)
            train = [make_game(data, "train", TASK_GROUPS[0], str(i)) for i in range(7)]
            unseen = [make_game(data, "valid_unseen", TASK_GROUPS[0], f"heldout-{i}") for i in range(2)]
            cfg = config_from(DEFAULT_CONFIG)
            cfg.update(bootstrap_tasks=1, stream_tasks=6, heldout_tasks=2, smoke_tasks=1,
                       max_steps=1, replay_repetitions=1)
            cfg["api"].update(max_retries=0, thinking={"type": "disabled"}, temperature=0)
            save(root / "config.json", cfg)
            sampled = task_plan(data, train, unseen, cfg)
            bootstrap_task = Path(sampled["bootstrap"][0]["path"]).parent.name
            first_stream = Path(sampled["stream"][0]["path"]).parent.name
            streams = {Path(t["path"]).parent.name for t in sampled["stream"]}
            lock = Lock()
            fail = [True]
            calls = []

            def request(**options):
                system = options["messages"][0]["content"]
                prompt = options["messages"][-1]["content"]
                with lock:
                    calls.append(prompt)
                    if prompt.startswith(f"**Query:** {first_stream}\n") and fail[0]:
                        fail[0] = False
                        raise HTTPFailure(503)
                if "Admissible actions" in prompt:
                    task = re.findall(r"(?m)^Your task is to: (.+)$", prompt)[-1]
                    retry = "Reflection from the previous attempt" in prompt
                    locked = "Always look twice." in prompt
                    failed_first = task == first_stream and not retry and "Prior experience:" not in prompt
                    # RB intentionally fails to practice retry, but never acquires the ExpeL rules.
                    no_rules = task in streams and "Prior experience:" not in prompt and not retry
                    return completion("1" if task == bootstrap_task or locked or failed_first or no_rules else "2")
                if prompt.startswith("**Query:**"):
                    return completion("Consider opening the cabinet.")
                if "add, edit or remove rules" in system and "STATUS: FAIL" in prompt:
                    return completion("ADD: Always look twice.\nADD: Check open cabinets.")
                return completion("Try the cabinet.")

            connection = ("https://mock.test/v1", "test-key", {r: "test-model"
                          for r in ("task_agent", "experience_writer", "reflection")})
            factory = lambda *args: MaaS(*args, client=endpoint(request))
            with patch("motivation.protocol.MaaS", side_effect=factory), patch(
                "motivation.protocol.load_environments", return_value=(FixtureDataset(train), FixtureDataset(unseen))
            ), patch("motivation.protocol.version", return_value="fixture"):
                run = Experiment(root, cfg, data, Budget(root, 1), connection)
                with self.assertRaisesRegex(APIError, "503"):
                    run.run(False)
                expel_first = read(root / "expel/stream/0001.json")
                self.assertIsNotNone(expel_first)
                run = Experiment(root, cfg, data, Budget(root, 1), connection)
                self.assertEqual(run.run(False), "complete")
                self.assertEqual(read(root / "expel/stream/0001.json"), expel_first)
                frozen = (root / "expel/final_bank.json").read_bytes()
                total = len(calls)
                self.assertEqual(run.run(False), "complete")
                self.assertEqual(len(calls), total)
                self.assertEqual((root / "expel/final_bank.json").read_bytes(), frozen)
                run.api.usage()
            generation = read(root / "manifest.json")["generation"]
            self.assertEqual(generation["thinking"], {"type": "disabled"})
            self.assertEqual(generation["task_agent"]["max_tokens"], 48)
            self.assertEqual(generation["reasoningbank_writer"], generation["expel_writer"])
            self.assertEqual(generation["reasoningbank_writer"]["temperature"], 0)
            groups = checkpoints(root / "expel/replay/groups")
            self.assertEqual(len(groups), 6)
            for group in groups:
                for outcome in group["arms"].values():
                    self.assertEqual(outcome["initial_observation"],
                                     group["arms"]["original"]["initial_observation"])
                    self.assertEqual(outcome["seed"], group["arms"]["original"]["seed"])
                expected = {"original", "remove_target"}
                if group["random_status"] == "available":
                    expected.add("remove_random")
                self.assertEqual(set(group["arms"]), expected)
            self.assertTrue(any(g["random_status"] == "available" for g in groups))
            holdout = checkpoints(root / "expel/heldout/groups")
            self.assertEqual(len(holdout), 2)
            self.assertTrue(all(group["delivered_targets"] for group in holdout))
            report = generate(root)
            self.assertEqual(report["systems"]["expel"]["preliminary_harm"], 1)
            self.assertEqual(report["systems"]["expel"]["same_version_survived"], 1)
            self.assertEqual(len(list((root / "analysis").glob("figure-*.png"))), 5)
            stream_tasks = {r["task"]["id"] for r in checkpoints(root / "expel/stream")}
            self.assertTrue(all(g["task"]["id"] in stream_tasks for g in groups))
            self.assertFalse({g["task"]["id"] for g in holdout} & stream_tasks)

    def test_each_system_runs_and_resumes_without_loading_the_other(self):
        systems = {"expel": "reasoningbank_prompts", "reasoningbank": "expel_sources"}
        for chosen, inactive_loader in systems.items():
            with self.subTest(system=chosen), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                data = root / "data"
                (data / "logic").mkdir(parents=True)
                for name in ("alfred.pddl", "alfred.twl2"):
                    (data / "logic" / name).write_text(name)
                train = [make_game(data, "train", TASK_GROUPS[0], str(i)) for i in range(2)]
                unseen = [make_game(data, "valid_unseen", TASK_GROUPS[0], "heldout")]
                cfg = config_from(DEFAULT_CONFIG)
                cfg.update(systems=[chosen], bootstrap_tasks=1, stream_tasks=1, heldout_tasks=1,
                           smoke_tasks=1, max_steps=1)
                save(root / "config.json", cfg)
                calls = []

                def request(call_log=calls, **options):
                    prompt = options["messages"][-1]["content"]
                    call_log.append(prompt)
                    return completion("2" if "Admissible actions" in prompt else "Open the cabinet.")

                connection = ("https://mock.test/v1", "test-key", {role: "mock-model" for role in ROLES})
                inactive = (set(systems) - {chosen}).pop()
                with patch("motivation.protocol.MaaS", side_effect=lambda *a: MaaS(*a, client=endpoint(request))), patch(
                    "motivation.protocol.load_environments", return_value=(FixtureDataset(train), FixtureDataset(unseen))
                ), patch("motivation.protocol.version", return_value="fixture"), patch(
                    f"motivation.protocol.{inactive_loader}", side_effect=AssertionError(f"Loaded {inactive}")
                ):
                    self.assertEqual(Experiment(root, cfg, data, Budget(root, 1), connection).run(False), "complete")
                    completed_calls = list(calls)
                    checkpoint = root / chosen / "stream/0001.json"
                    committed = checkpoint.read_bytes()
                    self.assertTrue(read(checkpoint)["attempts"][0]["success"])
                    self.assertEqual(Experiment(root, cfg, data, Budget(root, 1), connection).run(False), "complete")
                    self.assertEqual(calls, completed_calls)
                    self.assertEqual(checkpoint.read_bytes(), committed)
                self.assertEqual(set(read(root / "replay_plan.json")), {chosen})
                self.assertEqual(set(read(root / "heldout_plan.json")), {chosen})
                self.assertIn("evaluation_protocol", read(root / "screening_rule.json"))
                self.assertEqual(set(generate(root)["systems"]), {chosen})
                self.assertFalse((root / inactive).exists())

    def test_cli_budget_stop_writes_partial_report_without_a_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            env = {"MAAS_BASE_URL": "https://mock.test/v1", "MAAS_API_KEY": "test-key", "MAAS_MODEL": "mock"}
            with patch.dict(os.environ, env, clear=True), patch("openai.OpenAI") as client:
                result = main(["--out", str(root), "--budget-hours", "1e-10"])
            self.assertEqual(result, 0)
            self.assertEqual(read(root / "report.json")["status"], "partial")
            client.return_value.chat.completions.create.assert_not_called()

    def test_empty_candidate_report_emits_five_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root / "config.json", config_from(DEFAULT_CONFIG))
            save(root / "replay_plan.json", {s: {"eligible": [], "selected": []} for s in ("expel", "reasoningbank")})
            report = generate(root)
            self.assertEqual(report["replay_metrics"], [])
            self.assertEqual(report["status"], "partial")
            self.assertIn("No memory version met the screening criteria", (root / "report.md").read_text())
            for number in range(1, 6):
                self.assertTrue((root / "analysis" / f"figure-{number}.png").is_file())


if __name__ == "__main__":
    unittest.main()
