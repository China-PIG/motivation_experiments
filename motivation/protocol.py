"""Run shared bootstrap, native online learning, and two frozen interventions."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from importlib.metadata import version
from itertools import zip_longest
import random
from statistics import mean
import subprocess
import threading
import time

from run_alfworld import (EXPEL, RB, ROOT, UPSTREAM, action_from, action_prompt,
                          expel_sources, initial_state, load_environments,
                          missing_data, play, prompt_layout, reasoningbank_prompts, render_context,
                          transcript, upstream, utc_now)

from .api import MaaS, RejectedSeed
from .dataset import require_logic
from .memory import empty_bank, learn, lifecycle, retrieve, screen, screening_rule, version_key, without_bank, without_blocks
from .replay import EVALUATION_PROTOCOL, REPLAY_TASK_SELECTION, candidate_key, match_random, replay_plan, summarize_replay
from .sampling import freeze_task_plan, load_locked_task_plan, task_plan as task_plan
from .storage import checkpoints, digest, file_digest, read, save, seeded


SYSTEMS = ("reasoningbank", "expel")
ENV_LOCK = threading.Lock()


class LockedEnvironment:
    """TextWorld 1.8.0 shares PDDL and text-generation parser instances across games."""
    def __init__(self, env):
        self.env = env

    def reset(self):
        with ENV_LOCK:
            return self.env.reset()

    def step(self, commands):
        with ENV_LOCK:
            return self.env.step(commands)

    def close(self):
        with ENV_LOCK:
            self.env.close()


class EpisodeDataset:
    """Keep the game's dataset selection local to this episode."""
    def __init__(self, template):
        self.dataset = copy(template)

    def init_env(self, batch_size):
        with ENV_LOCK:
            self.dataset.game_files = self.game_files
            return LockedEnvironment(self.dataset.init_env(batch_size))


def load_task_environment(data, cfg, game_files=None):
    if game_files is not None:
        require_logic(data)
        return load_environments(data, cfg["max_steps"], game_files=game_files)
    missing = missing_data(data)
    if missing:
        raise ValueError("Missing ALFWorld data. Run bash setup_server.sh: " + ", ".join(missing))
    return load_environments(data, cfg["max_steps"])


def prepare_run_data(root, data, cfg, task_plan_path=None):
    frozen = load_locked_task_plan(root, data, cfg, task_plan_path)
    if frozen is not None:
        plan, game_files = frozen
        train, unseen = load_task_environment(data, cfg, game_files)
    else:
        train, unseen = load_task_environment(data, cfg)
        plan = freeze_task_plan(root, data, train.game_files, unseen.game_files, cfg)
    return plan, train, unseen


def freeze_screening_rule(root, cfg):
    path = root / "screening_rule.json"
    rule = {**screening_rule(cfg), "replay_task_selection": REPLAY_TASK_SELECTION,
            "evaluation_protocol": EVALUATION_PROTOCOL}
    existing = read(path)
    if existing is not None and existing != rule:
        raise ValueError("The frozen screening rule changed")
    if existing is None:
        save(path, rule)
    return rule


def first_state(dataset, path):
    episode = EpisodeDataset(dataset)
    episode.game_files = [str(path)]
    env = episode.init_env(1)
    try:
        initial, choices, _ = initial_state(env)
        if not initial or not choices:
            raise RuntimeError("ALFWorld returned an empty initial observation or action menu")
        return initial, choices
    finally:
        env.close()


def git_commit(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


class Experiment:
    def __init__(self, root, cfg, data, budget, connection, task_plan_path=None):
        self.root, self.cfg, self.data, self.budget = root, cfg, data, budget
        self.task_plan_path = task_plan_path
        self.systems = tuple(cfg["systems"])
        self.legacy_actions = False
        self.api = MaaS(root, connection, cfg["api"], budget)
        self.host_hash = digest(connection[0])

    def register(self):
        upstream_commits = {}
        required = {EXPEL} | ({RB} if "reasoningbank" in self.systems else set())
        for path, (url, expected) in UPSTREAM.items():
            if path not in required:
                continue
            if not (path / ".git").exists() or git_commit(path) != expected:
                raise ValueError(f"Expected {path.name} at {expected}. Run bash setup_server.sh")
            upstream_commits[path.name] = {"url": url, "commit": expected}
        self.plan, self.train, self.unseen = prepare_run_data(
            self.root, self.data, self.cfg, self.task_plan_path)
        loaders = {"reasoningbank": reasoningbank_prompts, "expel": expel_sources}
        self.sources = {system: loaders[system]() for system in self.systems}
        self.shots = upstream(EXPEL / "prompts/alfworld.py", ("d", "PREFIXES", "FEWSHOTS"))["FEWSHOTS"]
        files = [ROOT / "run_alfworld.py", ROOT / "run_motivation.py", *sorted((ROOT / "motivation").glob("*.py")),
                 EXPEL / "prompts/alfworld.py", EXPEL / "configs/benchmark/alfworld.yaml"]
        if "reasoningbank" in self.systems:
            files.append(RB / "WebArena/prompts/memory_instruction.py")
        if "expel" in self.systems:
            files.extend([EXPEL / "agent/expel.py", EXPEL / "prompts/templates/human.py"])
        temperature = self.api.temperature_for
        manifest = {
            "source_commit": git_commit(ROOT), "source_sha256": {str(p.relative_to(ROOT)): file_digest(p) for p in files},
            "upstream": upstream_commits, "models": self.api.models, "endpoint_hash": self.host_hash,
            "dependencies": {name: version(name) for name in ("alfworld", "textworld", "openai")},
            "dataset": "alfworld/json_2.1.1", "dataset_root_at_creation": str(self.data),
            "logic_sha256": {name: file_digest(self.data / "logic" / name)
                             for name in ("alfred.pddl", "alfred.twl2")},
            "config_sha256": digest(self.cfg),
            "generation": {
                "task_agent": {"temperature": temperature(0), "max_tokens": 48,
                               "max_steps": self.cfg["max_steps"]},
                "reasoningbank_writer": {"temperature": temperature(1), "max_tokens": 600},
                "expel_writer": {"temperature": temperature(0), "max_tokens": 600},
                "reflection": {"temperature": temperature(0), "max_tokens": 160},
                "thinking": self.cfg["api"].get("thinking"),
                "action_parser": "numbered_commands_v2",
                "seed_mode": self.cfg["api"]["seed"],
            },
        }
        rule = freeze_screening_rule(self.root, self.cfg)
        manifest["screening_rule"] = rule
        manifest["task_plan_sha256"] = digest(self.plan)
        previous = read(self.root / "manifest.json")
        if previous:
            for key, value in manifest.items():
                if key not in {"dataset_root_at_creation", "source_commit"} and previous[key] != value:
                    raise ValueError(f"Resume blocked because the registered {key} changed")
        else:
            save(self.root / "manifest.json", {**manifest, "created_at_utc": utc_now()})

    def preflight(self):
        path = self.root / "preflight.json"
        existing = read(path)
        if existing:
            self.use_seed = existing["seed_requested"]
            return
        task = self.plan["bootstrap"][0]
        initial, choices = first_state(self.train, self.data / task["path"])
        if self.plan["heldout"]:
            first_state(self.unseen, self.data / self.plan["heldout"][0]["path"])
        layout = prompt_layout(initial, [], self.shots[task["group"]], "")
        prompt = action_prompt(render_context(layout, []), 0, choices)
        self.use_seed = self.cfg["api"]["seed"] == "auto"
        def valid_action(answer):
            return action_from(answer, choices) in choices

        try:
            result = self.api.ask("preflight/action", "task_agent", prompt, 48,
                                  seed=self.cfg["seed"] if self.use_seed else None, validate=valid_action)
        except RejectedSeed:
            self.use_seed = False
            result = self.api.ask("preflight/action/no-seed", "task_agent", prompt, 48, validate=valid_action)
        for role in ("experience_writer", "reflection"):
            self.api.ask(f"preflight/{role}", role, "Reply with one short word or phrase.", 32)
        save(path, {"task": task, "action": action_from(result, choices), "seed_requested": self.use_seed,
                    "seed_limit": ("Endpoint accepted seed. Whether the provider honors it is unverified."
                                   if self.use_seed else "No provider seed requested in recorded trials."),
                    "status": "passed"})

    def execute_trial(self, scope, task, attempt=1, bank=None, replay=None, blocks=None,
                      reflection="", pair_seed=None):
        dataset = self.train if task["split"] == "train" else self.unseen
        recalled = []

        def get_memory(goal):
            if blocks is not None:
                return blocks
            if bank is not None:
                recalled.extend(retrieve(bank, goal, task["group"]))
            return recalled

        if pair_seed is None:
            pair_seed = seeded(self.cfg["seed"], scope)
        ask = self.api.scope(scope, "task_agent", pair_seed if self.use_seed else None)
        start = time.monotonic()
        trial = play(EpisodeDataset(dataset), self.data / task["path"], task["split"], attempt, ask,
                     self.cfg["max_steps"], self.shots, get_memory, reflection, replay_of=replay,
                     legacy_actions=self.legacy_actions)
        return {**trial, "trial_id": f"{scope}/{trial['trial_id']}", "retrieved_blocks": recalled,
                "seed": pair_seed if self.use_seed else None, "active_seconds": time.monotonic() - start}

    def attempts(self, scope, task, bank=None):
        trials, reflection = [], ""
        for attempt in range(1, self.cfg["native_retries"] + 2):
            ref = f"{scope}/attempt-{attempt}"
            seed = seeded(self.cfg["seed"], "native-task", task["id"], attempt)
            trial = self.execute_trial(ref, task, attempt, bank=bank, reflection=reflection, pair_seed=seed)
            trials.append(trial)
            if trial["success"]:
                break
            if attempt <= self.cfg["native_retries"]:
                reflection = self.api.scope(f"{ref}/reflection", "reflection")(
                    "Identify what went wrong and suggest a different, concise plan for a retry.\n\n"
                    + transcript(trial), max_tokens=160)
        return trials

    def learn_task(self, folder, system, stage, index, task, before, attempts):
        path = self.root / system / folder / f"{index:04}.json"
        existing = read(path)
        if existing:
            return existing
        before_version = f"M{index - 1}" if stage == "stream" else f"B{index - 1}"
        after_version = f"M{index}" if stage == "stream" else f"B{index}"
        if attempts is None:
            observation_path = path.parent.parent / "stream_attempts" / path.name
            attempts = read(observation_path)
            if attempts is None:
                attempts = self.attempts(f"{system}/{stage}/{index}", task, before)
                save(observation_path, attempts)
        start = time.monotonic()
        bank, events, updates = learn(
            before, attempts, self.api.scope(f"{system}/{stage}/{index}/learning", "experience_writer"),
            self.sources[system], stage, index, after_version,
        )
        row = {
            "index": index, "task": task, "attempts": attempts,
            "before_version": before_version, "after_version": after_version,
            "native_updates_before": before["native_updates"], "bank": bank,
            "events": events, "updates": updates, "learning_seconds": time.monotonic() - start,
        }
        save(path, row)
        self.budget.flush()
        return row

    def bootstrap(self, pool):
        stage = "bootstrap"
        smoke = min(self.cfg["smoke_tasks"], len(self.plan[stage]))
        path = self.root / "bootstrap" / "effective_count.json"
        limit = read(path, len(self.plan[stage]))
        started = self.budget.elapsed()
        banks = {system: empty_bank(system) for system in self.systems}
        rows = []
        native = {system: [] for system in self.systems}
        for index, task in enumerate(self.plan[stage], 1):
            if index > limit:
                break
            trial_path = self.root / "bootstrap" / "tasks" / f"{index:04}.json"
            row = read(trial_path)
            if not row:
                self.budget.require()
                start = time.monotonic()
                row = {"index": index, "task": task, "attempts": self.attempts(f"shared/bootstrap/{index}", task),
                       "active_seconds": time.monotonic() - start}
                save(trial_path, row)
            rows.append(row)
            futures = {system: pool.submit(self.learn_task, "bootstrap_updates", system, stage, index, task,
                                            banks[system], row["attempts"]) for system in self.systems}
            for system, future in futures.items():
                result = future.result()
                native[system].append(result)
                banks[system] = result["bank"]
            if index == smoke and not path.exists():
                avg_attempt = mean(t["active_seconds"] for row in rows for t in row["attempts"])
                avg_task = mean(row["active_seconds"] for row in rows)
                writer = {s: sum(r["learning_seconds"] for r in native[s]) / smoke for s in self.systems}
                usage = self.api.usage()
                estimate = {
                    "tasks": smoke, "mean_task_seconds": avg_task, "mean_episode_seconds": avg_attempt,
                    "mean_steps_per_episode": mean(len(t["steps"]) for row in rows for t in row["attempts"]),
                    "mean_request_seconds_by_role": {r: value["mean_request_seconds"] for r, value in usage.items()},
                    "learning_seconds_per_task": writer,
                    "native_inductions_observed": {s: sum(len(r["updates"]) for r in native[s]) for s in self.systems},
                    "estimated_full_stream_seconds_by_system": {
                        s: (avg_task + writer[s]) * len(self.plan["stream"]) for s in self.systems},
                    "estimated_max_replay_seconds_per_system": avg_attempt * 3
                    * self.cfg["max_harmful_candidates_per_system"]
                    * self.cfg["max_replay_tasks_per_memory"] * self.cfg["replay_repetitions"],
                    "estimated_max_heldout_seconds_per_system": avg_attempt * 3 * len(self.plan["heldout"]),
                    "usage_through_smoke": usage,
                }
                self.budget.estimate("smoke", estimate)
                seconds = max(1, avg_task + (max(writer.values()) if self.cfg["api"]["concurrency"] > 1
                                             else sum(writer.values())))
                stage_seconds = min(self.budget.total / 6 - (self.budget.elapsed() - started),
                                    (self.budget.remaining() - self.budget.reserve()) / 3)
                limit = min(limit, index + int(max(0, stage_seconds) / (seconds * 1.25)))
                self.budget.decision("bootstrap_tasks", len(self.plan[stage]), limit, "smoke timing")
                save(path, limit)
            print(f"Bootstrap {index}/{limit}", flush=True)
        if "expel" in self.systems:
            path = self.root / "expel/bootstrap_updates/finalize.json"
            expel_final = read(path)
            if expel_final is None:
                self.budget.require()
                before = banks["expel"]
                start = time.monotonic()
                bank, events, updates = learn(
                    before, [], self.api.scope("expel/bootstrap/finalize", "experience_writer"),
                    self.sources["expel"], "bootstrap", len(rows), "M0", bootstrap_seed=self.cfg["seed"],
                )
                expel_final = {
                    "index": len(rows), "attempts": [], "events": events, "updates": updates, "bank": bank,
                    "learning_seconds": time.monotonic() - start,
                }
                save(path, expel_final)
            native["expel"].append(expel_final)
            banks["expel"] = expel_final["bank"]
        self.budget.estimate("bootstrap_native_updates", {
            system: {"rounds": sum(len(row["updates"]) for row in records),
                     "writer_wall_seconds": sum(row["learning_seconds"] for row in records)}
            for system, records in native.items()
        })
        for system, bank in banks.items():
            save(self.root / system / "M0.json", bank)
        return banks

    def stream(self, pool, banks):
        plan = self.plan["stream"]
        limit_path = self.root / "stream_effective_count.json"
        limit = read(limit_path, len(plan))
        completed = {s: len(checkpoints(self.root / s / "stream")) for s in self.systems}
        smoke = self.budget.state["estimates"]["smoke"]
        costs = {s: smoke["mean_task_seconds"] + smoke["learning_seconds_per_task"][s] for s in self.systems}
        stream_started = self.budget.elapsed()
        parallel_systems = self.cfg["api"]["concurrency"] > 1
        combine = max if parallel_systems else sum
        prior_rows = [checkpoints(self.root / s / "stream") for s in self.systems]
        stream_spent = sum(combine(sum(t["active_seconds"] for t in row["attempts"]) + row["learning_seconds"]
                                   for row in pair if row is not None)
                           for pair in zip_longest(*prior_rows))
        for index, task in enumerate(plan[:limit], 1):
            if index > max(completed.values()):
                estimate = combine(costs.values())
                # Protect first-attempt history for both systems before spending on replay.
                stage_remaining = self.budget.total / 3 - stream_spent - (self.budget.elapsed() - stream_started)
                available = min(stage_remaining, self.budget.remaining() - self.budget.reserve())
                new_limit = max(index - 1, min(limit, index - 1 + int(available / max(1, 1.25 * estimate))))
                if new_limit < limit:
                    self.budget.decision("stream_tasks", limit, new_limit, "symmetric timing prefix")
                    limit = new_limit
                    save(limit_path, limit)
                if index > limit:
                    break
                self.budget.require()
            futures = {s: pool.submit(self.learn_task, "stream", s, "stream", index, task, banks[s], None)
                       for s in self.systems}
            for system, future in futures.items():
                row = future.result()
                banks[system] = row["bank"]
                measured = sum(t["active_seconds"] for t in row["attempts"]) + row["learning_seconds"]
                costs[system] = (costs[system] + measured) / 2
            print(f"Stream {index}/{limit} committed", flush=True)
        for s in self.systems:
            save(self.root / s / "final_bank.json", banks[s])
        save(limit_path, limit)
        return banks

    def replay_group(self, system, job, row):
        folder = self.root / system / "replay"
        path = folder / "groups" / f"{job['id']}.json"
        if path.exists():
            return
        original = row["attempts"][0]
        blocks = original["memory_blocks"]
        seed = seeded(self.cfg["seed"], system, "replay", job["task"]["id"], job["repetition"])
        removals = {"original": set(),
                    "remove_target": set(map(tuple, job.get("target_members", [job["target"]])))}
        control = job.get("random_members") if "target_members" in job else (
            [job["random_control"]] if job["random_control"] is not None else None)
        if control is not None:
            removals["remove_random"] = set(map(tuple, control))
        order = list(removals)
        random.Random(seeded(seed, "arm_order")).shuffle(order)
        arms_dir = folder / "arms" / job["id"]
        if not arms_dir.exists():
            self.budget.require(job["estimated_group_seconds"])
        arms = {}
        for arm in order:
            arm_path = arms_dir / f"{arm}.json"
            trial = read(arm_path)
            if trial is None:
                trial = self.execute_trial(f"{system}/replay/{job['id']}/{arm}", job["task"],
                                           replay=original, blocks=without_blocks(blocks, removals[arm]),
                                           pair_seed=seed)
                save(arm_path, trial)
            arms[arm] = trial
        save(path, {**job, "arms": arms, "arm_order": order,
                    "random_status": "available" if control is not None else "unavailable"})
        self.budget.flush()

    def replay(self, pool):
        plans_path = self.root / "replay_plan.json"
        plans = read(plans_path)
        rows = {s: checkpoints(self.root / s / "stream") for s in self.systems}
        if plans is None:
            smoke = self.budget.state["estimates"]["smoke"]
            costs = [t["active_seconds"] for stream in rows.values() for r in stream for t in r["attempts"]]
            episode = max(1, mean(costs) if costs else smoke["mean_episode_seconds"])
            n, reps = self.cfg["max_harmful_candidates_per_system"], self.cfg["replay_repetitions"]
            available = min(self.budget.total / 3, self.budget.remaining() - self.budget.reserve()
                            - min(self.budget.total / 12, episode * len(self.plan["heldout"]) * 3))
            slots = max(0, int(available * self.cfg["api"]["concurrency"] / (episode * 1.25 * 3)))
            n_system_tasks = len(self.systems) * self.cfg["max_replay_tasks_per_memory"]
            while n > 1 and n * reps * n_system_tasks > slots:
                n -= 1
            while reps > 1 and n * reps * n_system_tasks > slots:
                reps -= 1
            self.budget.decision("max_harmful_candidates_per_system",
                                 self.cfg["max_harmful_candidates_per_system"], n, "replay timing")
            self.budget.decision("replay_repetitions", self.cfg["replay_repetitions"], reps, "replay timing")
            plans = {}
            for system, stream in rows.items():
                all_candidates = screen(lifecycle(checkpoints(self.root / system / "bootstrap_updates"), stream),
                                        self.cfg["min_candidate_deliveries"])
                candidates = all_candidates[:n]
                jobs = replay_plan(system, candidates, stream, {**self.cfg, "replay_repetitions": reps})
                for job in jobs:
                    job["estimated_group_seconds"] = episode * 1.25 * (3 if job["random_control"] else 2)
                plans[system] = {"eligible": all_candidates, "selected": candidates, "jobs": jobs,
                                 "task_selection": REPLAY_TASK_SELECTION,
                                 "candidate_limit": n, "repetitions": reps}
            save(plans_path, plans)
        jobs = [(s, job, rows[s][job["stream_index"] - 1])
                for pair in zip_longest(*(plans[s]["jobs"] for s in self.systems))
                for s, job in zip(self.systems, pair) if job is not None]
        self.parallel(pool, self.replay_group, jobs)
        return {
            s: [summarize_replay(c, plans[s]["jobs"], checkpoints(self.root / s / "replay" / "groups"),
                                  self.cfg["seed"]) for c in plans[s]["selected"]]
            for s in self.systems
        }, plans

    def parallel(self, pool, function, jobs):
        size = self.cfg["api"]["concurrency"]
        for i in range(0, len(jobs), size):
            futures = [pool.submit(function, *args) for args in jobs[i:i + size]]
            for future in futures:
                future.result()

    def heldout_group(self, system, index, task, bank, plan):
        path = self.root / system / "heldout" / "groups" / f"{index:04}.json"
        if path.exists():
            return
        seed = seeded(self.cfg["seed"], "heldout", task["id"])
        target = {tuple(key) for key in plan["target"]}
        removals = {"original": set()}
        if target:
            removals["remove_target"] = target
        if plan["random_control"]:
            removals["remove_random"] = {tuple(key) for key in plan["random_control"]}
        order = list(removals)
        random.Random(seeded(seed, "arm_order")).shuffle(order)
        arms_dir = path.parent.parent / "arms" / path.stem
        if not arms_dir.exists():
            self.budget.require(plan["estimated_episode_seconds"] * len(order))
        arms = {}
        for arm in order:
            existing = next(iter(arms.values()), None)
            arm_path = arms_dir / f"{arm}.json"
            result = read(arm_path)
            if result is None:
                result = self.execute_trial(f"{system}/heldout/{index}/{arm}", task,
                                            bank=without_bank(bank, removals[arm]), pair_seed=seed)
            if existing and (result["initial_observation"] != existing["initial_observation"]
                             or result["initial_actions"] != existing["initial_actions"]):
                raise RuntimeError("Held-out reset differs across interventions")
            save(arm_path, result)
            arms[arm] = result
        delivered = [version_key(b) for b in arms["original"]["memory_blocks"] if version_key(b) in target]
        save(path, {"task": task, "arms": arms, "arm_order": order, "delivered_targets": delivered,
                    "random_status": "available" if plan["random_control"] else "unavailable"})
        self.budget.flush()

    def heldout(self, pool, banks, evidence, replay_plans):
        path = self.root / "heldout_plan.json"
        plans = read(path)
        if plans is None:
            plans = {}
            estimate = max(1, self.budget.state["estimates"]["smoke"]["mean_episode_seconds"] * 1.25)
            for s, reports in evidence.items():
                validated = [candidate_key(item) for item in reports if item["status"] == "preliminary_harm"]
                blocks = list(banks[s]["contents"].values())
                targets = [item for item in blocks if version_key(item) in validated]
                match = match_random(targets, blocks, seeded(self.cfg["seed"], s, "heldout-control"))
                plans[s] = {"validated": validated, "target": [version_key(item) for item in targets],
                            "random_control": [version_key(item) for item in match] if match else None,
                            "replay_plan_sha256": digest(replay_plans[s]), "estimated_episode_seconds": estimate}
            save(path, plans)
        self.parallel(pool, self.heldout_group, [
            (s, index, task, banks[s], plans[s])
            for index, task in enumerate(self.plan["heldout"], 1) for s in self.systems
        ])

    def run(self, preflight_only):
        self.budget.require()
        self.register()
        self.preflight()
        if preflight_only:
            return "preflight_only"
        with ThreadPoolExecutor(max_workers=self.cfg["api"]["concurrency"]) as pool:
            banks = self.bootstrap(pool)
            banks = self.stream(pool, banks)
            evidence, replay_plans = self.replay(pool)
            self.heldout(pool, banks, evidence, replay_plans)
        return "complete"
