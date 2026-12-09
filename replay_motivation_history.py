"""Analyze an archived Motivation run and optionally replay its frozen prompts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from importlib.metadata import version
import math
from pathlib import Path
from statistics import mean

from motivation.api import APIError, settings
from motivation.dataset import LOGIC_FILES, verify_panel
from motivation.diagnostics import failed_trials, memory_reuse, origins, parsing_summary
from motivation.memory import lifecycle, screen, screening_rule, version_key
from motivation.protocol import Experiment, load_task_environment
from motivation.replay import co_delivered_groups, replay_plan, summarize_replay
from motivation.storage import Budget, BudgetStop, atomic_text, checkpoints, digest, file_digest, read, save
from run_alfworld import expel_sources, parse_expel_output


def read_archive(source):
    config, manifest, plan, preflight = (read(source / name) for name in
                                           ("config.json", "manifest.json", "task_plan.json", "preflight.json"))
    if not all((config, manifest, plan, preflight)):
        raise ValueError("The archive must contain its config, manifest, task plan and preflight")
    if digest(config) != manifest["config_sha256"] or digest(plan) != manifest["task_plan_sha256"]:
        raise ValueError("Archived config or task plan differs from its manifest")
    paths = [source / name for name in ("config.json", "manifest.json", "task_plan.json", "preflight.json")]
    rows = {}
    for system in config["systems"]:
        folder = source / system
        rows[system] = {stage: checkpoints(folder / stage) for stage in ("bootstrap_updates", "stream")}
        for stage in ("bootstrap_updates", "stream", "memory_versions", "heldout/groups"):
            paths.extend(sorted((folder / stage).glob("*.json")))
    paths.extend(sorted((source / "bootstrap/tasks").glob("*.json")))
    status = read(source / "run_status.json")
    if status is not None:
        paths.append(source / "run_status.json")
    return config, manifest, plan, preflight, rows, {str(p.relative_to(source)): file_digest(p) for p in paths}


def choose_replays(cfg, rows):
    plans = {}
    for system, stages in rows.items():
        stream = stages["stream"]
        versions = lifecycle(stages["bootstrap_updates"], stream)
        candidates = screen(versions, cfg["min_candidate_deliveries"])
        groups = co_delivered_groups(candidates)
        selected = candidates + groups
        jobs = replay_plan(system, selected, stream, cfg)
        durations = [a["active_seconds"] for row in stream for a in row["attempts"] if "active_seconds" in a]
        seconds = max(1, mean(durations)) if durations else cfg["api"]["timeout_seconds"]
        for job in jobs:
            matched = bool(job.get("random_members") or job["random_control"])
            job["estimated_group_seconds"] = seconds * 1.25 * (3 if matched else 2)
        plans[system] = {"eligible": candidates, "groups": groups, "selected": selected, "jobs": jobs}
    return plans


def job_inputs(source, rows, plans, task_plan):
    tasks = {task["id"]: task for task in task_plan["stream"]}
    jobs = []
    for system, plan in plans.items():
        stream = {row["index"]: row for row in rows[system]["stream"]}
        for job in plan["jobs"]:
            row = stream[job["stream_index"]]
            if tasks.get(job["task"]["id"]) != job["task"] or row["task"] != job["task"]:
                raise ValueError(f"Historical replay task is outside the archived stream: {system}/{job['id']}")
            snapshot_path = source / system / "memory_versions" / f"{job['bank_version']}.json"
            snapshot = read(snapshot_path)
            trial = row["attempts"][0]
            if snapshot is None or any(key not in trial for key in
                                       ("prompt_layout", "initial_observation", "initial_actions", "memory_blocks")):
                raise ValueError(f"Missing archived snapshot or prompt for {system}/{job['id']}")
            for block in trial["memory_blocks"]:
                stored = snapshot["contents"].get(block["id"])
                if stored is None or version_key(stored) != version_key(block) or stored["content_hash"] != block["content_hash"]:
                    raise ValueError(f"Archived delivery mismatches its memory snapshot: {system}/{job['id']}")
            jobs.append((system, job, row))
    return jobs


def history_report(source, output, cfg, rows, plans, status, message):
    report = {"analysis_kind": "post_hoc_exploratory", "source": str(source), "status": status,
              "replay_error": message, "systems": {},
              "screening_rule": {**screening_rule(cfg), "max_candidates_per_system": None}}
    report["bootstrap_failures"] = failed_trials(checkpoints(source / "bootstrap/tasks"), cfg["max_steps"])
    native_parser = expel_sources()[0]["parse_rules"] if "expel" in rows else None
    for system, stages in rows.items():
        initial, stream = stages["bootstrap_updates"], stages["stream"]
        plan = plans[system]
        saved = checkpoints(output / system / "replay/groups")
        replay_results = []
        for c in plan["selected"]:
            result = summarize_replay(c, plan["jobs"], saved, cfg["seed"])
            result.update(candidate_kind=c.get("candidate_kind", "single_version"),
                          members=c.get("members", [[c["memory_id"], c["content_version"]]]))
            replay_results.append(result)
        section = {
            "memory_reuse": memory_reuse(lifecycle(initial, stream)),
            "candidate_origins": origins(plan["eligible"]),
            "co_source_co_delivery_groups": plan["groups"],
            "stream_failures": failed_trials(stream, cfg["max_steps"]),
            "heldout_failures": {
                arm: failed_trials([{"task": g["task"], "attempts": [g["arms"][arm]]}
                                    for g in checkpoints(source / system / "heldout/groups")
                                    if arm in g["arms"]], cfg["max_steps"])
                for arm in ("original", "remove_target", "remove_random")
            },
            "replay_results": replay_results,
            "planned_pairs": len(plan["jobs"]),
            "matched_random_pairs": sum(bool(j["random_control"] or j.get("random_members")) for j in plan["jobs"]),
            "replay_failures": {
                arm: failed_trials([{"task": g["task"], "attempts": [g["arms"][arm]]}
                                    for g in saved if arm in g["arms"]], cfg["max_steps"])
                for arm in ("original", "remove_target", "remove_random")
            },
        }
        if system == "expel":
            parsed = []
            for stage, stage_rows in (("bootstrap", initial), ("stream", stream)):
                for row in stage_rows:
                    for update in row["updates"]:
                        if "output" not in update:
                            continue
                        operations, details = parse_expel_output(update["output"], native_parser)
                        parsed.append({"phase": stage, **update, "post_hoc_parsed_operations": operations,
                                       "post_hoc_parsing": details})
            section["archived_expel_parsing"] = parsing_summary(parsed)
            section["recoverable_rounds_in_offline_reparse"] = sum(
                not u["proposals"] and bool(u["post_hoc_parsed_operations"]) for u in parsed)
            save(output / "expel_format_audit.json", parsed)
        report["systems"][system] = section
    save(output / "report.json", report)
    lines = ["# Post-hoc exploratory ALFWorld analysis", "", f"Status **{status}**.", "",
             "Failure tags describe observable actions and budget usage. They do not assign a cause. "
             "Archived ExpeL replies are reparsed for diagnostics only.", ""]
    if message:
        lines += [message, ""]
    for system, row in report["systems"].items():
        counts = row["candidate_origins"]
        lines += [f"## {system}", "",
                  f"- Eligible versions by origin · Bootstrap {counts['bootstrap']} · Stream {counts['stream']}",
                  f"- Exact co-source/co-delivery groups · {len(row['co_source_co_delivery_groups'])}",
                  f"- Planned pairs with matched random control · {row['matched_random_pairs']}/{row['planned_pairs']}",
                  f"- Stream failure observations · {row['stream_failures']['observation_counts']}"]
        if "archived_expel_parsing" in row:
            parsing = row["archived_expel_parsing"]
            lines += [f"- Archived ExpeL rounds with operations · {parsing['with_operations']}/{parsing['rounds']}",
                      f"- Previously empty rounds with recoverable operations · "
                      f"{row['recoverable_rounds_in_offline_reparse']}"]
        lines += ["", "| Candidate | Kind | Completed pairs | Gain over Original | Gain over Random | Status |",
                  "| --- | --- | ---: | ---: | ---: | --- |"]
        for result in row["replay_results"]:
            lines.append(f"| {result['memory_id']} v{result['content_version']} | {result['candidate_kind']} | "
                         f"{result['paired_repetitions']}/{result['planned_repetitions']} | {result['harm']} | "
                         f"{result['harm_adjusted']} | {result['status']} |")
        lines.append("")
    atomic_text(output / "report.md", "\n".join(lines))


def replay_archived(output, data, cfg, manifest, plan, preflight, hours, jobs):
    connection = settings(cfg["api"]["models"])
    if digest(connection[0]) != manifest["endpoint_hash"] or connection[2] != manifest["models"]:
        raise ValueError("The endpoint and models must match the archived run")
    for name in ("alfworld", "textworld"):
        if version(name) != manifest["dependencies"][name]:
            raise ValueError(f"Expected archived dependency {name}=={manifest['dependencies'][name]}")
    game_files = verify_panel(data, plan)
    engine = Experiment(output, cfg, data, Budget(output, hours), connection)
    for name in LOGIC_FILES:
        if file_digest(data / "logic" / name) != manifest["logic_sha256"][name]:
            raise ValueError(f"Archived logic hash mismatch for {name}")
    engine.train, engine.unseen = load_task_environment(data, cfg, game_files)
    engine.shots = {}  # Archived prompt_layout provides the original demonstrations.
    engine.use_seed = preflight["seed_requested"]
    engine.legacy_actions = manifest["generation"].get("action_parser", "legacy") == "legacy"
    try:
        with ThreadPoolExecutor(max_workers=cfg["api"]["concurrency"]) as pool:
            engine.parallel(pool, engine.replay_group, jobs)
    finally:
        engine.api.usage()
        engine.budget.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Execute the frozen replay plan through MaaS")
    parser.add_argument("--data", type=Path, help="Data directory matching the archived task plan")
    parser.add_argument("--budget-hours", type=float)
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.out.resolve()
    if source.is_relative_to(output) or output.is_relative_to(source):
        parser.error("Use an independent output directory outside the source archive")
    if args.execute and (args.data is None or args.budget_hours is None or not 0 < args.budget_hours < math.inf):
        parser.error("--execute requires --data and a positive finite --budget-hours")
    try:
        cfg, manifest, plan, preflight, rows, source_hashes = read_archive(source)
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            metadata = {"analysis_kind": "post_hoc_exploratory", "source": str(source),
                        "source_hashes": source_hashes,
                        "screening_rule": {**screening_rule(cfg), "max_candidates_per_system": None},
                        "selection": "all_eligible_single_versions_and_exact_co_delivery_groups"}
            existing = read(output / "history_manifest.json")
            if existing is None:
                if any(p.name != ".run.lock" for p in output.iterdir()):
                    raise ValueError("Choose a new output directory for historical analysis")
                plans = choose_replays(cfg, rows)
                metadata["replay_plan_sha256"] = digest(plans)
                save(output / "replay_plan.json", plans)
                save(output / "history_manifest.json", metadata)
            else:
                plans = read(output / "replay_plan.json")
                metadata["replay_plan_sha256"] = digest(plans)
                if existing != metadata:
                    raise ValueError("Archived inputs or the frozen replay plan have changed")
            jobs = job_inputs(source, rows, plans, plan)
            status, message, code = "planned", None, 0
            if args.execute:
                try:
                    replay_archived(output, args.data.resolve(), cfg, manifest, plan, preflight, args.budget_hours, jobs)
                    status = "complete"
                except BudgetStop as exc:
                    status, message = "partial", str(exc)
                except (APIError, OSError, RuntimeError, ValueError) as exc:
                    status, message, code = "error", str(exc), 1
                save(output / "replay_status.json", {"status": status, "message": message})
            else:
                previous = read(output / "replay_status.json", {})
                status, message = previous.get("status", status), previous.get("message")
            history_report(source, output, cfg, rows, plans, status, message)
            print(f"{status}: {output / 'report.md'}", flush=True)
            return code
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
