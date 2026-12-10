"""Analyze an archived Motivation run and optionally replay its frozen prompts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from importlib.metadata import version
import math
from pathlib import Path
from statistics import mean
from tarfile import open as open_tar

from motivation.api import APIError, settings
from motivation.dataset import LOGIC_FILES, verify_panel
from motivation.diagnostics import failed_trials, memory_reuse, origins, parsing_summary, update_effects
from motivation.memory import lifecycle, screen, screening_rule, version_key
from motivation.protocol import Experiment, load_task_environment
from motivation.replay import (EVALUATION_PROTOCOL, REPLAY_TASK_SELECTION, co_delivered_groups, persistence,
                               replay_plan, summarize_replay)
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


def choose_replays(cfg, rows, selection=None):
    plans = {}
    for system, stages in rows.items():
        if selection and system != selection["system"]:
            continue
        stream = stages["stream"]
        versions = lifecycle(stages["bootstrap_updates"], stream)
        candidates = screen(versions, cfg["min_candidate_deliveries"])
        groups = co_delivered_groups(candidates)
        selected = candidates + groups
        if selection:
            selected = [c for c in candidates if c["memory_id"] == selection["memory_id"]
                        and c["content_version"] == selection["content_version"]]
            if len(selected) != 1:
                raise ValueError("Requested memory version is absent or did not meet the archived screening threshold")
            candidate = selected[0]
            delivered = candidate["first_attempt_deliveries"]
            requested = selection["task_ids"]
            matches = [{d["task_id"] for d in delivered
                        if task in (d["task_id"], str(d["task_index"]))} for task in requested]
            if any(len(match) != 1 for match in matches) or len(set().union(*matches)) != len(requested):
                raise ValueError("Each requested task must be distinct and have received the requested version")
            task_ids = set().union(*matches)
            candidate["replay_deliveries"] = [d for d in delivered if d["task_id"] in task_ids]
            options = {**cfg, "max_replay_tasks_per_memory": len(task_ids),
                       "replay_repetitions": selection["repetitions"]}
        else:
            options = cfg
        jobs = replay_plan(system, selected, stream, options)
        durations = [a["active_seconds"] for row in stream for a in row["attempts"] if "active_seconds" in a]
        seconds = max(1, mean(durations)) if durations else cfg["api"]["timeout_seconds"]
        for job in jobs:
            matched = bool(job.get("random_members") or job["random_control"])
            job["estimated_group_seconds"] = seconds * 1.25 * (3 if matched else 2)
            if selection and not matched:
                job["random_unavailable_reason"] = "No distinct delivered block of the same type and 0.5–2x target length"
        plans[system] = {"eligible": candidates, "groups": groups, "selected": selected, "jobs": jobs}
    if selection and not plans:
        raise ValueError("Requested system is absent from the archive")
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


def audit_expel(stages):
    """Exercise native updates against each historical pre-round rule list in memory."""
    native = expel_sources()[0]
    archived = []
    active = []
    missing_output = []
    for stage in ("bootstrap_updates", "stream"):
        for row in stages[stage]:
            effective = update_effects(row)
            for update in row["updates"]:
                raw = update.get("output")
                restored, parsing = parse_expel_output(raw, native["parse_rules"]) if raw is not None else ([], {})
                if raw is None:
                    missing_output.append(update["update_index"])
                simulated = native["update_rules"](active.copy(), restored.copy(), list_full=len(active) >= 25)
                original = [tuple(p) for p in update["proposals"]]
                next_active = native["update_rules"](active.copy(), original, list_full=len(active) >= 25)
                archived.append({
                    **update, "phase": "bootstrap" if stage == "bootstrap_updates" else "stream",
                    "task_index": row["index"], "effective_update": effective[update["update_index"]],
                    "post_hoc_parsed_operations": restored, "post_hoc_parsing": parsing,
                    "archived_native_effect_verified": (next_active != active) == effective[update["update_index"]],
                    "offline_would_update": simulated != active,
                })
                active = next_active
            if active != [tuple(rule) for _, rule in row["bank"]["rules"]]:
                raise ValueError(f"Archived ExpeL rules cannot be reconstructed at {stage} task {row['index']}")
    summary = parsing_summary(archived)
    summary["missing_output_update_indices"] = missing_output
    reparsed = [{"proposals": row["post_hoc_parsed_operations"], "parsing": row["post_hoc_parsing"],
                 "effective_update": row["offline_would_update"]} for row in archived
                if row["update_index"] not in missing_output]
    summary["offline_reparse_against_archived_rules"] = parsing_summary(reparsed)
    summary["memory_events"] = {
        kind: sum(e["event"] == kind for stage in stages.values() for row in stage for e in row["events"])
        for kind in ("create", "edit", "weight_change", "delete")
    }
    return archived, summary


def prior_groups(path, system, target, source_hashes):
    if path.is_dir():
        manifest = read(path / "history_manifest.json")
        plan = read(path / "replay_plan.json")
        groups = checkpoints(path / system / "replay/groups")
    else:
        with open_tar(path, "r:*") as archive:
            manifests = [m for m in archive.getmembers() if m.isfile() and m.name.endswith("/history_manifest.json")]
            if len(manifests) != 1:
                raise ValueError("Prior replay archive must contain one history_manifest.json")
            member = manifests[0]
            manifest = json.load(archive.extractfile(member))
            root = member.name.rsplit("/", 1)[0]
            plan = json.load(archive.extractfile(root + "/replay_plan.json"))
            prefix = root + f"/{system}/replay/groups/"
            groups = [json.load(archive.extractfile(m)) for m in archive.getmembers()
                      if m.isfile() and m.name.startswith(prefix) and m.name.endswith(".json")]
    if not manifest or manifest["source_hashes"] != source_hashes:
        raise ValueError("Prior replay does not reference the exact original experiment archive")
    if not plan or digest(plan) != manifest["replay_plan_sha256"]:
        raise ValueError("Prior replay plan differs from its manifest")
    jobs = [j for j in plan[system]["jobs"] if j["target"] == target]
    by_id = {j["id"]: j for j in jobs}
    selected = [g for g in groups if g["target"] == target]
    if not selected:
        raise ValueError("Prior replay archive contains no completed group for the requested memory version")
    seen = set()
    for group in selected:
        job_id = group["id"]
        arms = {"original", "remove_target"}
        if group.get("random_members") or group["random_control"]:
            arms.add("remove_random")
        if (job_id in seen or job_id not in by_id or set(group["arms"]) != arms
                or any(group.get(key) != value for key, value in by_id[job_id].items())):
            raise ValueError(f"Prior replay group does not match its frozen plan: {job_id}")
        seen.add(job_id)
    return jobs, sorted(selected, key=lambda g: (g["stream_index"], g["repetition"]))


def history_report(source, output, cfg, rows, plans, status, message, prior_jobs=(), prior=()):
    report = {"analysis_kind": "post_hoc_exploratory", "source": str(source), "status": status,
              "replay_error": message, "systems": {},
              "screening_rule": {**screening_rule(cfg), "max_candidates_per_system": None}}
    report["bootstrap_failures"] = failed_trials(checkpoints(source / "bootstrap/tasks"), cfg["max_steps"])
    for system, plan in plans.items():
        stages = rows[system]
        initial, stream = stages["bootstrap_updates"], stages["stream"]
        saved = checkpoints(output / system / "replay/groups")
        replay_results = []
        for c in plan["selected"]:
            result = summarize_replay(c, plan["jobs"], saved, cfg["seed"])
            previous = [g for g in prior if g["target"] == [c["memory_id"], c["content_version"]]]
            prior_result = summarize_replay(c, prior_jobs, previous, cfg["seed"]) if previous else None
            result["prior_replay_metrics"] = prior_result
            result["persistence"] = persistence(
                c, stream, result, stream[-1]["bank"] if stream else None,
                prior_tasks=prior_result["tasks"] if prior_result else (),
            )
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
            parsed, section["archived_expel_parsing"] = audit_expel(stages)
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
        lines += ["", "| Candidate | Kind | Completed pairs | Gain over Original | Gain over Random | Strict status | Exploratory labels |",
                  "| --- | --- | ---: | ---: | ---: | --- | --- |"]
        for result in row["replay_results"]:
            lines.append(f"| {result['memory_id']} v{result['content_version']} | {result['candidate_kind']} | "
                         f"{result['paired_repetitions']}/{result['planned_repetitions']} | {result['harm']} | "
                         f"{result['harm_adjusted'] if result['specificity_status'] == 'available' else result['specificity_status']} "
                         f"| {result['status']} | "
                         f"{', '.join(result['persistence']['exploratory_labels'])} |")
            for signal in result["persistence"]["positive_tasks"]:
                lines.append(f"\nPositive Task {signal['stream_index']} from {signal['evidence_source']} "
                             f"with paired gain {signal['harm']:+.3f}.")
            for interval in result["persistence"]["planned_intervals"]:
                lines.append(f"\nArchived Tasks {interval['earlier_task']}–{interval['later_task']} · "
                             f"native induction attempts {interval['native_update_attempts']} · "
                             f"effective updates {interval['effective_native_updates']} · "
                             f"success-example insertions {interval['example_insertions']} · "
                             f"same version throughout {interval['same_version_throughout']}.")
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
    parser.add_argument("--system", choices=("expel", "reasoningbank"))
    parser.add_argument("--memory-id")
    parser.add_argument("--content-version", type=int)
    parser.add_argument("--task-id", action="append", help="Archived task ID or 1-based Stream task index")
    parser.add_argument("--replay-repetitions", type=int)
    parser.add_argument("--prior-replay", type=Path, help="Completed replay directory or .tar.gz for earlier evidence")
    args = parser.parse_args(argv)
    source, output = args.source.resolve(), args.out.resolve()
    if source.is_relative_to(output) or output.is_relative_to(source):
        parser.error("Use an independent output directory outside the source archive")
    if args.execute and (args.data is None or args.budget_hours is None or not 0 < args.budget_hours < math.inf):
        parser.error("--execute requires --data and a positive finite --budget-hours")
    selection = None
    selectors = (args.system, args.memory_id, args.content_version, args.task_id, args.replay_repetitions)
    if any(value is not None for value in selectors) or args.prior_replay:
        if not all(selectors) or args.content_version < 1 or args.replay_repetitions < 1:
            parser.error("Targeted replay requires --system, --memory-id, --content-version, --task-id and --replay-repetitions")
        selection = {"system": args.system, "memory_id": args.memory_id, "content_version": args.content_version,
                     "task_ids": args.task_id, "repetitions": args.replay_repetitions}
    try:
        cfg, manifest, plan, preflight, rows, source_hashes = read_archive(source)
        prior_jobs, prior = prior_groups(
            args.prior_replay, args.system, [args.memory_id, args.content_version], source_hashes,
        ) if args.prior_replay else ([], [])
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            metadata = {"analysis_kind": "post_hoc_exploratory", "source": str(source),
                        "source_hashes": source_hashes,
                        "screening_rule": {**screening_rule(cfg), "max_candidates_per_system": None},
                        "selection": "all_eligible_single_versions_and_exact_co_delivery_groups"}
            if selection:
                metadata.update(selection=selection, prior_replay_sha256=digest(prior),
                                prior_plan_sha256=digest(prior_jobs), evaluation_protocol=EVALUATION_PROTOCOL)
            existing = read(output / "history_manifest.json")
            if existing is None:
                if any(p.name != ".run.lock" for p in output.iterdir()):
                    raise ValueError("Choose a new output directory for historical analysis")
                plans = choose_replays(cfg, rows, selection)
                jobs = job_inputs(source, rows, plans, plan)
                if {g["task"]["id"] for g in prior} & {job["task"]["id"] for _, job, _ in jobs}:
                    raise ValueError("A supplemental task already has completed prior replay")
                if not selection:
                    metadata["replay_task_selection"] = REPLAY_TASK_SELECTION
                metadata["replay_plan_sha256"] = digest(plans)
                save(output / "replay_plan.json", plans)
                save(output / "history_manifest.json", metadata)
            else:
                plans = read(output / "replay_plan.json")
                metadata["replay_plan_sha256"] = digest(plans)
                if not selection and "replay_task_selection" in existing:
                    metadata["replay_task_selection"] = existing["replay_task_selection"]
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
            history_report(source, output, cfg, rows, plans, status, message, prior_jobs, prior)
            print(f"{status}: {output / 'report.md'}", flush=True)
            return code
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
