"""Outcome-independent controls and paired estimates for fixed-delivery replay."""

import itertools
import random
from statistics import mean

from .memory import version_key
from .storage import seeded


ARMS = ("original", "remove_target", "remove_random")


def candidate_key(item):
    return item["memory_id"], item["content_version"]


def match_random(targets, blocks, seed, max_ratio=2):
    """Match jointly without replacement, shuffle deterministically among close lengths."""
    excluded = {version_key(block) for block in targets}
    pools = []
    for target in targets:
        size = max(1, len(target["text"]))
        eligible = []
        for block in blocks:
            ratio = max(1, len(block["text"])) / size
            if (version_key(block) not in excluded and block["category"] == target["category"]
                    and 1 / max_ratio <= ratio <= max_ratio):
                eligible.append(block)
        pools.append(eligible)
    choices = [group for group in itertools.product(*pools)
               if len({version_key(block) for block in group}) == len(targets)]
    if not targets or not choices:
        return None
    return random.Random(seed).choice(choices)


def co_delivered_groups(candidates):
    """Exact source-set and first-delivery-set groups prevent double-counting co-exposure."""
    cohorts = {}
    for item in candidates:
        key = (tuple(sorted(set(item["source_trajectory_ids"]))),
               tuple(sorted(d["task_id"] for d in item["first_attempt_deliveries"])))
        cohorts.setdefault(key, []).append(item)
    groups = []
    for (sources, tasks), items in cohorts.items():
        if len(items) < 2:
            continue
        representative = items[0]
        groups.append({
            **representative, "memory_id": f"source-group-{len(groups) + 1:03}", "content_version": 1,
            "candidate_kind": "co_source_co_delivery", "source_trajectory_ids": list(sources),
            "co_delivered_task_ids": list(tasks), "members": [list(candidate_key(item)) for item in items],
            "created_in_phase": (representative["created_in_phase"] if
                                 len({item["created_in_phase"] for item in items}) == 1 else "mixed"),
        })
    return groups


def match_random_group(targets, blocks, seed):
    """Find a seeded, one-to-one group match without enumerating combinations."""
    excluded = {version_key(block) for block in targets}
    rng = random.Random(seed)
    pools = []
    for target in targets:
        size = max(1, len(target["text"]))
        options = [block for block in blocks if version_key(block) not in excluded
                   and block["category"] == target["category"] and 0.5 <= max(1, len(block["text"])) / size <= 2]
        rng.shuffle(options)
        pools.append(options)
    assigned = {}

    def assign(index, seen):
        for block in pools[index]:
            key = version_key(block)
            if key in seen:
                continue
            seen.add(key)
            if key not in assigned or assign(assigned[key], seen):
                assigned[key] = index
                return True
        return False

    if not all(assign(index, set()) for index in range(len(targets))):
        return None
    return [list(key) for key in sorted(assigned, key=assigned.get)]


def replay_plan(system, candidates, stream, cfg):
    by_task = {row["task"]["id"]: row for row in stream}
    jobs = []
    for candidate_index, candidate in enumerate(candidates, 1):
        key = candidate_key(candidate)
        deliveries = candidate["first_attempt_deliveries"]
        ordered = [d for d in deliveries if not d["success"]][:1]
        ordered += [d for d in deliveries if d["success"]][:1]
        chosen = {d["task_id"] for d in ordered}
        ordered += [d for d in deliveries if d["task_id"] not in chosen]
        for delivery in ordered[:cfg["max_replay_tasks_per_memory"]]:
            row = by_task[delivery["task_id"]]
            blocks = row["attempts"][0]["memory_blocks"]
            members = candidate.get("members", [list(key)])
            by_key = {version_key(block): block for block in blocks}
            targets = [by_key[tuple(member)] for member in members]
            seed = seeded(cfg["seed"], system, "replay-control", key, row["task"]["id"])
            random_control = match_random(targets, blocks, seed) if len(members) == 1 else None
            group_control = match_random_group(targets, blocks, seed) if len(members) > 1 else None
            for rep in range(1, cfg["replay_repetitions"] + 1):
                jobs.append({
                    "id": f"{candidate_index:02}-{row['index']:04}-{rep:02}",
                    "target": list(key), "task": row["task"], "stream_index": row["index"],
                    "bank_version": row["before_version"], "repetition": rep,
                    "historical_success": delivery["success"], "control_seed": seed,
                    "random_control": list(version_key(random_control[0])) if random_control else None,
                    **({"target_members": members, "random_members": group_control} if len(members) > 1 else {}),
                })
    return jobs


def intervals(samples, seed):
    rng = random.Random(seed)
    size = len(samples)
    values = []
    for _ in range(2000):
        tasks = rng.choices(samples, k=size)
        values.append(mean(mean(rng.choices(task, k=len(task))) for task in tasks))
    values.sort()
    return [values[50], values[1949]]


def summarize_replay(candidate, jobs, groups, seed):
    """Compute effects from task-averaged, within-repetition paired differences."""
    key = candidate_key(candidate)
    planned = [job for job in jobs if tuple(job["target"]) == key]
    completed = [group for group in groups if tuple(group["target"]) == key]
    by_task = {}
    for group in completed:
        by_task.setdefault(group["task"]["id"], []).append(group)
    task_stats, primary, full_target, adjusted = [], [], [], []
    for task_id, groups in by_task.items():
        results = [group["arms"] for group in groups]
        comparable = [arms for arms in results if "remove_random" in arms]
        target_effect = [int(a["remove_target"]["success"]) - int(a["original"]["success"]) for a in results]
        primary.append(target_effect)
        if comparable:
            full_target.append([int(a["remove_target"]["success"]) - int(a["original"]["success"])
                                for a in comparable])
            adjusted.append([int(a["remove_target"]["success"]) - int(a["remove_random"]["success"])
                             for a in comparable])
        metrics = {arm + "_sr": mean(a[arm]["success"] for a in results if arm in a)
                   if any(arm in a for a in results) else None for arm in ARMS}
        task_stats.append({"task_id": task_id, **metrics, "harm": mean(target_effect),
                           **{"matched_" + arm + "_sr": mean(a[arm]["success"] for a in comparable)
                              if comparable else None for arm in ARMS},
                           "paired_target_gain": mean(full_target[-1]) if comparable else None,
                           "adjusted_harm": mean(adjusted[-1]) if comparable else None,
                           "repetitions": len(results), "three_arm_repetitions": len(comparable)})
    harm = mean(map(mean, primary)) if primary else None
    adjusted_harm = mean(map(mean, adjusted)) if adjusted else None
    ci = intervals(primary, seed) if len(primary) >= 2 else None
    matched_ci = intervals(full_target, seed) if len(full_target) >= 2 else None
    adjusted_ci = intervals(adjusted, seed) if len(adjusted) >= 2 else None
    improved_both = sum(s["adjusted_harm"] is not None and s["paired_target_gain"] > 0
                        and s["adjusted_harm"] > 0 for s in task_stats)
    complete = bool(planned) and len(completed) == len(planned)
    evidence = (
        complete and improved_both >= 2 and harm > 0
        and all(bounds and bounds[0] > 0 and bounds[1] - bounds[0] <= 1.0
                for bounds in (ci, matched_ci, adjusted_ci))
    )
    comparable_tasks = [s for s in task_stats if s["adjusted_harm"] is not None]
    if evidence:
        status = "preliminary_harm"
    elif not complete or len(comparable_tasks) < 2:
        status = "inconclusive"
    elif all(s["harm"] <= 0 for s in task_stats) and all(
            s["adjusted_harm"] <= 0 and s["paired_target_gain"] <= 0 for s in comparable_tasks):
        status = "no_positive_evidence"
    else:
        status = "inconclusive"
    rates = {arm + "_sr": mean(s[arm + "_sr"] for s in task_stats if s[arm + "_sr"] is not None)
             if any(s[arm + "_sr"] is not None for s in task_stats) else None for arm in ARMS}
    matched_rates = {"matched_" + arm + "_sr": mean(s["matched_" + arm + "_sr"] for s in comparable_tasks)
                     if comparable_tasks else None for arm in ARMS}
    return {
        "memory_id": key[0], "content_version": key[1], **rates, **matched_rates, "harm": harm,
        "harm_adjusted": adjusted_harm, "harm_interval": ci, "matched_harm_interval": matched_ci,
        "adjusted_interval": adjusted_ci, "improved_tasks": sum(s["harm"] > 0 for s in task_stats),
        "regressed_tasks": sum(s["harm"] < 0 for s in task_stats),
        "unchanged_tasks": sum(s["harm"] == 0 for s in task_stats),
        "three_arm_repetitions": sum(s["three_arm_repetitions"] for s in task_stats),
        "paired_repetitions": len(completed), "planned_repetitions": len(planned),
        "status": status, "tasks": task_stats,
    }
