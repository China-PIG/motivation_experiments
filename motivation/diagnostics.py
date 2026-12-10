"""Observable trial diagnostics and descriptive counters."""

from collections import Counter
import re


def origins(candidates):
    return {phase: sum(c.get("created_in_phase") == phase for c in candidates)
            for phase in ("bootstrap", "stream")}


def memory_reuse(versions):
    return {
        phase: {
            "versions": len(cohort),
            "retrieved": sum(bool(v["retrievals"]) for v in cohort),
            "delivered": sum(bool(v["deliveries"]) for v in cohort),
            "never_retrieved": sum(not v["retrievals"] for v in cohort),
        }
        for phase in ("bootstrap", "stream")
        for cohort in ([v for v in versions if v["created_in_phase"] == phase],)
    }


def update_effects(row):
    """Count induction attempts with an observed net rule/item change."""
    changes = {}
    for event in row["events"]:
        before, after = event.get("before"), event.get("after")
        if (before or after or {}).get("category") == "example":
            continue
        key = (event["native_update_index"], event["memory_id"])
        if event["event"] in ("create", "edit", "delete"):
            first, _ = changes.get((key, "content"), (before, before))
            changes[key, "content"] = first, after
        elif event["event"] == "weight_change":
            first, _ = changes.get((key, "weight"), (event["before_weight"], None))
            changes[key, "weight"] = first, event["after_weight"]
    effective = {key[0] for (key, _), (before, after) in changes.items() if before != after}
    return {
        u["update_index"]: u.get("effective_update", u["update_index"] in effective)
        for u in row["updates"]
    }


def parsing_summary(updates):
    rounds = [row for row in updates if "proposals" in row]
    parsed = sum(bool(row["proposals"]) for row in rounds)
    noop = sum(not row["proposals"] and row.get("parsing", {}).get("explicit_noop", False) for row in rounds)
    known = [row for row in rounds if "effective_update" in row]
    effective = sum(row["effective_update"] for row in known)
    return {
        "rounds": len(rounds), "with_operations": parsed, "without_operations": len(rounds) - parsed,
        "explicit_noop": noop, "without_operations_or_explicit_noop": len(rounds) - parsed - noop,
        "parse_failures": len(rounds) - parsed - noop,
        "effective_update_rounds": effective if known else None,
        "update_outcomes_known": len(known),
        "parsed_without_effect": sum(bool(u["proposals"]) and not u["effective_update"] for u in known),
        "parse_success_rate": parsed / len(rounds) if rounds else None,
        "empty_operation_rate": (len(rounds) - parsed) / len(rounds) if rounds else None,
    }


def goal_object(task, trial):
    target = task.get("goal", {}).get("object")
    if target:
        return re.sub(r"[^a-z]", "", target.lower())
    # Older archived trials can lack structured goal metadata.
    match = re.search(r"\b(?:a|an) (?:(?:clean|hot|cool|heated|cooled) )?(\w+) (?:in|on)\b",
                      trial["task"].lower())
    return match[1] if match else None


def observed_failure(task, trial, max_steps):
    target = goal_object(task, trial)
    counts = Counter()
    actions = set()
    accepted_target = False
    searched = False
    for step in trial["steps"]:
        action = step["action"]
        valid = step.get("valid_action")
        if valid is None:
            valid = (action in step["admissible_actions"] if "admissible_actions" in step else
                     not step["observation"].startswith("Invalid action."))
        if action in actions and action:
            counts["repeated_action"] += 1
        actions.add(action)
        if not valid:
            counts["invalid_action"] += 1
            if re.match(r"^\d+[.)]\s*\S", action):
                counts["invalid_numbered_action"] += 1
            continue
        searched |= action == "look" or action.startswith(("go to ", "open "))
        operand = re.match(r"^(take|clean|cool|heat|move|put) (.+?) \d+ (?:from|with|to|in|on)\b", action)
        if target and operand:
            obj = re.sub(r"[^a-z]", "", operand[2])
            if obj != target:
                counts["different_object_type"] += 1
            elif operand[1] == "take":
                accepted_target = True
    exhausted = len(trial["steps"]) >= max_steps
    labels = [key for key in ("invalid_action", "repeated_action", "different_object_type") if counts[key]]
    if exhausted:
        labels.append("step_budget_exhausted")
        if target and searched and not accepted_target:
            labels.append("search_budget_exhausted_without_target_take")
    else:
        labels.append("ended_before_step_budget")
    if not counts["invalid_action"] and not counts["repeated_action"] and not counts["different_object_type"]:
        if "search_budget_exhausted_without_target_take" not in labels:
            labels.append("other_observed_failure")
    return {"trial_id": trial["trial_id"], "task_id": task.get("id"),
            "target_object_type": target, "observations": labels,
            "step_counts": dict(counts), "steps": len(trial["steps"])}


def failed_trials(rows, max_steps):
    failures = [
        {"attempt": i, **observed_failure(row["task"], trial, max_steps)}
        for row in rows for i, trial in enumerate(row["attempts"], 1) if not trial["success"]
    ]
    return {
        "failed_trials": len(failures),
        "first_attempt_failures": sum(f["attempt"] == 1 for f in failures),
        "observation_counts": dict(Counter(label for f in failures for label in f["observations"])),
        "trials": failures,
    }
