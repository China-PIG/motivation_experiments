"""State and provenance for the existing ALFWorld memory adapters."""

from copy import deepcopy
import random

from run_alfworld import (critique_expel, induce_reasoningbank, retrieve_expel,
                          retrieve_reasoningbank, transcript, utc_now)

from .storage import digest


EXPEL_BATCH_SIZE = 8


def version_key(item):
    return item["id"], item["content_version"]


def empty_bank(system):
    return {"system": system, "native_updates": 0, "contents": {}, "experiences": [],
            "rules": [], "next_rule_id": 1, "examples": [], "pending_successes": []}


def create_version(item, prior=None):
    version = prior["content_version"] + 1 if prior else 1
    return {**item, "content_version": version, "content_hash": digest(item["text"])}


def retrieve(bank, goal, group):
    if bank["system"] == "reasoningbank":
        blocks = retrieve_reasoningbank(goal, bank["experiences"])
    else:
        blocks = retrieve_expel(goal, group, bank["rules"], bank["examples"])
    return [
        {**block, "content_version": bank["contents"][block["id"]]["content_version"],
         "content_hash": bank["contents"][block["id"]]["content_hash"]}
        for block in blocks
    ]


def without_blocks(blocks, removed):
    return [block for block in blocks if version_key(block) not in removed]


def without_bank(bank, removed):
    result = deepcopy(bank)
    ids = {item["id"] for item in result["contents"].values() if version_key(item) in removed}
    for memory_id in ids:
        del result["contents"][memory_id]
    for experience in result["experiences"]:
        experience["items"] = [item for item in experience["items"] if item["id"] not in ids]
    result["experiences"] = [experience for experience in result["experiences"] if experience["items"]]
    result["rules"] = [rule for rule in result["rules"] if rule[0] not in ids]
    result["examples"] = [item for item in result["examples"] if item["id"] not in ids]
    return result


def learn(before, attempts, ask, sources, stage, task_index, memory_version, *, bootstrap_seed=None):
    """Return the post-task bank and ordered native mutations as one commit."""
    bank = deepcopy(before)
    events, updates = [], []

    def event(kind, memory_id, source_ids, **values):
        events.append({
            "event": kind, "phase": stage, "task_index": task_index, "bank_version": memory_version,
            "time_utc": utc_now(), "native_update_index": bank["native_updates"],
            "memory_id": memory_id, "source_trajectory_ids": source_ids, **values,
        })

    def set_content(item, source_ids):
        memory_id = item["id"]
        prior = bank["contents"].get(memory_id)
        current = create_version(item, prior)
        bank["contents"][memory_id] = current
        event("edit" if prior else "create", memory_id, source_ids, before=prior, after=current)

    if bank["system"] == "reasoningbank":
        for trial in attempts:
            bank["native_updates"] += 1
            items = induce_reasoningbank(trial, ask, sources, bank["native_updates"], trial["success"])
            for item in items:
                set_content(item, [trial["trial_id"]])
            bank["experiences"].append({"task": trial["task"], "items": items})
            updates.append({"update_index": bank["native_updates"], "kind": "induction",
                            "source_trajectory_ids": [trial["trial_id"]], "environment_won": trial["success"],
                            "effective_update": bool(items)})
        return bank, events, updates

    def critique(successes, failure=None):
        bank["native_updates"] += 1
        previous_rules = [(key, tuple(value)) for key, value in bank["rules"]]
        rules, next_id, changes, source_ids, operations, raw, parsing = critique_expel(
            ask, sources, previous_rules,
            bank["next_rule_id"], successes, failure,
        )
        bank["rules"], bank["next_rule_id"] = rules, next_id
        updates.append({
            "update_index": bank["native_updates"], "source_trajectory_ids": source_ids,
            "kind": "comparison" if failure else "success_batch", "proposals": operations, "output": raw,
            "parsing": parsing, "effective_update": rules != previous_rules,
        })
        for kind, memory_id, change in changes:
            if kind == "delete":
                event("delete", memory_id, source_ids, before=bank["contents"].pop(memory_id))
                continue
            text, weight = change["after"]
            prior_text, prior_weight = change.get("before", (None, None))
            if text != prior_text:
                set_content({"id": memory_id, "category": "insight_rule", "text": text}, source_ids)
            if prior_weight is not None and weight != prior_weight:
                item = bank["contents"][memory_id]
                event("weight_change", memory_id, source_ids, content_version=item["content_version"],
                      before_weight=prior_weight, after_weight=weight)
            elif kind == "create":
                events[-1]["initial_weight"] = weight

    if bootstrap_seed is not None:
        settled = bank["pending_successes"]
        random.Random(bootstrap_seed).shuffle(settled)
        for offset in range(0, len(settled), EXPEL_BATCH_SIZE):
            critique(settled[offset:offset + EXPEL_BATCH_SIZE])
        bank["pending_successes"] = []
        return bank, events, updates

    success = next((trial for trial in attempts if trial["success"]), None)
    if success:
        example = {"id": f"example-{len(bank['examples']) + 1:05}", "category": "example",
                   "group": success["group"], "task": success["task"], "text": transcript(success)}
        bank["examples"].append(example)
        set_content(example, [success["trial_id"]])
        for failure in attempts:
            if not failure["success"]:
                critique([success], failure)
        bank["pending_successes"].append(success)
        if stage == "stream" and len(bank["pending_successes"]) == EXPEL_BATCH_SIZE:
            critique(bank["pending_successes"])
            bank["pending_successes"] = []
    return bank, events, updates


def lifecycle(bootstrap, stream):
    versions = {}
    for row in [*bootstrap, *stream]:
        for attempt_index, attempt in enumerate(row["attempts"], 1):
            first_attempt = attempt_index == 1
            for block in attempt.get("retrieved_blocks", []):
                history = versions[version_key(block)]
                history["retrievals"].append({"task_id": row["task"]["id"], "attempt": attempt_index})
            for block in attempt["memory_blocks"]:
                history = versions[version_key(block)]
                history["deliveries"].append({
                    "task_id": row["task"]["id"], "task_index": row["index"],
                    "attempt": attempt_index, "trial_id": attempt["trial_id"],
                    "bank_version": row["before_version"], "success": attempt["success"],
                    "native_updates_before": row["native_updates_before"],
                })
                if first_attempt and not attempt["success"]:
                    history["associated_failed_task_ids"].append(row["task"]["id"])
        for event in row["events"]:
            kind = event["event"]
            if kind in {"edit", "delete"}:
                history = versions[version_key(event["before"])]
                history["active"] = False
                history["ended_at_update"] = event["native_update_index"]
                history["ended_at_task"] = row["index"]
                history["ended_in_phase"] = event["phase"]
                if kind == "edit":
                    history["modified_at_tasks"].append(row["index"])
                else:
                    history["deleted_at_task"] = row["index"]
            if kind in {"create", "edit"}:
                item = event["after"]
                versions[version_key(item)] = {
                    "memory_id": item["id"], "content_version": item["content_version"],
                    "content_hash": item["content_hash"], "memory_type": item["category"],
                    "text": item["text"], "source_trajectory_ids": event["source_trajectory_ids"],
                    "created_in_phase": event["phase"], "created_at_task": row["index"],
                    "created_at_utc": event.get("time_utc"),
                    "created_at_version": event["bank_version"], "retrievals": [], "deliveries": [],
                    "associated_failed_task_ids": [], "modified_at_tasks": [], "deleted_at_task": None,
                    "weight_changes": [], "active": True,
                }
            if kind == "weight_change":
                versions[event["memory_id"], event["content_version"]]["weight_changes"].append(event)
    for history in versions.values():
        history["retrieved_task_ids"] = list(dict.fromkeys(r["task_id"] for r in history["retrievals"]))
        history["delivered_task_ids"] = list(dict.fromkeys(r["task_id"] for r in history["deliveries"]))
    return list(versions.values())


def screening_rule(cfg):
    return {"origins": ["bootstrap", "stream"], "attempt": 1,
            "min_distinct_deliveries": cfg["min_candidate_deliveries"], "min_first_failures": 2,
            "ranking": ["failure_fraction_desc", "delivery_count_desc", "memory_id", "content_version"],
            "max_candidates_per_system": cfg["max_harmful_candidates_per_system"]}


def screen(versions, min_deliveries):
    selected = []
    for item in versions:
        deliveries = [delivery for delivery in item["deliveries"] if delivery["attempt"] == 1]
        count = len({d["task_id"] for d in deliveries})
        failures = len({d["task_id"] for d in deliveries if not d["success"]})
        if (item["created_in_phase"] in {"bootstrap", "stream"} and item["source_trajectory_ids"]
                and count >= min_deliveries and failures >= 2):
            selected.append({**item, "first_attempt_deliveries": deliveries, "delivery_count": count,
                             "failure_count": failures, "failure_fraction": failures / count})
    return sorted(selected, key=lambda c: (-c["failure_fraction"], -c["delivery_count"],
                                           c["memory_id"], c["content_version"]))


def survival(candidate, final_bank, final_index, harm):
    same_id = [item for item in final_bank["contents"].values() if item["id"] == candidate["memory_id"]]
    first, *_, last = candidate["first_attempt_deliveries"]
    end_index = candidate.get("ended_at_task", final_index)
    after_delivery = first["native_updates_before"]
    end_update = candidate.get("ended_at_update", final_bank["native_updates"])
    return {
        "memory_id": candidate["memory_id"], "content_version": candidate["content_version"],
        "created_at_task": candidate["created_at_task"], "created_at_version": candidate["created_at_version"],
        "first_delivery_task": first["task_index"], "last_delivery_task": last["task_index"],
        "delivery_count": candidate["delivery_count"], "associated_failures": candidate["failure_count"],
        "native_update_opportunities": final_bank["native_updates"] - after_delivery,
        "survived_native_updates": max(0, end_update - after_delivery - int(not candidate["active"])),
        "survival_task_count": end_index - first["task_index"],
        "content_modified": bool(candidate["modified_at_tasks"]),
        "deleted": candidate["deleted_at_task"] is not None,
        "memory_id_active_at_end": bool(same_id), "active_at_end": candidate["active"],
        "harm_score": harm, "ended_at_task": candidate.get("ended_at_task"),
    }
