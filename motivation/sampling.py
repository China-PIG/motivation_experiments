"""Deterministic ALFWorld panels built from static, pre-execution task metadata."""

from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean

from run_alfworld import TASK_GROUPS, choose_games, task_group

from .dataset import SPLITS, verify_panel
from .storage import digest, file_digest, read, save, seeded


FOCUS = ("pick_clean_then_place", "pick_heat_then_place", "pick_cool_then_place")
TARGETED_RANK = (
    "combined_goal_similarity", "same_type_similarity", "novel_floor_plan_for_goal",
    "novel_floor_plan_for_type", "novel_state_for_goal", "training_types_with_exact_object", "seeded_tie_break",
)
SUBTASKS = {
    "pick_and_place": ("find", "pick", "place"),
    "pick_clean_then_place": ("find", "pick", "clean", "place"),
    "pick_heat_then_place": ("find", "pick", "heat", "place"),
    "pick_cool_then_place": ("find", "pick", "cool", "place"),
    "look_at_obj": ("find", "pick", "toggle_light", "examine"),
    "pick_two_obj": ("find", "pick", "place", "find", "pick", "place"),
}
OBJECT_FAMILIES = {
    name: family for family, names in {
        "produce": ("Apple", "Lettuce", "Potato", "Tomato"),
        "tableware": ("Bowl", "Cup", "Mug", "Plate"),
        "cutlery": ("ButterKnife", "Fork", "Knife", "Spoon"),
        "cookware": ("Kettle", "Pan", "Pot"),
    }.items() for name in names
}


def instance(game):
    return game.parent.parent.name, game.parent.name


def available(games):
    counts = Counter(map(task_group, games))
    return {group: counts[group] for group in TASK_GROUPS}


def task_record(data, game, split):
    relative = game.relative_to(data)
    if relative.parts[:2] != ("json_2.1.1", split):
        raise ValueError(f"Expected an official {split} game: {relative}")
    return {"id": "/".join([split, *instance(game)]), "path": relative.as_posix(),
            "group": task_group(game), "split": split}


def describe_task(game, record):
    metadata = read(game.with_name("traj_data.json"))
    params = metadata.get("pddl_params", {})
    scene = metadata.get("scene", {})
    object_name = params.get("object_target") or None
    destination = params.get("parent_target") or None
    group = record["group"]
    return {
        **record,
        "official_task_id": metadata.get("task_id") or game.parent.name,
        "official_task_type": metadata.get("task_type"),
        "goal": {
            "object": object_name, "object_family": OBJECT_FAMILIES.get(object_name),
            "destination": destination, "toggle": params.get("toggle_target") or None,
            "movable_receptacle": params.get("mrecep_target") or None,
            "sliced": params.get("object_sliced"),
            "count": 2 if group == "pick_two_obj" else 1,
            "subtasks": list(SUBTASKS[group]),
        },
        "environment": {
            "floor_plan": scene.get("floor_plan") or scene.get("scene_num"),
            "scene_seed": scene.get("random_seed"),
            "state_sha256": digest({key: scene[key] for key in
                                   ("floor_plan", "scene_num", "random_seed", "init_action", "object_poses")
                                   if key in scene}) if scene else None,
        },
    }


def shares(a, b, key):
    return a[key] is not None and a[key] == b[key]


def goal_similarity(a, b):
    """0–6 points for object and destination overlap, independent of the operation."""
    object_points = 4 if shares(a, b, "object") else 2 if shares(a, b, "object_family") else 0
    return object_points + 2 * shares(a, b, "destination")


def same_goal(a, b):
    return (a["group"] == b["group"] and shares(a["goal"], b["goal"], "object")
            and a["goal"] == b["goal"])


def unique_instances(rows, used_ids=()):
    """Keep at most one path per official instance ID, choosing the first stable path."""
    used = set(used_ids)
    unique = []
    for row in rows:
        if row["official_task_id"] not in used:
            unique.append(row)
            used.add(row["official_task_id"])
    return unique


def comparison(a, b):
    ga, gb = a["goal"], b["goal"]
    steps_a, steps_b = Counter(ga["subtasks"]), Counter(gb["subtasks"])
    env_a, env_b = a["environment"], b["environment"]
    scenes_known = env_a["floor_plan"] is not None and env_b["floor_plan"] is not None
    return {
        "goal_similarity": goal_similarity(ga, gb) / 6,
        "exact_object": shares(ga, gb, "object"),
        "compatible_object": shares(ga, gb, "object") or shares(ga, gb, "object_family"),
        "exact_destination": shares(ga, gb, "destination"),
        "same_type": a["group"] == b["group"],
        "subtask_overlap": sum((steps_a & steps_b).values()) / sum((steps_a | steps_b).values()),
        "different_floor_plan": env_a["floor_plan"] != env_b["floor_plan"] if scenes_known else None,
        "different_environment_state": (
            env_a["state_sha256"] != env_b["state_sha256"]
            if env_a["state_sha256"] is not None and env_b["state_sha256"] is not None else None
        ),
    }


def summarize_pairs(pairs):
    values = [comparison(a, b) for a, b in pairs]
    metrics = {}
    if values:
        for field in values[0]:
            observed = [row[field] for row in values if row[field] is not None]
            metrics[field] = {"mean": mean(observed) if observed else None, "pairs": len(observed)}
    return {"pair_count": len(values), "metrics": metrics}


def similarity(panels):
    bootstrap, stream, heldout = (panels[stage] for stage in SPLITS)
    previous = bootstrap.copy()
    nearest, nearest_variant = [], []
    for task in stream:
        candidates = [row for row in previous if row["group"] == task["group"]]
        variants = [row for row in candidates if not same_goal(task, row)]
        for pool, matches in ((candidates, nearest), (variants, nearest_variant)):
            if pool:
                best = max(pool, key=lambda row: goal_similarity(task["goal"], row["goal"]))
                matches.append((task, best))
        previous.append(task)
    return {
        "within_bootstrap": summarize_pairs(combinations(bootstrap, 2)),
        "within_stream": summarize_pairs(combinations(stream, 2)),
        "within_heldout": summarize_pairs(combinations(heldout, 2)),
        "bootstrap_to_stream": summarize_pairs(product(bootstrap, stream)),
        "nearest_prior_same_type_to_stream": summarize_pairs(nearest),
        "nearest_prior_same_type_goal_variant_to_stream": summarize_pairs(nearest_variant),
        "training_to_heldout": summarize_pairs(product(bootstrap + stream, heldout)),
        "cross_type_in_training": summarize_pairs(
            (a, b) for a, b in combinations(bootstrap + stream, 2) if a["group"] != b["group"]),
    }


def inventory(rows):
    summaries = {}
    for group in TASK_GROUPS:
        tasks = [row for row in rows if row["group"] == group]
        summaries[group] = {
            "count": len(tasks), "subtasks": list(SUBTASKS[group]),
            "target_objects": dict(Counter(t["goal"]["object"] for t in tasks if t["goal"]["object"])),
            "destinations": dict(Counter(t["goal"]["destination"] for t in tasks if t["goal"]["destination"])),
            "distinct_floor_plans": len({t["environment"]["floor_plan"] for t in tasks
                                        if t["environment"]["floor_plan"] is not None}),
        }
    return summaries


def preferred_object_limit(count):
    per_type = (count + len(FOCUS) - 1) // len(FOCUS)
    return (per_type + 1) // 2


def choose_targeted(pool, count, seed, stage, training, references):
    """Fill the round-robin types with nearby goals and varied environments."""
    support = defaultdict(set)
    for row in training:
        target = row["goal"]["object"]
        if target and row["group"] in FOCUS:
            support[target].add(row["group"])
    buckets = {group: [row for row in pool if row["group"] == group] for group in FOCUS}
    chosen = []
    object_counts = Counter()
    object_limit = preferred_object_limit(count)

    def score(row):
        goal, group, env = row["goal"], row["group"], row["environment"]
        # Held-out choices use the fixed training panel for similarity throughout.
        neighbors = references if stage == "heldout" else references + chosen
        same = [other for other in neighbors if other["group"] == group]
        cross = [other for other in neighbors if other["group"] != group]
        exact = [other for other in same if same_goal(row, other)]

        def best_match(rows):
            ranked = [(goal_similarity(goal, other["goal"]), other["id"]) for other in rows]
            value, task_id = max(ranked, key=lambda pair: pair[0], default=(0, None))
            return value, task_id if value else None

        # ExpeL ignores examples with an identical task goal string. Use metadata
        # goal variants here to favor neighbors that could transfer to either system.
        same_score, same_id = best_match([other for other in same if not same_goal(row, other)])
        cross_score, cross_id = best_match(cross)
        return {
            "combined_goal_similarity": same_score + cross_score,
            "same_type_similarity": same_score,
            "novel_floor_plan_for_goal": int(env["floor_plan"] is not None
                                             and not any(shares(env, ref["environment"], "floor_plan") for ref in exact)),
            "novel_floor_plan_for_type": int(env["floor_plan"] is not None
                                             and not any(shares(env, ref["environment"], "floor_plan")
                                                         for ref in references + chosen if ref["group"] == group)),
            "novel_state_for_goal": int(env["state_sha256"] is not None
                                        and not any(shares(env, ref["environment"], "state_sha256") for ref in exact)),
            "training_types_with_exact_object": len(support[goal["object"]]),
            "seeded_tie_break": seeded(seed, "targeted-v1", stage, row["id"]),
            "cross_type_similarity": cross_score,
            "same_type_reference": same_id,
            "cross_type_reference": cross_id,
        }

    while len(chosen) < count and any(buckets.values()):
        for group, candidates in buckets.items():
            if not candidates or len(chosen) == count:
                continue
            diverse = [row for row in candidates if row["goal"]["object"] is not None
                       and object_counts[group, row["goal"]["object"]] < object_limit]
            ranked = [(score(row), row) for row in (diverse or candidates)]
            best, selected = max(ranked, key=lambda pair: tuple(pair[0][field] for field in TARGETED_RANK))
            candidates.remove(selected)
            key = group, selected["goal"]["object"]
            chosen.append({**selected, "selection": {
                **best, "previous_type_object_count": object_counts[key],
                "object_diversity_fallback": not diverse,
            }})
            object_counts[key] += 1
    return chosen


def task_plan(data, train, unseen, cfg):
    data = data.resolve()
    train, unseen = (sorted({Path(game).resolve() for game in pool}) for pool in (train, unseen))
    mode = cfg.get("sampling", "uniform")
    seeds = dict(zip(SPLITS, range(cfg["seed"], cfg["seed"] + len(SPLITS))))
    plan = {"seed": cfg["seed"], "sampling_seeds": seeds,
            "available": {"train": available(train), "valid_unseen": available(unseen)},
            "sampling": {"mode": mode, "policy": f"{mode}-v1"}}
    if mode == "targeted":
        training = [describe_task(p, task_record(data, p, "train")) for p in train]
        evaluation = [describe_task(p, task_record(data, p, "valid_unseen")) for p in unseen]
        training_pool = unique_instances(training)
        bootstrap = choose_targeted(training_pool, cfg["bootstrap_tasks"], seeds["bootstrap"], "bootstrap",
                                    training_pool, [])
        used = {row["official_task_id"] for row in bootstrap}
        stream = choose_targeted(unique_instances(training_pool, used), cfg["stream_tasks"], seeds["stream"],
                                 "stream", training_pool, bootstrap)
        used.update(row["official_task_id"] for row in stream)
        heldout = choose_targeted(unique_instances(evaluation, used), cfg["heldout_tasks"], seeds["heldout"],
                                  "heldout", training_pool, bootstrap + stream)
        panels = {"bootstrap": bootstrap, "stream": stream, "heldout": heldout}
        plan["sampling"].update(focused_types=list(FOCUS), ranking_order=list(TARGETED_RANK),
                                selection_basis="Official goal, subtask and scene metadata only",
                                same_type_reference="Structured goal variants only",
                                preferred_max_per_type_and_object={
                                    stage: preferred_object_limit(cfg[f"{stage}_tasks"]) for stage in SPLITS
                                },
                                goal_similarity_points={"exact_object": 4, "same_object_family": 2,
                                                        "exact_destination": 2},
                                object_similarity_families=OBJECT_FAMILIES,
                                dataset_inventory={"train": inventory(training),
                                                   "valid_unseen": inventory(evaluation)})
    else:
        bootstrap = choose_games(train, cfg["bootstrap_tasks"], seeds["bootstrap"])
        boot_set = set(bootstrap)
        stream_pool = [game for game in train if game not in boot_set]
        stream = choose_games(stream_pool, cfg["stream_tasks"], seeds["stream"]) if stream_pool else []
        used = {instance(game) for game in bootstrap + stream}
        heldout_pool = [game for game in unseen if instance(game) not in used]
        heldout = choose_games(heldout_pool, cfg["heldout_tasks"], seeds["heldout"]) if heldout_pool else []
        panels = {stage: [describe_task(p, task_record(data, p, SPLITS[stage])) for p in games]
                  for stage, games in zip(SPLITS, (bootstrap, stream, heldout))}
    if not panels["bootstrap"]:
        raise ValueError(f"No eligible Bootstrap instances for {mode} sampling")
    plan.update(panels)
    plan["distribution"] = {stage: available(data / task["path"] for task in tasks)
                            for stage, tasks in panels.items()}
    plan["requested"] = {stage: cfg[f"{stage}_tasks"] for stage in SPLITS}
    plan["shortfall"] = {stage: max(0, cfg[f"{stage}_tasks"] - len(tasks))
                         for stage, tasks in panels.items()}
    plan["similarity"] = similarity(panels)
    for tasks in panels.values():
        for task in tasks:
            path = data / task["path"]
            task["game_sha256"] = file_digest(path)
            task["trajectory_metadata_sha256"] = file_digest(path.with_name("traj_data.json"))
    return plan


def save_task_plan(root, data, cfg, plan):
    save(root / "task_plan.json", plan)
    save(root / "task_plan_lock.json", {"plan_sha256": digest(plan), "config_sha256": digest(cfg),
                                      "dataset_root_at_creation": str(data)})


def load_locked_task_plan(root, data, cfg, source=None):
    """Use the run's frozen plan or import one explicitly before sampling."""
    path = root / "task_plan.json"
    lock = read(root / "task_plan_lock.json")
    plan = read(path)
    if lock is not None:
        if lock["plan_sha256"] != digest(plan) or lock["config_sha256"] != digest(cfg):
            raise ValueError("Frozen task plan or its configuration has changed")
        return plan, verify_panel(data, plan)
    if source is None:
        return None

    imported = read(source)
    if not isinstance(imported, dict):
        raise ValueError(f"Could not read an ALFWorld task plan from {source}")
    sampling = imported.get("sampling")
    requested = {stage: cfg[f"{stage}_tasks"] for stage in SPLITS}
    if (not isinstance(sampling, dict) or imported.get("seed") != cfg["seed"]
            or sampling.get("mode") != cfg.get("sampling", "uniform")
            or imported.get("requested") != requested):
        raise ValueError("Imported task plan does not match the config's seed, sampling mode or task counts")
    if plan is not None and plan != imported:
        raise ValueError("Existing task plan differs from the imported task plan")
    games = verify_panel(data, imported)
    if any(len(imported[stage]) > requested[stage] for stage in SPLITS):
        raise ValueError("Imported task plan exceeds the configured task counts")
    save_task_plan(root, data, cfg, imported)
    return imported, games


def freeze_task_plan(root, data, train, unseen, cfg):
    """Create a plan from dataset pools when there is no frozen selection."""
    existing = load_locked_task_plan(root, data, cfg)
    if existing is not None:
        return existing[0]
    plan = read(root / "task_plan.json")
    planned = task_plan(data, train, unseen, cfg)
    if plan is not None and plan != planned:
        raise ValueError("Existing task plan does not match deterministic sampling for this config and dataset")
    save_task_plan(root, data, cfg, planned)
    return planned
