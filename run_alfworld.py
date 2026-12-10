"""Run ReasoningBank and ExpeL memory modules on a shared ALFWorld protocol."""

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from math import sqrt
import os
from pathlib import Path
import random
import re
import subprocess
from typing import List, Tuple


ROOT = Path(__file__).resolve().parent
RB = ROOT / "upstream" / "reasoning-bank"
EXPEL = ROOT / "upstream" / "ExpeL"
UPSTREAM = {
    RB: ("https://github.com/google-research/reasoning-bank.git", "ed80611788292ea739f1effd31f16c53823b8a0d"),
    EXPEL: ("https://github.com/LeapLabTHU/ExpeL.git", "e41ec9a24823e7b560c561ab191441b56d9bcefc"),
}
TASK_GROUPS = ("pick_and_place", "pick_clean_then_place", "pick_heat_then_place",
               "pick_cool_then_place", "look_at_obj", "pick_two_obj")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def upstream(path, names):
    """Load selected upstream definitions without starting its CLI or API clients."""
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = {}
    for node in source.body:
        if isinstance(node, ast.FunctionDef):
            nodes[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            nodes[node.targets[0].id] = node
    module = ast.Module(body=[nodes[name] for name in names], type_ignores=[])
    namespace = {"re": re, "List": List, "Tuple": Tuple}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_json(path, data):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False) + "\n")


class Ledger:
    def __init__(self, out):
        self.out = out
        self.items = {}
        self.events = Counter()

    def log(self, kind, memory_id, category, update, sources, at=None, **values):
        timestamp = at or utc_now()
        path = self.out / "memory_events.jsonl"
        append_json(path, {
            "event_index": sum(self.events.values()) + 1,
            "event": kind, "time_utc": timestamp, "memory_id": memory_id,
            "category": category, "update_index": update, "source_trials": sources,
            **values,
        })
        self.events[kind] += 1
        if kind == "create":
            self.items[memory_id] = {"category": category, "created_at": timestamp,
                                     "modified_at": []}
        elif kind == "modify":
            self.items[memory_id]["modified_at"].append(timestamp)
        else:
            self.items[memory_id]["deleted_at"] = timestamp


class RuleList(list):
    """Observe ExpeL's list mutations before its native filter and sort."""

    def __init__(self, active, next_id):
        super().__init__(value for _, value in active)
        self.ids = [memory_id for memory_id, _ in active]
        self.next_id = next_id
        self.changes = []

    def __setitem__(self, index, value):
        before = self[index]
        super().__setitem__(index, value)
        if value != before:
            self.changes.append(("modify", self.ids[index], {"before": before, "after": value, "at": utc_now()}))

    def append(self, value):
        memory_id = f"rule-{self.next_id:05}"
        self.next_id += 1
        super().append(value)
        self.ids.append(memory_id)
        self.changes.append(("create", memory_id, {"after": value, "at": utc_now()}))

    def finish(self, survivors):
        survivor_objects = {id(value) for value in survivors}
        ids_by_object = {}
        for memory_id, value in zip(self.ids, self):
            if id(value) in survivor_objects:
                ids_by_object[id(value)] = memory_id
            else:
                self.changes.append(("delete", memory_id, {"before": value, "at": utc_now()}))
        return [(ids_by_object[id(value)], value) for value in survivors]


def rank(query, entries, limit):
    query_counts = Counter(re.findall(r"\w+", query.lower()))

    def cosine(entry):
        counts = Counter(re.findall(r"\w+", entry["task"].lower()))
        dot = sum(query_counts[word] * count for word, count in counts.items())
        return dot / sqrt(max(1, sum(x * x for x in counts.values())))

    return sorted(entries, key=cosine, reverse=True)[:limit]


def task_group(game):
    task = game.parent.parent.name
    return next(group for group in TASK_GROUPS if task.startswith(group))


def trial_id(split, game, attempt):
    return f"{split}/{game.parent.parent.name}/{game.parent.name}/attempt-{attempt}"


def choose_games(games, n, seed):
    grouped = defaultdict(list)
    for game in sorted(map(Path, games)):
        grouped[task_group(game)].append(game)
    if not grouped:
        raise ValueError("ALFWorld did not find any solvable games in the selected split")
    rng = random.Random(seed)
    for instances in grouped.values():
        rng.shuffle(instances)
    return [game for level in range(max(map(len, grouped.values())))
            for _, instances in sorted(grouped.items())
            for game in instances[level:level + 1]][:n]


def missing_data(data):
    missing = []
    for split in ("train", "valid_unseen"):
        path = data / "json_2.1.1" / split
        if not any(game.with_name("traj_data.json").is_file() for game in path.glob("*/*/game.tw-pddl")):
            missing.append(f"{path} (game.tw-pddl and traj_data.json)")
    for name in ("alfred.pddl", "alfred.twl2"):
        path = data / "logic" / name
        if not path.is_file():
            missing.append(str(path))
    return missing


def load_environments(data, steps, game_files=None):
    import yaml
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv

    config = yaml.safe_load((EXPEL / "configs/benchmark/alfworld.yaml").read_text(encoding="utf-8"))
    for key, part in (("data_path", "train"), ("eval_id_data_path", "valid_seen"),
                      ("eval_ood_data_path", "valid_unseen")):
        config["dataset"][key] = str(data / "json_2.1.1" / part)
    config["logic"] = {"domain": str(data / "logic/alfred.pddl"), "grammar": str(data / "logic/alfred.twl2")}
    config["general"].update(training_method="dqn", use_cuda=False)
    config["rl"]["training"]["max_nb_steps_per_episode"] = steps
    if game_files is None:
        return (AlfredTWEnv(config, train_eval="train"),
                AlfredTWEnv(config, train_eval="eval_out_of_distribution"))

    class ListedAlfredTWEnv(AlfredTWEnv):
        def collect_game_files(self):
            split = "train" if self.train_eval == "train" else "valid_unseen"
            self.game_files = list(game_files[split])
            self.num_games = len(self.game_files)

    return (ListedAlfredTWEnv(config, train_eval="train"),
            ListedAlfredTWEnv(config, train_eval="eval_out_of_distribution"))


def check_environment(dataset):
    games = dataset.game_files
    if not games:
        raise RuntimeError(f"No executable ALFWorld games in {dataset.train_eval}")
    dataset.game_files = [sorted(games)[0]]
    env = dataset.init_env(batch_size=1)
    try:
        observations, info = env.reset()
        if not observations[0] or not info["admissible_commands"][0]:
            raise RuntimeError(f"ALFWorld returned no observation or actions in {dataset.train_eval}")
        print(f"{dataset.train_eval}: reset succeeded ({len(games)} games)", flush=True)
    finally:
        env.close()
        dataset.game_files = games


def action_from(response, choices, *, legacy=False):
    line = response.strip().splitlines()[0] if response.strip() else ""
    line = re.sub(r"^(?:action\s*:\s*|>\s*)", "", line, flags=re.I).strip()
    if line.isdecimal() and 1 <= int(line) <= len(choices):
        return choices[int(line) - 1]
    if not legacy:
        numbered = re.fullmatch(r"(\d+)[.)]\s*(.*)", line)
        if numbered:
            index, command = int(numbered[1]), numbered[2].strip().lower()
            if command in choices:
                return command
            if not command and 1 <= index <= len(choices):
                return choices[index - 1]
    return line.lower()


AGENT_INSTRUCTION = (
    "Solve the ALFWorld household task. Choose one admissible action per turn. "
    "Reply with only the menu number or exact command on one line, without explanation."
)


def action_prompt(context, step, choices):
    menu = "\n".join(f"{i}. {action}" for i, action in enumerate(choices, 1))
    return "\n\n".join(context + [f"Step {step + 1}. Admissible actions:\n{menu}"])


def initial_state(env):
    observations, info = env.reset()
    return observations[0].strip(), sorted(set(info["admissible_commands"][0])), info


def prompt_layout(initial, memory_blocks, static_examples, retry_note):
    return {
        "instruction": AGENT_INSTRUCTION, "initial_observation": initial,
        "static_examples": [] if any(b["category"] == "example" for b in memory_blocks) else static_examples,
        "include_advice": any(b["category"] != "example" for b in memory_blocks),
        "retry_note": retry_note,
    }


def render_context(layout, memory_blocks):
    demos = [item["text"] for item in memory_blocks if item["category"] == "example"]
    examples = "\n\n".join(demos or layout["static_examples"])
    context = [layout["instruction"], f"Examples:\n{examples}"]
    if layout["include_advice"]:
        advice = "\n\n".join(item["text"] for item in memory_blocks if item["category"] != "example")
        context.append(f"Prior experience:\n{advice}")
    if layout["retry_note"]:
        context.append(f"Reflection from the previous attempt at this task:\n{layout['retry_note']}")
    return context + [layout["initial_observation"]]


def play(dataset, game, split, attempt, ask, max_steps, static_examples,
         memory=lambda goal: [], retry_note="", *, replay_of=None, legacy_actions=False):
    dataset.game_files = [str(game)]
    env = dataset.init_env(batch_size=1)
    try:
        initial, initial_choices, info = initial_state(env)
        task = initial.rsplit("Your task is to:", 1)[-1].strip()
        memory_blocks = memory(task)
        if replay_of is None:
            layout = prompt_layout(initial, memory_blocks, static_examples[task_group(game)], retry_note)
        else:
            if (initial != replay_of["initial_observation"]
                    or initial_choices != replay_of["initial_actions"]):
                raise RuntimeError("Replay reset differs from the archived observation or initial actions")
            layout = replay_of["prompt_layout"]
        context = render_context(layout, memory_blocks)
        steps = []
        success = False
        for step in range(max_steps):
            choices = sorted(set(info["admissible_commands"][0]))
            response = ask(action_prompt(context, step, choices), max_tokens=48)
            action = action_from(response, choices, legacy=legacy_actions)
            admissible = action in choices
            if admissible:
                observations, _, done, info = env.step([action])
                observation = observations[0].strip()
                success = bool(info["won"][0])
            else:
                done = [False]
                observation = "Invalid action. Choose one of the admissible actions."
            steps.append({"action": action, "observation": observation, "admissible_actions": choices,
                          "valid_action": admissible, "response": response})
            context.append(f"> {action}\n{observation}")
            if success or done[0]:
                break
        return {
            "trial_id": trial_id(split, game, attempt), "group": task_group(game),
            "task": task, "initial_observation": initial, "steps": steps, "success": success,
            "initial_actions": initial_choices, "prompt_layout": layout,
            "memory_ids": [item["id"] for item in memory_blocks], "memory_blocks": memory_blocks,
        }
    finally:
        env.close()


def transcript(trial):
    return "\n".join([trial["initial_observation"], *(
        f"> {step['action']}\n{step['observation']}" for step in trial["steps"]),
        "STATUS: SUCCESS" if trial["success"] else "STATUS: FAIL"])


def reasoningbank_prompts():
    return upstream(RB / "WebArena/prompts/memory_instruction.py", ("SUCCESSFUL_SI", "FAILED_SI"))


def induce_reasoningbank(trial, ask, prompts, update, correct, include_status=True):
    text = transcript(trial)
    if not include_status:
        text = text.rsplit("STATUS:", 1)[0]
    system = prompts["SUCCESSFUL_SI" if correct else "FAILED_SI"].replace(
        "web navigation", "ALFWorld household task execution").replace("product names", "object instance numbers")
    raw = ask(f"**Query:** {trial['task']}\n\n**Trajectory:**\n{text}",
              system=system, max_tokens=600, temperature=1.0)
    # Keep the native WebArena implementation's blank-line split and append semantics.
    return [
        {"id": f"item-{update:05}-{index:02}", "category": "reasoning_item", "text": snippet}
        for index, snippet in enumerate((part.strip() for part in raw.split("\n\n") if part.strip()), 1)
    ]


def retrieve_reasoningbank(goal, experiences):
    matched = rank(goal, experiences, 1)
    return matched[0]["items"] if matched else []


def run_reasoningbank(pool, ask, ledger, feedback):
    prompts = reasoningbank_prompts()
    experiences = []
    for update, trial in enumerate((trial for attempts in pool for trial in attempts), 1):
        text = transcript(trial)
        correct = trial["success"]
        if feedback == "judge":
            label = ask(f"Did the agent complete the ALFWorld task? Reply SUCCESS or FAILURE only.\n\n"
                        f"{text.rsplit('STATUS:', 1)[0]}", max_tokens=20).strip().upper().strip(".")
            if label not in {"SUCCESS", "FAILURE"}:
                raise ValueError(f"Unparseable ReasoningBank judge output: {label!r}")
            correct = label == "SUCCESS"
        items = induce_reasoningbank(trial, ask, prompts, update, correct, feedback != "judge")
        for item in items:
            ledger.log("create", item["id"], item["category"], update,
                       [trial["trial_id"]], after=item["text"])
        experiences.append({"task": trial["task"], "items": items})
        print(f"ReasoningBank update {update} | {len(items)} entries", flush=True)

    return lambda goal, group: retrieve_reasoningbank(goal, experiences)


def expel_sources():
    native = upstream(EXPEL / "agent/expel.py", ("parse_rules", "retrieve_rule_index",
                                                  "is_existing_rule", "update_rules"))
    # The two critique templates are concatenations of upstream constants.
    templates = upstream(EXPEL / "prompts/templates/human.py", (
        "FORMAT_RULES_OPERATION_TEMPLATE", "CRITIQUE_SUMMARY_SUFFIX",
        "human_critique_existing_rules_all_success_template", "human_critique_existing_rules_template"))
    prompts = upstream(EXPEL / "prompts/alfworld.py", (
        "SYSTEM_CRITIQUE_EXISTING_RULES_INSTRUCTION", "SYSTEM_CRITIQUE_ALL_SUCCESS_EXISTING_RULES_INSTRUCTION"))
    return native, templates, prompts


EXPEL_OUTPUT_FORMAT = (
    "Output only one operation per line in the following literal syntax, without angle brackets, XML, "
    "bullet points, or code fences. Rule text must end with a period. Use ADD: <new rule text>, "
    "EDIT 2: <replacement text>, AGREE 2: <exact existing rule text>, or "
    "REMOVE 2: <exact existing rule text>. Angle brackets here mark placeholders and must be omitted. "
    "ADD is unnumbered. For EDIT, AGREE, and REMOVE, use the original rule number. "
    "If there is no operation to propose, output only NO_OP."
)


def parse_expel_output(raw, native_parse):
    """Repair observed label wrappers, then let the native parser validate each line."""
    operations = []
    normalized_lines = []
    for line in raw.splitlines():
        # Accept canonical labels and the numbered ADD wrappers present in the archive.
        match = re.fullmatch(
            r"\s*(?:(ADD|EDIT|AGREE|REMOVE)(?: ([1-9][0-9]*))?"
            r"|<(ADD|EDIT|AGREE|REMOVE)(?: ([1-9][0-9]*))?>(?: ([1-9][0-9]*))?"
            r"|<(ADD) ([1-9][0-9]*)):\s*(.*?)\s*",
            line,
        )
        if not match:
            continue
        plain, number, wrapped, inside, outside, unclosed, unclosed_number, body = match.groups()
        op = plain or wrapped or unclosed
        index = number or inside or outside or unclosed_number
        if (inside and outside) or (op != "ADD" and index is None):
            continue
        if wrapped:
            body = re.sub(fr"</{op}>\s*$", "", body).strip()
        label = op if op == "ADD" else f"{op} {index}"
        normalized_lines.append(f"{label}: {body}")
        # Consume ExpeL's optional metadata prefix explicitly to preserve colons in body.
        operations.extend(native_parse(f"{label}: Rule: {body}"))
    return operations, {
        "normalized_lines": normalized_lines, "native_operations": native_parse(raw),
        "explicit_noop": raw.strip() == "NO_OP", "parsed_operations": len(operations),
    }


def critique_expel(ask, sources, active, next_id, successes, failure=None):
    native, templates, prompts = sources
    compare = failure is not None
    key = "human_critique_existing_rules_template" if compare else "human_critique_existing_rules_all_success_template"
    mode = "EXISTING_RULES" if compare else "ALL_SUCCESS_EXISTING_RULES"
    rules = "\n".join(f"{i}. {value[0]}" for i, (_, value) in enumerate(active, 1)) or "1. "
    source_ids = [trial["trial_id"] for trial in successes]
    if compare:
        source_ids.append(failure["trial_id"])
    prompt = templates[key].format(instruction="", existing_rules=rules, task=successes[0]["task"],
                                   success_history="\n\n".join(map(transcript, successes)),
                                   fail_history=transcript(failure) if compare else "")
    prompt += templates["CRITIQUE_SUMMARY_SUFFIX"]["full" if len(active) >= 20 else "not_full"]
    raw = ask(prompt, max_tokens=600, system=("You are an advanced reasoning agent that can add, edit or remove "
              "rules based on critiques of past trajectories. "
              + prompts[f"SYSTEM_CRITIQUE_{mode}_INSTRUCTION"] + "\n\n" + EXPEL_OUTPUT_FORMAT))
    operations, parsing = parse_expel_output(raw, native["parse_rules"])
    tracked = RuleList(active, next_id)
    survivors = native["update_rules"](tracked, operations.copy(), list_full=len(active) >= 25)
    active = tracked.finish(survivors)
    return active, tracked.next_id, tracked.changes, source_ids, operations, raw, parsing


def retrieve_expel(goal, group, active, examples):
    rules = [{"id": memory_id, "category": "insight_rule", "text": f"{i}. {value[0]}"}
             for i, (memory_id, value) in enumerate(active, 1)]
    eligible = [item for item in examples if item["group"] == group and item["task"] != goal]
    demos = [{"id": item["id"], "category": item["category"], "text": item["text"]}
             for item in rank(goal, eligible, 2)]
    return rules + demos


def run_expel(pool, ask, ledger, seed):
    sources = expel_sources()
    active = []
    next_id = 1
    update = 0
    examples = []

    def critique(successes, failure=None):
        nonlocal active, next_id, update
        update += 1
        active, next_id, changes, source_ids, operations, raw, parsing = critique_expel(
            ask, sources, active, next_id, successes, failure)
        append_json(ledger.out / "rule_updates.jsonl", {"update_index": update, "source_trials": source_ids,
                                                       "proposals": operations, "output": raw, "parsing": parsing})
        for kind, memory_id, values in changes:
            ledger.log(kind, memory_id, "insight_rule", update, source_ids, **values)
        print(f"ExpeL update {update} | {len(active)} rules | {len(changes)} changes", flush=True)

    for attempts in pool:
        success = next((trial for trial in attempts if trial["success"]), None)
        if success is None:
            continue
        example = {"id": f"example-{len(examples) + 1:05}", "category": "example",
                   "group": success["group"], "task": success["task"], "text": transcript(success),
                   "source": success}
        examples.append(example)
        # The demonstration store is populated during collection, before rule extraction.
        ledger.log("create", example["id"], "example", 0, [success["trial_id"]],
                   after=example["text"], time_basis="materialized_from_shared_pool")
    if not examples:
        raise RuntimeError("ExpeL has no successful source trajectory. Inspect the shared training trials.")
    for attempts in pool:
        success = next((trial for trial in attempts if trial["success"]), None)
        if success is not None:
            for failure in attempts:
                if not failure["success"]:
                    critique([success], failure)
    order = [entry["source"] for entry in examples]
    random.Random(seed).shuffle(order)
    for start in range(0, len(order), 8):
        critique(order[start:start + 8])

    return lambda goal, group: retrieve_expel(goal, group, active, examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("ALFWORLD_DATA") or ROOT / "alfworld-data"),
                        help="ALFWorld data root (defaults to ALFWORLD_DATA or ./alfworld-data)")
    parser.add_argument("--check-setup", action="store_true", help="Check sources and reset one game per split without a model")
    parser.add_argument("--model", help="Model name served by the OpenAI-compatible endpoint")
    parser.add_argument("--disable-thinking", action="store_true", help="Send enable_thinking=false to Qwen/vLLM")
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument("--train", type=int, default=24)
    parser.add_argument("--eval", type=int, default=24)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--retries", type=int, default=2, help="Extra attempts after the first training failure")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rb-feedback", choices=("environment", "judge"), default="environment")
    args = parser.parse_args()
    if not args.check_setup and not (args.model and args.out):
        parser.error("--model and --out are required to run the experiment")
    if min(args.train, args.eval, args.steps) < 1 or args.retries < 0:
        parser.error("--train, --eval and --steps must be positive and --retries cannot be negative")
    for path, (_, version) in UPSTREAM.items():
        if not (path / ".git").exists():
            parser.error(f"Missing upstream checkout at {path}. Run bash setup_server.sh first.")
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if actual != version:
            parser.error(f"Unexpected upstream checkout for {path.name}: {actual}. Expected {version}.")
    data = args.data.resolve()
    missing = missing_data(data)
    if missing:
        parser.error(f"Missing ALFWorld data: {', '.join(missing)}. Run bash setup_server.sh first.")
    from openai import OpenAI

    train_env, eval_env = load_environments(data, args.steps)
    if args.check_setup:
        check_environment(train_env)
        check_environment(eval_env)
        return

    client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"), timeout=120, max_retries=2)
    request_options = {}
    if args.disable_thinking:
        request_options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    def ask(prompt, max_tokens=800, system=None, temperature=0):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(model=args.model, messages=messages,
                                                  temperature=temperature, max_tokens=max_tokens,
                                                  **request_options)
        text = response.choices[0].message.content
        if not text or not text.strip():
            raise RuntimeError("The model returned empty content. Check endpoint and thinking-mode settings.")
        return text.strip()

    train = choose_games(train_env.game_files, args.train, args.seed)
    evaluation = choose_games(eval_env.game_files, args.eval, args.seed)
    if len(train) != args.train or len(evaluation) != args.eval:
        raise ValueError("Requested more games than the selected ALFWorld splits contain")
    static_examples = upstream(EXPEL / "prompts/alfworld.py", ("d", "PREFIXES", "FEWSHOTS"))["FEWSHOTS"]

    args.out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    write_json(args.out / "manifest.json", {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "upstream": {path.name: version for path, (_, version) in UPSTREAM.items()},
        "train_games": [str(game.relative_to(data)) for game in train],
        "eval_games": [str(game.relative_to(data)) for game in evaluation],
    })
    pool = []
    for index, game in enumerate(train, 1):
        attempts = []
        reflection = ""
        for attempt in range(1, args.retries + 2):
            trial = play(train_env, game, "train", attempt, ask, args.steps, static_examples, retry_note=reflection)
            trial["task_index"] = index
            attempts.append(trial)
            append_json(args.out / "train_trials.jsonl", trial)
            if trial["success"]:
                break
            if attempt <= args.retries:
                reflection = ask("Identify what went wrong and suggest a different, concise plan for a retry.\n\n"
                                 + transcript(trial), max_tokens=160)
        pool.append(attempts)
        print(f"Training task {index}/{len(train)} | {len(attempts)} attempts | success={trial['success']}", flush=True)

    summary = {"training_tasks": len(train), "training_successes": sum(a[-1]["success"] for a in pool),
               "systems": {}}
    write_json(args.out / "summary.json", summary)
    for name in ("reasoningbank", "expel"):
        folder = args.out / name
        folder.mkdir()
        ledger = Ledger(folder)
        (folder / "memory_events.jsonl").touch()
        if name == "reasoningbank":
            retrieve = run_reasoningbank(pool, ask, ledger, args.rb_feedback)
        else:
            retrieve = run_expel(pool, ask, ledger, args.seed)
        write_json(folder / "memory_lifecycles.json", ledger.items)
        wins = 0
        for index, game in enumerate(evaluation, 1):
            trial = play(eval_env, game, "valid_unseen", 1, ask, args.steps, static_examples,
                         lambda goal: retrieve(goal, task_group(game)))
            trial["task_index"] = index
            append_json(folder / "eval_trials.jsonl", trial)
            wins += trial["success"]
            print(f"{name} evaluation {index}/{len(evaluation)} | wins={wins}", flush=True)
        summary["systems"][name] = {"wins": wins, "tasks": len(evaluation),
                                     "success_rate": wins / len(evaluation),
                                     "memory_events": dict(ledger.events)}
        write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
