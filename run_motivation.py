"""Run the ALFWorld trajectory-memory motivation experiment."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import signal

from motivation.api import ROLES, settings
from motivation.protocol import Experiment, SYSTEMS, freeze_screening_rule, prepare_run_data
from motivation.report import generate
from motivation.storage import Budget, BudgetStop, read, save
from run_alfworld import ROOT, utc_now


DEFAULT_CONFIG = ROOT / "configs/alfworld-maas-pilot.yaml"


def config_from(path):
    import yaml

    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path != DEFAULT_CONFIG:
        overrides = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(overrides, dict) or overrides.keys() - config.keys():
            raise ValueError("Invalid or unknown experiment config fields")
        api_overrides = overrides.pop("api", {})
        if not isinstance(api_overrides, dict) or api_overrides.keys() - config["api"].keys():
            raise ValueError("Invalid or unknown api config fields")
        config["api"].update(api_overrides)
        config.update(overrides)
    for field in ("bootstrap_tasks", "stream_tasks", "heldout_tasks", "max_steps",
                  "max_replay_tasks_per_memory", "replay_repetitions", "smoke_tasks"):
        if type(config[field]) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    for field, lower, upper in (("seed", 0, 2**31-1), ("native_retries", 0, None),
                                ("min_candidate_deliveries", 3, None),
                                ("max_harmful_candidates_per_system", 1, 2),
                                ("max_replay_tasks_per_memory", 1, 3)):
        value = config[field]
        if type(value) is not int or value < lower or (upper is not None and value > upper):
            raise ValueError(f"{field} lies outside the supported range")
    systems = config["systems"]
    if (config["dataset"] != "alfworld" or not isinstance(systems, list) or not systems
            or any(system not in SYSTEMS for system in systems)
            or len(set(systems)) != len(systems)):
        raise ValueError("Use ALFWorld with one or both of reasoningbank and expel")
    if config["sampling"] not in ("uniform", "targeted"):
        raise ValueError("sampling must be uniform or targeted")
    api = config["api"]
    if api["seed"] is False:  # PyYAML also parses the unquoted scalar off as false.
        api["seed"] = "off"
    for field, minimum in (("concurrency", 1), ("max_retries", 0)):
        if type(api[field]) is not int or api[field] < minimum:
            raise ValueError(f"Invalid api.{field}")
    if (api["seed"] not in {"auto", "off"}
            or not isinstance(api["timeout_seconds"], (int, float))
            or not 0 < api["timeout_seconds"] < math.inf):
        raise ValueError("Invalid api.seed or api.timeout_seconds")
    thinking = api["thinking"]
    if (thinking is not None and (not isinstance(thinking, dict) or set(thinking) != {"type"}
                                  or thinking["type"] not in ("enabled", "disabled"))):
        raise ValueError("api.thinking must be null or specify type: enabled or disabled")
    temperature = api["temperature"]
    if temperature is not None and (type(temperature) not in (int, float) or not 0 <= temperature <= 2):
        raise ValueError("api.temperature must be null or in [0, 2]")
    if api["max_requests"] is not None and (type(api["max_requests"]) is not int or api["max_requests"] < 1):
        raise ValueError("api.max_requests must be null or a positive integer")
    if (not isinstance(api["models"], dict) or set(api["models"]) - set(ROLES)
            or not all(isinstance(model, str) and model.strip() for model in api["models"].values())):
        raise ValueError("api.models must map known roles to nonempty model names")
    prices = api["prices_per_million"]
    if (not isinstance(prices, dict) or set(prices) - set(ROLES)
            or (prices and not (isinstance(api["cost_currency"], str) and api["cost_currency"].strip()))):
        raise ValueError("Provide cost_currency and known roles for prices_per_million")
    for price in prices.values():
        if (not isinstance(price, dict) or set(price) != {"input", "output"}
                or not all(type(v) in (int, float) and 0 <= v < math.inf for v in price.values())):
            raise ValueError("Each role price requires nonnegative finite input and output prices")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--task-plan", type=Path, help="Import a frozen plan without scanning for games")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path, help="New experiment directory")
    destination.add_argument("--resume", type=Path, help="Continue an existing experiment")
    parser.add_argument("--budget-hours", type=float, help="Total active wall-time allowance, including prior sessions")
    preparation = parser.add_mutually_exclusive_group()
    preparation.add_argument("--preflight-only", action="store_true", help="Check ALFWorld and live model responses, then stop")
    preparation.add_argument("--plan-only", action="store_true", help="Freeze an offline task plan without making API calls")
    args = parser.parse_args(argv)
    if args.resume and (args.config or args.task_plan):
        parser.error("--resume loads the saved configuration and task plan")
    if args.resume and args.plan_only:
        parser.error("--plan-only requires a new --out directory")
    root = (args.resume or args.out).resolve()
    try:
        config = (read(root / "config.json") if args.resume
                  else config_from(args.config or DEFAULT_CONFIG))
        if config is None:
            raise ValueError("No saved config.json in the resume directory")
        previous = read(root / "budget.json", {})
        hours = args.budget_hours if args.budget_hours is not None else previous.get(
            "budget_hours", config["wall_time_budget_hours"])
        if type(hours) not in (int, float) or not 0 < hours < math.inf:
            raise ValueError("The time budget must be positive and finite")
        already_done = bool(args.resume and read(root / "run_status.json", {}).get("status") == "complete")
        connection = None if already_done or args.plan_only else settings(config["api"]["models"])
        manifest = read(root / "manifest.json") or read(root / "task_plan_lock.json", {})
        data = (args.data or Path(os.getenv("ALFWORLD_DATA")
                                 or manifest.get("dataset_root_at_creation") or ROOT / "alfworld-data")).resolve()
        if not args.resume:
            root.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    with (root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An experiment already owns this run directory")
        if already_done:
            generate(root)
            print(f"complete: {root / 'report.md'}", flush=True)
            return 0
        if not args.resume:
            if args.plan_only:
                config["wall_time_budget_hours"] = hours
            save(root / "config.json", config)
        if args.plan_only:
            try:
                plan, _, _ = prepare_run_data(root, data, config, args.task_plan)
                freeze_screening_rule(root, config)
            except (ImportError, OSError, ValueError) as exc:
                parser.error(str(exc))
            counts = ", ".join(f"{stage}={len(plan[stage])}" for stage in ("bootstrap", "stream", "heldout"))
            print(f"Frozen {config['sampling']} plan ({counts}): {root / 'task_plan.json'}")
            return 0
        budget = Budget(root, hours)
        experiment = Experiment(root, config, data, budget, connection, args.task_plan)
        status, message, exit_code = "partial", None, 0

        def stop(signum, frame):
            budget.stopped.set()
            raise KeyboardInterrupt

        handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            status = experiment.run(args.preflight_only)
        except BudgetStop as exc:
            message = str(exc)
        except KeyboardInterrupt:
            message, exit_code = "Interrupted by operator", 130
        except Exception as exc:
            status, message, exit_code = "error", experiment.api.redacted(str(exc)), 1
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            experiment.api.usage()
            budget.flush()
            save(root / "run_status.json", {"status": status, "reason": message, "updated_at_utc": utc_now()})
            generate(root)
            budget.flush()
        print(f"{status}: {root / 'report.md'}", flush=True)
        if message:
            print(message, flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
