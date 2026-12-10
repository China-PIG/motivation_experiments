"""Deterministic analysis of committed experiment artifacts."""

from collections import Counter
import csv
import io
from statistics import mean

from .diagnostics import failed_trials, memory_reuse, origins, parsing_summary
from .memory import lifecycle, screen, survival
from .replay import ARMS, co_delivered_groups, persistence, summarize_replay
from .storage import atomic_text, checkpoints, jsonl, read, save


ADAPTATION = [
    "Both ports use the shared ALFWorld single-line admissible-action prompt, TextWorld resets, environment won feedback, and a shared retry-reflection prompt.",
    "ReasoningBank uses the official WebArena success/failure induction prompts with household wording, blank-line splitting, and append-only storage. It replaces the upstream label judge with won and embedding/instruction-aware retrieval with top-one source task by term cosine. It delivers every item from that source.",
    "ExpeL uses the official ALFWorld critique templates and native parse/update rules. AGREE raises weight, REMOVE lowers it, and a nonpositive rule is deleted. The adapter delivers all current rules and the top two eligible same-type successful examples by task-text cosine.",
    "ExpeL bootstrap follows the existing ALFWorld port: same-task success/failure comparisons, then seeded shuffled success batches of up to eight. The upstream offline implementation shuffles and balances its batches. In the stream the adapter compares same-task outcomes, then critiques chronological batches of eight and retains any unfinished batch.",
    "Prompts retain the full visible history and retrieved block text. These ports use the adapter's item limits and completion caps, with the context window supplied by the configured MaaS model.",
    "Retrieval and delivery record the adapter's returned blocks and visible model input. Delivery provides no direct evidence of rule following.",
    "Bootstrap and stream content versions can enter screening. Selection and replay use first attempts. The experiment uses small, selected samples. Bootstrap intervals are descriptive, with a preset stability rule, and carry no significance claim.",
    "Historical replay removes delivered blocks from archived prompt sections, preserving surviving block order and rule numbering. Held-out deletion removes exact content versions from the frozen final bank and reruns retrieval.",
]


def csv_table(path, rows, fields):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def fraction(values):
    return mean(values) if values else None


def heldout_summary(groups, plan, planned):
    def subset(rows):
        return {
            "tasks": len(rows),
            "rates": {arm: fraction([r["arms"][arm]["success"] for r in rows if arm in r["arms"]])
                      for arm in ARMS},
            "n_by_arm": {arm: sum(arm in r["arms"] for r in rows) for arm in ARMS},
        }

    return {"planned_tasks": planned, "validated": plan.get("validated", []),
            "target_active_versions": plan.get("target", []),
            "random_control": plan.get("random_control"),
            "deletion_hypothesis": bool(plan.get("target")), "plan_frozen": bool(plan),
            "all": subset(groups), "original_delivered_target": subset([r for r in groups if r["delivered_targets"]])}


def generate(root):
    cfg = read(root / "config.json")
    registered = read(root / "task_plan.json", {})
    plan = read(root / "replay_plan.json", {})
    heldout_plan = read(root / "heldout_plan.json", {})
    budget = read(root / "budget.json", {})
    status = read(root / "run_status.json", {"status": "partial"})
    preflight = read(root / "preflight.json", {})
    bootstrap = checkpoints(root / "bootstrap" / "tasks")
    jsonl(root / "bootstrap" / "trajectories.jsonl", [
        {**attempt, "task_index": row["index"], "task_record": row["task"]}
        for row in bootstrap for attempt in row["attempts"]
    ])
    summary, all_metrics, all_survival, replay_rows, cases, traces = {}, [], [], [], [], {}
    diagnostics = {"bootstrap": failed_trials(bootstrap, cfg["max_steps"])}
    for system in cfg["systems"]:
        folder = root / system
        initial = checkpoints(folder / "bootstrap_updates")
        stream = checkpoints(folder / "stream")
        versions = lifecycle(initial, stream)
        screened = plan.get(system, {})
        candidates = screened.get("selected", [])
        eligible = screened.get("eligible", screen(versions, cfg["min_candidate_deliveries"]))
        co_groups = co_delivered_groups(eligible)
        jobs = screened.get("jobs", [])
        replays = checkpoints(folder / "replay" / "groups")
        heldout = checkpoints(folder / "heldout" / "groups")
        metrics = [summarize_replay(candidate, jobs, replays, cfg["seed"]) for candidate in candidates]
        final = read(folder / "final_bank.json")
        survived = []
        for candidate, result in zip(candidates, metrics):
            result["persistence"] = persistence(candidate, stream, result, final)
            if final is not None and result["status"] == "preliminary_harm":
                item = survival(candidate, final, len(stream), result["harm"])
                item["memory_id_ever_deleted"] = any(
                    v["memory_id"] == item["memory_id"] and v["deleted_at_task"] is not None for v in versions)
                survived.append(item)
            relevant = [g for g in replays if g["target"] == [candidate["memory_id"], candidate["content_version"]]]
            cases.append({
                "system": system, "candidate": candidate, "result": result,
                "replay_records": [f"{system}/replay/groups/{g['id']}.json" for g in relevant],
                "observations": {kind: [t["task_id"] for t in result["tasks"] if test(t["harm"])]
                                 for kind, test in (("improved", lambda h: h > 0),
                                                    ("regressed", lambda h: h < 0),
                                                    ("unchanged", lambda h: h == 0))},
            })
        completed_by_id = {group["id"]: group for group in replays}
        for job in jobs:
            g = completed_by_id.get(job["id"])
            complete = g is not None
            if g is None:
                g = {**job, "arms": {arm: read(folder / "replay" / "arms" / job["id"] / f"{arm}.json")
                                      for arm in ARMS},
                     "random_status": "available" if job["random_control"] else "unavailable"}
            for arm, trial in g["arms"].items():
                if trial is None:
                    continue
                replay_rows.append({
                    "system": system, "group_id": g["id"], "task_id": g["task"]["id"],
                    "memory_id": g["target"][0], "content_version": g["target"][1], "arm": arm,
                    "repetition": g["repetition"], "success": trial["success"], "bank_version": g["bank_version"],
                    "random_status": g["random_status"], "paired_group_complete": complete, "trial_id": trial["trial_id"],
                })
        for row in stream:
            save(folder / "memory_versions" / f"{row['after_version']}.json", row["bank"])
        m0 = read(folder / "M0.json")
        if m0 is not None:
            save(folder / "memory_versions/M0.json", m0)
        events = [e for row in [*initial, *stream] for e in row["events"]]
        jsonl(folder / "memory_events.jsonl", ({"event_index": i, **e} for i, e in enumerate(events, 1)))
        jsonl(folder / "native_updates.jsonl", (
            {"phase": phase, "task_index": row["index"], **update}
            for phase, rows in (("bootstrap", initial), ("stream", stream)) for row in rows
            for update in row["updates"]
        ))
        jsonl(folder / "stream_trials.jsonl", [
            {"task": row["task"], "index": row["index"], "before_version": row["before_version"],
             "after_version": row["after_version"], "attempts": row["attempts"]} for row in stream
        ])
        save(folder / "memory_lifecycles.json", versions)
        save(folder / "suspicious_memories.json", {
            "candidate_origins": origins(eligible), "co_source_co_delivery_groups": co_groups,
            "screen_frozen": system in plan,
            "eligible": eligible, "selected": candidates,
            "status": ("screen_pending" if system not in plan else
                       "eligible_candidates" if eligible else "no_eligible_candidates"),
        })
        all_metrics.extend({"system": system, **result} for result in metrics)
        all_survival.extend({"system": system, **item} for item in survived)
        retried = [row for row in stream if len(row["attempts"]) > 1]
        summary[system] = {
            "stream_tasks": len(stream), "first_attempt_sr": fraction([r["attempts"][0]["success"] for r in stream]),
            "retry_tasks": len(retried), "retry_success_rate": fraction([r["attempts"][-1]["success"] for r in retried]),
            "eventual_sr": fraction([r["attempts"][-1]["success"] for r in stream]),
            "bootstrap_updates": sum(len(row["updates"]) for row in initial),
            "stream_updates": sum(len(row["updates"]) for row in stream),
            "memory_events": dict(Counter(e["event"] for e in events)), "screens_frozen": system in plan,
            "eligible_candidates": len(eligible), "selected_candidates": len(candidates),
            "candidate_origins": origins(eligible), "co_source_co_delivery_groups": len(co_groups),
            "memory_reuse": memory_reuse(versions),
            "expel_parsing": parsing_summary([u for row in [*initial, *stream] for u in row["updates"]])
            if system == "expel" else None,
            "preliminary_harm": len(survived), "same_version_survived": sum(i["active_at_end"] for i in survived),
            "validated_content_modified": sum(i["content_modified"] for i in survived),
            "validated_memory_ids_deleted": sum(i["memory_id_ever_deleted"] for i in survived),
            "heldout_random_control": bool(heldout_plan.get(system, {}).get("random_control")),
            "heldout": heldout_summary(heldout, heldout_plan.get(system, {}), len(registered.get("heldout", []))),
        }
        diagnostics[system] = {
            "stream": failed_trials(stream, cfg["max_steps"]),
            "heldout": {arm: failed_trials([{"task": g["task"], "attempts": [g["arms"][arm]]}
                                            for g in heldout if arm in g["arms"]], cfg["max_steps"])
                        for arm in ARMS},
            "replay": {arm: failed_trials([{"task": g["task"], "attempts": [g["arms"][arm]]}
                                           for g in replays if arm in g["arms"]], cfg["max_steps"])
                       for arm in ARMS},
        }
        save(folder / "summary.json", summary[system])
        traces[system] = {"active": ([len(m0["contents"])] if m0 is not None else [])
                          + [len(row["bank"]["contents"]) for row in stream], "eligible": eligible,
                          "edits": [row["index"] for row in stream
                                    if any(e["event"] == "edit" for e in row["events"])],
                          "deletions": [row["index"] for row in stream
                                        if any(e["event"] == "delete" for e in row["events"])]}
    analysis = root / "analysis"
    save(analysis / "failure_diagnostics.json", diagnostics)
    csv_table(analysis / "harmful_memory_statistics.csv", all_metrics, [
        "system", "memory_id", "content_version", "status", "original_sr", "remove_target_sr", "remove_random_sr",
        "matched_original_sr", "matched_remove_target_sr", "matched_remove_random_sr",
        "harm", "harm_adjusted", "harm_interval", "matched_harm_interval", "adjusted_interval", "improved_tasks",
        "regressed_tasks", "unchanged_tasks", "paired_repetitions", "three_arm_repetitions", "planned_repetitions",
    ])
    csv_table(analysis / "memory_survival.csv", all_survival, [
        "system", "memory_id", "content_version", "created_at_task", "created_at_version", "first_delivery_task",
        "last_delivery_task", "delivery_count", "associated_failures", "native_update_opportunities",
        "survived_native_updates", "survival_task_count", "content_modified", "deleted",
        "memory_id_ever_deleted", "memory_id_active_at_end", "active_at_end", "harm_score", "ended_at_task",
    ])
    csv_table(analysis / "replay_results.csv", replay_rows, [
        "system", "group_id", "task_id", "memory_id", "content_version", "arm", "repetition",
        "success", "bank_version", "random_status", "paired_group_complete", "trial_id",
    ])
    csv_table(analysis / "system_comparison.csv", [{"system": s, **r} for s, r in summary.items()], [
        "system", "stream_tasks", "first_attempt_sr", "retry_tasks", "retry_success_rate", "eventual_sr",
        "bootstrap_updates", "stream_updates", "eligible_candidates", "selected_candidates",
        "preliminary_harm", "same_version_survived", "validated_content_modified", "validated_memory_ids_deleted",
    ])
    save(analysis / "cases.json", cases)
    report = {
        **status, "systems": summary, "bootstrap_tasks": len(bootstrap), "preflight": preflight,
        "task_distribution": registered.get("distribution"),
        "sampling": {"mode": registered.get("sampling", {}).get("mode", cfg.get("sampling", "uniform")),
                     "policy": registered.get("sampling", {}).get("policy"),
                     "similarity": registered.get("similarity"), "shortfall": registered.get("shortfall")},
        "budget": budget,
        "api_usage": read(root / "api_usage.json", {}), "adaptation": ADAPTATION,
        "survival": all_survival, "replay_metrics": all_metrics,
        "frozen_evaluation": read(root / "screening_rule.json"),
    }
    save(root / "report.json", report)
    plots = figures(analysis, traces, all_metrics, all_survival, summary)
    atomic_text(root / "report.md", markdown(report, plots))
    return report


def percent(value):
    return "unavailable" if value is None else f"{value:.1%}"


def signed(value):
    return "unavailable" if value is None else f"{value * 100:+.1f} pp"


def markdown(report, plots):
    lines = ["# ALFWorld motivation experiment", "",
             f"Run status **{report['status']}** · Shared bootstrap tasks **{report['bootstrap_tasks']}**", ""]
    if report.get("reason"):
        lines += [report["reason"], ""]
    if report["preflight"]:
        lines += [report["preflight"]["seed_limit"], ""]
    if report["sampling"]["mode"] == "targeted":
        lines += [
            "This exploratory pilot targets tasks with opportunities for experience reuse. Its observed",
            "frequencies describe the selected panel and cannot estimate prevalence across ALFWorld.",
            "The frozen [task plan](task_plan.json) records metadata-only selection and structural similarities.", "",
        ]
    for system, row in report["systems"].items():
        heldout = row["heldout"]
        lines += [f"## {system}", "",
                  f"- Stream first-attempt success {percent(row['first_attempt_sr'])} ({row['stream_tasks']} tasks). "
                  f"Success among retried tasks {percent(row['retry_success_rate'])} ({row['retry_tasks']} retried).",
                  f"- Completed native induction rounds {row['bootstrap_updates']} bootstrap and "
                  f"{row['stream_updates']} stream.",
                  f"- Eligible suspicious versions {row['eligible_candidates']}, selected {row['selected_candidates']}, "
                  f"with preliminary harmful evidence {row['preliminary_harm']}, "
                  f"same-version survivors {row['same_version_survived']}.",
                  f"- Eligible by origin · Bootstrap {row['candidate_origins']['bootstrap']} · "
                  f"Stream {row['candidate_origins']['stream']} · {row['co_source_co_delivery_groups']} exact co-delivery groups.",
                  f"- Validated versions edited {row['validated_content_modified']}, "
                  f"validated memory IDs deleted by native updates {row['validated_memory_ids_deleted']}."]
        parsing = row["expel_parsing"]
        if parsing:
            lines.append(f"- ExpeL rounds with parsed operations {parsing['with_operations']}/{parsing['rounds']}. "
                         f"Empty-operation rate {percent(parsing['empty_operation_rate'])}. "
                         f"Explicit no-op replies {parsing['explicit_noop']}. "
                         f"Parse failures {parsing['parse_failures']}. "
                         f"Effective updates {parsing['effective_update_rounds']}.")
        if row["screens_frozen"] and not row["eligible_candidates"]:
            lines.append("- No memory version met the screening criteria.")
        if heldout["plan_frozen"] and not heldout["deletion_hypothesis"]:
            lines.append("- No exact validated version remained available for a held-out deletion hypothesis.")
        lines += ["", "| Held-out subset | Tasks | Original | Remove-Target | Remove-Random |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for key, label in (("all", "Full panel"), ("original_delivered_target", "Original delivered target")):
            subset = heldout[key]
            rates = [f"{percent(subset['rates'][a])} ({subset['n_by_arm'][a]})" for a in ARMS]
            lines.append(f"| {label} | {subset['tasks']} | " + " | ".join(rates) + " |")
        if heldout["all"]["tasks"] < heldout["planned_tasks"]:
            lines.append(f"\nHeld-out results cover {heldout['all']['tasks']} of {heldout['planned_tasks']} planned tasks.")
        lines.append("")
    lines += ["## Historical replay", ""]
    if report["replay_metrics"]:
        lines += ["| System and version | Target gain | Gain over random | Complete repetitions | Three-arm repetitions | Strict status | Exploratory labels |",
                  "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
        for result in report["replay_metrics"]:
            lines.append(f"| {result['system']} {result['memory_id']} v{result['content_version']} "
                         f"| {signed(result['harm'])} | "
                         f"{signed(result['harm_adjusted']) if result['specificity_status'] == 'available' else result['specificity_status']} "
                         f"| {result['paired_repetitions']}/{result['planned_repetitions']} "
                         f"| {result['three_arm_repetitions']} | {result['status']} | "
                         f"{', '.join(result['persistence']['exploratory_labels'])} |")
        lines.extend(["", "The JSON report records repeated exposure, exact-version survival, and induction attempts and changes between positive tasks."])
    else:
        lines.append("No selected memory has replay results.")
    lines += ["", "Per-task improvements, regressions and unchanged outcomes appear in [cases.json](analysis/cases.json).",
              "Observable failure tags and their denominators appear in [failure_diagnostics.json](analysis/failure_diagnostics.json). "
              "These overlapping tags do not attribute failures to memory.",
              "", "## Evidence and limitations", ""]
    if report["status"] != "complete":
        lines.append("This report covers the committed observations so far. Incomplete stages limit the inference.")
    elif not any(r["same_version_survived"] for r in report["systems"].values()):
        lines.append("This run did not observe a version that met the preliminary harm criterion and remained active in the final bank.")
    else:
        lines.append("The final bank retained at least one version that met the preliminary harm criterion.")
    lines += ["", *[f"- {item}" for item in report["adaptation"]], "", "## API use and time", ""]
    for role, usage in report["api_usage"].items():
        lines.append(f"- {role} · {usage['requests']} requests · {usage['total_tokens']} reported tokens "
                     f"· {usage['request_seconds']:.1f} cumulative request-seconds "
                     f"· {usage['missing_usage_requests']} requests without usage")
        cost = usage.get("estimated_cost_from_reported_tokens")
        if cost is not None:
            lines[-1] += f" · estimated recorded-token cost {cost:.4f} {usage['cost_currency']}"
    elapsed = report["budget"].get("elapsed_seconds", 0)
    lines += [f"- Active wall time at analysis start {elapsed / 3600:.2f} h.",
              "- See [budget.json](budget.json) for measurements and allocation changes.",
              "", "## Figures", ""]
    lines.extend(f"![{title}](analysis/{path})\n" for path, title in plots)
    return "\n".join(lines) + "\n"


def figures(folder, traces, replay, survival_rows, systems):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def bars(ax, labels, series, ceiling=None):
        if not labels or not any(value is not None for _, values in series for value in values):
            ax.text(0.5, 0.5, "No observations for this figure", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
            return
        width = 0.8 / len(series)
        for i, (label, values) in enumerate(series):
            points = [(j + (i - (len(series) - 1) / 2) * width, v)
                      for j, v in enumerate(values) if v is not None]
            ax.bar([x for x, _ in points], [v for _, v in points], width, label=label)
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right", fontsize=8)
        if ceiling:
            ax.set_ylim(0, ceiling)
        ax.legend(loc="best", fontsize=8)

    def persist(number, title, plot):
        fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
        ax.set_title(title)
        plot(ax)
        path = f"figure-{number}.png"
        fig.savefig(folder / path, dpi=140)
        plt.close(fig)
        return path, title

    def lifecycle_plot(ax):
        for system, trace in traces.items():
            if trace["active"]:
                line, = ax.step(range(len(trace["active"])), trace["active"], where="post", label=system)
                for event, marker in (("edits", "o"), ("deletions", "x")):
                    tasks = trace[event]
                    if tasks:
                        ax.scatter(tasks, [trace["active"][t] for t in tasks], marker=marker,
                                   color=line.get_color(), label=f"{system} {event}")
        if not ax.lines:
            bars(ax, [], [])
            return
        ax.set(xlabel="Completed stream tasks", ylabel="Active versions")
        ax.legend()

    def identifier(system, value):
        return f"{system} {value['memory_id']} v{value['content_version']}"

    suspicious = [(s, c) for s, trace in traces.items() for c in trace["eligible"]]

    def suspicious_plot(ax):
        if not suspicious:
            bars(ax, [], [])
            return
        for s in traces:
            observed = Counter((c["delivery_count"], c["failure_count"]) for system, c in suspicious if s == system)
            if observed:
                ax.scatter([x for x, _ in observed], [y for _, y in observed],
                           s=[24 + 12 * n for n in observed.values()], alpha=0.7, label=s)
        ax.set(xlabel="Distinct first-attempt deliveries", ylabel="Associated first-attempt failures")
        ax.legend()

    def survival_plot(ax):
        if not survival_rows:
            bars(ax, [], [])
            return
        for i, row in enumerate(survival_rows):
            end = row["first_delivery_task"] + row["survival_task_count"]
            ax.hlines(i, row["created_at_task"], end, color="tab:gray")
            ax.hlines(i, row["first_delivery_task"], end, color="tab:blue", linewidth=4)
            ax.scatter(row["last_delivery_task"], i, marker="|", color="black", zorder=3)
            ax.scatter(end, i, marker=">" if row["active_at_end"] else "x", color="tab:blue", zorder=3)
        ax.set_yticks(range(len(survival_rows)), [identifier(r["system"], r) for r in survival_rows])
        ax.set_xlabel("Stream task index (tick marks last delivery, arrow marks final active version)")

    return [
        persist(1, "Memory activity in the native stream", lifecycle_plot),
        persist(2, "Suspicious versions by delivery and failure count", suspicious_plot),
        persist(3, "Historical replay success on matched three-arm groups", lambda ax: bars(
            ax, [identifier(r["system"], r) for r in replay],
            [(arm, [r["matched_" + arm + "_sr"] for r in replay]) for arm in ARMS], 1)),
        persist(4, "Persistence of versions with preliminary evidence", survival_plot),
        persist(5, "Held-out success by frozen memory bank", lambda ax: bars(
            ax, list(systems), [(arm, [r["heldout"]["all"]["rates"][arm] for r in systems.values()])
                                for arm in ARMS], 1)),
    ]
