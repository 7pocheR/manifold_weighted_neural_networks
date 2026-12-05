#!/usr/bin/env python3
"""Summarize CIFAR-10 C-series observations for Appendix C.2, Table 5."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
import statistics

from experiment import CONDITIONS, cells


def valid_record(path, cell, smoke=False, paper_endpoints=False):
    obj = json.loads(path.read_text())
    expected = cell["arguments"]
    if obj.get("mode") != ("smoke" if smoke else "cifar10"):
        raise ValueError(f"{path}: wrong mode")
    for key, value in expected.items():
        if key == "stop_after_epoch":
            continue
        if obj.get("config", {}).get(key) != value:
            raise ValueError(f"{path}: expected {key}={value!r}, found {obj.get('config', {}).get(key)!r}")
    history = obj.get("history", {})
    status = obj.get("run_status")
    if status == "failed":
        return obj
    configured_cutoff = obj.get("config", {}).get("stop_after_epoch")
    allowed_partial = paper_endpoints and cell["condition"] == "C4" and cell["seed"] == 42 and not smoke
    if configured_cutoff is not None and not (allowed_partial and configured_cutoff == 372):
        raise ValueError(f"{path}: unexpected reporting cutoff {configured_cutoff}")
    wanted = configured_cutoff or expected["epochs"]
    wanted_status = "partial" if wanted < expected["epochs"] else "complete"
    if status != wanted_status or obj.get("completed_epochs") != wanted:
        raise ValueError(f"{path}: expected {wanted_status} with {wanted} observations")
    for key in ["epoch_losses", "test_accs", "train_accs", "epoch_times", "step_norms", "proj_norms"]:
        values = history.get(key)
        if not isinstance(values, list) or len(values) != wanted:
            raise ValueError(f"{path}: incorrect {key} length")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f"{path}: non-finite {key}")
    if not math.isclose(max(history["test_accs"]), history["best_test_acc"], abs_tol=1e-10):
        raise ValueError(f"{path}: best accuracy disagrees with history")
    return obj


def summarize(results_dir, suite="paper", allow_incomplete=False, smoke=False, conditions=None, paper_endpoints=False):
    expected = cells(suite, conditions=conditions, smoke=smoke, paper_endpoints=paper_endpoints)
    rows, problems = [], []
    for condition in CONDITIONS:
        selected = [x for x in expected if x["condition"] == condition]
        if not selected:
            continue
        records, absent, failed, invalid = [], [], [], []
        for cell in selected:
            path = results_dir / f"{condition}_seed{cell['seed']}.json"
            if not path.exists():
                absent.append(cell["seed"])
                continue
            try:
                obj = valid_record(path, cell, smoke, paper_endpoints)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                invalid.append({"seed": cell["seed"], "reason": str(exc)})
                continue
            if obj["run_status"] == "failed":
                error_type = obj.get("error", {}).get("type")
                if error_type not in ["FloatingPointError", "_LinAlgError", "LinAlgError"]:
                    invalid.append({"seed": cell["seed"], "reason": "Non-numerical execution failure: " + str(error_type)})
                    continue
                failed.append({"seed": cell["seed"], "error": obj.get("error"),
                               "completed_epochs": obj.get("completed_epochs", 0)})
            else:
                records.append(obj)
        selected_seeds = {x["seed"] for x in selected}
        extra = []
        for candidate in results_dir.glob(f"{condition}_seed*.json"):
            match = re.fullmatch(r"C\d+_seed(-?\d+)\.json", candidate.name)
            if match and int(match.group(1)) not in selected_seeds:
                extra.append(int(match.group(1)))
        is_failure_control = CONDITIONS[condition].get("failure_control", False) and not smoke
        row = {"condition": condition, "expected_seeds": [x["seed"] for x in selected],
               "available_seeds": [x["config"]["seed"] for x in records],
               "missing_seeds": absent, "unexpected_seeds": sorted(extra), "failed_runs": failed, "invalid_records": invalid,
               "partial_training_seeds": [x["config"]["seed"] for x in records if x["run_status"] == "partial"],
               "partial_seeds": [42] if paper_endpoints and condition == "C4" and any(x["config"]["seed"] == 42 for x in records) and not smoke else [],
               "n": len(records), "mode": "smoke" if smoke else "cifar10"}
        if absent or extra or invalid or (failed and not is_failure_control):
            row["coverage"] = "incomplete"
            problems.append(condition)
        else:
            row["coverage"] = "complete"
        if is_failure_control:
            row["result_type"] = "failure_control"
            row["observation"] = f"{len(failed)} failed; {len(records)} completed; {len(absent)} missing"
        elif records:
            values = [x["history"]["test_accs"][:372] if paper_endpoints and condition == "C4" and x["config"]["seed"] == 42 and not smoke
                      else x["history"]["test_accs"] for x in records]
            best = [max(v) for v in values]
            final = [v[-1] for v in values]
            row["selected_epochs"] = {str(x["config"]["seed"]): len(v) for x, v in zip(records, values)}
            row.update(result_type="accuracy", best_mean=statistics.mean(best),
                       best_sample_sd=statistics.stdev(best) if len(best) > 1 else None,
                       final_mean=statistics.mean(final),
                       final_sample_sd=statistics.stdev(final) if len(final) > 1 else None)
        else:
            row["result_type"] = "no_valid_accuracy"
        if not smoke:
            row["reported_reference"] = {"best": CONDITIONS[condition].get("reported_best"),
                                         "final": CONDITIONS[condition].get("reported_final")}
        rows.append(row)
    if problems and not allow_incomplete:
        raise ValueError("Missing, extra, invalid or unexpectedly failed observations for " + ", ".join(problems)
                         + ". Use --allow-incomplete only to produce an explicitly incomplete summary.")
    return {"paper_location": "Appendix C.1-C.2, Table 5", "mode": "smoke" if smoke else "cifar10",
            "suite": suite, "endpoint_selection": "paper (C4/42 at372; other cells400)" if paper_endpoints and not smoke else "full scheduled histories", "coverage": "incomplete" if problems else "complete",
            "sd_definition": "sample SD, denominator n-1", "rows": rows}


def write_report(report, destination, basename="table5"):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"{basename}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    columns = ["condition", "coverage", "n", "best_mean", "best_sample_sd", "final_mean", "final_sample_sd", "partial_seeds", "partial_training_seeds", "missing_seeds", "unexpected_seeds"]
    with (destination / f"{basename}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["rows"])
    lines = ["# CIFAR-10 C-series summary", "", "Mode: " + report["mode"] + ". Coverage: " + report["coverage"] + ".", "", "Endpoint selection: " + report["endpoint_selection"] + ".", "",
             "| Condition | n | Best test % (mean ± sample SD) | Final test % (mean ± sample SD) | Coverage / status |",
             "| --- | ---: | ---: | ---: | --- |"]
    for row in report["rows"]:
        if row["result_type"] == "accuracy":
            def fmt(prefix):
                sd = row[prefix + "_sample_sd"]
                return f"{row[prefix + '_mean']:.2f}" + (f" ± {sd:.2f}" if sd is not None else " (SD unavailable)")
            status = row["coverage"] + ("; selected partial observations for seeds " + str(row["partial_seeds"]) if row["partial_seeds"] else "")
            lines.append(f"| {row['condition']} | {row['n']} | {fmt('best')} | {fmt('final')} | {status} |")
        else:
            lines.append(f"| {row['condition']} | {row['n']} | — | — | {row.get('observation', row['coverage'])} |")
    (destination / f"{basename}.md").write_text("\n".join(lines) + "\n")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results/cifar10")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--suite", choices=["paper", "failures", "all"], default="paper")
    parser.add_argument("--condition", nargs="+", choices=list(CONDITIONS))
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--paper-endpoints", action="store_true", help="Select the372-epoch C4/seed42 prefix to match the Table5 observation convention.")
    parser.add_argument("--smoke", action="store_true", help="Read the smoke/ subdirectory and label outputs as smoke checks.")
    args = parser.parse_args()
    source = Path(args.results_dir)
    if args.smoke:
        source = source / "smoke"
    destination = Path(args.output_dir) if args.output_dir else source / "summary"
    try:
        report = summarize(source, args.suite, args.allow_incomplete, args.smoke, args.condition, args.paper_endpoints)
    except ValueError as exc:
        parser.exit(1, str(exc) + "\n")
    full_report = None
    if args.paper_endpoints and not args.smoke:
        try:
            full_report = summarize(source, args.suite, False, False, args.condition, False)
            report["full400_summary"] = "table5_full400.json"
        except ValueError as exc:
            report["full400_summary"] = None
            report["full400_summary_unavailable_reason"] = str(exc)
    lines = write_report(report, destination)
    if full_report is not None:
        write_report(full_report, destination, "table5_full400")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
