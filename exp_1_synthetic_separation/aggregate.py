"""Aggregate Appendix C.3 outputs without combining different optimizers."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from run import SUITES, argument_value, select_runs


def mean_sd(values):
    return {"n": len(values), "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None}


def validate_result(data, run):
    args = run["args"]
    expected_epochs = int(argument_value(args, "--epochs"))
    cfg = data["config"]
    expected = {"seed": run["seed"], "width": int(argument_value(args, "--width")),
                "depth": int(argument_value(args, "--depth")), "epochs": expected_epochs,
                "sawtooth_k": int(argument_value(args, "--sawtooth_k")),
                "lr": float(argument_value(args, "--lr"))}
    if data["condition"] != run["condition"]:
        raise ValueError("condition mismatch")
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"configuration mismatch: {key}={cfg.get(key)!r}, expected {value!r}")
    if data.get("protocol") != run["protocol"]:
        raise ValueError("optimizer protocol mismatch")
    history = data["history"]
    if len(history) != expected_epochs or [r["epoch"] for r in history] != list(range(1, expected_epochs + 1)):
        raise ValueError("incomplete or nonconsecutive epoch history")
    if not all(math.isfinite(float(r["test_mse"])) for r in history):
        raise ValueError("nonfinite test MSE")
    if not math.isclose(float(data["final_mse"]), float(history[-1]["test_mse"]), rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("final MSE does not match last epoch")
    invocation = data.get("invocation")
    if invocation is not None:
        for flag in ["input_dim", "n_train", "n_test", "s_init", "intervention_epoch", "intervention_factor", "tag"]:
            option = "--" + flag
            if option in args and str(invocation.get(flag)) != argument_value(args, option):
                # Numeric values may have equivalent spellings such as 1e-3.
                try:
                    same = float(invocation.get(flag)) == float(argument_value(args, option))
                except (TypeError, ValueError):
                    same = False
                if not same:
                    raise ValueError(f"invocation mismatch for {option}")
    return history[-1]


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(results_dir, suite="paper", seeds=None, conditions=None, smoke=False):
    expected = select_runs(suite, seeds, conditions, smoke)
    if not expected:
        raise ValueError("No configured runs match this selection.")
    root = results_dir / ("smoke" if smoke else "paper")
    records, missing, invalid = [], [], []
    configured = select_runs(suite, smoke=False)
    allowed_paths = {r["result"] for r in configured}
    for directory in {r["suite"] for r in configured}:
        for file in (root / directory).glob("*.json"):
            if file.name.endswith(".status.json"):
                continue
            relative = file.relative_to(root).as_posix()
            if relative not in allowed_paths:
                invalid.append({"file": relative, "reason": "unexpected condition/seed/configuration filename"})
    for run in expected:
        file = root / run["result"]
        if not file.is_file():
            missing.append(run["result"])
            continue
        try:
            data = json.loads(file.read_text())
            status_path = file.with_suffix(".status.json")
            if status_path.exists():
                status = json.loads(status_path.read_text())
                if status["status"] != "complete":
                    raise ValueError("wrapper recorded an execution failure")
                if status.get("mode") != run["mode"] or status.get("protocol") != run["protocol"]:
                    raise ValueError("wrapper mode/protocol mismatch")
            final = validate_result(data, run)
            gates = [float(value) for key, value in final.items() if key.startswith("s_")]
            record = {"suite": run["suite"], "group": run["group"], "condition": run["condition"],
                      "seed": run["seed"], "protocol": run["protocol"], "mode": run["mode"],
                      "file": run["result"], "final_mse": data["final_mse"],
                      "fit_criterion_satisfied": data["success"], "execution_status": "complete",
                      "random_pair_lipschitz": data.get("final_emp_lip"),
                      "directional_e1_lipschitz": data.get("final_emp_lip_e1"),
                      "mean_final_scalar_gate": statistics.mean(gates) if gates else None,
                      "product_upper_bound": final.get("prod_upper_bound"),
                      "max_layer_norm": final.get("max_layer_norm"),
                      "mean_gate_gradient": final.get("mean_gate_grad"),
                      "max_gate_gradient": final.get("max_gate_grad"),
                      "constant_reference_mse": data.get("baselines", {}).get("constant_mse"),
                      "affine_reference_mse": data.get("baselines", {}).get("lip1_floor_mse"),
                      "intervention_count": len(data.get("intervention_log", []))}
            records.append(record)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            invalid.append({"file": run["result"], "reason": str(error)})
    groups = []
    for suite_name, group in dict.fromkeys((r["suite"], r["group"]) for r in expected):
        observed = [r for r in records if r["suite"] == suite_name and r["group"] == group]
        wanted = [r for r in expected if r["suite"] == suite_name and r["group"] == group]
        entry = {"suite": suite_name, "group": group, "protocol": wanted[0]["protocol"],
                 "expected_seeds": [r["seed"] for r in wanted],
                 "available_seeds": [r["seed"] for r in observed],
                 "complete": len(observed) == len(wanted),
                 "final_mse": mean_sd([r["final_mse"] for r in observed]) if observed else None,
                 "fit_count": sum(r["fit_criterion_satisfied"] for r in observed)}
        representative = next((r for r in observed if r["seed"] == 42), None)
        entry["seed42_diagnostics"] = representative
        entry["diagnostic_means"] = {}
        for key in ["random_pair_lipschitz", "directional_e1_lipschitz", "mean_final_scalar_gate",
                    "product_upper_bound", "max_layer_norm", "mean_gate_gradient", "max_gate_gradient"]:
            values = [r[key] for r in observed if r[key] is not None]
            entry["diagnostic_means"][key] = statistics.mean(values) if values else None
        groups.append(entry)
    return {"paper_location": "Appendix C.3; initial suite is Table 6", "mode": "smoke" if smoke else "paper",
            "expected_runs": len(expected), "complete_runs": len(records), "missing": missing, "invalid": invalid,
            "aggregation": "Final test MSE; arithmetic mean and sample SD (n-1). Diagnostics use named per-seed values.",
            "protocol_note": "Initial Adam Table 6 and follow-up AdamW diagnostics are separate measurements. The s=0.1 AdamW slice is not substituted for the original Adam T4 mean.",
            "groups": groups, "per_seed": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/synthetic"))
    parser.add_argument("--output-dir", type=Path, help="Default: results-dir/{paper,smoke}/summary/SUITE")
    parser.add_argument("--suite", choices=SUITES, default="paper")
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--condition", action="append", choices=[f"T{i}" for i in range(1, 8)])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true", help="Export available rows with explicit missing-cell status.")
    args = parser.parse_args()
    result = aggregate(args.results_dir, args.suite, args.seed, args.condition, args.smoke)
    output = args.output_dir or args.results_dir / ("smoke" if args.smoke else "paper") / "summary" / args.suite
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_csv(output / "per_seed_diagnostics.csv", result["per_seed"])
    flat = []
    for group in result["groups"]:
        values = group["final_mse"] or {"n": 0, "mean": None, "sample_sd": None}
        representative = group["seed42_diagnostics"] or {}
        flat.append({"suite": group["suite"], "group": group["group"], "protocol": group["protocol"],
                     "complete": group["complete"], "n": values["n"], "mse_mean": values["mean"],
                     "mse_sample_sd": values["sample_sd"], "fit_count": group["fit_count"],
                     "seed42_random_pair_lipschitz": representative.get("random_pair_lipschitz"),
                     "seed42_directional_e1_lipschitz": representative.get("directional_e1_lipschitz"),
                     "seed42_mean_scalar_gate": representative.get("mean_final_scalar_gate"),
                     "seed42_product_upper_bound": representative.get("product_upper_bound"),
                     "seed42_max_layer_norm": representative.get("max_layer_norm")})
        flat[-1].update({"mean_" + key: value for key, value in group["diagnostic_means"].items()})
    write_csv(output / "group_summary.csv", flat)
    for suite in ["initial", "sweep", "intervention", "factorial", "slices", "auxiliary"]:
        rows = [r for r in flat if r["suite"] == suite]
        write_csv(output / ("table6.csv" if suite == "initial" else f"{suite}.csv"), rows)
    print(f"{result['complete_runs']}/{result['expected_runs']} complete runs; output: {output}")
    if result["invalid"] or (result["missing"] and not args.allow_incomplete):
        raise SystemExit("Incomplete/invalid inputs; see summary.json. Missing inputs require --allow-incomplete for a partial summary.")


if __name__ == "__main__":
    main()
