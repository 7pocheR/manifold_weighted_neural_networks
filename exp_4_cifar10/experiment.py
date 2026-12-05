"""CIFAR-10 Table 5 configurations and reported reference values."""

COMMON = {
    "rank": 160, "width": 512, "depth": 8, "dropout": 0.05,
    "epochs": 400, "batch_size": 256, "warmup_epochs": 5,
    "grad_clip": 1.0, "wd": 0.0005,
}
FIVE_SEEDS = [11, 31, 42, 91, 137]
FOUR_SEEDS = [11, 31, 91, 137]
CONDITIONS = {
    "C0": {"projection": "none", "lr": 0.001, "factor_rank": 160, "seeds": FIVE_SEEDS, "reported_best": [58.60, 0.33], "reported_final": [58.23, 0.45]},
    "C1": {"projection": "symmetrize", "lr": 0.001, "factor_rank": 160, "seeds": FOUR_SEEDS, "reported_best": [57.89, 0.12], "reported_final": [57.50, 0.16]},
    "C2": {"projection": "stiefel", "lr": 0.001, "factor_rank": 160, "seeds": FOUR_SEEDS, "reported_best": [61.58, 0.44], "reported_final": [61.45, 0.37]},
    "C3": {"projection": "truncated_svd", "lr": 0.001, "factor_rank": 160, "seeds": FIVE_SEEDS, "failure_control": True},
    "C4": {"projection": "partial_isometry", "lr": 0.001, "factor_rank": 160, "seeds": [31, 42, 91, 137], "reported_best": [66.15, 0.33], "reported_final": [66.04, 0.28]},
    "C5": {"projection": "symmetric_lowrank", "lr": 0.001, "factor_rank": 160, "seeds": FIVE_SEEDS, "failure_control": True},
    "C6": {"projection": "full_projector", "lr": 0.001, "factor_rank": 160, "seeds": FIVE_SEEDS, "reported_best": [66.95, 0.12], "reported_final": [66.79, 0.14]},
    "C7": {"projection": "uv_sym", "lr": 0.001, "factor_rank": 160, "seeds": FIVE_SEEDS, "reported_best": [63.64, 0.24], "reported_final": [63.41, 0.32]},
    "C8": {"projection": "uv_sym", "lr": 0.002, "factor_rank": 160, "seeds": FIVE_SEEDS, "reported_best": [63.39, 0.39], "reported_final": [63.26, 0.39]},
    "C9": {"projection": "qq_stiefel", "lr": 0.001, "factor_rank": 160, "seeds": FIVE_SEEDS, "reported_best": [66.90, 0.06], "reported_final": [66.68, 0.15]},
    "C10": {"projection": "qq_stiefel", "lr": 0.002, "factor_rank": 160, "seeds": FIVE_SEEDS, "reported_best": [66.67, 0.14], "reported_final": [66.54, 0.16]},
    "C11": {"projection": "uv_sym", "lr": 0.001, "factor_rank": 80, "seeds": FOUR_SEEDS, "reported_best": [63.25, 0.20], "reported_final": [63.06, 0.32]},
    "C12": {"projection": "uv_sym", "lr": 0.002, "factor_rank": 80, "seeds": FOUR_SEEDS, "reported_best": [63.59, 0.33], "reported_final": [63.45, 0.31]},
    "C13": {"projection": "qq_free", "lr": 0.002, "factor_rank": 160, "seeds": [7, 11, 31, 42, 91, 123, 137], "reported_best": [63.42, 0.38], "reported_final": [63.28, 0.34]},
}


def cells(suite="paper", conditions=None, seed=None, smoke=False, paper_endpoints=False):
    """Enumerate selected observations; a partial C4 observation is explicit."""
    result = []
    for name, spec in CONDITIONS.items():
        if conditions and name not in conditions:
            continue
        failure = spec.get("failure_control", False)
        if not smoke and ((suite == "paper" and failure) or (suite == "failures" and not failure)):
            continue
        for current_seed in ([0] if smoke else spec["seeds"]):
            if seed is not None and current_seed != seed:
                continue
            args = dict(COMMON)
            args.update({k: spec[k] for k in ["projection", "lr", "factor_rank"]})
            args.update(condition=name, seed=current_seed)
            if name == "C4" and current_seed == 42 and not smoke and paper_endpoints:
                args["stop_after_epoch"] = 372
            if smoke:
                args.update(width=16, depth=3, rank=4, factor_rank=2 if name in ("C11", "C12") else 4,
                            epochs=2, batch_size=8, warmup_epochs=0)
            result.append({"condition": name, "seed": current_seed,
                           "failure_control": failure, "arguments": args})
    return result
