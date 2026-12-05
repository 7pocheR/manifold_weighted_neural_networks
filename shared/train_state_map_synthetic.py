"""S1q smooth synthetic regression at width D=d+2 (Appendix C.6).

The paper configuration uses d=3, sixteen square-Grassmann atoms, rank two,
AdamW, 5,000 updates, and fp64 polar projection. Loss summaries are averages
of the first and last fifty minibatch training losses, not held-out test errors.
Auxiliary targets and unconstrained controls are exposed by the CLI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F

from theory_atoms import ConstrainedResidualAtom
from state_map_stack import StateMapResidualStack, StateMapRegressionModel


# =============================================================================
# Synthetic targets
# =============================================================================

def phi_smooth(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    out[..., 0] = torch.sin(2 * math.pi * x[..., 0]) * x[..., 1] + x[..., 2]
    if x.shape[-1] >= 2:
        out[..., 1] = torch.cos(math.pi * x[..., 1]) * x[..., 0]
    if x.shape[-1] >= 3:
        out[..., 2] = x[..., 0] * x[..., 2] - 0.5 * x[..., 1]
    if x.shape[-1] > 3:
        out[..., 3:] = x[..., 3:]
    return out


def phi_sawtooth_T4(x: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Discontinuous periodic sawtooth on x[0]; auxiliary target, not Table 6. """
    out = torch.empty_like(x)
    # sawtooth: 2 * (k*x mod 1) - 1, with linear continuation
    z = x[..., 0]
    out[..., 0] = 2.0 * ((k * (z + 1) / 2) - torch.floor(k * (z + 1) / 2)) - 1.0
    if x.shape[-1] > 1:
        out[..., 1:] = x[..., 1:]
    return out


def phi_lipschitz_chain(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    out[..., 0] = F.relu(2 * x[..., 0] - 1) - F.relu(-2 * x[..., 0] - 1)
    if x.shape[-1] >= 2:
        out[..., 1] = torch.sign(x[..., 0] * x[..., 1])
    if x.shape[-1] > 2:
        out[..., 2:] = x[..., 2:]
    return out


TARGETS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "phi_smooth": phi_smooth,
    "phi_sawtooth_T4": phi_sawtooth_T4,
    "phi_lipschitz_chain": phi_lipschitz_chain,
}


# =============================================================================
# Config dataclass
# =============================================================================

@dataclass
class SyntheticConfig:
    # Task
    target: str = "phi_smooth"
    d_in: int = 3
    batch: int = 256

    # Architecture
    family: str = "grassmann_qqt"
    n_atoms: int = 16
    rank: int = 2          # for d=3, atom_dim=5, rank in (0, 5)
    use_outer_gate: bool = True
    use_inner_gate: bool = True
    use_bias: bool = True
    gate_init_s: float = 1.0
    gate_init_t: float = 1.0

    # Optimizer
    lr_real: float = 1e-3
    lr_q: float = 1e-3
    weight_decay_real: float = 0.0   # gates/biases — usually no decay
    iters: int = 5000
    seed: int = 0
    polar_every: int = 1   # apply polar projection every N steps
    polar_precision: str = "float64"
    device: str = "auto"
    fail_on_small_loss_drop: bool = False

    # Logging
    log_every: int = 100
    smooth_window: int = 50
    out: str = "runs/synthetic_default.json"


# =============================================================================
# Provenance helpers
# =============================================================================

def _git_sha() -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return sha
    except Exception:
        return "unknown"


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return bool(out)
    except Exception:
        return False


# =============================================================================
# Trainer
# =============================================================================

def train_synthetic(cfg: SyntheticConfig) -> dict:
    torch.manual_seed(cfg.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    if cfg.iters < 1 or cfg.batch < 1 or cfg.smooth_window < 1 or cfg.log_every < 1 or cfg.polar_every < 1:
        raise ValueError("Iteration, batch, smoothing and logging/projection counts must be positive")
    if cfg.target == "phi_smooth" and cfg.d_in < 3:
        raise ValueError("phi_smooth requires d_in >= 3")

    if cfg.target not in TARGETS:
        raise ValueError(f"Unknown target '{cfg.target}'. Options: {list(TARGETS)}")
    target_fn = TARGETS[cfg.target]

    # Build model: dense_unconstrained uses the same atom stack but without
    # manifold constraint; this serves as the matched-architecture control.
    model = StateMapRegressionModel(
        d_in=cfg.d_in,
        n_atoms=cfg.n_atoms,
        family=cfg.family,
        rank=cfg.rank if cfg.family in ("stiefel", "grassmann_qqt",
                                          "unconstrained_qqt",
                                          "symmetric_uvt") else None,
        gate_init_s=cfg.gate_init_s,
        gate_init_t=cfg.gate_init_t,
        bias=cfg.use_bias,
        allow_soft_stiefel=(cfg.family == "stiefel"),
        polar_precision=cfg.polar_precision,
    ).to(device)

    # Override gate flags if requested (StateMapRegressionModel always uses
    # both by default; reach into the stack to toggle). Cleaner: rebuild with
    # use_outer_gate / use_inner_gate flags propagated. Quick path:
    if not cfg.use_outer_gate or not cfg.use_inner_gate:
        # Replace each atom with one having the requested flags
        new_atoms = torch.nn.ModuleList()
        for a in model.stack.atoms:
            new_atom = ConstrainedResidualAtom(
                dim=a.dim,
                family=a.family,
                rank=a.rank if a.family in ("stiefel", "grassmann_qqt",
                                              "unconstrained_qqt",
                                              "symmetric_uvt") else None,
                use_outer_gate=cfg.use_outer_gate,
                use_inner_gate=cfg.use_inner_gate,
                bias=cfg.use_bias,
                gate_init_s=cfg.gate_init_s,
                gate_init_t=cfg.gate_init_t,
                allow_soft_stiefel=(a.family == "stiefel"),
                polar_precision=cfg.polar_precision,
            ).to(device)
            new_atoms.append(new_atom)
        model.stack.atoms = new_atoms

    real_params = list(model.stack.real_params())
    q_params = list(model.stack.constrained_params())
    n_real = sum(p.numel() for p in real_params)
    n_q = sum(p.numel() for p in q_params)

    param_groups = [
        {"params": real_params, "lr": cfg.lr_real, "weight_decay": cfg.weight_decay_real},
    ]
    if q_params:
        param_groups.append({"params": q_params, "lr": cfg.lr_q, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups)

    # Sample x uniform on [-1, 1]^d_in
    def sample_batch():
        x = torch.rand(cfg.batch, cfg.d_in, device=device) * 2 - 1
        with torch.no_grad():
            t = target_fn(x)
        return x, t

    losses: list[float] = []
    smoothed_curve: list[float] = []
    stiefel_curve: list[tuple[int, float]] = []
    smoother: deque = deque(maxlen=cfg.smooth_window)
    initial_smooth: float | None = None

    print(f"=== train_state_map_synthetic ===")
    print(f"  device: {device}")
    print(f"  target: {cfg.target}")
    print(f"  family: {cfg.family}")
    print(f"  d_in: {cfg.d_in}, atom_dim: {cfg.d_in + 2}, n_atoms: {cfg.n_atoms}, rank: {cfg.rank}")
    print(f"  gates: outer_s={cfg.use_outer_gate}, inner_t={cfg.use_inner_gate}, bias={cfg.use_bias}")
    print(f"  optimizer: AdamW lr_real={cfg.lr_real}, lr_q={cfg.lr_q}, wd={cfg.weight_decay_real}")
    print(f"  iters: {cfg.iters}, batch: {cfg.batch}, polar_every: {cfg.polar_every}")
    print(f"  param count: real={n_real:,}, constrained={n_q:,}")
    print()

    t0 = time.time()
    for step in range(cfg.iters):
        x, target = sample_batch()
        y = model(x)
        loss = F.mse_loss(y, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if cfg.family in ("stiefel", "grassmann_qqt") and (step + 1) % cfg.polar_every == 0:
            model.stack.polar_step()

        losses.append(loss.item())
        smoother.append(loss.item())

        if step + 1 == cfg.smooth_window:
            initial_smooth = sum(smoother) / len(smoother)

        if (step + 1) % cfg.log_every == 0:
            sm = sum(smoother) / len(smoother)
            smoothed_curve.append(sm)
            sv = model.stiefel_violation()
            stiefel_curve.append((step + 1, sv))
            elapsed = time.time() - t0
            it_per_sec = (step + 1) / max(elapsed, 1e-9)
            print(f"  step {step+1:6d} | loss {loss.item():.4f} | "
                  f"smooth {sm:.4f} | Stiefel {sv:.2e} | "
                  f"{it_per_sec:.0f} it/s")

    if initial_smooth is None:
        initial_smooth = sum(losses[: cfg.smooth_window]) / max(len(losses[: cfg.smooth_window]), 1)
    final_smooth = sum(smoother) / len(smoother)
    rel_drop = (initial_smooth - final_smooth) / max(initial_smooth, 1e-12)
    final_violation = model.stiefel_violation()

    elapsed = time.time() - t0
    print(f"\n=== summary ===")
    print(f"  smoothed init MSE:   {initial_smooth:.6f}")
    print(f"  smoothed final MSE:  {final_smooth:.6f}")
    print(f"  relative drop:       {rel_drop * 100:.2f}%")
    print(f"  Stiefel @ end:       {final_violation:.2e}")
    print(f"  wallclock:           {elapsed:.1f}s")

    record = {
        "config": asdict(cfg),
        "loss_curve": losses,
        "smoothed_loss_50": smoothed_curve,
        "stiefel_violation": [{"step": s, "value": v} for s, v in stiefel_curve],
        "final_metrics": {
            "smoothed_init": initial_smooth,
            "smoothed_final": final_smooth,
            "rel_drop_pct": rel_drop * 100,
            "stiefel_final": final_violation,
            "wallclock_s": elapsed,
        },
        "param_counts": {"real": n_real, "constrained": n_q},
        "provenance": {
            "git_sha": _git_sha(),
            "git_dirty": _git_dirty(),
            "torch_version": torch.__version__,
            "device": str(device),
            "argv": sys.argv,
        },
    }
    return record


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> SyntheticConfig:
    p = argparse.ArgumentParser()
    cfg = SyntheticConfig()
    # Task
    p.add_argument("--target", type=str, default=cfg.target,
                   choices=list(TARGETS.keys()))
    p.add_argument("--d-in", type=int, default=cfg.d_in)
    p.add_argument("--batch", type=int, default=cfg.batch)
    # Architecture
    p.add_argument("--family", type=str, default=cfg.family,
                   choices=["stiefel", "grassmann_qqt", "unconstrained_qqt",
                            "symmetric_uvt", "dense_unconstrained"])
    p.add_argument("--n-atoms", type=int, default=cfg.n_atoms)
    p.add_argument("--rank", type=int, default=cfg.rank)
    p.add_argument("--no-outer-gate", action="store_true")
    p.add_argument("--no-inner-gate", action="store_true")
    p.add_argument("--no-bias", action="store_true")
    p.add_argument("--gate-init-s", type=float, default=cfg.gate_init_s)
    p.add_argument("--gate-init-t", type=float, default=cfg.gate_init_t)
    # Optimizer
    p.add_argument("--lr-real", type=float, default=cfg.lr_real)
    p.add_argument("--lr-q", type=float, default=cfg.lr_q)
    p.add_argument("--weight-decay-real", type=float, default=cfg.weight_decay_real)
    p.add_argument("--iters", type=int, default=cfg.iters)
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--polar-every", type=int, default=cfg.polar_every)
    p.add_argument("--polar-precision", choices=["float32", "float64"], default=cfg.polar_precision)
    p.add_argument("--device", default=cfg.device, choices=["auto", "cpu", "cuda"])
    p.add_argument("--fail-on-small-loss-drop", action="store_true", help="Exit nonzero if final loss reduction is below 30 percent")
    # Logging
    p.add_argument("--log-every", type=int, default=cfg.log_every)
    p.add_argument("--smooth-window", type=int, default=cfg.smooth_window)
    p.add_argument("--out", type=str, default=cfg.out)

    args = p.parse_args()
    return SyntheticConfig(
        target=args.target,
        d_in=args.d_in,
        batch=args.batch,
        family=args.family,
        n_atoms=args.n_atoms,
        rank=args.rank,
        use_outer_gate=not args.no_outer_gate,
        use_inner_gate=not args.no_inner_gate,
        use_bias=not args.no_bias,
        gate_init_s=args.gate_init_s,
        gate_init_t=args.gate_init_t,
        lr_real=args.lr_real,
        lr_q=args.lr_q,
        weight_decay_real=args.weight_decay_real,
        iters=args.iters,
        seed=args.seed,
        polar_every=args.polar_every,
        polar_precision=args.polar_precision,
        device=args.device,
        fail_on_small_loss_drop=args.fail_on_small_loss_drop,
        log_every=args.log_every,
        smooth_window=args.smooth_window,
        out=args.out,
    )


def main() -> int:
    cfg = parse_args()
    record = train_synthetic(cfg)

    out_path = cfg.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"\nResults written to {out_path}")

    # Optimization outcome is distinct from successful execution; opt in to
    # enforcing a minimum improvement when using this as a training test.
    rel_drop = record["final_metrics"]["rel_drop_pct"]
    if rel_drop < 30.0:
        print(f"WARNING: loss decrease only {rel_drop:.1f}% — below 30% threshold")
        return 1 if cfg.fail_on_small_loss_drop else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
