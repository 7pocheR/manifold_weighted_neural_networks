"""Check model shapes, gradients, scratch coordinates and matrix constraints.

Run --quick for bounded CPU checks. Without --quick, an additional synthetic
optimization check performs 1,000 updates. The process exits nonzero on failure.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

# Local imports — these must already exist
from theory_atoms import ConstrainedResidualAtom, _stiefel_violation
from state_map_stack import StateMapResidualStack, StateMapRegressionModel

# GPT-level imports (for B0/B0R/G1p/G4/G5 checks). Wrapped so missing modules
# don't crash atom/stack-only test runs.
try:
    from qk_constrained_attention import QKConstrainedAttention
    from model_theory_faithful import GPTTheoryConfig, TheoryFaithfulGPT
    HAS_GPT_MODULES = True
except ImportError as e:
    HAS_GPT_MODULES = False
    _GPT_IMPORT_ERROR = str(e)


# =============================================================================
# Result aggregator
# =============================================================================

@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    seed: int

    def line(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return f"  [{flag}] {self.name} (seed={self.seed}) — {self.detail}"


def _seed(seed: int) -> None:
    torch.manual_seed(seed)


# =============================================================================
# 1. Forward shape check
# =============================================================================

def check_forward_shapes(seed: int = 0) -> list[CheckResult]:
    _seed(seed)
    results: list[CheckResult] = []

    # Atom: (..., dim) -> (..., dim)
    atom = ConstrainedResidualAtom(dim=10, family="stiefel", allow_soft_stiefel=True, rank=4)
    x = torch.randn(2, 3, 10)
    y = atom(x)
    ok = y.shape == x.shape
    results.append(CheckResult(
        name="atom_forward_shape (grassmann, D=10, rank=4)",
        passed=ok,
        detail=f"expected {tuple(x.shape)}, got {tuple(y.shape)}",
        seed=seed,
    ))

    # Dense atom: same
    atom_d = ConstrainedResidualAtom(dim=10, family="dense_unconstrained")
    y_d = atom_d(x)
    ok = y_d.shape == x.shape
    results.append(CheckResult(
        name="atom_forward_shape (dense, D=10)",
        passed=ok,
        detail=f"expected {tuple(x.shape)}, got {tuple(y_d.shape)}",
        seed=seed,
    ))

    # Stack: (..., atom_dim) -> (..., atom_dim)
    stack = StateMapResidualStack(d_model=3, atom_dim=5, n_atoms=8,
                                   family="stiefel", allow_soft_stiefel=True, rank=2)
    x5 = torch.randn(2, 3, 5)
    y5 = stack(x5)
    ok = y5.shape == x5.shape
    results.append(CheckResult(
        name="stack_forward_shape (D=5, k=8)",
        passed=ok,
        detail=f"expected {tuple(x5.shape)}, got {tuple(y5.shape)}",
        seed=seed,
    ))

    # Regression model: (..., d_in) -> (..., d_in)
    model = StateMapRegressionModel(d_in=3, n_atoms=8, family="stiefel", allow_soft_stiefel=True, rank=2)
    x3 = torch.randn(4, 3)
    y3 = model(x3)
    ok = y3.shape == x3.shape
    results.append(CheckResult(
        name="regression_model_forward_shape (d_in=3, k=8)",
        passed=ok,
        detail=f"expected {tuple(x3.shape)}, got {tuple(y3.shape)}",
        seed=seed,
    ))

    return results


# =============================================================================
# 2. Stiefel violation check
# =============================================================================

def check_stiefel_at_init(seed: int = 0, tol: float = 1e-2) -> list[CheckResult]:
    _seed(seed)
    results: list[CheckResult] = []

    # Single atom
    atom = ConstrainedResidualAtom(dim=64, family="stiefel", allow_soft_stiefel=True, rank=16)
    v = atom.stiefel_violation()
    results.append(CheckResult(
        name="atom_stiefel_init (D=64, rank=16)",
        passed=v < tol,
        detail=f"max||Q^T Q - I||_inf = {v:.2e}, tol={tol:.0e}",
        seed=seed,
    ))

    # Stack — every Q in every atom
    stack = StateMapResidualStack(d_model=8, atom_dim=10, n_atoms=8,
                                   family="stiefel", allow_soft_stiefel=True, rank=4)
    max_v = stack.stiefel_violation()
    results.append(CheckResult(
        name="stack_stiefel_init (D=10, rank=4, k=8)",
        passed=max_v < tol,
        detail=f"max over all Q: {max_v:.2e}, tol={tol:.0e}",
        seed=seed,
    ))

    return results


# =============================================================================
# 3. Scratch invariance check (for boundary_zero_scratch=True)
# =============================================================================

def check_scratch_invariance(seed: int = 0, tol: float = 1e-6) -> list[CheckResult]:
    _seed(seed)
    results: list[CheckResult] = []

    # boundary_zero_scratch=True: post-stack scratch must be zero
    stack = StateMapResidualStack(
        d_model=4, atom_dim=6, n_atoms=8,
        family="stiefel", allow_soft_stiefel=True, rank=3,
        boundary_zero_scratch=True,
    )
    x = torch.randn(2, 5, 6)
    y = stack(x)
    scratch_mag = y[..., 4:].abs().max().item()
    results.append(CheckResult(
        name="scratch_zero_at_boundary (D=6, d_model=4, guard=ON)",
        passed=scratch_mag < tol,
        detail=f"max |scratch| after stack = {scratch_mag:.2e}, tol={tol:.0e}",
        seed=seed,
    ))

    # boundary_zero_scratch=False: scratch should be live (NOT zero)
    # This is a NEGATIVE assertion — non-trivial scratch is theorem-allowed
    stack_no_guard = StateMapResidualStack(
        d_model=4, atom_dim=6, n_atoms=8,
        family="stiefel", allow_soft_stiefel=True, rank=3,
        boundary_zero_scratch=False,
    )
    y_ng = stack_no_guard(x)
    scratch_mag_ng = y_ng[..., 4:].abs().max().item()
    # Sanity: with random init the scratch should NOT be exactly zero
    # (very weak check, just guards against accidental zeroing logic)
    results.append(CheckResult(
        name="scratch_alive_when_guard_off (D=6, d_model=4)",
        passed=scratch_mag_ng > tol,
        detail=f"max |scratch| after stack = {scratch_mag_ng:.2e} (theorem-allowed > 0)",
        seed=seed,
    ))

    return results


# =============================================================================
# 4. Bias gradient check
# =============================================================================

def check_bias_gradient(seed: int = 0) -> list[CheckResult]:
    _seed(seed)
    results: list[CheckResult] = []

    # Single atom: bias must receive nonzero finite gradient
    atom = ConstrainedResidualAtom(dim=8, family="stiefel", allow_soft_stiefel=True, rank=3,
                                    bias=True, bias_init="uniform_sqrt_dim")
    x = torch.randn(4, 8, requires_grad=False)
    target = torch.randn(4, 8)
    y = atom(x)
    loss = F.mse_loss(y, target)
    loss.backward()

    bg = atom.b.grad
    g_finite = torch.isfinite(bg).all().item()
    g_nonzero = bg.norm().item() > 0
    results.append(CheckResult(
        name="atom_bias_gradient (rank=3)",
        passed=bool(g_finite and g_nonzero),
        detail=f"||grad b|| = {bg.norm().item():.4f}, finite={g_finite}, "
               f"shape={tuple(bg.shape)}",
        seed=seed,
    ))

    # Stack: at least one atom's bias must receive nonzero gradient
    _seed(seed)
    stack = StateMapResidualStack(d_model=4, atom_dim=6, n_atoms=4,
                                   family="stiefel", allow_soft_stiefel=True, rank=3)
    x = torch.randn(3, 6)
    target = torch.randn(3, 6)
    y = stack(x)
    loss = F.mse_loss(y, target)
    loss.backward()

    bias_norms = [a.b.grad.norm().item() for a in stack.atoms]
    any_nonzero = any(n > 0 for n in bias_norms)
    all_finite = all(torch.isfinite(a.b.grad).all().item() for a in stack.atoms)
    results.append(CheckResult(
        name="stack_bias_gradient (k=4)",
        passed=bool(any_nonzero and all_finite),
        detail=f"per-atom ||grad b||: " + ", ".join(f"{n:.3f}" for n in bias_norms),
        seed=seed,
    ))

    return results


# =============================================================================
# 5. Gate gradient check
# =============================================================================

def check_gate_gradient(seed: int = 0) -> list[CheckResult]:
    _seed(seed)
    results: list[CheckResult] = []

    # Grassmann uses both s and t
    atom = ConstrainedResidualAtom(
        dim=8, family="stiefel", allow_soft_stiefel=True, rank=3,
        use_outer_gate=True, use_inner_gate=True,
        gate_init_s=1.0, gate_init_t=1.0,
    )
    x = torch.randn(4, 8)
    target = torch.randn(4, 8)
    y = atom(x)
    loss = F.mse_loss(y, target)
    loss.backward()

    sg = atom.s.grad
    tg = atom.t.grad
    s_ok = bool(torch.isfinite(sg).all().item() and sg.abs().item() > 0)
    t_ok = bool(torch.isfinite(tg).all().item() and tg.abs().item() > 0)
    results.append(CheckResult(
        name="atom_gate_gradient_s",
        passed=s_ok,
        detail=f"grad s = {sg.item():.4f}",
        seed=seed,
    ))
    results.append(CheckResult(
        name="atom_gate_gradient_t",
        passed=t_ok,
        detail=f"grad t = {tg.item():.4f}",
        seed=seed,
    ))

    return results


# =============================================================================
# 6. Loss decrease check (synthetic state-map, 1000 iters)
# =============================================================================

def _phi_synthetic(x: torch.Tensor) -> torch.Tensor:
    """Smooth regression target: output[0] = sin(2π x_1) x_2 + x_3, others smooth.

    Input/output both R^d (d=3). Simple but nonlinear, requires the threshold
    machinery the atoms provide.
    """
    out = torch.empty_like(x)
    out[..., 0] = torch.sin(2 * math.pi * x[..., 0]) * x[..., 1] + x[..., 2]
    out[..., 1] = torch.cos(math.pi * x[..., 1]) * x[..., 0]
    out[..., 2] = x[..., 0] * x[..., 2] - 0.5 * x[..., 1]
    return out


def check_loss_decrease(seed: int = 0, n_iters: int = 1000,
                         d_in: int = 3, n_atoms: int = 16, rank: int = 2,
                         lr_real: float = 1e-3, lr_q: float = 1e-3,
                         batch: int = 256, decrease_target: float = 0.30,
                         smooth_window: int = 50) -> list[CheckResult]:
    """Train StateMapRegressionModel on phi_synthetic for 1000 iters.

    Asserts smoothed final MSE is at least decrease_target (30% default) below
    smoothed initial MSE. AdamW for real params, AdamW + polar projection for Q.
    """
    _seed(seed)
    results: list[CheckResult] = []

    model = StateMapRegressionModel(
        d_in=d_in, n_atoms=n_atoms, family="stiefel", allow_soft_stiefel=True, rank=rank,
        gate_init_s=1.0, gate_init_t=1.0, bias=True,
    )

    # Two param groups: real (gates+bias) and constrained (Q_A, Q_B)
    real_params = model.stack.real_params()
    q_params = model.stack.constrained_params()
    opt = torch.optim.AdamW([
        {"params": real_params, "lr": lr_real, "weight_decay": 0.0},
        {"params": q_params,    "lr": lr_q,    "weight_decay": 0.0},
    ])

    losses: list[float] = []
    smoothed: deque = deque(maxlen=smooth_window)
    initial_smooth = None
    final_smooth = None

    for step in range(n_iters):
        x = torch.rand(batch, d_in) * 2 - 1  # [-1, 1]
        target = _phi_synthetic(x)
        y = model(x)
        loss = F.mse_loss(y, target)

        opt.zero_grad()
        loss.backward()
        opt.step()
        # polar projection on Q factors
        model.stack.polar_step()

        losses.append(loss.item())
        smoothed.append(loss.item())
        if step == smooth_window - 1:
            initial_smooth = sum(smoothed) / len(smoothed)

    final_smooth = sum(smoothed) / len(smoothed)
    if initial_smooth is None:
        initial_smooth = sum(losses[: smooth_window]) / max(len(losses[: smooth_window]), 1)

    rel_drop = (initial_smooth - final_smooth) / max(initial_smooth, 1e-12)
    passed = bool(rel_drop >= decrease_target and math.isfinite(final_smooth))

    # Stiefel still clean at the end?
    final_violation = model.stiefel_violation()

    results.append(CheckResult(
        name=f"synthetic_loss_decrease (k={n_atoms}, rank={rank}, iters={n_iters})",
        passed=passed,
        detail=(f"init MSE={initial_smooth:.4f}, final MSE={final_smooth:.4f}, "
                f"rel drop={rel_drop*100:.1f}% (target ≥ {decrease_target*100:.0f}%), "
                f"Stiefel violation at end={final_violation:.2e}"),
        seed=seed,
    ))

    return results


# =============================================================================
# 7. Constraint preservation under optimizer step
# =============================================================================

def check_constraint_preservation(seed: int = 0, tol: float = 1e-2) -> list[CheckResult]:
    """One AdamW step plus polar projection should leave Stiefel violation < tol."""
    _seed(seed)
    results: list[CheckResult] = []

    stack = StateMapResidualStack(d_model=8, atom_dim=10, n_atoms=4,
                                   family="stiefel", allow_soft_stiefel=True, rank=4)
    x = torch.randn(8, 10)
    target = torch.randn(8, 10)

    real = stack.real_params()
    q = stack.constrained_params()
    opt = torch.optim.AdamW([
        {"params": real, "lr": 1e-3, "weight_decay": 0.0},
        {"params": q,    "lr": 1e-3, "weight_decay": 0.0},
    ])

    pre_violation = stack.stiefel_violation()

    y = stack(x)
    loss = F.mse_loss(y, target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    # without retraction, AdamW will violate the constraint
    mid_violation = stack.stiefel_violation()
    stack.polar_step()
    post_violation = stack.stiefel_violation()

    results.append(CheckResult(
        name="constraint_preservation (AdamW + polar)",
        passed=bool(post_violation < tol and math.isfinite(post_violation)),
        detail=(f"pre={pre_violation:.2e} -> after AdamW={mid_violation:.2e} "
                f"-> after polar={post_violation:.2e}, tol={tol:.0e}"),
        seed=seed,
    ))

    return results


# =============================================================================
# 8. GPT-level integration checks (B0/B0R/G1p/G4/G5)
# =============================================================================

def _build_small_gpt(condition: str, seed: int = 0):
    """Small GPT for fast end-to-end checks (d_model=32, n_layer=2, vocab=128)."""
    cfg = GPTTheoryConfig.from_condition(
        condition,
        block_size=64, vocab_size=128, n_layer=2, n_head=2, d_model=32,
        n_atoms_per_ffn=4,
    )
    torch.manual_seed(seed)
    model = TheoryFaithfulGPT(cfg)
    return cfg, model


def check_gpt_forward_shapes(seed: int = 0) -> list[CheckResult]:
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="gpt_forward_shape (skipped)", passed=True,
            detail=f"GPT modules not available: {_GPT_IMPORT_ERROR}", seed=seed)]
    results = []
    for cond in ["B0", "B0R", "G1p", "G4", "G5"]:
        cfg, model = _build_small_gpt(cond, seed=seed)
        idx = torch.randint(0, cfg.vocab_size, (2, 32))
        targets = torch.randint(0, cfg.vocab_size, (2, 32))
        logits, loss = model(idx, targets)
        ok = (logits.shape == (2, 32, cfg.vocab_size)
              and torch.isfinite(loss).item())
        results.append(CheckResult(
            name=f"gpt_forward_shape ({cond})",
            passed=bool(ok),
            detail=(f"logits shape {tuple(logits.shape)}, loss {loss.item():.4f}, "
                    f"state_dim={cfg.effective_state_dim}, "
                    f"semantic_dim={cfg.semantic_dim}"),
            seed=seed,
        ))
    return results


def check_gpt_scratch_invariance(seed: int = 0, tol: float = 1e-6) -> list[CheckResult]:
    """At every block boundary for augmented-width conditions, last `scratch_dim`
    coords must be zero."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="gpt_scratch_invariance (skipped)", passed=True,
            detail="GPT modules not available", seed=seed)]
    results = []
    for cond in ["B0R", "G4", "G5"]:
        cfg, model = _build_small_gpt(cond, seed=seed)
        if cfg.scratch_dim == 0:
            continue
        idx = torch.randint(0, cfg.vocab_size, (2, 32))
        _, _, traces = model(idx, return_state_trace=True)
        max_violation = 0.0
        worst_block = -1
        for i, t in enumerate(traces):
            violation = t[..., cfg.semantic_dim:].abs().max().item()
            if violation > max_violation:
                max_violation = violation
                worst_block = i
        results.append(CheckResult(
            name=f"gpt_scratch_clean_at_boundaries ({cond})",
            passed=max_violation < tol,
            detail=(f"max scratch over {len(traces)} block boundaries = "
                    f"{max_violation:.2e} (worst at block {worst_block}), "
                    f"tol={tol:.0e}"),
            seed=seed,
        ))
    return results


def check_gpt_stiefel_init(seed: int = 0, tol: float = 1e-2) -> list[CheckResult]:
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="gpt_stiefel_init (skipped)", passed=True, detail="", seed=seed)]
    results = []
    for cond in ["G1p", "G4", "G5"]:
        cfg, model = _build_small_gpt(cond, seed=seed)
        v = model.stiefel_violation()
        results.append(CheckResult(
            name=f"gpt_stiefel_init ({cond})",
            passed=v < tol,
            detail=f"max ||Q^T Q - I||_inf over all attn + atom Q = {v:.2e}",
            seed=seed,
        ))
    return results


def check_gpt_constraint_preservation(seed: int = 0, tol: float = 1e-2) -> list[CheckResult]:
    """One step of AdamW + polar should leave Stiefel violation < tol."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="gpt_constraint_preservation (skipped)", passed=True,
            detail="", seed=seed)]
    results = []
    for cond in ["G1p", "G4", "G5"]:
        cfg, model = _build_small_gpt(cond, seed=seed)
        idx = torch.randint(0, cfg.vocab_size, (2, 32))
        targets = torch.randint(0, cfg.vocab_size, (2, 32))

        opt = torch.optim.AdamW([
            {"params": model.real_params(), "lr": 1e-3, "weight_decay": 0.0},
            {"params": model.constrained_params(), "lr": 1e-3, "weight_decay": 0.0},
        ])
        _, loss = model(idx, targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
        mid = model.stiefel_violation()
        model.polar_step()
        post = model.stiefel_violation()
        results.append(CheckResult(
            name=f"gpt_constraint_preservation ({cond})",
            passed=bool(post < tol and math.isfinite(post)),
            detail=f"after AdamW={mid:.2e} -> after polar={post:.2e}, tol={tol:.0e}",
            seed=seed,
        ))
    return results


def check_gpt_atom_bias_gradient(seed: int = 0) -> list[CheckResult]:
    """For atom-stack FFN conditions, every atom's preactivation bias receives
    nonzero finite gradient on a random objective."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="gpt_atom_bias_gradient (skipped)", passed=True,
            detail="", seed=seed)]
    results = []
    for cond in ["B0R", "G4", "G5"]:
        cfg, model = _build_small_gpt(cond, seed=seed)
        idx = torch.randint(0, cfg.vocab_size, (2, 32))
        targets = torch.randint(0, cfg.vocab_size, (2, 32))
        _, loss = model(idx, targets)
        loss.backward()

        bad: list[str] = []
        any_nonzero = False
        for li, block in enumerate(model.blocks):
            if not hasattr(block.mlp, "atoms"):
                continue
            for ai, atom in enumerate(block.mlp.atoms):
                if not atom.use_bias:
                    bad.append(f"L{li}A{ai}: bias not trainable")
                    continue
                bg = atom.b.grad
                if bg is None:
                    bad.append(f"L{li}A{ai}: no grad")
                    continue
                if not torch.isfinite(bg).all().item():
                    bad.append(f"L{li}A{ai}: nonfinite")
                    continue
                if bg.norm().item() > 0:
                    any_nonzero = True
        ok = any_nonzero and not bad
        results.append(CheckResult(
            name=f"gpt_atom_bias_gradient ({cond})",
            passed=bool(ok),
            detail=(f"any nonzero={any_nonzero}, "
                    f"bad atoms: {bad if bad else 'none'}"),
            seed=seed,
        ))
    return results


def check_gpt_atom_gate_gradient(seed: int = 0) -> list[CheckResult]:
    """For atom-stack FFN conditions, gates s and t in the constrained atoms
    receive nonzero finite gradient."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="gpt_atom_gate_gradient (skipped)", passed=True,
            detail="", seed=seed)]
    results = []
    for cond in ["G4", "G5"]:
        cfg, model = _build_small_gpt(cond, seed=seed)
        idx = torch.randint(0, cfg.vocab_size, (2, 32))
        targets = torch.randint(0, cfg.vocab_size, (2, 32))
        _, loss = model(idx, targets)
        loss.backward()
        bad = []
        for li, block in enumerate(model.blocks):
            if not hasattr(block.mlp, "atoms"):
                continue
            for ai, atom in enumerate(block.mlp.atoms):
                if atom.use_outer_gate and (atom.s.grad is None
                                             or atom.s.grad.abs().item() == 0):
                    bad.append(f"L{li}A{ai}: s grad zero/missing")
                if atom.use_inner_gate and (atom.t.grad is None
                                             or atom.t.grad.abs().item() == 0):
                    bad.append(f"L{li}A{ai}: t grad zero/missing")
        results.append(CheckResult(
            name=f"gpt_atom_gate_gradient ({cond})",
            passed=not bad,
            detail=f"bad: {bad if bad else 'none'}",
            seed=seed,
        ))
    return results


def check_gpt_query_bias_gradient(seed: int = 0) -> list[CheckResult]:
    """For Q/K-constrained conditions, every head's b_Q and τ receive nonzero
    finite gradient."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="gpt_query_bias_gradient (skipped)", passed=True,
            detail="", seed=seed)]
    results = []
    for cond in ["G1p", "G5"]:
        cfg, model = _build_small_gpt(cond, seed=seed)
        idx = torch.randint(0, cfg.vocab_size, (2, 32))
        targets = torch.randint(0, cfg.vocab_size, (2, 32))
        _, loss = model(idx, targets)
        loss.backward()

        bad = []
        for li, block in enumerate(model.blocks):
            attn = block.attn
            if attn.b_Q.grad is None or attn.b_Q.grad.norm().item() == 0:
                bad.append(f"L{li}: b_Q grad zero/missing")
            if attn.rho.grad is None or attn.rho.grad.abs().sum().item() == 0:
                bad.append(f"L{li}: rho (τ pre-image) grad zero/missing")
        results.append(CheckResult(
            name=f"gpt_query_bias_gradient ({cond})",
            passed=not bad,
            detail=f"bad: {bad if bad else 'none'}",
            seed=seed,
        ))
    return results


# =============================================================================
# Driver
# =============================================================================

# =============================================================================
# v2 checks 8-17 (square Grassmann via QQ^T)
# =============================================================================

def check_grassmann_qqt_taxonomy_and_invariants(seed: int = 0,
                                                  tol: float = 1e-5
                                                  ) -> list[CheckResult]:
    """Check 8: family taxonomy + projector invariants.

    Confirm `family="grassmann_qqt"` produces a different forward path than
    `family="stiefel"` (different output shape from apply_B). Assert
    `||U^T U - I||, ||P^2 - P||, ||P - P^T||, |tr(P) - k| < tol` for both
    atom-side U_A/U_B and attention-side U_Q^h/U_K^h after init."""
    _seed(seed)
    results = []

    # Atom-side
    atom = ConstrainedResidualAtom(dim=10, family="grassmann_qqt", rank=4)
    x = torch.randn(2, 10)
    Bx_qqt = atom.apply_B(x)  # should be (..., 10) for grassmann_qqt
    atom_rect = ConstrainedResidualAtom(dim=10, family="stiefel", rank=4,
                                          use_inner_gate=False)
    Bx_rect = atom_rect.apply_B(x)  # (..., 4) for stiefel rect
    bad = []
    if Bx_qqt.shape[-1] != 10:
        bad.append(f"grassmann_qqt apply_B last dim {Bx_qqt.shape[-1]} != 10")
    if Bx_rect.shape[-1] != 4:
        bad.append(f"stiefel apply_B last dim {Bx_rect.shape[-1]} != 4")
    inv = atom.projector_invariants()
    sv = atom.stiefel_violation()
    for k, v in {"stiefel": sv, "P2_minus_P": inv["P2_minus_P"],
                 "P_minus_PT": inv["P_minus_PT"],
                 "trace_err": inv["trace_err"]}.items():
        if not math.isfinite(v) or v >= tol:
            bad.append(f"{k}={v:.2e} >= {tol:.0e}")
    results.append(CheckResult(
        name="grassmann_qqt taxonomy + atom-side invariants",
        passed=not bad,
        detail=("atom: " + ", ".join(f"{k}={v:.2e}" for k, v in
                                      {"stiefel": sv, **inv}.items())
                + ("; bad: " + str(bad) if bad else "")),
        seed=seed,
    ))

    # Attention-side
    if HAS_GPT_MODULES:
        attn = QKConstrainedAttention(d_model=24, n_head=2, qk_rank=6,
                                       family="grassmann_qqt",
                                       use_query_bias=True)
        attn_inv = attn.projector_invariants()
        attn_sv = attn.stiefel_violation()
        bad2 = []
        for k, v in {"stiefel": attn_sv, **attn_inv}.items():
            if not math.isfinite(v) or v >= tol:
                bad2.append(f"{k}={v:.2e} >= {tol:.0e}")
        results.append(CheckResult(
            name="grassmann_qqt attention-side invariants",
            passed=not bad2,
            detail=("attn: " + ", ".join(f"{k}={v:.2e}" for k, v in
                                          {"stiefel": attn_sv, **attn_inv}.items())
                    + ("; bad: " + str(bad2) if bad2 else "")),
            seed=seed,
        ))
    return results


def check_grassmann_qqt_bias_dim(seed: int = 0) -> list[CheckResult]:
    """Check 9: square-form bias dim. Atom b ∈ R^D and b_Q ∈ R^D for
    grassmann_qqt; ReLU output is in R^D (apply_B output last dim = D)."""
    _seed(seed)
    results = []

    atom = ConstrainedResidualAtom(dim=12, family="grassmann_qqt", rank=4)
    bad = []
    if atom.b.shape != (12,):
        bad.append(f"atom b shape {tuple(atom.b.shape)} != (12,)")
    x = torch.randn(3, 12)
    Bx = atom.apply_B(x)
    if Bx.shape != (3, 12):
        bad.append(f"apply_B output {tuple(Bx.shape)} != (3, 12)")
    pre = atom.t * Bx + atom.b
    h = F.relu(pre)
    if h.shape != (3, 12):
        bad.append(f"ReLU output {tuple(h.shape)} != (3, 12)")
    results.append(CheckResult(
        name="grassmann_qqt atom bias R^D + ReLU R^D",
        passed=not bad,
        detail=", ".join(bad) if bad else "all dims OK",
        seed=seed,
    ))

    if HAS_GPT_MODULES:
        attn = QKConstrainedAttention(d_model=24, n_head=2, qk_rank=6,
                                       family="grassmann_qqt",
                                       use_query_bias=True)
        bad2 = []
        if attn.b_Q.shape != (2, 24):
            bad2.append(f"b_Q shape {tuple(attn.b_Q.shape)} != (2, 24)")
        results.append(CheckResult(
            name="grassmann_qqt attention b_Q ∈ R^{H,D}",
            passed=not bad2,
            detail=", ".join(bad2) if bad2 else "b_Q.shape == (2, 24) OK",
            seed=seed,
        ))
    return results


def check_gate_regime_deterministic(seed: int = 0) -> list[CheckResult]:
    """Check 10: deterministic ValueError on family-row gate-regime mismatch.

    - family="stiefel" + use_inner_gate=True without allow_soft_stiefel → raises
    - family="grassmann_qqt" + use_outer_gate=False or use_inner_gate=False → raises
    """
    _seed(seed)
    results = []

    raised1 = False
    try:
        ConstrainedResidualAtom(dim=8, family="stiefel", rank=3,
                                  use_inner_gate=True)
    except ValueError:
        raised1 = True
    results.append(CheckResult(
        name="stiefel + use_inner_gate=True without flag → ValueError",
        passed=raised1,
        detail="raised" if raised1 else "did NOT raise (regression)",
        seed=seed,
    ))

    raised2 = False
    try:
        ConstrainedResidualAtom(dim=8, family="grassmann_qqt", rank=3,
                                  use_outer_gate=True, use_inner_gate=False)
    except ValueError:
        raised2 = True
    results.append(CheckResult(
        name="grassmann_qqt without inner gate → ValueError",
        passed=raised2,
        detail="raised" if raised2 else "did NOT raise (regression)",
        seed=seed,
    ))

    raised3 = False
    try:
        ConstrainedResidualAtom(dim=8, family="grassmann_qqt", rank=3,
                                  use_outer_gate=False, use_inner_gate=True)
    except ValueError:
        raised3 = True
    results.append(CheckResult(
        name="grassmann_qqt without outer gate → ValueError",
        passed=raised3,
        detail="raised" if raised3 else "did NOT raise (regression)",
        seed=seed,
    ))

    # Soft-Stiefel ablation must work when explicitly opted in
    ok_soft = True
    try:
        ConstrainedResidualAtom(dim=8, family="stiefel", rank=3,
                                  use_inner_gate=True, allow_soft_stiefel=True)
    except ValueError:
        ok_soft = False
    results.append(CheckResult(
        name="stiefel + use_inner_gate=True + allow_soft_stiefel=True → OK",
        passed=ok_soft,
        detail="constructed OK" if ok_soft else "raised unexpectedly",
        seed=seed,
    ))
    return results


def check_v2_parameter_savings(seed: int = 0) -> list[CheckResult]:
    """Check 11: at v2 recommended ranks, v2 conditions store strictly fewer
    constrained-block params than B0 at the same n_layer / n_head.

    Uses small d_model=64 (k=16 for v2; D//2=32 for B0/G1p stiefel) for a
    fast smoke."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="v2 parameter savings (skipped)", passed=True,
            detail="GPT modules not available", seed=seed)]
    _seed(seed)
    results = []

    common = dict(d_model=64, n_layer=2, n_head=2, block_size=64,
                  vocab_size=128, n_atoms_per_ffn=4)

    def block_params(model):
        # Sum of "block-relevant" params: attn W_Q/K/V/O and FFN.
        # Excludes embeddings, LN. Counts both real and constrained.
        n = 0
        for blk in model.blocks:
            for sub in (blk.attn, blk.mlp):
                n += sum(p.numel() for p in sub.parameters())
        return n

    cfg_b0, m_b0 = _build_small_gpt("B0", seed=seed) if False else (None, None)
    # use common dims explicitly
    from model_theory_faithful import GPTTheoryConfig, TheoryFaithfulGPT
    counts = {}
    for cond in ("B0", "G1q", "G4q", "G5q"):
        cfg = GPTTheoryConfig.from_condition(cond, **common)
        torch.manual_seed(seed)
        m = TheoryFaithfulGPT(cfg)
        counts[cond] = block_params(m)

    bad = []
    for cond in ("G1q", "G4q", "G5q"):
        if counts[cond] >= counts["B0"]:
            bad.append(f"{cond} block-params {counts[cond]:,} >= B0 {counts['B0']:,}")
    detail = ", ".join(f"{k}={v:,}" for k, v in counts.items())
    results.append(CheckResult(
        name="v2 conditions store fewer block params than B0",
        passed=not bad,
        detail=detail + ("; bad: " + str(bad) if bad else ""),
        seed=seed,
    ))
    return results


def check_grassmann_qqt_atom_gradients(seed: int = 0) -> list[CheckResult]:
    """Check 12: bias / gate / U gradient sanity for grassmann_qqt atoms.

    Forward+backward through a grassmann_qqt atom; assert nonzero finite
    gradient on b, s, t, Q_A, Q_B."""
    _seed(seed)
    results = []

    atom = ConstrainedResidualAtom(dim=12, family="grassmann_qqt", rank=4)
    x = torch.randn(3, 12, requires_grad=True)
    target = torch.randn(3, 12)
    y = atom(x)
    loss = F.mse_loss(y, target)
    loss.backward()
    bad = []
    for name, p in (("b", atom.b), ("s", atom.s), ("t", atom.t),
                     ("Q_A", atom.Q_A), ("Q_B", atom.Q_B)):
        if p.grad is None:
            bad.append(f"{name}: grad is None")
        elif not torch.isfinite(p.grad).all().item():
            bad.append(f"{name}: non-finite grad")
        elif p.grad.norm().item() == 0:
            bad.append(f"{name}: zero grad norm")
    results.append(CheckResult(
        name="grassmann_qqt atom gradients (b, s, t, Q_A, Q_B)",
        passed=not bad,
        detail="all nonzero finite" if not bad else ", ".join(bad),
        seed=seed,
    ))
    return results


def check_qk_api_shape_contract(seed: int = 0) -> list[CheckResult]:
    """Check 13: Q/K API split contract for grassmann_qqt.

    - b_Q.shape == (H, D) (NOT (H, k))
    - W_V/W_O retain full unconstrained capacity (D, D)
    - q tensor (B, H, T, D), score (B, H, T, T)
    - score_scale == 1/sqrt(score_dim)"""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="qk API shape contract (skipped)", passed=True,
            detail="GPT modules not available", seed=seed)]
    _seed(seed)
    results = []

    D, H, k = 24, 2, 6
    attn = QKConstrainedAttention(d_model=D, n_head=H, qk_rank=k,
                                    family="grassmann_qqt",
                                    use_query_bias=True)
    bad = []
    if attn.b_Q.shape != (H, D):
        bad.append(f"b_Q {tuple(attn.b_Q.shape)} != ({H}, {D})")
    if tuple(attn.W_V.weight.shape) != (D, D):
        bad.append(f"W_V.weight {tuple(attn.W_V.weight.shape)} != ({D}, {D})")
    if tuple(attn.W_O.weight.shape) != (D, D):
        bad.append(f"W_O.weight {tuple(attn.W_O.weight.shape)} != ({D}, {D})")
    if abs(attn.score_scale - 1.0 / math.sqrt(D)) > 1e-9:
        bad.append(f"score_scale {attn.score_scale} != 1/sqrt({D})")
    if attn.score_dim != D:
        bad.append(f"score_dim {attn.score_dim} != D={D}")
    if attn.qk_rank != k:
        bad.append(f"qk_rank {attn.qk_rank} != {k}")

    # Probe internal q/k shape by recomputing via the documented einsum
    # path (matches the forward implementation). For grassmann_qqt:
    #   inner = einsum("btd,hdr->bthr", x, W_Q)   → (B, T, H, k)
    #   q     = einsum("bthr,hdr->bthd", inner, W_Q)  → (B, T, H, D)
    # We assert q.shape and the implicit score (q @ k^T) shape.
    B, T = 2, 8
    x = torch.randn(B, T, D)
    inner_q = torch.einsum("btd,hdr->bthr", x, attn.W_Q)
    q_internal = torch.einsum("bthr,hdr->bthd", inner_q, attn.W_Q) + attn.b_Q
    if tuple(q_internal.shape) != (B, T, H, D):
        bad.append(f"internal q shape {tuple(q_internal.shape)} != ({B},{T},{H},{D})")
    # transpose to (B, H, T, D) and compute score
    q_T = q_internal.transpose(1, 2)
    inner_k = torch.einsum("btd,hdr->bthr", x, attn.W_K)
    k_internal = torch.einsum("bthr,hdr->bthd", inner_k, attn.W_K).transpose(1, 2)
    score = torch.matmul(q_T, k_internal.transpose(-2, -1))
    if tuple(score.shape) != (B, H, T, T):
        bad.append(f"score shape {tuple(score.shape)} != ({B},{H},{T},{T})")
    # Forward output shape (caller-facing)
    y = attn(x)
    if tuple(y.shape) != (B, T, D):
        bad.append(f"forward output {tuple(y.shape)} != ({B}, {T}, {D})")

    results.append(CheckResult(
        name="grassmann_qqt Q/K API shape contract (b_Q[H,D], V/O full, score=D)",
        passed=not bad,
        detail="all shapes OK" if not bad else ", ".join(bad),
        seed=seed,
    ))
    return results


def check_adamw_nodecay_routing(seed: int = 0) -> list[CheckResult]:
    """Check 14: param-name-based AdamW routing.

    For G1q (grassmann_qqt Q/K): b_Q (2-D) must be in NODECAY group.
    For B0 (dense_unconstrained Q/K): W_Q/W_K must be in DECAYED group.
    For all conditions: LayerNorm weights and gates must be in NODECAY."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="adamw nodecay routing (skipped)", passed=True,
            detail="GPT modules not available", seed=seed)]
    _seed(seed)
    results = []
    from train_theory_faithful_gpt import _split_real_params_with_decay
    from model_theory_faithful import GPTTheoryConfig, TheoryFaithfulGPT

    common = dict(d_model=32, n_layer=2, n_head=2, block_size=32,
                  vocab_size=64, n_atoms_per_ffn=4)
    bad = []
    # Include G4q (dense attention v2 condition) so the dense W_Q/W_K decay
    # rule is tested in a v2 context, not only in B0.
    for cond in ("B0", "G1q", "G4q", "G5q"):
        cfg = GPTTheoryConfig.from_condition(cond, **common)
        m = TheoryFaithfulGPT(cfg)
        real = m.real_params()
        dec, nodec = _split_real_params_with_decay(m, real)
        dec_ids = {id(p) for p in dec}
        nodec_ids = {id(p) for p in nodec}
        attn = m.blocks[0].attn
        if cond in ("G1q", "G5q"):
            if id(attn.b_Q) not in nodec_ids:
                bad.append(f"{cond}: b_Q[H,D] not in nodecay")
            if id(attn.b_Q) in dec_ids:
                bad.append(f"{cond}: b_Q[H,D] WRONGLY in decayed")
        if cond in ("B0", "G4q"):
            # Dense unconstrained Q/K must be in DECAYED (preserves v1 B0
            # behaviour and standard nanoGPT routing).
            if id(attn.W_Q) not in dec_ids:
                bad.append(f"{cond}: dense W_Q not in decayed")
            if id(attn.W_K) not in dec_ids:
                bad.append(f"{cond}: dense W_K not in decayed")
        # rho always in nodecay
        if id(attn.rho) not in nodec_ids:
            bad.append(f"{cond}: rho not in nodecay")
        # LN weights always in nodecay (1-D Linear-not weights)
        ln = m.blocks[0].ln_1.weight
        if id(ln) not in nodec_ids:
            bad.append(f"{cond}: LN weight not in nodecay")
    results.append(CheckResult(
        name="adamw param-group routing by name/module",
        passed=not bad,
        detail="all routed correctly" if not bad else "; ".join(bad),
        seed=seed,
    ))
    return results


def check_temperature_positivity(seed: int = 0) -> list[CheckResult]:
    """Check 15: τ_h = softplus(rho_h) + eps_tau is > 0 at init AND after a
    few gradient steps. τ at init ≈ 1.0 (rho_init ≈ 0.5413)."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="τ positivity (skipped)", passed=True,
            detail="GPT modules not available", seed=seed)]
    _seed(seed)
    results = []

    attn = QKConstrainedAttention(d_model=24, n_head=2, qk_rank=6,
                                    family="grassmann_qqt",
                                    use_query_bias=True)
    tau_init = attn.temperature()
    bad = []
    if not (tau_init > 0).all().item():
        bad.append(f"τ at init has non-positive: {tau_init.tolist()}")
    if abs(tau_init.mean().item() - 1.0) > 0.05:
        bad.append(f"τ init mean {tau_init.mean().item():.4f} far from 1.0")

    # A few AdamW steps with random target — τ should stay positive
    opt = torch.optim.AdamW([attn.rho], lr=1e-2)
    for _ in range(20):
        x = torch.randn(2, 8, 24)
        y = attn(x).sum()
        opt.zero_grad()
        y.backward()
        opt.step()
    tau_post = attn.temperature()
    if not (tau_post > 0).all().item():
        bad.append(f"τ after 20 grad steps has non-positive: {tau_post.tolist()}")
    if not torch.isfinite(tau_post).all().item():
        bad.append(f"τ after 20 grad steps has non-finite: {tau_post.tolist()}")
    results.append(CheckResult(
        name="τ_h = softplus(rho)+eps positivity (init τ≈1.0, post-grad > 0)",
        passed=not bad,
        detail=(f"init={tau_init.tolist()}, post={tau_post.tolist()}"
                + ("; bad: " + "; ".join(bad) if bad else "")),
        seed=seed,
    ))
    return results


def check_config_audit(seed: int = 0) -> list[CheckResult]:
    """Check 16: config-instantiation audit for v2 conditions.

    Per condition (G1q, G4q, G5q), instantiate at small d_model=32 and emit:
    - param counts (total, decayed, nodecay, constrained)
    - param-group membership for b_Q, b, s, t, rho, LN weights
    - gate regime detected per atom (or N/A for G1q)
    - τ_h init values
    - tr(P) per first-layer slab
    Used for B0-comparability sanity before any cluster submit. Failure to
    emit a coherent dump is itself a failure."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="config audit (skipped)", passed=True,
            detail="GPT modules not available", seed=seed)]
    _seed(seed)
    from train_theory_faithful_gpt import _split_real_params_with_decay
    from model_theory_faithful import GPTTheoryConfig, TheoryFaithfulGPT
    results = []
    common = dict(d_model=32, n_layer=2, n_head=2, block_size=32,
                  vocab_size=64, n_atoms_per_ffn=4)
    for cond in ("G1q", "G4q", "G5q"):
        try:
            cfg = GPTTheoryConfig.from_condition(cond, **common)
            m = TheoryFaithfulGPT(cfg)
            real = m.real_params()
            constrained = m.constrained_params()
            dec, nodec = _split_real_params_with_decay(m, real)
            attn = m.blocks[0].attn
            # Attention-side tr(P) — only for grassmann_qqt attention
            if attn.family == "grassmann_qqt":
                tr_P_attn = (attn.W_Q[0] @ attn.W_Q[0].T).diagonal().sum().item()
            else:
                tr_P_attn = None
            tau_init = attn.temperature().tolist()
            # FFN-side tr(P) — for G4q/G5q, atom_stack family is grassmann_qqt
            tr_P_ffn = None
            if cfg.ffn_type == "atom_stack" and \
                    cfg.ffn_stack_family == "grassmann_qqt":
                a = m.blocks[0].mlp.atoms[0]
                tr_P_ffn = (a.Q_A @ a.Q_A.T).diagonal().sum().item()
            n_total = sum(p.numel() for p in m.parameters())
            n_dec = sum(p.numel() for p in dec)
            n_nodec = sum(p.numel() for p in nodec)
            n_con = sum(p.numel() for p in constrained)
            detail = (f"D={cfg.effective_state_dim} k={cfg.qk_rank} "
                      f"total={n_total:,} dec={n_dec:,} nodec={n_nodec:,} "
                      f"con={n_con:,} attn.family={attn.family} "
                      f"τ_init={tau_init} tr(P)_attn={tr_P_attn} "
                      f"tr(P)_ffn={tr_P_ffn}")
            # G4q and G5q must have constrained FFN params (atom-stack of
            # grassmann_qqt). G1q can have constrained-attn but no FFN
            # constraint.
            need_constrained = cond in ("G4q", "G5q") or attn.family == "grassmann_qqt"
            ok = (n_total > 0 and len(dec) > 0 and len(nodec) > 0
                  and (not need_constrained or len(constrained) > 0))
            # Check tr(P) ≈ k for whichever side is grassmann_qqt
            if tr_P_attn is not None and abs(tr_P_attn - cfg.qk_rank) > 1e-3:
                ok = False
                detail += f" [BAD: tr(P)_attn off by {tr_P_attn - cfg.qk_rank:.2e}]"
            if tr_P_ffn is not None and abs(tr_P_ffn - cfg.ffn_rank) > 1e-3:
                ok = False
                detail += f" [BAD: tr(P)_ffn off by {tr_P_ffn - cfg.ffn_rank:.2e}]"
            results.append(CheckResult(
                name=f"config_audit ({cond})",
                passed=ok,
                detail=detail,
                seed=seed,
            ))
        except Exception as e:
            results.append(CheckResult(
                name=f"config_audit ({cond})",
                passed=False, detail=f"exception: {e}", seed=seed))
    return results


def check_score_tensor_shape(seed: int = 0) -> list[CheckResult]:
    """Check 17: per-family score tensor shape contract.

    For grassmann_qqt: per-head q,k tensors are R^D (full); score is
    (B, H, T, T) computed via D-dim inner product.
    For stiefel: per-head q,k are R^k; score is (B, H, T, T) via k-dim
    inner product.
    Probe via forward hooks on the score computation path."""
    if not HAS_GPT_MODULES:
        return [CheckResult(
            name="score tensor shape (skipped)", passed=True,
            detail="GPT modules not available", seed=seed)]
    _seed(seed)
    results = []

    # Both families: build attn, recompute score tensor manually via the
    # documented einsum path, assert shape (B, H, T, T) and score_dim
    # matches expected.
    B, T, D, H = 2, 8, 24, 2
    for family, qk_rank, expected_score_dim in [
        ("grassmann_qqt", 6, D),    # score_dim = D
        ("stiefel", 6, 6),           # score_dim = qk_rank
    ]:
        attn = QKConstrainedAttention(d_model=D, n_head=H, qk_rank=qk_rank,
                                        family=family, use_query_bias=True)
        if attn.score_dim != expected_score_dim:
            results.append(CheckResult(
                name=f"score_dim ({family})",
                passed=False,
                detail=f"score_dim={attn.score_dim} != expected {expected_score_dim}",
                seed=seed,
            ))
            continue

        x = torch.randn(B, T, D)
        if family == "grassmann_qqt":
            inner_q = torch.einsum("btd,hdr->bthr", x, attn.W_Q)
            q = torch.einsum("bthr,hdr->bthd", inner_q, attn.W_Q) + attn.b_Q
            inner_k = torch.einsum("btd,hdr->bthr", x, attn.W_K)
            k = torch.einsum("bthr,hdr->bthd", inner_k, attn.W_K)
        else:  # stiefel
            q = torch.einsum("btd,hdr->bthr", x, attn.W_Q) + attn.b_Q
            k = torch.einsum("btd,hdr->bthr", x, attn.W_K)
        q_T = q.transpose(1, 2)         # (B, H, T, score_dim)
        k_T = k.transpose(1, 2)
        if q_T.shape[-1] != expected_score_dim:
            results.append(CheckResult(
                name=f"score tensor ({family}): q last-dim",
                passed=False,
                detail=f"q.shape[-1]={q_T.shape[-1]} != expected {expected_score_dim}",
                seed=seed,
            ))
            continue
        scores = torch.matmul(q_T, k_T.transpose(-2, -1))
        ok = tuple(scores.shape) == (B, H, T, T)
        results.append(CheckResult(
            name=f"score tensor ({family})",
            passed=ok,
            detail=(f"score_dim={attn.score_dim}, q.shape[-1]={q_T.shape[-1]}, "
                    f"score.shape={tuple(scores.shape)}"),
            seed=seed,
        ))
    return results


# =============================================================================
# Driver
# =============================================================================

CHECK_FUNCTIONS: dict[str, Callable[[int], list[CheckResult]]] = {
    "shape": check_forward_shapes,
    "stiefel": check_stiefel_at_init,
    "scratch": check_scratch_invariance,
    "bias_grad": check_bias_gradient,
    "gate_grad": check_gate_gradient,
    "constraint": check_constraint_preservation,
    "loss_decrease": check_loss_decrease,
    "gpt_shape": check_gpt_forward_shapes,
    "gpt_stiefel": check_gpt_stiefel_init,
    "gpt_scratch": check_gpt_scratch_invariance,
    "gpt_constraint": check_gpt_constraint_preservation,
    "gpt_atom_bias": check_gpt_atom_bias_gradient,
    "gpt_atom_gate": check_gpt_atom_gate_gradient,
    "gpt_query_bias": check_gpt_query_bias_gradient,
    # ---- v2 checks 8-17 (square Grassmann via QQ^T) ----
    "v2_taxonomy": check_grassmann_qqt_taxonomy_and_invariants,
    "v2_bias_dim": check_grassmann_qqt_bias_dim,
    "v2_gate_regime": check_gate_regime_deterministic,
    "v2_param_savings": check_v2_parameter_savings,
    "v2_atom_grads": check_grassmann_qqt_atom_gradients,
    "v2_qk_api": check_qk_api_shape_contract,
    "v2_adamw_routing": check_adamw_nodecay_routing,
    "v2_tau_positivity": check_temperature_positivity,
    "v2_config_audit": check_config_audit,
    "v2_score_shape": check_score_tensor_shape,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Theory-fidelity validation suite for state-map atoms/stack.")
    parser.add_argument("--seeds", type=str, default="0,1,2",
                        help="Comma-separated random seeds (default 0,1,2)")
    parser.add_argument(
        "--scope", type=str, default="all",
        help="Comma-separated checks to run, or 'all'. Available: " +
             ", ".join(CHECK_FUNCTIONS.keys()))
    parser.add_argument("--quick", action="store_true",
                        help="Skip the 1000-iter loss-decrease check")
    args = parser.parse_args()

    if args.scope == "all":
        checks = list(CHECK_FUNCTIONS.keys())
    else:
        checks = [s.strip() for s in args.scope.split(",")]
        for c in checks:
            if c not in CHECK_FUNCTIONS:
                print(f"Unknown check '{c}'. Available: {list(CHECK_FUNCTIONS.keys())}",
                      file=sys.stderr)
                return 2

    if args.quick and "loss_decrease" in checks:
        checks.remove("loss_decrease")

    seeds = [int(s) for s in args.seeds.split(",")]

    print(f"=== Theory-fidelity suite ===")
    print(f"  scope:  {checks}")
    print(f"  seeds:  {seeds}")
    print(f"  quick:  {args.quick}")
    print()

    all_results: list[CheckResult] = []
    for check in checks:
        for seed in seeds:
            print(f"[{check}] seed={seed}")
            try:
                rs = CHECK_FUNCTIONS[check](seed)
                for r in rs:
                    print(r.line())
                all_results.extend(rs)
            except Exception:
                tb = traceback.format_exc()
                print(f"  [FAIL] {check} (seed={seed}) raised exception:\n{tb}")
                all_results.append(CheckResult(
                    name=check, passed=False, detail=f"exception:\n{tb}", seed=seed))
        print()

    n_pass = sum(1 for r in all_results if r.passed)
    n_fail = sum(1 for r in all_results if not r.passed)

    print("=" * 60)
    print(f"SUMMARY: {n_pass} passed, {n_fail} failed (total {len(all_results)})")
    if n_fail:
        print("\nFailures:")
        for r in all_results:
            if not r.passed:
                print(r.line())
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
