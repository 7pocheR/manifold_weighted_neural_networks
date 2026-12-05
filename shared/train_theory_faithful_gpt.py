"""Train the nanoGPT-scale attention and MLP panels (Appendix C.5).

Consumes uint16 train.bin and val.bin token streams. Real parameters are
partitioned by module and parameter name for AdamW decay; constrained factors
receive a separate group and polar projection after each update. CUDA uses
bfloat16 by default; small CPU checks use float32. The inclusive loop preserves
20,001 updates for --max-iters 20000, followed by the final table evaluation.
Saved checkpoints correspond to the best scheduled validation evaluation and
need not correspond to the separate final evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

from model_theory_faithful import GPTTheoryConfig, TheoryFaithfulGPT


# =============================================================================
# Argparse
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Theory-faithful GPT training driver.")

    # Condition + scale
    p.add_argument("--condition", type=str, required=True,
                   choices=["B0", "B0R", "G1p", "G4", "G5",
                            "G1q", "G4q", "G5q",
                            "G1u", "G4u", "G5u",
                            "G1uv", "G4uv", "G5uv",
                            "G1qs", "G6A",
                            "G4qg", "G5qg",
                            "G6Au",
                            "G1lr", "G6Alr"])
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=2)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=50304,
                   help="Used if data dir has no meta.pkl")

    # Theorem-specific
    p.add_argument("--qk-rank", type=int, default=None,
                   help="Override default qk_rank for the condition")
    p.add_argument("--ffn-rank", type=int, default=None)
    p.add_argument("--n-atoms-per-ffn", type=int, default=8)
    p.add_argument("--gate-init-s", type=float, default=1.0)
    p.add_argument("--gate-init-t", type=float, default=1.0)
    p.add_argument("--no-bias", action="store_true",
                   help="Disable atom preactivation bias (ablation only)")
    p.add_argument("--no-inner-gate", action="store_true",
                   help="Disable atom inner gate t (ablation only)")
    p.add_argument("--no-outer-gate", action="store_true")

    # Training
    p.add_argument("--max-iters", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=6e-4)
    p.add_argument("--lr-q", type=float, default=None,
                   help="Separate LR for constrained Q params; default = learning_rate")
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-iters", type=int, default=200)
    p.add_argument("--lr-decay-iters", type=int, default=None,
                   help="Iters over which to cosine-decay; default = max-iters")
    p.add_argument("--no-decay-lr", action="store_true")
    p.add_argument("--weight-decay", type=float, default=0.1)
    # WD override for the QQ^T factor matrices Q in the BlockGrassmannMLP
    # (G6A / G6Au) and the unconstrained_qqt atom-stack family (G1u / G4u
    # / G5u). Default None preserves the prior behavior:
    #   - constrained Q (G6A / G1q / G4q / G5q etc.): WD = 0 (Stiefel-side
    #     never gets WD; manifold step handles regularization).
    #   - unconstrained Q (G6Au / G1u / G4u / G5u): WD = --weight-decay
    #     (free factor decayed like a real param, matching the prior
    #     G1u/G4u/G5u CIFAR controls).
    # Override use cases (2x2 fairness study):
    #   - G6A with --wd-q 0.1: applies WD=0.1 to the constrained Q (then
    #     polar normalizes the shrinkage out, mostly).
    #   - G6Au with --wd-q 0: applies WD=0 to the free Q (matching G6A's
    #     no-WD treatment for the clean manifold-vs-free contrast).
    p.add_argument("--wd-q", type=float, default=None,
                   help="Override WD on Q (constrained or free). None = "
                        "default behavior (constrained=0, free=weight_decay).")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0)

    # Polar
    p.add_argument("--polar-every", type=int, default=1)

    # Eval / log / IO
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="data/openwebtext")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16",
                   choices=["float32", "bfloat16", "float16"])
    p.add_argument("--compile", action="store_true",
                   help="Apply torch.compile to the model.")
    p.add_argument("--no-compile", action="store_true",
                   help="Force-disable torch.compile.")
    p.add_argument("--save-checkpoint", action="store_true",
                   help="Save best checkpoint when val loss improves.")

    return p.parse_args()


# =============================================================================
# Helpers
# =============================================================================

def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def _get_lr(it: int, warmup: int, decay_iters: int,
             lr: float, min_lr: float, decay: bool) -> float:
    if not decay:
        return lr
    if it < warmup:
        return lr * (it + 1) / warmup
    if it > decay_iters:
        return min_lr
    decay_ratio = (it - warmup) / max(decay_iters - warmup, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


def _split_real_params_with_decay(
    model: torch.nn.Module,
    real_params: list[torch.nn.Parameter],
    wd_q: float | None = None,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Param-group split by NAME and parent module type, NOT tensor rank.

    Routing only by `param.ndim` incorrectly decays 2-D `b_Q[H, D]` (per-head query bias for grassmann_qqt).
    The correct rule:
      - DECAYED:  `weight` of `nn.Linear` / `nn.Embedding`, AND
                  raw `W_Q` / `W_K` of `QKConstrainedAttention` when
                  `family == "dense_unconstrained"` (standard nanoGPT
                  decays the c_attn matrix; preserved for B0 reproducibility).
      - NODECAY:  everything else (biases incl. 2-D `b_Q`, LayerNorm
                  weight/bias, scalar gates `s`/`t`/`rho`, atom biases `b`).

    Constrained Stiefel `U` factors are in a separate group and not passed
    through this function.
    """
    # Lazy import to avoid module-load cycle at top.
    from qk_constrained_attention import QKConstrainedAttention

    real_ids = {id(p) for p in real_params}

    # Convenience: when --wd-q 0 is requested, exclude unconstrained Q
    # factors from the decayed group (so they go to nodecay → no WD).
    # This applies to ALL three sites that hold unconstrained_qqt Q
    # factors: QKConstrainedAttention, ConstrainedResidualAtom, and
    # BlockGrassmannMLP. Without this multi-site override, --wd-q 0 only
    # affected G6A/G6Au but left G1u/G4u/G5u WD-confounded.
    suppress_wd_on_uncon_q = (wd_q is not None and wd_q == 0)

    decay_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            if module.weight is not None and id(module.weight) in real_ids:
                decay_param_ids.add(id(module.weight))
        # Dense or unconstrained-projector Q/K: behave like nn.Linear weights
        # (matrix params with no Stiefel constraint, get standard nanoGPT
        # weight decay). Stiefel-storage Q/K (stiefel/grassmann_qqt) are in
        # the constrained group, not in real_params.
        if isinstance(module, QKConstrainedAttention):
            if module.family == "dense_unconstrained":
                # Standard MHA Q/K — always decayed like nn.Linear weight.
                for p in (module.W_Q, module.W_K):
                    if id(p) in real_ids:
                        decay_param_ids.add(id(p))
            elif module.family == "unconstrained_qqt":
                # Free QQ^T Q/K — decay by default; suppress when --wd-q 0.
                if not suppress_wd_on_uncon_q:
                    for p in (module.W_Q, module.W_K):
                        if id(p) in real_ids:
                            decay_param_ids.add(id(p))
            elif module.family == "symmetric_uvt":
                for p in (module.W_QU, module.W_QV, module.W_KU, module.W_KV):
                    if id(p) in real_ids:
                        decay_param_ids.add(id(p))
            elif module.family == "unconstrained_uvt":
                # Asymmetric UV^T (G1lr): U, V free; standard AdamW with WD by
                # default. Suppress decay on both factors when --wd-q 0 (mirrors
                # G1u's matched-WD treatment for fair pair comparison).
                if not suppress_wd_on_uncon_q:
                    for p in (module.W_QU, module.W_QV,
                              module.W_KU, module.W_KV):
                        if id(p) in real_ids:
                            decay_param_ids.add(id(p))
        # Same logic for atom-stack ConstrainedResidualAtom: unconstrained_qqt /
        # symmetric_uvt atoms have free factors that get standard weight decay.
        from theory_atoms import ConstrainedResidualAtom
        if isinstance(module, ConstrainedResidualAtom):
            if module.family == "unconstrained_qqt":
                if not suppress_wd_on_uncon_q:
                    for p in (module.Q_A, module.Q_B):
                        if id(p) in real_ids:
                            decay_param_ids.add(id(p))
            elif module.family == "symmetric_uvt":
                for p in (module.U_A, module.V_A, module.U_B, module.V_B):
                    if id(p) in real_ids:
                        decay_param_ids.add(id(p))
        # Same logic for BlockGrassmannMLP (G6A / G6Au): the
        # unconstrained_qqt variant's Q is in real_params (no Stiefel
        # constraint to maintain) and should be decayed like the
        # G1u/G4u/G5u atom-stack controls. The grassmann_qqt variant's Q
        # is in constrained_params (not in real_params), so this branch
        # never fires for G6A. B is intentionally left in nodecay to
        # match the G6A 828529 baseline and keep the G6A/G6Au pairing
        # clean (only Q's WD treatment differs between the two).
        # When `wd_q == 0` (override), G6Au's Q stays in nodecay to
        # match G6A's no-WD treatment for the clean manifold-vs-free
        # contrast.
        from block_grassmann_mlp import BlockGrassmannMLP
        if isinstance(module, BlockGrassmannMLP):
            if module.family == "unconstrained_qqt":
                if id(module.Q) in real_ids and not suppress_wd_on_uncon_q:
                    decay_param_ids.add(id(module.Q))
            elif module.family == "unconstrained_uvt":
                # G6Alr: U/V free, get standard AdamW WD; --wd-q 0 suppresses
                # both factors (matched-WD pair with G6Au).
                if not suppress_wd_on_uncon_q:
                    for p in (module.Q_U, module.Q_V):
                        if id(p) in real_ids:
                            decay_param_ids.add(id(p))

    decayed: list[torch.nn.Parameter] = []
    nodecay: list[torch.nn.Parameter] = []
    for p in real_params:
        if id(p) in decay_param_ids:
            decayed.append(p)
        else:
            nodecay.append(p)
    return decayed, nodecay


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    seed = args.seed
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device)
    device_type = "cuda" if device.type == "cuda" else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
               "float16": torch.float16}[args.dtype]
    autocast_ctx = (nullcontext() if device_type == "cpu"
                     else torch.amp.autocast(device_type=device_type, dtype=ptdtype))

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- vocab ----
    meta_vocab = None
    meta_path = os.path.join(args.data_dir, "meta.pkl")
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        meta_vocab = meta.get("vocab_size")
    vocab_size = meta_vocab if meta_vocab is not None else args.vocab_size

    # ---- config ----
    overrides = dict(
        block_size=args.block_size, vocab_size=vocab_size,
        n_layer=args.n_layer, n_head=args.n_head, d_model=args.d_model,
        n_atoms_per_ffn=args.n_atoms_per_ffn,
        atom_use_outer_gate=not args.no_outer_gate,
        atom_use_inner_gate=not args.no_inner_gate,
        atom_use_bias=not args.no_bias,
        atom_gate_init_s=args.gate_init_s, atom_gate_init_t=args.gate_init_t,
        dropout=args.dropout,
    )
    if args.qk_rank is not None:
        overrides["qk_rank"] = args.qk_rank
    if args.ffn_rank is not None:
        overrides["ffn_rank"] = args.ffn_rank
    cfg = GPTTheoryConfig.from_condition(args.condition, **overrides)

    # ---- model ----
    model = TheoryFaithfulGPT(cfg).to(device)

    real_params = model.real_params()
    constrained_params = model.constrained_params()
    decayed, nodecay = _split_real_params_with_decay(
        model, real_params, wd_q=args.wd_q,
    )

    # Theorem-fidelity guard: constrained Q-factors must remain fp32 storage
    # so polar projection (always fp32 internally) writes back without rounding
    # error. The forward pass autocasts these matmuls to bf16 anyway.
    bad_dtype = [(n, p.dtype) for n, p in model.named_parameters()
                  if id(p) in {id(q) for q in constrained_params}
                  and p.dtype != torch.float32]
    assert not bad_dtype, (
        f"Constrained parameters must be fp32 for theorem-faithful polar "
        f"projection. Offenders: {bad_dtype}")

    n_decayed = sum(p.numel() for p in decayed)
    n_nodecay = sum(p.numel() for p in nodecay)
    n_constrained = sum(p.numel() for p in constrained_params)
    n_total = sum(p.numel() for p in model.parameters())

    print(f"=== Theory-faithful GPT training ===")
    print(f"  condition: {args.condition}")
    print(f"  d_model: {cfg.d_model}, state_dim: {cfg.effective_state_dim}, "
          f"semantic_dim: {cfg.semantic_dim}, scratch_dim: {cfg.scratch_dim}")
    print(f"  n_layer: {cfg.n_layer}, n_head: {cfg.n_head}")
    print(f"  qk_family: {cfg.qk_family}, qk_rank: {cfg.qk_rank}")
    print(f"  ffn_type: {cfg.ffn_type}, ffn_stack_family: {cfg.ffn_stack_family}, "
          f"ffn_rank: {cfg.ffn_rank}, n_atoms_per_ffn: {cfg.n_atoms_per_ffn}")
    print(f"  block_size: {cfg.block_size}, vocab_size: {cfg.vocab_size}")
    print(f"  param counts: real_decayed={n_decayed:,}, real_nodecay={n_nodecay:,}, "
          f"constrained={n_constrained:,}, total={n_total:,}")
    print(f"  Stiefel violation @ init: {model.stiefel_violation():.2e}")
    print(f"  device: {device}, dtype: {args.dtype}")

    # ---- optimizers ----
    lr_q = args.lr_q if args.lr_q is not None else args.learning_rate
    lr_decay_iters = args.lr_decay_iters if args.lr_decay_iters is not None else args.max_iters

    fused_ok = device_type == "cuda"
    param_groups = [
        {"params": decayed, "weight_decay": args.weight_decay, "lr": args.learning_rate},
        {"params": nodecay, "weight_decay": 0.0, "lr": args.learning_rate},
    ]
    if constrained_params:
        # Constrained-Q WD: default 0 (manifold step handles regularization).
        # When --wd-q is passed, apply that WD to constrained Q as well —
        # supports the G6A-withWD cell of the 2x2 fairness study (the
        # polar projection mostly normalizes the WD shrinkage out for
        # Stiefel-locked Q, but we still want the empirical check).
        wd_constrained = args.wd_q if args.wd_q is not None else 0.0
        param_groups.append(
            {"params": constrained_params,
             "weight_decay": wd_constrained, "lr": lr_q})
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(args.beta1, args.beta2),
        fused=fused_ok,
    )
    # Save indices for LR scheduling
    real_pg_indices = list(range(len(param_groups) - (1 if constrained_params else 0)))
    q_pg_index = len(param_groups) - 1 if constrained_params else None

    scaler = torch.amp.GradScaler(enabled=(args.dtype == "float16"))

    # ---- compile ----
    do_compile = args.compile and not args.no_compile and device_type == "cuda"
    if do_compile:
        print("Compiling model with torch.compile (~1 min)...")
        model = torch.compile(model)

    # ---- data ----
    def get_batch(split: str):
        path = os.path.join(args.data_dir, f"{split}.bin")
        data = np.memmap(path, dtype=np.uint16, mode="r")
        ix = torch.randint(len(data) - cfg.block_size, (args.batch_size,))
        x = torch.stack([torch.from_numpy(data[i : i + cfg.block_size].astype(np.int64))
                          for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + cfg.block_size].astype(np.int64))
                          for i in ix])
        if device_type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device); y = y.to(device)
        return x, y

    # ---- eval ----
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                X, Y = get_batch(split)
                with autocast_ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # ---- provenance ----
    provenance = {
        "git_sha": _git_sha(),
        "torch_version": torch.__version__,
        "device": str(device),
        "dtype": args.dtype,
        "argv": sys.argv,
        "config": {
            "condition": cfg.condition,
            "block_size": cfg.block_size,
            "vocab_size": cfg.vocab_size,
            "n_layer": cfg.n_layer, "n_head": cfg.n_head,
            "d_model": cfg.d_model, "state_dim": cfg.effective_state_dim,
            "scratch_dim": cfg.scratch_dim,
            "qk_family": cfg.qk_family, "qk_rank": cfg.qk_rank,
            "ffn_type": cfg.ffn_type, "ffn_stack_family": cfg.ffn_stack_family,
            "ffn_rank": cfg.ffn_rank, "n_atoms_per_ffn": cfg.n_atoms_per_ffn,
            "use_query_bias": cfg.use_query_bias,
            "atom_use_bias": cfg.atom_use_bias,
            "atom_use_outer_gate": cfg.atom_use_outer_gate,
            "atom_use_inner_gate": cfg.atom_use_inner_gate,
            "atom_gate_init_s": cfg.atom_gate_init_s,
            "atom_gate_init_t": cfg.atom_gate_init_t,
            "dropout": cfg.dropout,
        },
        "args": vars(args),
        "param_counts": {
            "real_decayed": n_decayed,
            "real_nodecay": n_nodecay,
            "constrained": n_constrained,
            "total": n_total,
        },
    }
    with open(os.path.join(args.out_dir, "provenance.json"), "w") as f:
        json.dump(provenance, f, indent=2)

    # ---- training loop ----
    metrics: list[dict] = []
    best_val_loss = float("inf")
    iter_num = 0
    t0 = time.time()

    # Use the unwrapped model for utility methods (compile may wrap it)
    raw_model = model._orig_mod if do_compile else model

    print()
    while iter_num <= args.max_iters:
        # set LR
        lr_now = _get_lr(iter_num, args.warmup_iters, lr_decay_iters,
                          args.learning_rate, args.min_lr, not args.no_decay_lr)
        lr_q_now = _get_lr(iter_num, args.warmup_iters, lr_decay_iters,
                            lr_q, args.min_lr * (lr_q / args.learning_rate),
                            not args.no_decay_lr)
        for i in real_pg_indices:
            optimizer.param_groups[i]["lr"] = lr_now
        if q_pg_index is not None:
            optimizer.param_groups[q_pg_index]["lr"] = lr_q_now

        # eval + log
        if (iter_num % args.eval_interval == 0) and iter_num > 0:
            losses = estimate_loss()
            violation = raw_model.stiefel_violation()
            entry = {
                "iter": iter_num, "train_loss": losses["train"],
                "val_loss": losses["val"], "stiefel": violation,
                "lr": lr_now, "lr_q": lr_q_now,
                "time_s": time.time() - t0,
            }
            metrics.append(entry)
            print(f"step {iter_num}: train {losses['train']:.4f}, val "
                  f"{losses['val']:.4f}, stiefel {violation:.2e}, lr {lr_now:.2e}",
                  flush=True)
            if args.save_checkpoint and losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt = {
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                    "config": provenance["config"],
                }
                torch.save(ckpt, os.path.join(args.out_dir, "ckpt.pt"))

            with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)

        # forward + backward with grad accum
        loss_accum = 0.0
        X, Y = get_batch("train")
        for micro in range(args.grad_accum_steps):
            with autocast_ctx:
                _, loss = model(X, Y)
                loss = loss / args.grad_accum_steps
            X, Y = get_batch("train")
            scaler.scale(loss).backward()
            loss_accum += loss.item()

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            # Clip the joint global gradient over all parameter groups.
            all_clip_params = decayed + nodecay + constrained_params
            torch.nn.utils.clip_grad_norm_(all_clip_params, args.grad_clip)

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # polar projection on constrained Q
        if constrained_params and (iter_num + 1) % args.polar_every == 0:
            raw_model.polar_step()

        if iter_num % args.log_interval == 0:
            dt = (time.time() - t0)
            it_per_s = (iter_num + 1) / max(dt, 1e-9)
            # loss_accum is the average per-microbatch CE; same scale as the
            # eval-loop train/val losses. (Earlier multiplier-by-grad_accum_steps
            # was wrong: it inflated reported loss by grad_accum_steps×.)
            print(f"iter {iter_num}: loss {loss_accum:.4f}, "
                  f"{it_per_s:.2f} it/s", flush=True)

        iter_num += 1

    # final eval + write
    final_losses = estimate_loss()
    final_violation = raw_model.stiefel_violation()
    metrics.append({
        "iter": iter_num, "train_loss": final_losses["train"],
        "val_loss": final_losses["val"], "stiefel": final_violation,
        "lr": lr_now, "lr_q": lr_q_now,
        "time_s": time.time() - t0,
    })
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n=== final ===")
    print(f"  iter {iter_num}: train {final_losses['train']:.4f}, "
          f"val {final_losses['val']:.4f}, stiefel {final_violation:.2e}")
    print(f"  total time: {(time.time() - t0):.1f}s")
    print(f"  metrics written to {args.out_dir}/metrics.json")


if __name__ == "__main__":
    main()
