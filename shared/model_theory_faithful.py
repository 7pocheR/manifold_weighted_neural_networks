"""Transformer models for the attention and MLP constraint experiments.

B0 uses dense attention and a GELU MLP. G1q/G1u/G1lr vary the Q/K factors;
G6A/G6Au/G6Alr vary the low-rank MLP factors. Additional atom-stack variants
are available for architectural checks. Embedding and language-model-head
weights are tied. Attention and MLP residual branches follow the supplied
configuration; experiment wrappers provide the paper settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from theory_atoms import ConstrainedResidualAtom
from state_map_stack import StateMapResidualStack
from qk_constrained_attention import QKConstrainedAttention
from block_grassmann_mlp import BlockGrassmannMLP


# =============================================================================
# Config
# =============================================================================

@dataclass
class GPTTheoryConfig:
    """Configuration for theory-faithful GPT.

    Use the factory `from_condition` to set sensible defaults for each
    experimental condition and override only what the user needs.
    """
    # Condition tag (B0, B0R, G1p, G4, G5)
    condition: str = "G1p"

    # Sequence + vocab
    block_size: int = 256
    vocab_size: int = 50304

    # Architecture
    n_layer: int = 6
    n_head: int = 2
    d_model: int = 384         # semantic dim
    state_dim: int | None = None   # residual stream width; None -> auto

    # QK constraint
    qk_family: str = "dense_unconstrained"
    qk_rank: int | None = None
    use_query_bias: bool = True

    # FFN type
    ffn_type: str = "gelu_mlp"  # "gelu_mlp" or "atom_stack"
    ffn_stack_family: str = "stiefel"  # "stiefel" | "grassmann_qqt" | "dense_unconstrained"
    ffn_rank: int | None = None
    n_atoms_per_ffn: int = 8
    atom_use_outer_gate: bool = True
    atom_use_inner_gate: bool = True
    atom_use_bias: bool = True
    atom_gate_init_s: float = 1.0
    atom_gate_init_t: float = 1.0
    # Atom activation: "relu" (theorem-canonical, default) or "gelu" (empirical
    # G4qg/G5qg conditions). Switching to "gelu" requires the activation-
    # substitution corollary GELU(αz)/α → ReLU(z) for theorem coverage.
    atom_activation: str = "relu"
    # If True, family="stiefel" with use_inner_gate=True is permitted (soft
    # Stiefel ablation = v1's regime). v2 grassmann_qqt path ignores this.
    # Default True for backward compat with v1 G4/G5 runs.
    allow_soft_stiefel: bool = True

    # Boundaries / dropout
    dropout: float = 0.0
    bias: bool = True

    # ---- factory ----
    @classmethod
    def from_condition(cls, condition: str, **overrides) -> "GPTTheoryConfig":
        """Sensible defaults per experimental condition.

        Applies user overrides BEFORE deriving rank/state-dim defaults so that
        e.g. `d_model=32` correctly produces `state_dim=34` (not 386 from the
        default `d_model=384`).
        """
        c = cls(condition=condition)

        # Apply non-derived overrides first (d_model, n_head, etc.).
        derived = {"state_dim", "qk_rank", "ffn_rank", "qk_family",
                   "ffn_type", "ffn_stack_family", "allow_soft_stiefel"}
        deferred = {}
        for key, val in overrides.items():
            if not hasattr(c, key):
                raise AttributeError(f"GPTTheoryConfig has no field '{key}'")
            if key in derived:
                deferred[key] = val
            else:
                setattr(c, key, val)

        # Derive defaults from (possibly overridden) d_model.
        if condition == "B0":
            c.state_dim = c.d_model
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "gelu_mlp"
        elif condition == "B0R":
            c.state_dim = c.d_model + 2
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "dense_unconstrained"
            c.ffn_rank = None
        elif condition == "G1p":
            c.state_dim = c.d_model
            c.qk_family = "stiefel"
            c.qk_rank = c.d_model // 2
            c.ffn_type = "gelu_mlp"
        elif condition == "G4":
            c.state_dim = c.d_model + 2
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "stiefel"
            c.ffn_rank = (c.d_model + 2) // 2 + 1
        elif condition == "G5":
            c.state_dim = c.d_model + 2
            c.qk_family = "stiefel"
            c.qk_rank = (c.d_model + 2) // 2 + 1
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "stiefel"
            c.ffn_rank = (c.d_model + 2) // 2 + 1
        # ---- v2 conditions (square Grassmann via QQ^T at k = D/4) ----
        # NB: gate flags (atom_use_outer_gate / atom_use_inner_gate) are NOT
        # forced here. The defaults are both True (RIH); if a user passes
        # `--no-inner-gate` for a v2 condition, the ConstrainedResidualAtom
        # constructor raises a deterministic ValueError because
        # this implementation of `family="grassmann_qqt"` requires both gates.
        elif condition == "G1q":
            # G1q: square-Grassmann Q/K at d_model, k = D/4, GELU MLP unchanged.
            #
            # G1q has NO atom stack (FFN is standard GELU MLP), so the
            # ConstrainedResidualAtom gate-regime ValueError pathway does NOT
            # apply here. atom_use_*_gate flags are silently ignored — we
            # force them True as a config invariant (no ValueError raised
            # for G1q with --no-inner-gate; the flag is unused).
            c.state_dim = c.d_model
            c.qk_family = "grassmann_qqt"
            c.qk_rank = c.d_model // 4
            c.ffn_type = "gelu_mlp"
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
        elif condition == "G4q":
            # G4q: dense unconstrained attention; FFN atom stack of grassmann_qqt
            # atoms at width d+2, k = D/4.
            c.state_dim = c.d_model + 2
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "grassmann_qqt"
            c.ffn_rank = (c.d_model + 2) // 4   # = 96 at D=384 → state=386
        elif condition == "G5q":
            # G5q: combined G1q's Q/K + G4q's FFN at d+2, both at k = D/4.
            c.state_dim = c.d_model + 2
            c.qk_family = "grassmann_qqt"
            c.qk_rank = (c.d_model + 2) // 4
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "grassmann_qqt"
            c.ffn_rank = (c.d_model + 2) // 4
        # ---- v2 controls: unconstrained UU^T (same shape as Gxq, no polar) ----
        # Isolates "manifold constraint" from "rank-k structure". If Gxu ≈ Gxq,
        # then the Stiefel constraint isn't doing the work — rank-k bilinear
        # form alone is. If Gxq < Gxu, the constraint provides genuine
        # regularization/optimization benefit.
        elif condition == "G1u":
            c.state_dim = c.d_model
            c.qk_family = "unconstrained_qqt"
            c.qk_rank = c.d_model // 4
            c.ffn_type = "gelu_mlp"
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
        elif condition == "G4u":
            c.state_dim = c.d_model + 2
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "unconstrained_qqt"
            c.ffn_rank = (c.d_model + 2) // 4
        elif condition == "G5u":
            c.state_dim = c.d_model + 2
            c.qk_family = "unconstrained_qqt"
            c.qk_rank = (c.d_model + 2) // 4
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "unconstrained_qqt"
            c.ffn_rank = (c.d_model + 2) // 4
        # ---- v2 controls: symmetric UV^T (paper C7/C8 analog, no idempotency) ----
        # W = (UV^T + VU^T)/2: symmetric, rank ≤ 2k, NOT PSD/idempotent. Free
        # U,V factors. Storage is 2× of Gxq at same k. CIFAR-10 paper showed
        # 3-4 pp gap vs QQ^T form (idempotent wins). v2 GPT-scale test.
        elif condition == "G1uv":
            c.state_dim = c.d_model
            c.qk_family = "symmetric_uvt"
            c.qk_rank = c.d_model // 4
            c.ffn_type = "gelu_mlp"
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
        elif condition == "G4uv":
            c.state_dim = c.d_model + 2
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "symmetric_uvt"
            c.ffn_rank = (c.d_model + 2) // 4
        elif condition == "G5uv":
            c.state_dim = c.d_model + 2
            c.qk_family = "symmetric_uvt"
            c.qk_rank = (c.d_model + 2) // 4
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "symmetric_uvt"
            c.ffn_rank = (c.d_model + 2) // 4
        # Single P_Q ∈ Gr(k, D) shared across heads; D-dim output split into
        # H per-head chunks of D/H each via INTERLEAVED indices (head h gets
        # rows [h, h+H, ...]). Per-head q_h ∈ R^{D/H} matches standard MHA.
        # Q+K storage 2Dk vs per-head 2HDk → 67% Q/K saving at k=D/3 (matches
        # the per-matrix saving). Score-compute T²·D/H per head (2× faster
        # than per-head grassmann_qqt at H=2).
        elif condition == "G1qs":
            # G1qs: shared-Grassmann Q/K only at d_model, GELU MLP unchanged.
            c.state_dim = c.d_model
            c.qk_family = "shared_grassmann_qqt"
            c.qk_rank = c.d_model // 4
            c.ffn_type = "gelu_mlp"
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
        # ---- v2.12 block-Grassmann GELU MLP (G6A, A-only) ----
        # Single residual GELU MLP per layer with A row-partitioned into 4
        # rank-k Grassmann blocks; B dense; per-block scalar s_i, t_i and
        # D-dim bias b_i. NOT theorem-covered — empirical rank-constrained
        elif condition == "G6A":
            c.state_dim = c.d_model
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "block_grassmann_mlp"
            c.ffn_stack_family = "grassmann_qqt"
            c.ffn_rank = c.d_model // 4
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
            c.atom_gate_init_s = 0.1
            c.atom_gate_init_t = 1.0
        # ---- v2.14 G6Au control: block low-rank QQ^T without Stiefel ----
        # Same architecture as G6A but Q is freely parameterized (no polar
        # projection). Isolates the rank-k bilinear-form effect from the
        # Stiefel constraint. Prior v2 sweep showed unconstrained_qqt beats
        # Stiefel-constrained at the atom-stack level by 0.04-0.06 nats;
        # G6Au tests whether this also holds for the parallel-block FFN.
        elif condition == "G6Au":
            c.state_dim = c.d_model
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "block_grassmann_mlp"
            c.ffn_stack_family = "unconstrained_qqt"
            c.ffn_rank = c.d_model // 4
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
            c.atom_gate_init_s = 0.1
            c.atom_gate_init_t = 1.0
        # ---- v2.20 G1lr / G6Alr controls: standard low-rank UV^T baseline ----
        # Same SHAPE as G1u / G6Au at the same rank, but W parametrized as
        # W = U V^T (asymmetric, NOT symmetric, NOT PSD) instead of
        # W = Q Q^T (symmetric PSD). 2× the params per W matrix at the same
        # rank-k. This is the standard low-rank attention/FFN baseline
        # (LoRA-style factorization) used by Linformer-/Performer-/LoRA-style
        # prior work. Tests whether the rank-k *bottleneck* alone (not the
        # PSD structure) is what drives the cross-corpus generalization
        # signal observed in G1u (v2.19 cross-corpus eval, Wikitext-103
        # Δ vs B0 = -0.045 nats).
        # Param count per W matrix at d=384, k=128:
        #   QQ^T (G1u/G6Au): D × k = 49152 params
        #   UV^T (G1lr/G6Alr): 2 × D × k = 98304 params  (2× QQ^T)
        elif condition == "G1lr":
            # Same as G1u except qk_family is asymmetric UV^T instead of QQ^T.
            # Default rank d_model//4 matches G1u; the 20K headline submit
            # script overrides via --qk-rank 128 for k=128 comparability.
            c.state_dim = c.d_model
            c.qk_family = "unconstrained_uvt"
            c.qk_rank = c.d_model // 4
            c.ffn_type = "gelu_mlp"
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
        elif condition == "G6Alr":
            # Same as G6Au except ffn_stack_family is asymmetric UV^T.
            # Default rank d_model//4 matches G6Au; submit script overrides
            # via --ffn-rank 128 for k=128 comparability.
            c.state_dim = c.d_model
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "block_grassmann_mlp"
            c.ffn_stack_family = "unconstrained_uvt"
            c.ffn_rank = c.d_model // 4
            c.atom_use_outer_gate = True
            c.atom_use_inner_gate = True
            c.atom_gate_init_s = 0.1
            c.atom_gate_init_t = 1.0
        # ---- v2.13 GELU-activation variants of G4q/G5q ----
        # Same as G4q/G5q (square-Grassmann atom stack at width d+2, k = D/4)
        # but with σ = GELU instead of σ = ReLU. Empirical activation-confound
        # These GELU settings are empirical comparisons.
        elif condition == "G4qg":
            c.state_dim = c.d_model + 2
            c.qk_family = "dense_unconstrained"
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "grassmann_qqt"
            c.ffn_rank = (c.d_model + 2) // 4
            c.atom_activation = "gelu"
        elif condition == "G5qg":
            c.state_dim = c.d_model + 2
            c.qk_family = "grassmann_qqt"
            c.qk_rank = (c.d_model + 2) // 4
            c.ffn_type = "atom_stack"
            c.ffn_stack_family = "grassmann_qqt"
            c.ffn_rank = (c.d_model + 2) // 4
            c.atom_activation = "gelu"
        else:
            raise ValueError(
                f"Unknown condition '{condition}'. Use B0, B0R, G1p, G4, G5 "
                f"(v1, rect-Stiefel), G1q/G4q/G5q (v2, square-Grassmann), "
                f"G1u/G4u/G5u (v2 controls, unconstrained UU^T), "
                f"G1uv/G4uv/G5uv (v2 controls, symmetric (UV^T+VU^T)/2), "
                f"G1qs (v2.1, shared-Grassmann split-head), "
                f"G6A (v2.12, block-Grassmann GELU MLP A-only), "
                f"G4qg/G5qg (v2.13, G4q/G5q with GELU atom activation), or "
                f"G6Au (v2.14, G6A with unconstrained UU^T — no polar), or "
                f"G1lr/G6Alr (v2.20, asymmetric UV^T low-rank baseline)."
            )

        # Now apply derived overrides (these win over the auto-defaults above).
        for key, val in deferred.items():
            setattr(c, key, val)
        return c

    @property
    def semantic_dim(self) -> int:
        return self.d_model

    @property
    def scratch_dim(self) -> int:
        sd = self.state_dim if self.state_dim is not None else self.d_model
        return sd - self.d_model

    @property
    def effective_state_dim(self) -> int:
        return self.state_dim if self.state_dim is not None else self.d_model


# =============================================================================
# Building blocks
# =============================================================================

class SemanticLayerNorm(nn.Module):
    """LayerNorm on first `semantic_dim` coords; leaves scratch coords untouched.

    LN inside the model is applied as a boundary wrapper that
    normalizes only the first `d_model` coordinates (`spec line 659-660` says
    LN is omitted from the theorem; here we apply it as a stability boundary).
    Scratch coords pass through unchanged so the (X, 0, 0) convention is
    preserved when scratch is zero.
    """
    def __init__(self, state_dim: int, semantic_dim: int,
                 eps: float = 1e-5, bias: bool = True):
        super().__init__()
        self.state_dim = state_dim
        self.semantic_dim = semantic_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(semantic_dim))
        if bias:
            self.bias_param = nn.Parameter(torch.zeros(semantic_dim))
        else:
            self.register_buffer("bias_param", torch.zeros(semantic_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sem = x[..., : self.semantic_dim]
        scratch = x[..., self.semantic_dim:]
        sem_normed = F.layer_norm(sem, (self.semantic_dim,),
                                   self.weight, self.bias_param, self.eps)
        if scratch.shape[-1] == 0:
            return sem_normed
        return torch.cat([sem_normed, scratch], dim=-1)


class StandardMLP(nn.Module):
    """Standard 4-d hidden GELU MLP for B0 / G1' (FFN type 'gelu_mlp')."""
    def __init__(self, state_dim: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.c_fc = nn.Linear(state_dim, 4 * state_dim, bias=bias)
        self.c_proj = nn.Linear(4 * state_dim, state_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class TheoryBlock(nn.Module):
    """One transformer block. Architecture switched by config."""
    def __init__(self, config: GPTTheoryConfig):
        super().__init__()
        self.config = config
        D = config.effective_state_dim
        sem = config.semantic_dim
        scratch_dim = config.scratch_dim

        # LayerNorm boundary before attention sublayer
        self.ln_1 = SemanticLayerNorm(D, sem, bias=config.bias)

        # Attention sublayer — four families:
        #   stiefel        (v1, rect):              qk_rank typically D/2; bias in R^k.
        #   grassmann_qqt  (v2, square + Stiefel):  qk_rank typically D/4; bias in R^D.
        #   unconstrained_qqt (v2 control, square): same shape as grassmann_qqt,
        #                                           NO polar (free factor).
        #   dense_unconstrained:                    per-head std init; bias in R^k.
        if config.qk_family == "stiefel":
            qk_rank = config.qk_rank or (D // 2)
            attn_family = "stiefel"
        elif config.qk_family == "grassmann_qqt":
            qk_rank = config.qk_rank or (D // 4)
            attn_family = "grassmann_qqt"
        elif config.qk_family == "unconstrained_qqt":
            qk_rank = config.qk_rank or (D // 4)
            attn_family = "unconstrained_qqt"
        elif config.qk_family == "symmetric_uvt":
            qk_rank = config.qk_rank or (D // 4)
            attn_family = "symmetric_uvt"
        elif config.qk_family == "unconstrained_uvt":
            qk_rank = config.qk_rank or (D // 4)
            attn_family = "unconstrained_uvt"
        elif config.qk_family == "shared_grassmann_qqt":
            qk_rank = config.qk_rank or (D // 4)
            attn_family = "shared_grassmann_qqt"
        elif config.qk_family == "dense_unconstrained":
            qk_rank = config.qk_rank or (D // config.n_head)
            attn_family = "dense_unconstrained"
        else:
            raise ValueError(f"Unknown qk_family '{config.qk_family}'. Use "
                              f"stiefel / grassmann_qqt / unconstrained_qqt / "
                              f"symmetric_uvt / unconstrained_uvt / "
                              f"shared_grassmann_qqt / dense_unconstrained.")
        self.attn = QKConstrainedAttention(
            d_model=D,
            n_head=config.n_head,
            qk_rank=qk_rank,
            family=attn_family,
            use_query_bias=config.use_query_bias,
            max_seq_len=config.block_size,
            dropout_p=config.dropout,
            scratch_dim=scratch_dim,
        )

        # FFN sublayer
        if config.ffn_type == "gelu_mlp":
            self.ln_2: nn.Module | None = SemanticLayerNorm(D, sem, bias=config.bias)
            self.mlp: nn.Module = StandardMLP(D, dropout=config.dropout,
                                                bias=config.bias)
            self.ffn_is_residual_sublayer = False
        elif config.ffn_type == "block_grassmann_mlp":
            # G6A / G6Au: replaces 4D-expansion GELU MLP with a sum of 4
            # parallel rank-k blocks. ffn_stack_family selects whether Q is
            # polar-projected (grassmann_qqt → G6A) or freely parameterized
            # (unconstrained_qqt → G6Au control). Pre-LN residual sublayer.
            self.ln_2 = SemanticLayerNorm(D, sem, bias=config.bias)
            ffn_rank = config.ffn_rank or (D // 4)
            block_family = (
                config.ffn_stack_family
                if config.ffn_stack_family in ("grassmann_qqt",
                                                "unconstrained_qqt",
                                                "unconstrained_uvt")
                else "grassmann_qqt"
            )
            self.mlp = BlockGrassmannMLP(
                dim=D,
                rank=ffn_rank,
                n_blocks=4,
                family=block_family,
                use_outer_gate=config.atom_use_outer_gate,
                use_inner_gate=config.atom_use_inner_gate,
                bias=config.atom_use_bias,
                gate_init_s=config.atom_gate_init_s,
                gate_init_t=config.atom_gate_init_t,
                bias_init="uniform_sqrt_dim",
                dropout=config.dropout,
            )
            self.ffn_is_residual_sublayer = False
        elif config.ffn_type == "atom_stack":
            # Stack is itself residual: each atom does x ← x + dx
            self.ln_2 = None
            ffn_rank = (config.ffn_rank
                        if config.ffn_stack_family in ("stiefel", "grassmann_qqt",
                                                          "unconstrained_qqt",
                                                          "symmetric_uvt")
                        else None)
            # For dense unconstrained atoms (B0R), scale W_A by
            # 1/sqrt(n_atoms_per_ffn * n_layer) so 48+ sequential residual
            # updates don't blow up. Grassmann atoms keep dense_write_scale=1
            # (no effect — they don't use W_A).
            dense_write_scale = (
                1.0 / math.sqrt(config.n_atoms_per_ffn * config.n_layer)
                if config.ffn_stack_family == "dense_unconstrained" else 1.0
            )
            self.mlp = StateMapResidualStack(
                d_model=sem,
                atom_dim=D,
                n_atoms=config.n_atoms_per_ffn,
                family=config.ffn_stack_family,
                rank=ffn_rank,
                boundary_zero_scratch=(scratch_dim > 0),
                gate_init_s=config.atom_gate_init_s,
                gate_init_t=config.atom_gate_init_t,
                bias=config.atom_use_bias,
                use_outer_gate=config.atom_use_outer_gate,
                use_inner_gate=config.atom_use_inner_gate,
                dense_write_scale=dense_write_scale,
                allow_soft_stiefel=config.allow_soft_stiefel,
                activation=config.atom_activation,
            )
            self.ffn_is_residual_sublayer = True
        else:
            raise ValueError(f"Unknown ffn_type '{config.ffn_type}'")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention sublayer (pre-LN residual)
        x = x + self.attn(self.ln_1(x))

        # FFN sublayer
        if self.ffn_is_residual_sublayer:
            # Stack is itself residual (sequence of x ← x + dx_i)
            # No pre-LN before the stack (LN is a boundary operation)
            x = self.mlp(x)
        else:
            # Standard pre-LN residual MLP
            x = x + self.mlp(self.ln_2(x))
        return x


# =============================================================================
# Top-level model
# =============================================================================

class TheoryFaithfulGPT(nn.Module):
    """Theory-faithful GPT for any condition in {B0, B0R, G1', G4, G5}.

    Forward args:
        idx: (B, T) int64 token IDs
        targets: (B, T) int64 next-token labels, or None
        return_state_trace: if True, also return per-block residual stream

    Returns:
        (logits, loss) where logits is (B, T, vocab_size) and loss is scalar
        cross-entropy if targets given else None.
    """

    def __init__(self, config: GPTTheoryConfig):
        super().__init__()
        self.config = config
        D = config.effective_state_dim
        sem = config.semantic_dim

        # Embeddings produce semantic state in R^{d_model}
        self.tok_emb = nn.Embedding(config.vocab_size, sem)
        self.pos_emb = nn.Embedding(config.block_size, sem)
        self.emb_drop = nn.Dropout(config.dropout)

        # Blocks operate on residual stream of width D
        self.blocks = nn.ModuleList(
            [TheoryBlock(config) for _ in range(config.n_layer)])

        # Final boundary LN before LM head
        self.ln_f = SemanticLayerNorm(D, sem, bias=config.bias)

        # LM head reads first d_model coords (outside theorem)
        # Tied weight optional: nanoGPT typically ties; we keep it untied for
        # explicit auditability, but the user can tie via post-init if desired.
        self.lm_head = nn.Linear(sem, config.vocab_size, bias=False)

        # Tie weights with token embedding (standard nanoGPT)
        self.lm_head.weight = self.tok_emb.weight

        self._init_special_inits()

    def _init_special_inits(self) -> None:
        """nanoGPT-standard init: Normal(0, 0.02) on every unique Linear and
        Embedding weight, zero biases, then residual-scale c_proj and W_O by
        1/sqrt(2*n_layer). The id()-seen-set skips tied lm_head.weight (which
        shares storage with tok_emb.weight). Constrained `nn.Parameter`
        Q-factors (Q_A, Q_B in atoms; W_Q, W_K in attention) are NOT touched
        — those keep their orthogonal initialization, which is the manifold
        init."""
        nl = self.config.n_layer
        seen: set[int] = set()
        for module in self.modules():
            if isinstance(module, nn.Linear):
                w = module.weight
                if id(w) not in seen:
                    nn.init.normal_(w, mean=0.0, std=0.02)
                    seen.add(id(w))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                w = module.weight
                if id(w) not in seen:
                    nn.init.normal_(w, mean=0.0, std=0.02)
                    seen.add(id(w))

        # Residual scaling AFTER std=0.02 base init.
        scale = 1.0 / math.sqrt(2 * nl)
        for module in self.modules():
            if isinstance(module, StandardMLP):
                module.c_proj.weight.data *= scale
            if isinstance(module, QKConstrainedAttention):
                module.W_O.weight.data *= scale

    # -------------------------------------------------------------------------

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                return_state_trace: bool = False):
        B, T = idx.shape
        assert T <= self.config.block_size, f"seq len {T} > block_size {self.config.block_size}"
        device = idx.device

        # Embedding -> semantic state
        tok = self.tok_emb(idx)                                # (B, T, sem)
        pos = self.pos_emb(torch.arange(T, device=device))     # (T, sem)
        x_sem = self.emb_drop(tok + pos)                       # (B, T, sem)

        # Pad to state_dim if augmented width
        scratch_dim = self.config.scratch_dim
        if scratch_dim > 0:
            zeros = torch.zeros(B, T, scratch_dim, device=device, dtype=x_sem.dtype)
            x = torch.cat([x_sem, zeros], dim=-1)              # (B, T, D)
        else:
            x = x_sem

        # Blocks
        traces = [x] if return_state_trace else None
        for block in self.blocks:
            x = block(x)
            if return_state_trace:
                traces.append(x)

        # Final LN, then LM head reads first d_model coords
        x = self.ln_f(x)
        sem_state = x[..., : self.config.semantic_dim]
        logits = self.lm_head(sem_state)                       # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )

        if return_state_trace:
            return logits, loss, traces
        return logits, loss

    # -------------------------------------------------------------------------
    # Parameter routing
    # -------------------------------------------------------------------------

    def constrained_params(self) -> list[nn.Parameter]:
        """All manifold-constrained Q/K factors and FFN-atom Q factors."""
        params = []
        for block in self.blocks:
            params.extend(block.attn.constrained_params())
            if hasattr(block.mlp, "constrained_params"):
                params.extend(block.mlp.constrained_params())
        return params

    def real_params(self) -> list[nn.Parameter]:
        """All real-valued parameters (embeddings, LN, biases, gates, V/O, lm_head)."""
        constrained_set = {id(p) for p in self.constrained_params()}
        return [p for p in self.parameters() if id(p) not in constrained_set]

    def stiefel_violation(self) -> float:
        """Max Stiefel violation across attn + FFN atoms."""
        v_max = 0.0
        for block in self.blocks:
            v_max = max(v_max, block.attn.stiefel_violation())
            if hasattr(block.mlp, "stiefel_violation"):
                v_max = max(v_max, block.mlp.stiefel_violation())
        return v_max

    @torch.no_grad()
    def polar_step(self) -> None:
        """Polar-project all constrained Q matrices in attention + FFN."""
        for block in self.blocks:
            block.attn.polar_step()
            if hasattr(block.mlp, "polar_step"):
                block.mlp.polar_step()

    def num_params(self) -> dict:
        """Param counts split by routing group."""
        n_real = sum(p.numel() for p in self.real_params())
        n_q = sum(p.numel() for p in self.constrained_params())
        return {"real": n_real, "constrained": n_q, "total": n_real + n_q}


# =============================================================================
# Sanity check
# =============================================================================

if __name__ == "__main__":
    print("=== TheoryFaithfulGPT sanity check ===\n")

    for cond in ["B0", "B0R", "G1p", "G4", "G5"]:
        # Smaller settings for quick check
        cfg = GPTTheoryConfig.from_condition(
            cond,
            block_size=64, vocab_size=128, n_layer=2, n_head=2,
            d_model=32,
        )
        # qk_rank and ffn_rank scale with d_model; recompute for small case
        if cfg.qk_family == "stiefel":
            cfg.qk_rank = cfg.effective_state_dim // 2
        if cfg.ffn_type == "atom_stack" and cfg.ffn_stack_family == "stiefel":
            cfg.ffn_rank = cfg.effective_state_dim // 2

        model = TheoryFaithfulGPT(cfg)
        idx = torch.randint(0, cfg.vocab_size, (2, 32))
        targets = torch.randint(0, cfg.vocab_size, (2, 32))
        logits, loss, traces = model(idx, targets, return_state_trace=True)

        print(f"--- {cond} ---")
        print(f"  state_dim={cfg.effective_state_dim}, semantic_dim={cfg.semantic_dim}, "
              f"scratch_dim={cfg.scratch_dim}")
        print(f"  qk_family={cfg.qk_family}, qk_rank={cfg.qk_rank}")
        print(f"  ffn_type={cfg.ffn_type}, ffn_stack_family={cfg.ffn_stack_family}, "
              f"ffn_rank={cfg.ffn_rank}, n_atoms={cfg.n_atoms_per_ffn}")
        print(f"  logits: {tuple(logits.shape)}, loss: {loss.item():.4f}")
        print(f"  Stiefel violation: {model.stiefel_violation():.2e}")
        counts = model.num_params()
        print(f"  Params: real={counts['real']:,}, constrained={counts['constrained']:,}, "
              f"total={counts['total']:,}")

        # Scratch should be zero at every block boundary for augmented width
        if cfg.scratch_dim > 0:
            for i, t in enumerate(traces):
                scratch = t[..., cfg.semantic_dim:].abs().max().item()
                tag = "embed" if i == 0 else f"block_{i}"
                print(f"  scratch @ {tag}: {scratch:.2e}")

        # Backward + polar
        loss.backward()
        if model.stiefel_violation() > 0:
            model.polar_step()
            print(f"  After polar step: violation={model.stiefel_violation():.2e}")
        print()
