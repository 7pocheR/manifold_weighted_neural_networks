"""Multi-head attention with constrained or free Q/K factors.

Square-Grassmann Q/K operators act as Q Q^T; free symmetric and asymmetric
low-rank controls retain their stated factorization. Per-head query bias and
positive trainable temperature accompany the fixed 1/sqrt(score_dimension)
scale. V/O maps remain dense. Each constrained factor is projected in fp32
with TF32 disabled. Residual addition is performed by the containing block.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


SUPPORTED_FAMILIES = {"stiefel", "grassmann_qqt", "unconstrained_qqt",
                       "symmetric_uvt", "unconstrained_uvt",
                       "shared_grassmann_qqt",
                       "dense_unconstrained"}


@torch.no_grad()
def _polar_project_stiefel_(Q: torch.Tensor) -> None:
    """In-place polar projection for a single Stiefel matrix Q ∈ R^{D × r}.

    fp32 SVD + TF32-disabled matmul. See theory_atoms._polar_project_stiefel_
    for rationale: TF32 was the culprit in v1's 3e-4 drift; fp32-with-TF32-off
    gives ~1e-6 violation. fp64 was 5-100× slower on A100 PCIe for no
    measurable benefit at a <1e-5 constraint tolerance.
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        Q32 = Q.detach().to(torch.float32) if Q.dtype != torch.float32 else Q.detach()
        U, _, Vh = torch.linalg.svd(Q32, full_matrices=False)
        Q.copy_((U @ Vh).to(Q.dtype))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def _polar_project_stack_(Qs: torch.Tensor) -> None:
    """In-place polar projection of each (D, r) slab in Qs ∈ R^{H × D × r}."""
    H = Qs.shape[0]
    for h in range(H):
        _polar_project_stiefel_(Qs[h])


def _stiefel_violation(Q: torch.Tensor) -> float:
    """For Q of shape (..., D, r), return max ||Q^T Q - I||_inf over the leading dims.

    Computed in fp32 with TF32 disabled — honest diagnostic regardless of `Q` dtype.
    """
    with torch.no_grad():
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            Q32 = Q.detach().to(torch.float32)
            Qt_Q = Q32.transpose(-1, -2) @ Q32             # (..., r, r)
            I = torch.eye(Q32.shape[-1], device=Q32.device, dtype=Q32.dtype)
            return (Qt_Q - I).abs().max().item()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class QKConstrainedAttention(nn.Module):
    """Causal multi-head attention with constrained Q/K and required query bias.

    Three families share Stiefel storage `(n_head, d_model, qk_rank)` for
    `W_Q, W_K` but differ in the forward path:

      - "stiefel" (rect-Stiefel, v1): per-head q,k computed in R^{qk_rank}
        via `Q^T x`. Score is dot product in R^{qk_rank}. Bias `b_Q ∈ R^{qk_rank}`
        per head. Per-head V dim defaults to `qk_rank`.

      - "grassmann_qqt" (square Grassmann via Stiefel parametrization, v2): per-head
        q,k computed in R^D via `Q(Q^T x) = P x`. Score is dot product in R^D
        (NOT R^{qk_rank}). Bias `b_Q ∈ R^D` per head. Per-head V dim defaults
        to `d_model // n_head` (standard nanoGPT capacity, full D after concat).

      - "dense_unconstrained": no manifold constraint; same shape as stiefel
        for storage; per-head q,k in R^{qk_rank} (matches v1 stiefel rect).

    Polar projection acts on the Stiefel factor `W_Q[h], W_K[h]` (D × qk_rank);
    NEVER on the materialized projector P = QQ^T.

    Temperature τ_h is positive via `τ_h = softplus(rho_h) + eps_tau`. Init
    targets `τ_h ≈ 1/sqrt(score_dim)` (standard scaled-dot-product scale).

    Args:
        d_model: residual-stream width D.
        n_head: number of attention heads H.
        qk_rank: Stiefel storage rank `k` for W_Q, W_K. Same shape across
            families. For stiefel this is also the per-head head dim.
            (Backward-compat alias `q_dim` accepted; if both provided, must
            agree.)
        family: "stiefel" | "grassmann_qqt" | "dense_unconstrained".
        use_query_bias: must be True for theorem-faithful runs.
        value_dim: per-head V dim. Default: `qk_rank` for stiefel/dense
            (v1 semantic), `d_model // n_head` for grassmann_qqt
            (standard nanoGPT, full D capacity through W_V/W_O).
        eps_tau: positive shift in τ = softplus(rho) + eps_tau.
        max_seq_len: pre-built causal mask buffer length.
        dropout_p: attention dropout on softmax weights.
        scratch_dim: zero last `scratch_dim` coords of the residual update.
        q_dim: deprecated alias for qk_rank.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        qk_rank: int | None = None,
        family: str = "stiefel",
        use_query_bias: bool = True,
        value_dim: int | None = None,
        eps_tau: float = 1e-4,
        max_seq_len: int = 1024,
        dropout_p: float = 0.0,
        scratch_dim: int = 0,
        q_dim: int | None = None,
    ):
        super().__init__()
        if family not in SUPPORTED_FAMILIES:
            raise NotImplementedError(
                f"Family '{family}' not supported. Available: {SUPPORTED_FAMILIES}.")
        if not use_query_bias:
            raise ValueError(
                "use_query_bias must be True for theorem-faithful runs. "
                "spec/attention_universality_v2.tex:632-638 — query bias is load-bearing. "
                "If you really want a no-bias ablation, instantiate manually.")

        # qk_rank / q_dim alias resolution.
        if qk_rank is None and q_dim is None:
            raise ValueError("Must provide either `qk_rank` or `q_dim`.")
        if qk_rank is None:
            qk_rank = q_dim
        elif q_dim is not None and q_dim != qk_rank:
            raise ValueError(
                f"`qk_rank` ({qk_rank}) and deprecated alias `q_dim` ({q_dim}) "
                f"disagree. Pass only one, or make them match."
            )
        if qk_rank <= 0:
            raise ValueError(f"qk_rank must be > 0; got {qk_rank}")
        if qk_rank > d_model:
            raise ValueError(f"qk_rank {qk_rank} cannot exceed d_model {d_model}")

        # Per-family score_dim and default value_dim.
        if family in ("grassmann_qqt", "unconstrained_qqt", "symmetric_uvt",
                       "unconstrained_uvt"):
            # Square-form forward: q,k in R^D. grassmann_qqt = projector
            # (constraint), unconstrained_qqt = PSD rank-k (no constraint),
            # symmetric_uvt = symmetric rank ≤ 2k (no constraint, paper C7/C8
            # analog), unconstrained_uvt = asymmetric rank-k UV^T (no
            # constraint, vanilla low-rank attention baseline). All four share
            # the same score_dim = D and the per-head V dim D/H.
            score_dim = d_model
            default_value_dim = d_model // n_head
            if d_model % n_head != 0:
                raise ValueError(
                    f"family='{family}' requires d_model divisible by n_head; "
                    f"got d_model={d_model}, n_head={n_head}"
                )
            bq_dim = d_model
        elif family == "shared_grassmann_qqt":
            # Shared single Grassmann projector P_Q = W_Q W_Q^T applied to x,
            # then D-dim output split into H per-head chunks of D/H each.
            # Per-head q_h ∈ R^{D/H} matches standard MHA; score is over D/H
            # dims (NOT full D as in per-head grassmann_qqt). Storage is one
            # W_Q ∈ R^{D × k}, NOT H × D × k.
            score_dim = d_model // n_head
            default_value_dim = d_model // n_head
            if d_model % n_head != 0:
                raise ValueError(
                    f"family='{family}' requires d_model divisible by n_head; "
                    f"got d_model={d_model}, n_head={n_head}"
                )
            bq_dim = score_dim   # b_Q ∈ R^{H × D/H}, per-head bias on chunk
        else:  # stiefel (rect) or dense_unconstrained (full D×k)
            score_dim = qk_rank
            default_value_dim = qk_rank
            bq_dim = qk_rank

        self.d_model = d_model
        self.n_head = n_head
        self.qk_rank = qk_rank
        self.q_dim = qk_rank  # v1 alias kept on instance for callers reading attn.q_dim
        self.score_dim = score_dim
        self.value_dim = value_dim if value_dim is not None else default_value_dim
        self.family = family
        self.use_query_bias = use_query_bias
        self.dropout_p = dropout_p
        self.scratch_dim = scratch_dim
        self.semantic_dim = d_model - scratch_dim
        self.eps_tau = eps_tau

        # Q/K storage. Per-family layout:
        #   stiefel/grassmann_qqt/unconstrained_qqt/dense: single (H, D, k)
        #     per Q and K (per-head independent factors).
        #   symmetric_uvt: two (H, D, k) factors per Q (and per K).
        #   shared_grassmann_qqt: ONE (D, k) factor per Q and K (no head dim).
        if family == "shared_grassmann_qqt":
            # Single shared Stiefel factor for Q and K. Output is split into
            # H per-head chunks via interleaved indices (head h gets
            # rows [h, h+H, h+2H, ...]) to ensure energy balance under
            # random orthogonal init.
            self.W_Q = nn.Parameter(torch.empty(d_model, qk_rank))
            self.W_K = nn.Parameter(torch.empty(d_model, qk_rank))
            nn.init.orthogonal_(self.W_Q)
            nn.init.orthogonal_(self.W_K)
            # Interleaved head indices: head_idx[h] = [h, h+H, ..., h+(D/H-1)*H]
            head_idx = torch.stack([
                torch.arange(h, d_model, n_head) for h in range(n_head)
            ])  # shape (H, D/H)
            self.register_buffer("head_idx", head_idx, persistent=False)
        elif family not in ("symmetric_uvt", "unconstrained_uvt"):
            self.W_Q = nn.Parameter(torch.empty(n_head, d_model, qk_rank))
            self.W_K = nn.Parameter(torch.empty(n_head, d_model, qk_rank))
            if family in ("stiefel", "grassmann_qqt", "unconstrained_qqt"):
                for h in range(n_head):
                    nn.init.orthogonal_(self.W_Q.data[h])
                    nn.init.orthogonal_(self.W_K.data[h])
            else:  # dense_unconstrained
                for h in range(n_head):
                    nn.init.normal_(self.W_Q.data[h], std=1.0 / math.sqrt(d_model))
                    nn.init.normal_(self.W_K.data[h], std=1.0 / math.sqrt(d_model))
        else:
            # symmetric_uvt: W_Q^h = (U V^T + V U^T)/2 (symmetric, NOT PSD).
            # unconstrained_uvt: W_Q^h = U V^T (asymmetric, NOT PSD, NOT symmetric).
            # Both use two D×k factors per W_Q (and per W_K) — 2× the params of
            # the QQ^T families at the same rank. The G1uv/G6Auv UV^T baseline.
            self.W_QU = nn.Parameter(torch.empty(n_head, d_model, qk_rank))
            self.W_QV = nn.Parameter(torch.empty(n_head, d_model, qk_rank))
            self.W_KU = nn.Parameter(torch.empty(n_head, d_model, qk_rank))
            self.W_KV = nn.Parameter(torch.empty(n_head, d_model, qk_rank))
            for h in range(n_head):
                nn.init.orthogonal_(self.W_QU.data[h])
                nn.init.orthogonal_(self.W_QV.data[h])
                nn.init.orthogonal_(self.W_KU.data[h])
                nn.init.orthogonal_(self.W_KV.data[h])

        # Per-head query bias b_Q. Dimension depends on family.
        self.b_Q = nn.Parameter(torch.zeros(n_head, bq_dim))
        if use_query_bias:
            bound = 1.0 / math.sqrt(bq_dim)
            nn.init.uniform_(self.b_Q, -bound, bound)

        # Per-head temperature: τ_h = softplus(rho_h) + eps_tau, init targets
        # τ_h ≈ 1.0 (rho_init ≈ 0.5413, since softplus(0.5413) ≈ 1.0). The
        # fixed score_scale = 1/sqrt(score_dim) below provides the standard
        # dimensional scaling; τ_h is the learnable per-head multiplier on
        # top, which AdamW can move freely around 1.0.
        rho_init_target_tau = 1.0
        rho_init = math.log(math.expm1(max(rho_init_target_tau - eps_tau, 1e-6)))
        self.rho = nn.Parameter(torch.full((n_head,), rho_init))
        # Fixed scaling factor applied to the score in forward.
        self.score_scale = 1.0 / math.sqrt(self.score_dim)

        # V: unconstrained per-head linear, fused into one matrix.
        # Output is n_head * value_dim. For grassmann_qqt with default
        # value_dim = D//H, total V output is D = full unconstrained capacity.
        self.W_V = nn.Linear(d_model, n_head * self.value_dim, bias=True)
        # O: unconstrained, projects concatenated heads back to d_model.
        self.W_O = nn.Linear(n_head * self.value_dim, d_model, bias=True)

        # Causal mask buffer (max_seq_len x max_seq_len)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

        # Scratch-clean V mask (if scratch_dim > 0): zero out last scratch_dim
        # output dimensions of the *attention residual update* (i.e., O's output).
        # The simplest way: register a buffer mask applied to the residual update.
        if scratch_dim > 0:
            scratch_clean_mask = torch.cat([
                torch.ones(self.semantic_dim),
                torch.zeros(scratch_dim),
            ])
            self.register_buffer("scratch_clean_mask", scratch_clean_mask,
                                  persistent=False)
        else:
            self.scratch_clean_mask = None

    # -------------------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Q/K-constrained causal attention.

        x: (B, T, d_model)
        returns: (B, T, d_model) — RESIDUAL UPDATE only (caller adds to x).

        Per-family forward path:
          - stiefel / dense_unconstrained: q,k computed in R^{qk_rank} via Q^T x.
            Score is (B, H, T, T) from a qk_rank-dim inner product.
          - grassmann_qqt: q,k computed in R^D via Q(Q^T x). Score is
            (B, H, T, T) from a D-dim inner product (NOT D/H).

        We return the update so the caller controls residual addition and any
        scratch-clean post-processing.
        """
        B, T, D = x.shape
        H = self.n_head
        v_dim = self.value_dim

        if self.family == "shared_grassmann_qqt":
            # Single shared P_Q · x (and P_K · x) computed once, then sliced
            # into per-head chunks via interleaved head_idx.
            # x: (B, T, D). W_Q: (D, k).
            inner_q = torch.einsum("btd,dr->btr", x, self.W_Q)         # (B, T, k)
            q_full = torch.einsum("btr,dr->btd", inner_q, self.W_Q)    # (B, T, D)
            inner_k = torch.einsum("btd,dr->btr", x, self.W_K)
            k_full = torch.einsum("btr,dr->btd", inner_k, self.W_K)
            # Slice to per-head chunks via interleaved indices.
            # head_idx: (H, D/H); q_full[..., head_idx] → (B, T, H, D/H)
            q = q_full[..., self.head_idx]
            k = k_full[..., self.head_idx]
            # Add per-head query bias b_Q ∈ R^{H, D/H}; broadcast over B, T.
            q = q + self.b_Q                                            # (B,T,H,D/H) + (H,D/H)
            # Transpose to (B, H, T, D/H)
            q = q.transpose(1, 2).contiguous()
            k = k.transpose(1, 2).contiguous()
        elif self.family in ("grassmann_qqt", "unconstrained_qqt"):
            # x: (B, T, D), W_Q: (H, D, k)
            # Square-form: q = W (W^T x), k similarly. For grassmann_qqt this
            # is the projector P_Q = W W^T applied with W on Stiefel; for
            # unconstrained_qqt the same path with W free (drifts off Stiefel).
            inner_q = torch.einsum("btd,hdr->bthr", x, self.W_Q)        # (B,T,H,k)
            inner_k = torch.einsum("btd,hdr->bthr", x, self.W_K)
            q = torch.einsum("bthr,hdr->bthd", inner_q, self.W_Q)       # (B,T,H,D)
            k = torch.einsum("bthr,hdr->bthd", inner_k, self.W_K)
            # Add per-head query bias b_Q ∈ R^{H,D}; broadcast over B,T.
            q = q + self.b_Q                                              # (B,T,H,D) + (H,D)
            # Transpose to (B, H, T, D)
            q = q.transpose(1, 2).contiguous()
            k = k.transpose(1, 2).contiguous()
        elif self.family == "symmetric_uvt":
            # W_Q^h = (W_QU^h W_QV^{h,T} + W_QV^h W_QU^{h,T}) / 2 applied to x.
            # Lazy: (W_QU (W_QV^T x) + W_QV (W_QU^T x)) / 2.
            uv_q = torch.einsum("btd,hdr->bthr", x, self.W_QV)
            uv_q = torch.einsum("bthr,hdr->bthd", uv_q, self.W_QU)
            vu_q = torch.einsum("btd,hdr->bthr", x, self.W_QU)
            vu_q = torch.einsum("bthr,hdr->bthd", vu_q, self.W_QV)
            q = 0.5 * (uv_q + vu_q) + self.b_Q
            uv_k = torch.einsum("btd,hdr->bthr", x, self.W_KV)
            uv_k = torch.einsum("bthr,hdr->bthd", uv_k, self.W_KU)
            vu_k = torch.einsum("btd,hdr->bthr", x, self.W_KU)
            vu_k = torch.einsum("bthr,hdr->bthd", vu_k, self.W_KV)
            k = 0.5 * (uv_k + vu_k)
            q = q.transpose(1, 2).contiguous()
            k = k.transpose(1, 2).contiguous()
        elif self.family == "unconstrained_uvt":
            # W_Q^h = W_QU (W_QV)^T applied to x: q = (W_QU W_QV^T) x.
            # Same matmul chain as QQ^T (x → V^T → U), but U ≠ V (asymmetric).
            # 2× params of unconstrained_qqt at the same rank-k bottleneck.
            inner_q = torch.einsum("btd,hdr->bthr", x, self.W_QV)  # V^T x
            q = torch.einsum("bthr,hdr->bthd", inner_q, self.W_QU)  # U (V^T x)
            inner_k = torch.einsum("btd,hdr->bthr", x, self.W_KV)
            k = torch.einsum("bthr,hdr->bthd", inner_k, self.W_KU)
            q = q + self.b_Q
            q = q.transpose(1, 2).contiguous()
            k = k.transpose(1, 2).contiguous()
        else:
            # stiefel / dense_unconstrained: q,k in R^{qk_rank}
            q = torch.einsum("btd,hdr->bthr", x, self.W_Q) + self.b_Q   # (B,T,H,k)
            k = torch.einsum("btd,hdr->bthr", x, self.W_K)
            q = q.transpose(1, 2).contiguous()                           # (B,H,T,k)
            k = k.transpose(1, 2).contiguous()

        # V: (B, T, H * value_dim) -> (B, H, T, value_dim)
        v = self.W_V(x).view(B, T, H, v_dim).transpose(1, 2).contiguous()

        # Score = q @ k^T scaled by (fixed score_scale) × (learnable τ_h).
        #   score_scale = 1/sqrt(score_dim) (dimensional, fixed)
        #   τ_h = softplus(rho_h) + eps_tau (learnable, init ≈ 1.0, positive)
        # Effective per-head multiplier: score_scale · τ_h.
        tau = (F.softplus(self.rho) + self.eps_tau).view(1, H, 1, 1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.score_scale * tau)

        # Causal mask: only attend to earlier positions
        mask = self.causal_mask[:T, :T]
        scores = scores.masked_fill(~mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        if self.dropout_p > 0:
            attn = F.dropout(attn, p=self.dropout_p, training=self.training)

        # Apply attention to V: (B, H, T, T) @ (B, H, T, v_dim) -> (B, H, T, v_dim)
        out_h = torch.matmul(attn, v)
        # Concat heads: (B, T, H * v_dim)
        out_concat = out_h.transpose(1, 2).contiguous().view(B, T, H * v_dim)
        # Project back to d_model
        out = self.W_O(out_concat)                              # (B, T, D)

        # Scratch-clean: zero out scratch coordinates of the residual update
        if self.scratch_clean_mask is not None:
            out = out * self.scratch_clean_mask

        return out

    # -------------------------------------------------------------------------
    # Constraint maintenance
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def polar_step(self) -> None:
        """Polar-project W_Q and W_K for every head onto Stiefel.

        Acts on the Stiefel factor `W_Q[h], W_K[h]` (D × qk_rank).
        NEVER on the materialized projector P = Q Q^T.
        Same code path for stiefel and grassmann_qqt — storage is identical;
        only the forward pass differs.
        """
        if self.family in ("stiefel", "grassmann_qqt"):
            _polar_project_stack_(self.W_Q.data)
            _polar_project_stack_(self.W_K.data)
        elif self.family == "shared_grassmann_qqt":
            # Single (D, k) Stiefel factor per Q/K; project directly.
            _polar_project_stiefel_(self.W_Q.data)
            _polar_project_stiefel_(self.W_K.data)

    def stiefel_violation(self) -> float:
        """Max Stiefel violation across all heads of W_Q, W_K."""
        if self.family in ("stiefel", "grassmann_qqt"):
            return max(_stiefel_violation(self.W_Q),
                       _stiefel_violation(self.W_K))
        if self.family == "shared_grassmann_qqt":
            return max(_stiefel_violation(self.W_Q),
                       _stiefel_violation(self.W_K))
        return 0.0

    def projector_invariants(self) -> dict:
        """Max ||P^2 - P||_F, ||P - P^T||_F, |tr(P) - k| diagnostics.

        - grassmann_qqt: per-head, materialize H × P then max-reduce.
        - shared_grassmann_qqt: single P (no per-head loop).
        - other families: return zeros.

        fp64 SVD recovery; bounded by fp32 init noise floor (~1e-6 at D=384).
        """
        if self.family not in ("grassmann_qqt", "shared_grassmann_qqt"):
            return {"P2_minus_P": 0.0, "P_minus_PT": 0.0, "trace_err": 0.0}
        with torch.no_grad():
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                p2_max = 0.0
                pt_max = 0.0
                tr_max = 0.0
                # Iterate over W_Q and W_K. For per-head form, also iterate
                # over heads. For shared form, single (D, k) matrix per
                # Q/K (no head loop).
                if self.family == "grassmann_qqt":
                    slabs = [(W[h], self.qk_rank)
                              for W in (self.W_Q, self.W_K)
                              for h in range(self.n_head)]
                else:  # shared_grassmann_qqt
                    slabs = [(self.W_Q, self.qk_rank),
                             (self.W_K, self.qk_rank)]
                for slab, target_rank in slabs:
                    Q64 = slab.detach().to(torch.float64)
                    P = Q64 @ Q64.T
                    p2_max = max(p2_max, (P @ P - P).norm().item())
                    pt_max = max(pt_max, (P - P.T).norm().item())
                    tr_max = max(tr_max,
                                  abs(P.diagonal().sum().item() - target_rank))
                return {"P2_minus_P": p2_max, "P_minus_PT": pt_max,
                        "trace_err": tr_max}
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # -------------------------------------------------------------------------
    # Parameter routing
    # -------------------------------------------------------------------------

    def constrained_params(self) -> list[nn.Parameter]:
        """Manifold-constrained parameters.

        - stiefel / grassmann_qqt: per-head W_Q/W_K with H-dim
        - shared_grassmann_qqt: single shared W_Q/W_K (D, k)
        - unconstrained_qqt / symmetric_uvt / dense_unconstrained: no
          constraint; matrices live in real_params() instead.
        """
        if self.family in ("stiefel", "grassmann_qqt", "shared_grassmann_qqt"):
            return [self.W_Q, self.W_K]
        return []

    def real_params(self) -> list[nn.Parameter]:
        """Unconstrained real-valued parameters (b_Q, rho, V, O, biases, and
        any unconstrained Q/K factors)."""
        params = [self.b_Q, self.rho]
        params.extend(list(self.W_V.parameters()))
        params.extend(list(self.W_O.parameters()))
        if self.family in ("dense_unconstrained", "unconstrained_qqt"):
            params.extend([self.W_Q, self.W_K])
        elif self.family == "symmetric_uvt":
            params.extend([self.W_QU, self.W_QV, self.W_KU, self.W_KV])
        return params

    def temperature(self) -> torch.Tensor:
        """Current per-head τ = softplus(rho) + eps_tau (positive)."""
        return F.softplus(self.rho) + self.eps_tau

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, n_head={self.n_head}, "
            f"qk_rank={self.qk_rank}, score_dim={self.score_dim}, "
            f"value_dim={self.value_dim}, family={self.family}, "
            f"query_bias={self.use_query_bias}, scratch_dim={self.scratch_dim}"
        )


# =============================================================================
# Sanity check
# =============================================================================

if __name__ == "__main__":
    print("=== QKConstrainedAttention sanity check ===")

    # ---- v2 grassmann_qqt: G1q shape at D=384, H=2, k=96 ----
    print("\n--- G1q (grassmann_qqt): d_model=384, H=2, qk_rank=96 ---")
    attn_q = QKConstrainedAttention(
        d_model=384, n_head=2, qk_rank=96,
        family="grassmann_qqt", use_query_bias=True,
    )
    print(f"  {attn_q}")
    print(f"  b_Q.shape: {tuple(attn_q.b_Q.shape)} (expect (2, 384) — R^D per head)")
    print(f"  W_V.weight.shape: {tuple(attn_q.W_V.weight.shape)} "
          f"(expect (D, D) = (384, 384) for full V capacity)")
    print(f"  W_O.weight.shape: {tuple(attn_q.W_O.weight.shape)} "
          f"(expect (D, D) = (384, 384))")
    print(f"  τ_h init: {attn_q.temperature().tolist()} (target ≈ 1.0)")
    print(f"  score_scale (fixed 1/sqrt(score_dim)): {attn_q.score_scale:.4f} "
          f"(= 1/sqrt(384))")
    print(f"  Stiefel violation: {attn_q.stiefel_violation():.2e}")
    inv = attn_q.projector_invariants()
    print(f"  Projector P^2-P: {inv['P2_minus_P']:.2e}, P-P^T: {inv['P_minus_PT']:.2e}, "
          f"|tr(P)-k|: {inv['trace_err']:.2e}")
    n_constrained = sum(p.numel() for p in attn_q.constrained_params())
    n_real = sum(p.numel() for p in attn_q.real_params())
    print(f"  Constrained params: {n_constrained:,} (expect 2·H·D·k = "
          f"{2*2*384*96:,})")
    print(f"  Real params: {n_real:,}")

    x = torch.randn(2, 16, 384, requires_grad=True)
    y = attn_q(x)
    print(f"  Forward: x={tuple(x.shape)} -> y={tuple(y.shape)}")
    assert y.shape == x.shape

    loss = y.sum()
    loss.backward()
    print(f"  W_Q grad norm: {attn_q.W_Q.grad.norm().item():.4f}")
    print(f"  b_Q grad norm: {attn_q.b_Q.grad.norm().item():.4f}")
    print(f"  rho grad: {attn_q.rho.grad.tolist()}")
    print(f"  W_V weight grad norm: {attn_q.W_V.weight.grad.norm().item():.4f}")
    print(f"  W_O weight grad norm: {attn_q.W_O.weight.grad.norm().item():.4f}")

    # ---- v1 stiefel (rect): G1p backward-compat using deprecated q_dim alias ----
    print("\n--- G1p (stiefel rect, q_dim alias for v1 compat): "
          "d_model=384, H=2, q_dim=192 ---")
    attn = QKConstrainedAttention(
        d_model=384, n_head=2, q_dim=192,
        family="stiefel", use_query_bias=True,
    )
    print(f"  {attn}")
    print(f"  b_Q.shape: {tuple(attn.b_Q.shape)} (expect (2, 192) — R^k per head)")
    print(f"  Stiefel violation: {attn.stiefel_violation():.2e}")
    y = attn(x)
    print(f"  Forward: x={tuple(x.shape)} -> y={tuple(y.shape)}")

    attn.W_Q.data += 0.01 * torch.randn_like(attn.W_Q.data)
    pre_v = attn.stiefel_violation()
    attn.polar_step()
    print(f"  Stiefel after perturb: {pre_v:.2e} -> after polar: "
          f"{attn.stiefel_violation():.2e}")

    # ---- G5q (grassmann_qqt + scratch): d_model=386, H=2, k=96, scratch=2 ----
    print("\n--- G5q: d_model=386, H=2, qk_rank=96, scratch_dim=2 ---")
    attn5 = QKConstrainedAttention(
        d_model=386, n_head=2, qk_rank=96,
        family="grassmann_qqt", use_query_bias=True,
        scratch_dim=2,
    )
    print(f"  {attn5}")
    x5 = torch.randn(2, 16, 386)
    y5 = attn5(x5)
    print(f"  Forward: x={tuple(x5.shape)} -> y={tuple(y5.shape)}")
    scratch_mag = y5[..., 384:].abs().max().item()
    print(f"  Output scratch magnitude: {scratch_mag:.2e} (should be 0)")
    assert scratch_mag == 0.0, f"Scratch leak: {scratch_mag}"

    print("\nAll sanity checks passed.")
