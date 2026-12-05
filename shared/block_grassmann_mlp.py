"""Parallel low-rank GELU MLP blocks for G6A, G6Au and G6Alr.

The output is sum_i s_i B_i GELU(t_i W_i x + b_i), with dense B_i and
trainable scalar coefficients and biases. W_i is projected Q_i Q_i^T (G6A),
free Q_i Q_i^T (G6Au), or free U_i V_i^T (G6Alr). The caller adds the residual.
These are finite-scale empirical GELU comparisons, separate from the ReLU
universality constructions.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from theory_atoms import _polar_project_stiefel_, _stiefel_violation


_SUPPORTED_FAMILIES = {"grassmann_qqt", "unconstrained_qqt",
                        "unconstrained_uvt"}


class BlockGrassmannMLP(nn.Module):
    """Block-low-rank residual MLP for G6A (Stiefel-polar) / G6Au (free).

    Forward shapes:
      x: (..., D)
      y: (..., D)  (the residual addition is the caller's responsibility,
                    matching StandardMLP convention.)

    Args:
        dim:   ambient dimension D.
        rank:  rank k of each Q_i. Must satisfy 0 < k <= D.
        n_blocks: number of parallel rank-k blocks. Default 4 (matches the
                  standard 4x FFN expansion factor in nanoGPT).
        family: "grassmann_qqt" (G6A, polar-project Q each step,
                Q ∈ Stiefel(D,k), P_i = Q_i Q_i^T is a projector) OR
                "unconstrained_qqt" (G6Au, no polar projection, Q drifts
                freely, P_i = Q_i Q_i^T is rank-k symmetric PSD but NOT
                necessarily idempotent).
        use_outer_gate / use_inner_gate: whether s_i / t_i are trainable.
        bias: whether per-block bias b_i is trainable.
        gate_init_s: initial s_i (paper value: 0.1).
        gate_init_t: initial t_i (paper value: 1.0).
        bias_init: 'zero' or 'uniform_sqrt_dim' (b ~ U(-1/sqrt(D), 1/sqrt(D))).
        dropout: dropout on output.

    For family="grassmann_qqt", polar projection acts on each Q_i
    independently; constrained_params returns the stacked Q tensor.
    For family="unconstrained_qqt", polar_step is a no-op; Q is in
    real_params (gets standard AdamW with weight decay).
    """

    def __init__(
        self,
        dim: int,
        rank: int,
        n_blocks: int = 4,
        family: str = "grassmann_qqt",
        use_outer_gate: bool = True,
        use_inner_gate: bool = True,
        bias: bool = True,
        gate_init_s: float = 0.1,
        gate_init_t: float = 1.0,
        bias_init: str = "uniform_sqrt_dim",
        dropout: float = 0.0,
    ):
        super().__init__()
        if not (0 < rank <= dim):
            raise ValueError(
                f"rank must be in (0, dim]; got rank={rank}, dim={dim}"
            )
        if n_blocks <= 0:
            raise ValueError(f"n_blocks must be > 0; got {n_blocks}")
        if family not in _SUPPORTED_FAMILIES:
            raise ValueError(
                f"family must be one of {_SUPPORTED_FAMILIES}; got '{family}'"
            )

        self.dim = dim
        self.rank = rank
        self.n_blocks = n_blocks
        self.family = family
        self.use_outer_gate = use_outer_gate
        self.use_inner_gate = use_inner_gate
        self.use_bias = bias

        # Per-family low-rank factors. All three families use the same
        # functional form: y_i = B_i GELU(t_i (W_i x) + b_i), but the W_i
        # parametrization differs:
        #   grassmann_qqt / unconstrained_qqt: W_i = Q_i Q_i^T (one D×k factor)
        #   unconstrained_uvt:                 W_i = U_i V_i^T (two D×k factors)
        if family == "unconstrained_uvt":
            # 2× the params of QQ^T at the same rank-k. Asymmetric, NOT PSD.
            self.Q_U = nn.Parameter(torch.empty(n_blocks, dim, rank))
            self.Q_V = nn.Parameter(torch.empty(n_blocks, dim, rank))
            for i in range(n_blocks):
                nn.init.orthogonal_(self.Q_U.data[i])
                nn.init.orthogonal_(self.Q_V.data[i])
        else:
            # grassmann_qqt / unconstrained_qqt: single D×k factor per block.
            # Polar projects each slab independently for grassmann_qqt.
            # nn.init.orthogonal_ on a 2-D view (per slab) is equivalent to
            # drawing N independent random orthonormal frames.
            self.Q = nn.Parameter(torch.empty(n_blocks, dim, rank))
            for i in range(n_blocks):
                nn.init.orthogonal_(self.Q.data[i])

        # Stacked dense write maps B in R^{N x D x D}. Init at 1/sqrt(D) so
        # the per-block contribution is O(1) magnitude before s_i scales it.
        self.B = nn.Parameter(torch.empty(n_blocks, dim, dim))
        for i in range(n_blocks):
            nn.init.normal_(self.B.data[i], std=1.0 / math.sqrt(dim))

        if use_outer_gate:
            self.s = nn.Parameter(torch.full((n_blocks,), gate_init_s))
        else:
            self.register_buffer("s", torch.full((n_blocks,), 1.0))

        if use_inner_gate:
            self.t = nn.Parameter(torch.full((n_blocks,), gate_init_t))
        else:
            self.register_buffer("t", torch.full((n_blocks,), 1.0))

        if bias:
            if bias_init == "zero":
                self.b = nn.Parameter(torch.zeros(n_blocks, dim))
            elif bias_init == "uniform_sqrt_dim":
                bound = 1.0 / math.sqrt(dim)
                self.b = nn.Parameter(
                    torch.empty(n_blocks, dim).uniform_(-bound, bound)
                )
            else:
                raise ValueError(f"Unknown bias_init '{bias_init}'")
        else:
            self.register_buffer("b", torch.zeros(n_blocks, dim))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., D). Compute per-block:
        #   Wx_i    = W_i x in R^D           (..., n, D)
        #   pre_i   = t_i * Wx_i + b_i       (..., n, D)
        #   h_i     = GELU(pre_i)            (..., n, D)
        #   y_i     = B_i h_i                (..., n, D)  (B_i applied as linear)
        # Sum: y = sum_i s_i * y_i.
        # W_i depends on family:
        #   QQ^T families (grassmann_qqt / unconstrained_qqt):
        #       inner_i = Q_i^T x   (..., n, k)
        #       W_i x   = Q_i inner_i = (Q_i Q_i^T) x   (..., n, D)
        #   UV^T family (unconstrained_uvt):
        #       inner_i = V_i^T x   (..., n, k)
        #       W_i x   = U_i inner_i = (U_i V_i^T) x   (..., n, D)
        if self.family == "unconstrained_uvt":
            inner = torch.einsum("...d,ndr->...nr", x, self.Q_V)   # (..., n, k)
            Wx = torch.einsum("...nr,ndr->...nd", inner, self.Q_U)  # (..., n, D)
        else:
            inner = torch.einsum("...d,ndr->...nr", x, self.Q)   # (..., n, k)
            Wx = torch.einsum("...nr,ndr->...nd", inner, self.Q)  # (..., n, D)
        pre = self.t.unsqueeze(-1) * Wx + self.b              # (..., n, D)
        h = F.gelu(pre)
        # B_i h_i: B has shape (n, D_out, D_in); h has (..., n, D_in).
        # einsum "...nb,nab->...na" → (..., n, D_out).
        Bh = torch.einsum("...nb,nab->...na", h, self.B)
        sBh = self.s.unsqueeze(-1) * Bh                       # (..., n, D)
        y = sBh.sum(dim=-2)                                    # (..., D)
        return self.dropout(y)

    @torch.no_grad()
    def polar_step(self) -> None:
        """Polar-project each Q_i back to Stiefel(D, rank).

        For family="grassmann_qqt" (G6A): in-place polar projection of each
        Q_i slab via fp32 SVD (delegated to _polar_project_stiefel_).
        For family="unconstrained_qqt" (G6Au): no-op. Q drifts freely under
        AdamW; the rank-k QQ^T structure is preserved by the parametrization
        but the Stiefel constraint is NOT enforced.
        For family="unconstrained_uvt" (G6Auv): no-op. U, V drift freely.
        """
        if self.family != "grassmann_qqt":
            return
        for i in range(self.n_blocks):
            _polar_project_stiefel_(self.Q.data[i])

    def stiefel_violation(self) -> float:
        """Max ||Q_i^T Q_i - I||_inf over all blocks.

        For grassmann_qqt: should be ~1e-5 with polar applied each step.
        For unconstrained_qqt: a diagnostic only — measures how far Q has
        drifted from Stiefel; expected to grow during training.
        For unconstrained_uvt: there is no canonical Stiefel reference (W_i
        is asymmetric, NOT PSD); we report the max of U/V violations as a
        diagnostic only — the architectural family does NOT aim for Stiefel.
        """
        if self.family == "unconstrained_uvt":
            uv_viols = []
            for i in range(self.n_blocks):
                uv_viols.append(_stiefel_violation(self.Q_U[i]))
                uv_viols.append(_stiefel_violation(self.Q_V[i]))
            return max(uv_viols)
        return max(
            _stiefel_violation(self.Q[i]) for i in range(self.n_blocks)
        )

    def projector_invariants(self) -> dict:
        """P_i^2 ≈ P_i, P_i = P_i^T, tr(P_i) ≈ rank diagnostics, max over i.

        Meaningful only for grassmann_qqt; for unconstrained_qqt, P_i is
        not a projector and the diagnostics report drift from idempotency.
        For unconstrained_uvt, W_i = U_i V_i^T is not even symmetric; we
        report ‖W − W^T‖ (asymmetry), trace, and ‖W‖_F as diagnostics
        instead of projector invariants.
        """
        with torch.no_grad():
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                if self.family == "unconstrained_uvt":
                    asym_max = 0.0
                    fro_max = 0.0
                    tr_max = 0.0
                    for i in range(self.n_blocks):
                        U32 = self.Q_U[i].detach().to(torch.float32)
                        V32 = self.Q_V[i].detach().to(torch.float32)
                        W = U32 @ V32.T
                        asym_max = max(asym_max, (W - W.T).norm().item())
                        fro_max = max(fro_max, W.norm().item())
                        tr_max = max(tr_max,
                                      abs(W.diagonal().sum().item()))
                    return {"W_minus_WT": asym_max, "W_fro": fro_max,
                            "trace_abs": tr_max}
                p2_max = 0.0
                pt_max = 0.0
                tr_max = 0.0
                for i in range(self.n_blocks):
                    Q32 = self.Q[i].detach().to(torch.float32)
                    P = Q32 @ Q32.T
                    p2_max = max(p2_max, (P @ P - P).norm().item())
                    pt_max = max(pt_max, (P - P.T).norm().item())
                    tr_max = max(tr_max,
                                  abs(P.diagonal().sum().item() - self.rank))
                return {"P2_minus_P": p2_max, "P_minus_PT": pt_max,
                        "trace_err": tr_max}
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def constrained_params(self) -> list[nn.Parameter]:
        """Stiefel-constrained parameters.

        For grassmann_qqt (G6A): returns [Q] (polar-projected each step).
        For unconstrained_qqt (G6Au): returns [] (no constraint to maintain).
        For unconstrained_uvt (G6Auv): returns [] (no constraint to maintain).
        """
        if self.family == "grassmann_qqt":
            return [self.Q]
        return []

    def real_params(self) -> list[nn.Parameter]:
        """Unconstrained real-valued parameters.

        For grassmann_qqt: B, s, t, b (Q goes to constrained_params).
        For unconstrained_qqt: Q, B, s, t, b (Q gets standard AdamW).
        For unconstrained_uvt: Q_U, Q_V, B, s, t, b (both factors get AdamW).
        """
        params: list[nn.Parameter] = []
        if self.family == "unconstrained_qqt":
            params.append(self.Q)
        elif self.family == "unconstrained_uvt":
            params.append(self.Q_U)
            params.append(self.Q_V)
        params.append(self.B)
        if self.use_outer_gate:
            params.append(self.s)
        if self.use_inner_gate:
            params.append(self.t)
        if self.use_bias:
            params.append(self.b)
        return params

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, rank={self.rank}, n_blocks={self.n_blocks}, "
            f"family={self.family}, "
            f"outer_gate={self.use_outer_gate}, "
            f"inner_gate={self.use_inner_gate}, "
            f"bias={self.use_bias}"
        )
