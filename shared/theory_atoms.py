"""Residual atoms with trainable scalar coefficients and matrix constraints.

An atom computes x + s A activation(t B x + b). The square-Grassmann
family stores column-orthonormal factors Q_A,Q_B and applies A=Q_A Q_A^T,
B=Q_B Q_B^T. Rectangular Stiefel and unconstrained controls are also available.
Projection precision is explicit: fp32 is the transformer default; S1q uses
fp64 SVD followed by conversion back to the parameter storage dtype.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


SUPPORTED_FAMILIES = {"stiefel", "grassmann_qqt", "unconstrained_qqt",
                       "symmetric_uvt", "dense_unconstrained"}


@torch.no_grad()
def _polar_project_stiefel_(Q: torch.Tensor, precision: str = "float32") -> None:
    """Project onto the nearest column-orthonormal factor using the chosen SVD dtype."""
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be float32 or float64")
    dtype = torch.float64 if precision == "float64" else torch.float32
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        Q32 = Q.detach().to(dtype) if Q.dtype != dtype else Q.detach()
        U, _, Vh = torch.linalg.svd(Q32, full_matrices=False)
        Q.copy_((U @ Vh).to(Q.dtype))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _stiefel_violation(Q: torch.Tensor) -> float:
    """Max ||Q^T Q - I||_∞ for Q ∈ Stiefel(D, rank). Returns scalar float.

    Should be < 1e-5 throughout training if polar projection is applied.
    Computed in fp32 with TF32 disabled so the diagnostic is honest even
    when `Q` is stored in lower precision.
    """
    with torch.no_grad():
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            Q32 = Q.detach().to(torch.float32)
            gram = Q32.T @ Q32
            I = torch.eye(Q32.shape[1], device=Q32.device, dtype=Q32.dtype)
            return (gram - I).abs().max().item()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class ConstrainedResidualAtom(nn.Module):
    """Single theorem-canonical atom: x ← x + s · A · ReLU(t · B · x + b).

    Per-manifold A, B factorization. Real-valued gates and bias are mandatory
    for theorem fidelity.

    Args:
        dim: ambient dimension D
        family: "stiefel" or "dense_unconstrained"
        rank: rank of QQ^T projector (Grassmann); ignored for dense
        use_outer_gate: whether outer gate s is trainable (per family table)
        use_inner_gate: whether inner gate t is trainable (per family table)
        bias: whether preactivation bias b is trainable (theorem requires True)
        gate_init_s, gate_init_t: initial values for gates (default 1.0)
        bias_init: "zero" or "uniform_sqrt_dim"
    """

    def __init__(
        self,
        dim: int,
        family: str = "stiefel",
        rank: int | None = None,
        use_outer_gate: bool = True,
        use_inner_gate: bool = True,
        bias: bool = True,
        gate_init_s: float = 1.0,
        gate_init_t: float = 1.0,
        bias_init: str = "uniform_sqrt_dim",
        dense_write_scale: float = 1.0,
        allow_soft_stiefel: bool = False,
        activation: str = "relu",
        polar_precision: str = "float32",
    ):
        """
        dense_write_scale: extra scalar applied to W_A's init std for the
            dense_unconstrained family only. Used to stabilize deep dense
            atom stacks (B0R) by keeping the residual stream's variance bounded
            across n_atoms × n_layer sequential updates. Recommended:
            `dense_write_scale = 1/sqrt(n_atoms_per_ffn * n_layer)` for B0R.
            Has no effect on constrained atoms.
        allow_soft_stiefel: if True, allows family="stiefel" with
            use_inner_gate=True (the soft-Stiefel ablation, NOT the canonical
            rect-Stiefel row of the per-manifold table). Default False so the
            canonical gate regime is enforced deterministically.
        activation: "relu" (theorem-canonical, default) or "gelu" (empirical
            ablation; used for the activation comparison
            G4qg/G5qg). The state-map proof uses ReLU; switching to GELU
            requires the activation-substitution lemma
            `GELU(αz)/α → ReLU(z)` uniformly on compact intervals, which
            is sketched in the appendix and not formally proved.
        """
        super().__init__()
        if activation not in ("relu", "gelu"):
            raise ValueError(
                f"activation must be 'relu' or 'gelu'; got '{activation}'"
            )
        self.activation = activation
        if polar_precision not in ("float32", "float64"):
            raise ValueError("polar_precision must be float32 or float64")
        self.polar_precision = polar_precision
        if family == "grassmann":
            raise NotImplementedError(
                "family='grassmann' is reserved as a deprecated alias. The square "
                "QQ^T projector form is now family='grassmann_qqt' (per-manifold "
                "definition using square Grassmann projectors, "
                "Grassmann RIH row, both s and t gates). The rectangular-Stiefel "
                "form (R^D -> R^k via Q_B^T, ReLU in R^k) remains family='stiefel'."
            )
        if family not in SUPPORTED_FAMILIES:
            raise NotImplementedError(
                f"Family '{family}' not implemented. Supported: {SUPPORTED_FAMILIES}. "
                "Choose one of the implemented factor families."
            )

        # Gate-regime enforcement per per-manifold table (deterministic, no
        # warn-pass-through). Validation check 10 in test_theory_fidelity.py
        # asserts ValueError is raised on the canonical-mismatch case.
        if family == "stiefel":
            if use_inner_gate and not allow_soft_stiefel:
                raise ValueError(
                    "family='stiefel' (rect-Stiefel) canonical row uses outer gate "
                    "s only. To "
                    "instantiate the canonical rect-Stiefel atom set use_inner_gate=False. "
                    "To run the soft-Stiefel ablation (rect storage with both gates, "
                    "pass allow_soft_stiefel=True)."
                )
        elif family == "grassmann_qqt":
            if not (use_outer_gate and use_inner_gate):
                raise ValueError(
                    "family='grassmann_qqt' (square Grassmann RIH row, per "
                    "factor convention) requires both "
                    f"s and t gates trainable. Got use_outer_gate={use_outer_gate}, "
                    f"use_inner_gate={use_inner_gate}. The s-only Grassmann ablation "
                    "(thm:d2-gatefree) is reserved for a separate family path."
                )

        if family in ("stiefel", "grassmann_qqt", "unconstrained_qqt",
                       "symmetric_uvt"):
            if rank is None or rank <= 0 or rank > dim:
                raise ValueError(
                    f"family='{family}' requires 0 < rank <= dim; got rank={rank}, "
                    f"dim={dim}"
                )
            self.rank = rank
        else:  # dense_unconstrained
            self.rank = dim

        self.dim = dim
        self.family = family
        self.use_outer_gate = use_outer_gate
        self.use_inner_gate = use_inner_gate
        self.use_bias = bias

        # Factor storage — depends on family:
        #   - stiefel:           Q ∈ R^{D × rank};   rect forward;       polar on
        #   - grassmann_qqt:     Q ∈ R^{D × rank};   W = QQ^T idempotent; polar on
        #   - unconstrained_qqt: Q ∈ R^{D × rank};   W = QQ^T PSD;       NO polar
        #   - symmetric_uvt:     U, V ∈ R^{D × rank}; W = (UV^T+VU^T)/2  symmetric
        #                        rank ≤ 2k, NOT PSD/idempotent. Paper C7/C8
        #                        analog. Storage: 2× of QQ^T families.
        if family in ("stiefel", "grassmann_qqt", "unconstrained_qqt"):
            self.Q_A = nn.Parameter(torch.empty(dim, rank))
            self.Q_B = nn.Parameter(torch.empty(dim, rank))
            nn.init.orthogonal_(self.Q_A)
            nn.init.orthogonal_(self.Q_B)
        elif family == "symmetric_uvt":
            # Two free factors per slab. Init both orthogonal so the
            # symmetrized W is well-conditioned at start; without polar they
            # drift freely.
            self.U_A = nn.Parameter(torch.empty(dim, rank))
            self.V_A = nn.Parameter(torch.empty(dim, rank))
            self.U_B = nn.Parameter(torch.empty(dim, rank))
            self.V_B = nn.Parameter(torch.empty(dim, rank))
            nn.init.orthogonal_(self.U_A)
            nn.init.orthogonal_(self.V_A)
            nn.init.orthogonal_(self.U_B)
            nn.init.orthogonal_(self.V_B)
        else:  # dense_unconstrained
            # A, B ∈ R^{D × D} as standard linear weights (no constraint)
            self.W_A = nn.Parameter(torch.empty(dim, dim))
            self.W_B = nn.Parameter(torch.empty(dim, dim))
            # B (read map) at standard 1/sqrt(D) so preactivations stay O(1).
            nn.init.normal_(self.W_B, std=1.0 / math.sqrt(dim))
            # A (write map) optionally downscaled to bound residual-stream growth
            # over deep stacks. With dense_write_scale=1/sqrt(n_atoms * n_layer),
            # 48 sequential atom residual updates keep variance ~O(1).
            nn.init.normal_(self.W_A,
                             std=(1.0 / math.sqrt(dim)) * dense_write_scale)

        # Outer scalar gate s
        if use_outer_gate:
            self.s = nn.Parameter(torch.full((1,), gate_init_s))
        else:
            self.register_buffer("s", torch.full((1,), 1.0))

        # Inner scalar gate t
        if use_inner_gate:
            self.t = nn.Parameter(torch.full((1,), gate_init_t))
        else:
            self.register_buffer("t", torch.full((1,), 1.0))

        # Preactivation bias dimension depends on family:
        #   - stiefel (rect): hidden is in R^rank, so b ∈ R^rank.
        #   - all other families have hidden ∈ R^dim, so b ∈ R^dim.
        if family == "stiefel":
            bias_dim = self.rank
        else:  # grassmann_qqt, unconstrained_qqt, symmetric_uvt, dense_unconstrained
            bias_dim = self.dim
        self._bias_dim = bias_dim
        if bias:
            if bias_init == "zero":
                self.b = nn.Parameter(torch.zeros(bias_dim))
            elif bias_init == "uniform_sqrt_dim":
                bound = 1.0 / math.sqrt(dim)
                self.b = nn.Parameter(torch.empty(bias_dim).uniform_(-bound, bound))
            else:
                raise ValueError(f"Unknown bias_init '{bias_init}'")
        else:
            # Theorem-fidelity: bias should be present. This branch is for
            # explicit ablations only.
            self.register_buffer("b", torch.zeros(bias_dim))

    def apply_B(self, x: torch.Tensor) -> torch.Tensor:
        """Compute B · x.

        Output shapes:
          - stiefel (rect):                    (..., rank)  via x → Q_B^T x
          - grassmann_qqt / unconstrained_qqt: (..., dim)   via x → Q_B (Q_B^T x)
          - symmetric_uvt:                     (..., dim)   via
                                               x → (U_B(V_B^T x) + V_B(U_B^T x))/2
          - dense_unconstrained:               (..., dim)   via x → W_B x
        """
        if self.family == "stiefel":
            # x: (..., D) → Q_B^T x: (..., rank)
            return F.linear(x, self.Q_B.T, bias=None)
        if self.family in ("grassmann_qqt", "unconstrained_qqt"):
            # Lazy bilinear form Q (Q^T x): two D×rank matmuls. For grassmann_qqt
            # this is the projector P_B applied. For unconstrained_qqt the same
            # path but Q drifts off Stiefel (no polar) so it's a generic rank-k
            # symmetric PSD operator, not a projector.
            inner = F.linear(x, self.Q_B.T, bias=None)
            return F.linear(inner, self.Q_B, bias=None)
        if self.family == "symmetric_uvt":
            # W_B = (U_B V_B^T + V_B U_B^T) / 2, applied lazily.
            uv = F.linear(x, self.V_B.T, bias=None)   # (..., rank)
            uv = F.linear(uv, self.U_B, bias=None)     # (..., D)
            vu = F.linear(x, self.U_B.T, bias=None)
            vu = F.linear(vu, self.V_B, bias=None)
            return 0.5 * (uv + vu)
        # dense_unconstrained
        return F.linear(x, self.W_B, bias=None)

    def apply_A(self, h: torch.Tensor) -> torch.Tensor:
        """Compute A · h.

        Output shapes (always (..., dim)):
          - stiefel (rect):                 h is (..., rank); h → Q_A h
          - grassmann_qqt / unconstrained_qqt: h is (..., dim); h → Q_A (Q_A^T h)
          - dense_unconstrained:            h is (..., dim); h → W_A h
        """
        if self.family == "stiefel":
            # h: (..., rank) → Q_A h: (..., D)
            return F.linear(h, self.Q_A, bias=None)
        if self.family in ("grassmann_qqt", "unconstrained_qqt"):
            # h: (..., D) → Q_A^T h: (..., rank) → Q_A (Q_A^T h): (..., D).
            inner = F.linear(h, self.Q_A.T, bias=None)
            return F.linear(inner, self.Q_A, bias=None)
        if self.family == "symmetric_uvt":
            uv = F.linear(h, self.V_A.T, bias=None)
            uv = F.linear(uv, self.U_A, bias=None)
            vu = F.linear(h, self.U_A.T, bias=None)
            vu = F.linear(vu, self.V_A, bias=None)
            return 0.5 * (uv + vu)
        # dense_unconstrained
        return F.linear(h, self.W_A, bias=None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Theorem-canonical forward: y = x + s · A · σ(t · B · x + b).

        σ is ReLU by default (theorem-canonical); GELU is supported as
        an empirical ablation under the activation-substitution corollary.

        x: (..., dim)
        returns: (..., dim) — residual update
        """
        Bx = self.apply_B(x)              # stiefel: (..., rank); grassmann_qqt/dense: (..., dim)
        pre = self.t * Bx + self.b        # broadcast t scalar; b matches Bx last dim
        if self.activation == "gelu":
            h = F.gelu(pre)
        else:
            h = F.relu(pre)
        Ah = self.apply_A(h)               # always (..., dim)
        dx = self.s * Ah                   # (..., dim)
        return x + dx

    @torch.no_grad()
    def polar_step(self) -> None:
        """Project Q_A, Q_B back to Stiefel manifold via polar decomposition.

        Call after each AdamW step on Q_A, Q_B for theorem-faithful runs.
        Acts on the Stiefel factor U directly; never on the materialized
        projector P = U U^T. No-op for dense_unconstrained.
        """
        if self.family in ("stiefel", "grassmann_qqt"):
            _polar_project_stiefel_(self.Q_A.data, self.polar_precision)
            _polar_project_stiefel_(self.Q_B.data, self.polar_precision)

    def stiefel_violation(self) -> float:
        """Max ||Q^T Q - I|| over Q_A, Q_B. Should be ~1e-6 if polar projected."""
        if self.family not in ("stiefel", "grassmann_qqt"):
            return 0.0
        return max(_stiefel_violation(self.Q_A), _stiefel_violation(self.Q_B))

    def projector_invariants(self) -> dict:
        """Return P^2 ≈ P, P^T ≈ P, tr(P) ≈ rank diagnostics for grassmann_qqt.

        Returns dict with keys:
          - 'P2_minus_P': max(||P_A^2 - P_A||_F, ||P_B^2 - P_B||_F)
          - 'P_minus_PT': max(||P_A - P_A^T||_F, ||P_B - P_B^T||_F)
          - 'trace_err':  max(|tr(P_A) - rank|, |tr(P_B) - rank|)

        Returns all zeros for non-grassmann_qqt families. Computed in fp32
        with TF32 disabled. Materializes P = Q Q^T temporarily for the check;
        this is a diagnostic, not a forward-path operation.
        """
        if self.family != "grassmann_qqt":
            return {"P2_minus_P": 0.0, "P_minus_PT": 0.0, "trace_err": 0.0}
        with torch.no_grad():
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                p2_max = 0.0
                pt_max = 0.0
                tr_max = 0.0
                for Q in (self.Q_A, self.Q_B):
                    Q32 = Q.detach().to(torch.float32)
                    P = Q32 @ Q32.T  # (D, D)
                    p2_max = max(p2_max, (P @ P - P).norm().item())
                    pt_max = max(pt_max, (P - P.T).norm().item())
                    tr_max = max(tr_max, abs(P.diagonal().sum().item() - self.rank))
                return {"P2_minus_P": p2_max, "P_minus_PT": pt_max, "trace_err": tr_max}
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def constrained_params(self) -> list[nn.Parameter]:
        """Manifold-constrained parameters (Q_A, Q_B for stiefel/grassmann_qqt).

        These are excluded from AdamW weight decay and updated via polar
        projection after each step. Storage shape (D × rank) is identical
        across stiefel, grassmann_qqt, AND unconstrained_qqt — but the latter
        is NOT in this list because it has no constraint to maintain (Q
        evolves freely under standard AdamW with weight_decay).
        """
        if self.family in ("stiefel", "grassmann_qqt"):
            return [self.Q_A, self.Q_B]
        return []

    def real_params(self) -> list[nn.Parameter]:
        """Unconstrained real-valued parameters (gates s, t, bias b, and any
        unconstrained factor matrices).

        These get standard AdamW updates with weight decay routed by name in
        the higher-level optimizer setup.

        Per family:
          - unconstrained_qqt: Q_A, Q_B (no constraint, in real)
          - symmetric_uvt:     U_A, V_A, U_B, V_B (no constraint)
          - dense_unconstrained: W_A, W_B
        """
        params = []
        if self.use_outer_gate:
            params.append(self.s)
        if self.use_inner_gate:
            params.append(self.t)
        if self.use_bias:
            params.append(self.b)
        if self.family == "dense_unconstrained":
            params.extend([self.W_A, self.W_B])
        elif self.family == "unconstrained_qqt":
            params.extend([self.Q_A, self.Q_B])
        elif self.family == "symmetric_uvt":
            params.extend([self.U_A, self.V_A, self.U_B, self.V_B])
        return params

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, family={self.family}, rank={self.rank}, "
            f"outer_gate={self.use_outer_gate}, inner_gate={self.use_inner_gate}, "
            f"bias={self.use_bias}"
        )


# =============================================================================
# Sanity check (run this file directly to verify atom forward/backward)
# =============================================================================

if __name__ == "__main__":
    print("=== ConstrainedResidualAtom sanity check ===")

    # Square Grassmann atom (v2 RIH row): both s, t gates, b ∈ R^D
    print("\n--- grassmann_qqt (D=10, rank=5; square form, both gates) ---")
    atom_qqt = ConstrainedResidualAtom(
        dim=10, family="grassmann_qqt", rank=5,
        use_outer_gate=True, use_inner_gate=True,
    )
    print(f"  {atom_qqt}")
    print(f"  bias dim: {atom_qqt._bias_dim} (should be D=10)")
    print(f"  Stiefel violation at init: {atom_qqt.stiefel_violation():.2e}")
    inv = atom_qqt.projector_invariants()
    print(f"  P^2 - P: {inv['P2_minus_P']:.2e}, P - P^T: {inv['P_minus_PT']:.2e}, "
          f"|tr(P) - k|: {inv['trace_err']:.2e}")
    print(f"  Constrained params: {sum(p.numel() for p in atom_qqt.constrained_params()):,}")
    print(f"  Real params: {sum(p.numel() for p in atom_qqt.real_params()):,}")

    x = torch.randn(2, 4, 10, requires_grad=True)
    y = atom_qqt(x)
    print(f"  Forward: x={tuple(x.shape)} → y={tuple(y.shape)}")
    print(f"  Mean residual update magnitude: {(y - x).abs().mean().item():.4f}")
    loss = y.sum()
    loss.backward()
    print(f"  Q_A grad norm: {atom_qqt.Q_A.grad.norm().item():.4f}")
    print(f"  Q_B grad norm: {atom_qqt.Q_B.grad.norm().item():.4f}")
    print(f"  s grad: {atom_qqt.s.grad.item():.4f}")
    print(f"  t grad: {atom_qqt.t.grad.item():.4f}")
    print(f"  b grad norm: {atom_qqt.b.grad.norm().item():.4f}")
    atom_qqt.Q_A.data += 0.01 * torch.randn_like(atom_qqt.Q_A.data)
    pre_polar_v = atom_qqt.stiefel_violation()
    atom_qqt.polar_step()
    print(f"  Stiefel after perturb: {pre_polar_v:.2e} → after polar: "
          f"{atom_qqt.stiefel_violation():.2e}")

    # Rect Stiefel canonical row: outer s only, b ∈ R^rank
    print("\n--- stiefel canonical (D=10, rank=5; rect form, s-only) ---")
    atom_rect = ConstrainedResidualAtom(
        dim=10, family="stiefel", rank=5,
        use_outer_gate=True, use_inner_gate=False,
    )
    print(f"  {atom_rect}")
    print(f"  bias dim: {atom_rect._bias_dim} (should be rank=5)")
    print(f"  Stiefel violation at init: {atom_rect.stiefel_violation():.2e}")
    y_rect = atom_rect(x)
    print(f"  Forward: x={tuple(x.shape)} → y={tuple(y_rect.shape)}")

    # Soft-Stiefel ablation (rect storage with both gates, v1 default)
    print("\n--- stiefel soft (allow_soft_stiefel=True, both gates) ---")
    atom_soft = ConstrainedResidualAtom(
        dim=10, family="stiefel", rank=5,
        use_outer_gate=True, use_inner_gate=True,
        allow_soft_stiefel=True,
    )
    print(f"  {atom_soft}")

    # Gate-regime mismatch detection (deterministic ValueError)
    print("\n--- gate-regime enforcement (must raise ValueError) ---")
    try:
        ConstrainedResidualAtom(dim=10, family="stiefel", rank=5,
                                 use_inner_gate=True)
    except ValueError as e:
        print(f"  stiefel + use_inner_gate=True without flag: ValueError raised ✓")
    try:
        ConstrainedResidualAtom(dim=10, family="grassmann_qqt", rank=5,
                                 use_outer_gate=True, use_inner_gate=False)
    except ValueError as e:
        print(f"  grassmann_qqt without inner gate: ValueError raised ✓")

    # Dense atom (control)
    print("\n--- Dense unconstrained (D=10) ---")
    dense = ConstrainedResidualAtom(dim=10, family="dense_unconstrained")
    print(f"  {dense}")
    y_d = dense(x)
    print(f"  Forward: x={tuple(x.shape)} → y={tuple(y_d.shape)}")
    print(f"  Constrained params: {sum(p.numel() for p in dense.constrained_params()):,}")
    print(f"  Real params: {sum(p.numel() for p in dense.real_params()):,}")
