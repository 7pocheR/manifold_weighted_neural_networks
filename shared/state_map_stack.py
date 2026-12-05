"""Sequential residual-atom stacks at augmented width D=d+2.

Internal scratch coordinates remain available between atoms. An optional mask
zeros them only after the complete stack. The regression model pads a d-vector
with two zeros and returns the first d output coordinates.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from theory_atoms import ConstrainedResidualAtom


class StateMapResidualStack(nn.Module):
    """Sequential stack of `n_atoms` theorem-canonical atoms at ambient width D.

    For state-map runs, D = d_model + 2; the last 2 coordinates are the scratch
    registers (s = D-1 frozen scalar code, r = D active/reset). The stack itself
    does NOT enforce scratch=0 between atoms — that's a wrapper guard for
    transformer composition only, applied at the OUTER boundary if requested.

    Args:
        d_model: semantic dimension (data lives here)
        atom_dim: ambient width D for atoms; defaults to d_model + 2 (state-map)
        n_atoms: number of sequential atoms
        family: "stiefel" or "dense_unconstrained"
        rank: Stiefel rank for Grassmann atoms
        boundary_zero_scratch: if True, zero scratch coords AFTER the stack
            (useful for transformer composition guard; NOT theorem-required for
            internal atoms). Default False.
        gate_init_s, gate_init_t: gate inits per atom
        bias: whether atoms have trainable preactivation bias (theorem requires True)
        use_outer_gate, use_inner_gate: gate regime per family table
    """

    def __init__(
        self,
        d_model: int,
        atom_dim: int | None = None,
        n_atoms: int = 8,
        family: str = "stiefel",
        rank: int | None = None,
        boundary_zero_scratch: bool = False,
        gate_init_s: float = 1.0,
        gate_init_t: float = 1.0,
        bias: bool = True,
        use_outer_gate: bool = True,
        use_inner_gate: bool = True,
        dense_write_scale: float = 1.0,
        allow_soft_stiefel: bool = False,
        activation: str = "relu",
        polar_precision: str = "float32",
    ):
        super().__init__()
        self.d_model = d_model
        self.atom_dim = atom_dim if atom_dim is not None else d_model + 2
        self.n_atoms = n_atoms
        self.family = family
        self.rank = rank
        self.boundary_zero_scratch = boundary_zero_scratch
        self.scratch_dim = self.atom_dim - d_model
        self.activation = activation

        if self.scratch_dim < 0:
            raise ValueError(f"atom_dim {self.atom_dim} must be >= d_model {d_model}")

        # Sequential atoms
        self.atoms = nn.ModuleList([
            ConstrainedResidualAtom(
                dim=self.atom_dim,
                family=family,
                rank=rank,
                use_outer_gate=use_outer_gate,
                use_inner_gate=use_inner_gate,
                bias=bias,
                gate_init_s=gate_init_s,
                gate_init_t=gate_init_t,
                dense_write_scale=dense_write_scale,
                allow_soft_stiefel=allow_soft_stiefel,
                activation=activation,
                polar_precision=polar_precision,
            )
            for _ in range(n_atoms)
        ])

        # Scratch boundary mask (only used if boundary_zero_scratch=True)
        if boundary_zero_scratch and self.scratch_dim > 0:
            mask = torch.cat([torch.ones(d_model), torch.zeros(self.scratch_dim)])
            self.register_buffer('boundary_mask', mask)
        else:
            self.boundary_mask = None

    def forward(self, x: torch.Tensor, return_trace: bool = False) -> torch.Tensor:
        """Apply the sequential stack.

        x: (..., atom_dim)
        Returns: (..., atom_dim) after k sequential atom updates.

        If `return_trace=True`, returns (output, list of intermediate states for
        diagnostics). The trace is for validation only — do NOT use in training
        loops.
        """
        trace = [x] if return_trace else None
        for atom in self.atoms:
            x = atom(x)
            if return_trace:
                trace.append(x)

        # Outer boundary scratch guard (transformer composition only)
        if self.boundary_zero_scratch and self.boundary_mask is not None:
            x = x * self.boundary_mask

        if return_trace:
            return x, trace
        return x

    def polar_step(self) -> None:
        """Apply polar projection to all atoms (constraint preservation)."""
        for atom in self.atoms:
            atom.polar_step()

    def stiefel_violation(self) -> float:
        """Max Stiefel violation across all atoms."""
        return max((atom.stiefel_violation() for atom in self.atoms), default=0.0)

    def scratch_magnitude(self, x: torch.Tensor) -> float:
        """Max |x[..., d_model:]| — for validation logging.

        Should be small if `boundary_zero_scratch=True` and `x` is the stack
        output. Internal-atom scratch values may be nonzero (theorem allows).
        """
        if self.scratch_dim == 0:
            return 0.0
        return x[..., self.d_model:].abs().max().item()

    def constrained_params(self) -> list:
        """All Q_A, Q_B parameters across atoms (for separate optimizer routing)."""
        params = []
        for atom in self.atoms:
            params.extend(atom.constrained_params())
        return params

    def real_params(self) -> list:
        """All real-valued parameters (gates, biases) across atoms."""
        params = []
        for atom in self.atoms:
            params.extend(atom.real_params())
        return params

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, atom_dim={self.atom_dim}, n_atoms={self.n_atoms}, "
            f"family={self.family}, rank={self.rank}, "
            f"boundary_zero_scratch={self.boundary_zero_scratch}"
        )


class StateMapRegressionModel(nn.Module):
    """Synthetic R^d → R^d regression model.

    Architecture: pad input with 2 zero scratch coords, apply state-map stack,
    return first d coordinates. NO attention, NO LM head, NO LayerNorm. Loss is
    MSE on continuous target.

    This is the cleanest empirical test of `thm:state-map`: the architectural
    object trained directly on a continuous regression task.
    """

    def __init__(
        self,
        d_in: int,
        n_atoms: int = 8,
        family: str = "stiefel",
        rank: int | None = None,
        gate_init_s: float = 1.0,
        gate_init_t: float = 1.0,
        bias: bool = True,
        allow_soft_stiefel: bool = False,
        polar_precision: str = "float32",
    ):
        super().__init__()
        self.d_in = d_in
        self.atom_dim = d_in + 2  # state-map width

        if rank is None and family in ("stiefel", "grassmann_qqt"):
            rank = max(1, self.atom_dim // 2)

        self.stack = StateMapResidualStack(
            d_model=d_in,
            atom_dim=self.atom_dim,
            n_atoms=n_atoms,
            family=family,
            rank=rank,
            boundary_zero_scratch=False,  # synthetic test allows internal scratch
            gate_init_s=gate_init_s,
            gate_init_t=gate_init_t,
            bias=bias,
            allow_soft_stiefel=allow_soft_stiefel,
            polar_precision=polar_precision,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., d_in) → output: (..., d_in)."""
        # Zero-pad to atom_dim
        zeros = torch.zeros(*x.shape[:-1], 2, device=x.device, dtype=x.dtype)
        x_padded = torch.cat([x, zeros], dim=-1)
        y = self.stack(x_padded)
        return y[..., : self.d_in]

    def stiefel_violation(self) -> float:
        return self.stack.stiefel_violation()


# =============================================================================
# Sanity check
# =============================================================================

if __name__ == "__main__":
    print("=== StateMapResidualStack sanity check ===")

    # State-map stack at d_model=3, D=5, k=8 atoms (soft-Stiefel ablation
    # default-True for backward compat with v1; canonical row uses
    # use_inner_gate=False)
    stack = StateMapResidualStack(
        d_model=3, atom_dim=5, n_atoms=8,
        family="stiefel", rank=2,
        boundary_zero_scratch=False,
        allow_soft_stiefel=True,
    )
    print(f"  {stack}")
    print(f"  Init Stiefel violation: {stack.stiefel_violation():.2e}")
    print(f"  Constrained params: {sum(p.numel() for p in stack.constrained_params()):,}")
    print(f"  Real params: {sum(p.numel() for p in stack.real_params()):,}")

    # Forward + trace
    x = torch.randn(2, 5, requires_grad=True)
    y, trace = stack(x, return_trace=True)
    print(f"  Forward: x={tuple(x.shape)} → y={tuple(y.shape)}")
    print(f"  Trace length: {len(trace)} (= n_atoms+1)")
    print(f"  Internal scratch magnitudes through stack:")
    for i, t in enumerate(trace):
        print(f"    after atom {i if i > 0 else 'init'}: "
              f"scratch_mag={t[..., 3:].abs().max().item():.4f}")

    # Backward
    y.sum().backward()
    print(f"  Q grad nonzero: {sum(p.grad.norm().item() for p in stack.constrained_params()):.4f}")
    print(f"  Real grad nonzero: {sum(p.grad.norm().item() for p in stack.real_params()):.4f}")

    print("\n=== StateMapRegressionModel sanity check ===")
    model = StateMapRegressionModel(d_in=3, n_atoms=8, family="stiefel", rank=2,
                                     allow_soft_stiefel=True)
    print(f"  Stack: {model.stack}")
    x = torch.randn(4, 3)
    y = model(x)
    print(f"  Forward: x={tuple(x.shape)} → y={tuple(y.shape)}")

    target = torch.randn_like(y)
    loss = F.mse_loss(y, target)
    print(f"  Init MSE loss: {loss.item():.4f}")
    loss.backward()
    print(f"  Backward OK")
