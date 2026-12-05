"""Deterministic width-2 Grassmann CAFC diagnostic (Appendix C.4, Figure 6).

Rank-1 projectors A and B realize residual blocks x + s*A*ReLU(B*x+b).
On the slice x_init=(0,y), the readout is g(0)+w1.T@(state-x_init).
The approximant is the continuous piecewise-linear interpolant of either
0.5+0.15*sin(2*pi*y)+0.10*sin(10*pi*y), or the seven-jump BV target below.

This is a univariate interpolation experiment with no training. Its measured
N^-2 and N^-1 errors do not test a depth rate for the multidimensional CAFC
theorem. N counts residual folds, with width fixed at two.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ---------------- Geometry: totally-nonzero ONB on R^2 ----------------

def totally_nonzero_onb(theta: float):
    """Return (w_1, w_2) where w_2 = (cos t, sin t) is all-positive and
    w_1 is the orthogonal complement (totally nonzero).

    Requires t in (0, pi/2) so cos t > 0, sin t > 0, and w_1 = (-sin t, cos t)
    has both entries nonzero.
    """
    assert 0.0 < theta < np.pi / 2
    w2 = np.array([np.cos(theta), np.sin(theta)])
    w1 = np.array([-np.sin(theta), np.cos(theta)])
    assert np.all(w2 > 0)
    assert np.all(np.abs(w1) > 1e-9)
    return w1, w2


# ---------------- CAFC atom on Gr(1, 2) ----------------

def make_op_block(w_p, w_q, c, beta, j_active, K_max_norm):
    """Build a single Grassmann-constrained residual block realizing the
    fold x -> x + c * w_p * ReLU(nu * w_q^T x + beta) on the compact ball
    of radius K_max_norm, with rank-1 projectors A, B in Gr(1, 2).

    Implementation:
      A = w_p w_p^T, B = w_q w_q^T (both rank-1 projectors).
      Block: F(x) = x + s * A * ReLU(B x + b) with t = 1 (CAFC route).

      The argument of ReLU is (w_q^T x) * w_q + b in R^2. The j_active
      coordinate carries the active read; the inactive coordinate is
      bias-killed below zero on the ball.

      Surviving read coefficient nu = (w_q)[j_active], which we keep
      positive (else flip sign of w_q -- equivalent fold since
      w_q w_q^T is the same projector).

      A * (ReLU_value * e_j_active) = ReLU_value * (w_p)[j_active] * w_p,
      so to match the target amplitude c we set s = c / (w_p)[j_active].
    """
    if w_q[j_active] < 0:
        w_q = -w_q  # equivalent rank-1 projector w_q w_q^T = (-w_q)(-w_q)^T
    nu = w_q[j_active]
    assert nu > 0
    assert abs(w_p[j_active]) > 1e-12, "w_p[j_active] must be nonzero"

    A = np.outer(w_p, w_p)
    B = np.outer(w_q, w_q)

    # Bias-kill: for m != j_active, choose b[m] strictly negative on the
    # whole ball of radius K_max_norm around origin.
    # The argument component m is (w_q^T x) * (w_q)[m] + b[m].
    # On the K-ball, |w_q^T x| <= K_max_norm. So
    # b[m] < -K_max_norm * |(w_q)[m]| - 1 suffices.
    b = np.zeros(2)
    b[j_active] = beta  # active bias (target shift)
    for m in range(2):
        if m != j_active:
            b[m] = -K_max_norm * abs(w_q[m]) - 1.0

    s = c / w_p[j_active]
    t = 1.0
    return s, A, B, b, t, nu


def apply_block(x, s, A, B, b, t):
    """Vectorized residual block for a batch x of shape (N, 2)."""
    pre = t * (B @ x.T).T + b
    return x + s * (A @ np.maximum(0.0, pre).T).T


def apply_blocks(x, blocks):
    for (s, A, B, b, t, _nu) in blocks:
        x = apply_block(x, s, A, B, b, t)
    return x


# ---------------- Target and staircase construction ----------------

def target_g_smooth(y):
    """Smooth target: two-scale C^infinity function on [0, 1]:
        g(y) = 0.5 + 0.15 sin(2 pi y) + 0.10 sin(10 pi y)
    Single-period and 5x components give a visibly richer curve while
    preserving boundedness; the C^2 norm is finite, so the CPWL
    interpolant attains O(N^{-2}) error.
    """
    return (0.5
            + 0.15 * np.sin(2.0 * np.pi * y)
            + 0.10 * np.sin(10.0 * np.pi * y))


def target_g_bv_step(y):
    """Non-smooth BV target: 7-jump staircase with non-dyadic break points
    and mixed-sign amplitudes. In BV([0, 1]) with TV = 1.40, not continuous.
    Break points are deliberately non-dyadic so they do not align with the
    uniform 1/N grid for any N in {4, 8, 16, ...}.
    """
    jumps = [0.11, 0.23, 0.34, 0.47, 0.58, 0.71, 0.83]
    heights = [0.20, -0.15, 0.30, -0.25, 0.20, -0.20, 0.10]
    out = np.full_like(y, 0.25, dtype=float)
    for j, h in zip(jumps, heights):
        out = out + h * (y >= j).astype(float)
    return out


TARGETS = {"smooth": target_g_smooth, "bv_step": target_g_bv_step}


def build_op_resnet(target_fn, N: int, theta: float = np.pi / 3,
                    K_max_norm: float = 2.0):
    """Construct N CAFC folds approximating target_fn via a Grassmann ResNet.

    Each fold writes in direction w_p = w_1 and reads in direction w_q = w_2
    in a totally-nonzero ONB (w_2 all-positive). Inner gate t = 1 throughout
    (CAFC route uses only outer gate s).

    Strategy: build a CPWL (continuous piecewise linear) approximant of
    target_fn with N ReLU pieces, breakpoints at y_k = k/N for k=0..N-1.
    Each ReLU piece is realized by one Grassmann residual block via
    make_op_block (above). For BV step targets the CPWL fit is the only
    approximation source; for smooth targets the CPWL gets the C^2 rate.
    """
    w1, w2 = totally_nonzero_onb(theta)
    j_active = 1  # use coordinate 1; w_2[1] = sin(theta) > 0
    sin_theta = np.sin(theta)

    y_break = np.linspace(0.0, 1.0, N + 1)
    g_break = target_fn(y_break)
    slopes = (g_break[1:] - g_break[:-1]) * N

    a = np.zeros(N)
    a[0] = slopes[0]
    a[1:] = slopes[1:] - slopes[:-1]
    g0 = g_break[0]

    # Each fold contributes c_ell * ReLU(sin(theta)^2 * y + beta_ell).
    # Rescale to match a_k * ReLU(y - y_break[k]) using positive homogeneity:
    # ReLU(alpha * (y - y_k)) = alpha * ReLU(y - y_k) for alpha > 0.
    alpha = sin_theta ** 2
    blocks = []
    for k in range(N):
        c_ell = a[k] / alpha
        beta_ell = -alpha * y_break[k]
        blocks.append(make_op_block(w1, w2, c=c_ell, beta=beta_ell,
                                    j_active=j_active, K_max_norm=K_max_norm))
    return blocks, w1, w2, g0, j_active


# ---------------- Evaluation ----------------

def readout(state, x_init, w1):
    """Readout: L_out(state, x_init) = w_1^T (state - x_init).
    With w_p = w_1 in all folds, state - x_init = sum_ell c_ell * w_1 * ReLU(...)
    which lies along w_1; the readout extracts the scalar coefficient.
    Plus the constant g0 for the staircase initial level.
    """
    return ((state - x_init) @ w1)


def evaluate_approximant(target_name: str, N: int, n_grid: int = 8192,
                         theta: float = np.pi / 3):
    """Evaluate the N-fold CAFC approximant on a uniform y-grid; return L1 error."""
    target_fn = TARGETS[target_name]
    blocks, w1, w2, g0, j_active = build_op_resnet(target_fn, N, theta=theta)
    y = np.linspace(0.0, 1.0, n_grid)
    x_init = np.column_stack([np.zeros_like(y), y])
    state = apply_blocks(x_init.copy(), blocks)
    out = g0 + readout(state, x_init, w1)
    g_true = target_fn(y)
    l1 = np.mean(np.abs(out - g_true))
    return l1, y, out, g_true


# ---------------- Main: depth-vs-error ----------------

def verify_grassmann_constraints(blocks, atol=1e-10):
    """Sanity check: each block uses A, B in Gr(1, 2)
    (rank-1 orthogonal projectors).

    Conditions for P in Gr(k, d):
      P = P^T (symmetric), P^2 = P (idempotent), tr(P) = k.
    """
    for i, (s, A, B, b, t, _nu) in enumerate(blocks):
        for name, M in [("A", A), ("B", B)]:
            assert M.shape == (2, 2), f"block {i} {name}: shape {M.shape}"
            assert np.allclose(M, M.T, atol=atol), f"block {i} {name}: not symmetric"
            assert np.allclose(M @ M, M, atol=atol), f"block {i} {name}: not idempotent"
            assert abs(np.trace(M) - 1.0) < atol, \
                f"block {i} {name}: trace {np.trace(M)} != 1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", "--out_dir", dest="out_dir", type=str,
                        default="results/cafc")
    parser.add_argument("--theta", type=float, default=np.pi / 3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sanity-verify the Grassmann constraints on a representative block set.
    sample_blocks, *_ = build_op_resnet(target_g_smooth, N=16,
                                        theta=args.theta)
    verify_grassmann_constraints(sample_blocks)
    print("Grassmann Gr(1, 2) constraint verification: PASSED")
    print("  (each block uses rank-1 orthogonal projectors A, B)\n")

    # Ns for rate fit start at 8: the smooth target has a 5x harmonic
    # (sin(10 pi y)), and N=4 severely undersamples it (the Nyquist
    # threshold for a 5-cycle is N ~ 10), which would pull the smooth
    # log-log slope shallow by mixing the undersampled regime into the fit.
    # We still show N=4 in the approximant panels to make the
    # undersampling visible.
    Ns = [8, 16, 32, 64, 128, 256]
    results = {}
    for tname in ("smooth", "bv_step"):
        print(f"\n=== Target: {tname} ===")
        print(f"{'N':>5}  {'L1 error':>14}")
        print("-" * 24)
        l1s = []
        for N in Ns:
            l1, _, _, _ = evaluate_approximant(tname, N, theta=args.theta)
            l1s.append(l1)
            print(f"{N:>5}  {l1:>14.6e}")
        slope, _ = np.polyfit(np.log(Ns), np.log(l1s), 1)
        print(f"Log-log slope: {slope:.3f}")
        results[tname] = {"Ns": Ns, "l1_errors": l1s, "slope": float(slope)}

    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps({
        "theta": args.theta,
        "manifold": "Gr(1, 2)",
        "route": "CAFC fold-and-cut, t = 1, outer gate s only, width = 2",
        "targets": {
            "smooth": "0.5 + 0.15 sin(2 pi y) + 0.10 sin(10 pi y) on [0,1] (C^infty)",
            "bv_step": "0.25 + sum a_j*1{y>=b_j}; b=[0.11,0.23,0.34,0.47,0.58,0.71,0.83], a=[0.20,-0.15,0.30,-0.25,0.20,-0.20,0.10]",
        },
        "interpolation_reference_rates": {
            "smooth": "C^2-rate O(N^{-2}) for piecewise-linear interpolant",
            "bv_step": "O(N^{-1}) univariate piecewise-linear interpolation behavior for this finite-jump BV target",
        },
        "results": results,
    }, indent=2))
    print(f"\nResults written to {json_path}")

    # Layout: 3-row grid.
    #   Row 1 (full width): rate plot.
    #   Row 2 (4 small panels): smooth approximant at N in {4, 16, 64, 256}.
    #   Row 3 (4 small panels): BV approximant at N in {4, 16, 64, 256}.
    view_Ns = [4, 16, 64, 256]
    fig = plt.figure(figsize=(12.5, 8.0))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.35, 1.0, 1.0],
                          hspace=0.45, wspace=0.32)
    ax_rate = fig.add_subplot(gs[0, :])

    for tname, color, label in [("smooth", "C0", "smooth target"),
                                 ("bv_step", "C3", "BV staircase")]:
        ax_rate.loglog(Ns, results[tname]["l1_errors"],
                       "o-", color=color, linewidth=1.5, markersize=7,
                       label=f"{label} (slope {results[tname]['slope']:.2f})")
    ax_rate.loglog(Ns, results["bv_step"]["l1_errors"][0]
                   * (np.array(Ns) / Ns[0]) ** (-1.0),
                   "k--", linewidth=0.9, alpha=0.6,
                   label=r"$\propto N^{-1}$ (BV)")
    ax_rate.loglog(Ns, results["smooth"]["l1_errors"][0]
                   * (np.array(Ns) / Ns[0]) ** (-2.0),
                   "k:", linewidth=0.9, alpha=0.6,
                   label=r"$\propto N^{-2}$ ($C^2$)")
    ax_rate.set_xlabel(r"depth $N$ (number of CAFC folds)")
    ax_rate.set_ylabel(r"$L^1$ error")
    ax_rate.set_title("CAFC construction depth vs. approximation error")
    ax_rate.legend(loc="lower left", fontsize=8)
    ax_rate.grid(True, which="both", alpha=0.3)

    # Per-N approximant panels (separate subpanel for each N).
    y_t = np.linspace(0.0, 1.0, 4096)
    g_smooth_true = target_g_smooth(y_t)
    g_bv_true = target_g_bv_step(y_t)

    smooth_color = plt.cm.viridis(0.45)
    bv_color = plt.cm.plasma(0.45)

    smooth_ylim = (g_smooth_true.min() - 0.05, g_smooth_true.max() + 0.05)
    bv_ylim = (g_bv_true.min() - 0.05, g_bv_true.max() + 0.05)

    for col, N in enumerate(view_Ns):
        # Smooth row.
        ax_s = fig.add_subplot(gs[1, col])
        _, y, out, _ = evaluate_approximant("smooth", N, theta=args.theta)
        ax_s.plot(y_t, g_smooth_true, "k-", linewidth=1.2, alpha=0.7)
        ax_s.plot(y, out, "-", color=smooth_color, linewidth=1.4)
        ax_s.set_title(fr"smooth, $N={N}$", fontsize=9)
        ax_s.set_ylim(smooth_ylim)
        ax_s.grid(True, alpha=0.3)
        if col == 0:
            ax_s.set_ylabel("output", fontsize=9)
        else:
            ax_s.set_yticklabels([])
        ax_s.set_xticklabels([])

        # BV row.
        ax_b = fig.add_subplot(gs[2, col])
        _, y, out, _ = evaluate_approximant("bv_step", N, theta=args.theta)
        ax_b.plot(y_t, g_bv_true, "k-", linewidth=1.2, alpha=0.7)
        ax_b.plot(y, out, "-", color=bv_color, linewidth=1.4)
        ax_b.set_title(fr"BV, $N={N}$", fontsize=9)
        ax_b.set_ylim(bv_ylim)
        ax_b.set_xlabel("$y$", fontsize=9)
        ax_b.grid(True, alpha=0.3)
        if col == 0:
            ax_b.set_ylabel("output", fontsize=9)
        else:
            ax_b.set_yticklabels([])

    fig_path = out_dir / "cafc_construction_rate.pdf"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure written to {fig_path}")


if __name__ == "__main__":
    main()
