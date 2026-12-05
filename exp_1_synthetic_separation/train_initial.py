"""Synthetic Lipschitz-separation experiments on [0,1]^8.

T1/T3/T6 use composition-only Grassmann blocks; T2/T4 use Grassmann
residual blocks with scalar gates; T5/T7 are unconstrained controls.
Targets are a Lip-2 linear function, a continuous Lip-8 triangular wave,
and a sinusoid with Lipschitz constant 0.3*pi. See Appendix C.3, Table 6.

The fit criterion stored as ``success`` concerns approximation error; a
false value is an observed optimization outcome, not an execution failure.
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Manifold projections ─────────────────────────────────────────────

@torch.no_grad()
def project_grassmann(W, r, a=1.0, b=0.0):
    """Project to Gr_{a,b}(r,d)."""
    n = W.size(0)
    device, dtype = W.device, W.dtype
    S = 0.5 * (W + W.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(S)
    indices = torch.argsort(eigenvalues, descending=(a > b))
    Q_r = eigenvectors[:, indices[:r]]
    P = Q_r @ Q_r.T
    c = a - b
    I = torch.eye(n, device=device, dtype=dtype)
    result = b * I + c * P
    return 0.5 * (result + result.T)


@torch.no_grad()
def initialize_grassmann(n, r, device, dtype, a=1.0, b=0.0):
    """Random element of Gr_{a,b}(r,d)."""
    Q, _ = torch.linalg.qr(torch.randn(n, n, device=device, dtype=dtype))
    D = torch.zeros(n, device=device, dtype=dtype)
    D[:r] = 1.0
    P = Q @ torch.diag(D) @ Q.T
    c = a - b
    I = torch.eye(n, device=device, dtype=dtype)
    result = b * I + c * P
    return 0.5 * (result + result.T)


# ── Target functions ─────────────────────────────────────────────────

def target_linear(x, lip_constant=2.0):
    """f(x) = lip_constant * x_1. Lip = lip_constant."""
    return lip_constant * x[:, 0:1]


def target_sawtooth(x, k=4):
    """f(x) = sawtooth(k * x_1) on [0,1]. Lip = 2k.
    sawtooth(t) = 2 * |t - floor(t+0.5)| maps [0,1] to [0,1] with k folds."""
    t = k * x[:, 0:1]
    return 2.0 * torch.abs(t - torch.floor(t + 0.5))


def target_smooth_low_lip(x, lip_constant=0.3):
    """f(x) = lip_constant * sin(pi * x_1). Lip = lip_constant * pi.
    For lip_constant=0.3, actual Lip ≈ 0.94 < 1."""
    return lip_constant * torch.sin(math.pi * x[:, 0:1])


# ── Network blocks ───────────────────────────────────────────────────

class CompositionBlock(nn.Module):
    def __init__(self, d, manifold, rank):
        super().__init__()
        self.d = d
        self.manifold = manifold
        self.rank = rank
        self.W = nn.Parameter(torch.empty(d, d))
        self.bias = nn.Parameter(torch.empty(d))
        self._init()

    def _init(self):
        if self.manifold == 'grassmann':
            self.W.data.copy_(initialize_grassmann(self.d, self.rank, self.W.device, self.W.dtype))
        else:
            nn.init.kaiming_normal_(self.W)
        nn.init.uniform_(self.bias, -1.0 / (self.d ** 0.5), 1.0 / (self.d ** 0.5))

    def forward(self, x):
        return F.relu(F.linear(x, self.W, self.bias))


class ResidualBlock(nn.Module):
    def __init__(self, d, manifold, rank):
        super().__init__()
        self.d = d
        self.manifold = manifold
        self.rank = rank
        self.A = nn.Parameter(torch.empty(d, d))
        self.B = nn.Parameter(torch.empty(d, d))
        self.bias = nn.Parameter(torch.empty(d))
        self.s = nn.Parameter(torch.tensor(0.1))  # initial scalar gate for Table 6
        self._init()

    def _init(self):
        if self.manifold == 'grassmann':
            self.A.data.copy_(initialize_grassmann(self.d, self.rank, self.A.device, self.A.dtype))
            self.B.data.copy_(initialize_grassmann(self.d, self.rank, self.B.device, self.B.dtype))
        else:
            nn.init.kaiming_normal_(self.A)
            nn.init.kaiming_normal_(self.B)
        nn.init.uniform_(self.bias, -1.0 / (self.d ** 0.5), 1.0 / (self.d ** 0.5))

    def forward(self, x):
        h = F.relu(F.linear(x, self.B, self.bias))
        out = F.linear(h, self.A)
        return x + self.s * out


class SyntheticNet(nn.Module):
    """Network for function approximation on [0,1]^d → R.

    For composition-only with manifold constraints, input_proj and output_proj
    are also norm-constrained to maintain the global 1-Lipschitz property.
    input_proj is projected to Stiefel (||W||_op=1) after each step.
    output_proj is projected to have ||W||_op ≤ 1 after each step.
    This ensures the full network satisfies Lip(f) ≤ 1 when all blocks have
    ||W||_op ≤ 1, making the obstruction theorem test valid.

    Grassmann residual networks use the same input/output constraints.
    Unconstrained controls initialize these projections with unit norm but
    do not re-project them after optimizer updates.
    """

    def __init__(self, input_dim, width, depth, manifold, rank, residual):
        super().__init__()
        # Input/output use Stiefel matrices (||V||_op = 1) to maintain global Lip bound.
        # V_in ∈ St(input_dim, width): shape (width, input_dim), V^T V = I
        # V_out ∈ St(1, width): shape (1, width), unit row vector
        self.input_proj = nn.Linear(input_dim, width, bias=True)
        self.output_proj = nn.Linear(width, 1, bias=True)
        self.manifold = manifold

        blocks = []
        for _ in range(depth):
            if residual:
                blocks.append(ResidualBlock(width, manifold, rank))
            else:
                blocks.append(CompositionBlock(width, manifold, rank))
        self.blocks = nn.ModuleList(blocks)
        self.residual = residual

        # Initialize input/output on Stiefel
        self._init_stiefel_io()

    def _init_stiefel_io(self):
        # Input: (width, input_dim) — project to Stiefel via QR
        W = self.input_proj.weight.data  # (width, input_dim)
        Q, _ = torch.linalg.qr(W)  # Q is (width, input_dim) with Q^T Q = I
        self.input_proj.weight.data.copy_(Q)
        # Output: (1, width) — normalize to unit vector
        v = self.output_proj.weight.data  # (1, width)
        self.output_proj.weight.data.copy_(v / (torch.norm(v) + 1e-8))

    def forward(self, x):
        x = F.relu(self.input_proj(x))
        for block in self.blocks:
            x = block(x)
        return self.output_proj(x)


@torch.no_grad()
def project_to_unit_op_norm(W):
    """Project rectangular matrix to have ||W||_op ≤ 1 via SVD clamping."""
    U, S, Vt = torch.linalg.svd(W, full_matrices=False)
    S_clamped = torch.clamp(S, max=1.0)
    return U @ torch.diag(S_clamped) @ Vt


@torch.no_grad()
def audit_layer_norms(model):
    """Return per-layer top singular values (operator norms) and the
    product upper bound on the model's Lipschitz constant.
    For constrained composition-only networks, prod ≤ 1 verifies nonexpansiveness."""
    norms = {}
    # Input projection
    s = torch.linalg.svdvals(model.input_proj.weight).max().item()
    norms['input_proj'] = s
    prod = s
    # Middle blocks
    for i, block in enumerate(model.blocks):
        if hasattr(block, 'W'):
            s = torch.linalg.svdvals(block.W).max().item()
            norms[f'block{i}_W'] = s
            # For residual: Lip(I + s·W) ≤ 1 + |s|·||W||·(stuff). But for comp-only, just ||W||
            if not getattr(model, 'residual', False):
                prod *= s
        if hasattr(block, 'A'):
            sA = torch.linalg.svdvals(block.A).max().item()
            sB = torch.linalg.svdvals(block.B).max().item()
            norms[f'block{i}_A'] = sA
            norms[f'block{i}_B'] = sB
            # Residual contribution: 1 + |s_gate|·||A||·||B|| (loose)
            if hasattr(block, 's'):
                prod *= (1.0 + abs(block.s.item()) * sA * sB)
    # Output projection
    s = torch.linalg.svdvals(model.output_proj.weight).max().item()
    norms['output_proj'] = s
    prod *= s
    norms['_prod_upper_bound'] = prod
    norms['_max_layer_norm'] = max(v for k, v in norms.items() if not k.startswith('_'))
    return norms


@torch.no_grad()
def project_weights(model, manifold, rank):
    """Project constrained weights back to manifold.
    Also projects input_proj and output_proj to ||W||_op ≤ 1
    to maintain global Lipschitz bound for the obstruction test."""
    # Project input/output to Stiefel (||W||_op = 1) for global Lip bound.
    # Input: (width, input_dim) → QR to get orthonormal columns
    # Output: (1, width) → normalize to unit vector
    if manifold != 'none':
        W_in = model.input_proj.weight.data
        Q, _ = torch.linalg.qr(W_in)
        model.input_proj.weight.data.copy_(Q)
        v_out = model.output_proj.weight.data
        model.output_proj.weight.data.copy_(v_out / (torch.norm(v_out) + 1e-8))

    if manifold == 'none':
        return
    for block in model.blocks:
        if hasattr(block, 'W'):
            block.W.data.copy_(project_grassmann(block.W.data, rank))
        if hasattr(block, 'A'):
            block.A.data.copy_(project_grassmann(block.A.data, rank))
            block.B.data.copy_(project_grassmann(block.B.data, rank))


# ── Training ──────────────────────────────────────────────────────────

def generate_data(n_samples, input_dim, target_fn, device):
    """Generate uniform random data on [0,1]^d with target values."""
    x = torch.rand(n_samples, input_dim, device=device)
    y = target_fn(x)
    return x, y


def train(model, target_fn, manifold, rank, device, config):
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['epochs'], eta_min=config['lr'] * 0.01)

    # Fixed test set for evaluation
    x_test, y_test = generate_data(config['n_test'], config['input_dim'], target_fn, device)

    history = []
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        # Fresh training batch each epoch
        x_train, y_train = generate_data(config['n_train'], config['input_dim'], target_fn, device)

        optimizer.zero_grad()
        pred = model(x_train)
        loss = F.mse_loss(pred, y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Project back to manifold
        project_weights(model, manifold, rank)

        # Evaluate
        model.eval()
        with torch.no_grad():
            pred_test = model(x_test)
            test_mse = F.mse_loss(pred_test, y_test).item()
            # Compute empirical Lipschitz estimate via random pairs
            if len(x_test) > 100:
                # Sample 500 random pairs for more robust estimate
                idx1 = torch.randint(len(x_test), (500,))
                idx2 = torch.randint(len(x_test), (500,))
                dx = x_test[idx1] - x_test[idx2]
                dy = pred_test[idx1] - pred_test[idx2]
                dists = torch.norm(dx, dim=1)
                mask = dists > 1e-6  # avoid division by zero
                if mask.any():
                    lip_ratios = torch.abs(dy[mask].squeeze()) / dists[mask]
                    emp_lip = lip_ratios.max().item()
                else:
                    emp_lip = 0.0
            else:
                emp_lip = 0.0

        record = {
            'epoch': epoch,
            'train_mse': loss.item(),
            'test_mse': test_mse,
            'emp_lip': emp_lip,
        }
        # Log gate values
        for i, block in enumerate(model.blocks):
            if hasattr(block, 's'):
                record[f's_{i}'] = block.s.item()

        # Per-layer SVD audit every 25 epochs (cheap but not free)
        if epoch == 1 or epoch % 25 == 0 or epoch == config['epochs']:
            norms = audit_layer_norms(model)
            record['lip_per_layer'] = norms
            record['prod_upper_bound'] = norms['_prod_upper_bound']
            record['max_layer_norm'] = norms['_max_layer_norm']

        history.append(record)

        if epoch % 50 == 0 or epoch == 1:
            extra = ''
            if 'prod_upper_bound' in record:
                extra = f" | prod_lip≤{record['prod_upper_bound']:.3f} max_layer={record['max_layer_norm']:.3f}"
            print(f"  [{epoch:4d}/{config['epochs']}] train_mse={loss.item():.6f} "
                  f"test_mse={test_mse:.6f} emp_lip={emp_lip:.2f}{extra}")
            sys.stdout.flush()

    return history


# ── Conditions ────────────────────────────────────────────────────────

CONDITIONS = {
    # Lip-2 linear target: f(x) = 2*x_1
    'T1': {'manifold': 'grassmann', 'residual': False, 'target': 'lip2',
            'desc': 'Grassmann comp → Lip-2 linear (should FAIL)'},
    'T2': {'manifold': 'grassmann', 'residual': True,  'target': 'lip2',
            'desc': 'Grassmann resid+s → Lip-2 linear (should SUCCEED)'},

    # k-fold sawtooth: Lip = 2k
    'T3': {'manifold': 'grassmann', 'residual': False, 'target': 'sawtooth',
            'desc': 'Grassmann comp → sawtooth (should FAIL)'},
    'T4': {'manifold': 'grassmann', 'residual': True,  'target': 'sawtooth',
            'desc': 'Grassmann residual+s → sawtooth (default initialization may not fit)' },
    'T5': {'manifold': 'none',      'residual': False, 'target': 'sawtooth',
            'desc': 'Unconstrained comp → sawtooth (should SUCCEED)'},

    # Control: Lip < 1 target (both should succeed)
    'T6': {'manifold': 'grassmann', 'residual': False, 'target': 'lowlip',
            'desc': 'Grassmann comp → Lip<1 (should SUCCEED — within barrier)'},

    # Control: unconstrained residual+s, separates "unconstrained helps" from "residual helps"
    'T7': {'manifold': 'none',      'residual': True,  'target': 'sawtooth',
            'desc': 'Unconstrained resid+s → sawtooth (should SUCCEED, separates unconstr vs resid)'},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition', type=str, required=True,
                        choices=list(CONDITIONS.keys()))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--input_dim', type=int, default=8)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--rank_frac', type=float, default=0.5)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--n_train', type=int, default=1024)
    parser.add_argument('--n_test', type=int, default=2048)
    parser.add_argument('--sawtooth_k', type=int, default=4,
                        help='Number of folds for sawtooth target')
    parser.add_argument('--output_dir', type=str, default='./results')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()

    cond = CONDITIONS[args.condition]
    rank = max(1, int(args.width * args.rank_frac))

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device_name = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; choose --device cpu for a small check.')
    device = torch.device(device_name)

    # Select target function
    if cond['target'] == 'lip2':
        target_fn = lambda x: target_linear(x, lip_constant=2.0)
        target_lip = 2.0
    elif cond['target'] == 'sawtooth':
        target_fn = lambda x: target_sawtooth(x, k=args.sawtooth_k)
        target_lip = 2.0 * args.sawtooth_k
    elif cond['target'] == 'lowlip':
        target_fn = lambda x: target_smooth_low_lip(x, lip_constant=0.3)
        target_lip = 0.3 * math.pi  # ≈ 0.94 < 1
    else:
        raise ValueError(f"Unknown target: {cond['target']}")

    print(f"Condition {args.condition}: {cond['desc']}")
    print(f"  manifold={cond['manifold']}, residual={cond['residual']}")
    print(f"  target={cond['target']}, target_lip={target_lip:.2f}")
    print(f"  width={args.width}, depth={args.depth}, rank={rank}")
    print(f"  seed={args.seed}, device={device}")
    sys.stdout.flush()

    model = SyntheticNet(
        input_dim=args.input_dim, width=args.width, depth=args.depth,
        manifold=cond['manifold'], rank=rank, residual=cond['residual'],
    ).to(device)

    # Initialize on manifold
    project_weights(model, cond['manifold'], rank)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters: {n_params:,}")
    sys.stdout.flush()

    config = {
        'epochs': args.epochs,
        'lr': args.lr,
        'n_train': args.n_train,
        'n_test': args.n_test,
        'input_dim': args.input_dim,
    }

    t0 = time.time()
    history = train(model, target_fn, cond['manifold'], rank, device, config)
    elapsed = time.time() - t0

    final_mse = history[-1]['test_mse']
    final_lip = history[-1]['emp_lip']
    best_mse = min(r['test_mse'] for r in history)

    print(f"\nDone in {elapsed:.0f}s. Final MSE={final_mse:.6f}, "
          f"Best MSE={best_mse:.6f}, Emp Lip={final_lip:.2f}, Target Lip={target_lip:.2f}")

    # Determine success/failure using final MSE (not best, to avoid test leakage)
    # Threshold scales with target: low-lip targets have smaller range
    if cond['target'] == 'lowlip':
        mse_threshold = 0.005
    else:
        mse_threshold = 0.01
    success = final_mse < mse_threshold
    print(f"{'SUCCESS' if success else 'FAIL'}: final_mse={final_mse:.6f} {'<' if success else '>='} {mse_threshold}")

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    result = {
        'condition': args.condition,
        'config': {**cond, 'rank': rank, 'seed': args.seed, 'width': args.width,
                   'depth': args.depth, 'epochs': args.epochs, 'lr': args.lr,
                   'target_lip': target_lip, 'sawtooth_k': args.sawtooth_k},
        'best_mse': best_mse,
        'final_mse': final_mse,
        'final_emp_lip': final_lip,
        'success': success,
        'history': history,
    }
    result['invocation'] = vars(args)
    result['protocol'] = 'adam_no_warmup'
    fname = f"{args.condition}_seed{args.seed}.json"
    with open(os.path.join(args.output_dir, fname), 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Saved to {fname}")


if __name__ == '__main__':
    main()
