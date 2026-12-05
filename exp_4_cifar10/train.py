#!/usr/bin/env python
"""
Projection Ablation Experiment: fourteen conditions testing which projection
components (symmetry, rank, eigenvalue clamping, parametrization) matter.

Conditions 0-6: Projection-on-W (AdamW step on W, then project)
  0: none (AdamW control)
  1: symmetrize only — W <- (W+W^T)/2
  2: stiefel — SVD, W <- UV^T (full rank, all sigma=1)
  3: truncated_svd — SVD, W <- U_r S_r V_r^T (rank r, unclamped)
  4: partial_isometry — SVD, W <- U_r V_r^T (rank r, sigma=1)
  5: symmetric_lowrank — Sym+EVD, W <- Q_r L_r Q_r^T (rank r, unclamped lambda)
  6: full_projector — Sym+EVD, W <- Q_r Q_r^T (rank r, lambda=1)

Conditions 7-13: Parametrized (maintain factors, derive W)
  7: uv_sym lr=1e-3 — maintain U,V; W=(UV^T+VU^T)/2
  8: uv_sym lr=2e-3
  9: qq_stiefel lr=1e-3 — maintain Q; QR-project Q; W=QQ^T
  10: qq_stiefel lr=2e-3
  11: uv_sym lr=1e-3, factor rank=80
  12: uv_sym lr=2e-3, factor rank=80
  13: qq_free  lr=2e-3 — maintain Q; W=QQ^T; NO QR projection (free Q)

All: 512x8 MLP, CIFAR-10, 400 epochs, aug, dropout=0.05, WD=0 on square layers.
"""

import argparse
import math
import json
import sys
import traceback
from pathlib import Path
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# Model
# ============================================================

class ConstantWidthMLP(nn.Module):
    def __init__(self, width=512, depth=8, dropout=0.05):
        super().__init__()
        self.fc_in = nn.Linear(3072, width, bias=True)
        self.hidden = nn.ModuleList([
            nn.Linear(width, width, bias=True)
            for _ in range(depth - 1)
        ])
        self.fc_out = nn.Linear(width, 10, bias=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x):
        x = x.view(-1, 3072)
        x = torch.relu(self.fc_in(x))
        if self.dropout:
            x = self.dropout(x)
        for layer in self.hidden:
            x = torch.relu(layer(x))
            if self.dropout:
                x = self.dropout(x)
        return self.fc_out(x)


# ============================================================
# Initialization helpers
# ============================================================

@torch.no_grad()
def initialize_on_grassmann(W, r):
    """Initialize weight as rank-r symmetric projector (a=1, b=0)."""
    assert W.ndim == 2 and W.shape[0] == W.shape[1]
    n = W.size(0)
    device, dtype = W.device, W.dtype
    Q, _ = torch.linalg.qr(torch.randn(n, n, device=device, dtype=dtype))
    D = torch.zeros(n, device=device, dtype=dtype)
    D[:r] = 1.0
    P = Q @ torch.diag(D) @ Q.T
    return 0.5 * (P + P.T)


@torch.no_grad()
def extract_top_r_eigenvectors(W, r):
    """Extract top-r eigenvectors from symmetric-ish matrix."""
    S = 0.5 * (W + W.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(S)
    indices = torch.argsort(eigenvalues, descending=True)
    return eigenvectors[:, indices[:r]]


# ============================================================
# Projection functions (conditions 0-6)
# ============================================================

PROJECTION_TYPES = [
    'none', 'symmetrize', 'stiefel', 'truncated_svd',
    'partial_isometry', 'symmetric_lowrank', 'full_projector',
    'uv_sym', 'qq_stiefel', 'qq_free'
]


@torch.no_grad()
def apply_projection(W, proj_type, r):
    """Apply projection to weight matrix W in-place."""
    if proj_type == 'none':
        return W

    elif proj_type == 'symmetrize':
        return 0.5 * (W + W.T)

    elif proj_type == 'stiefel':
        U, S, Vh = torch.linalg.svd(W)
        return U @ Vh

    elif proj_type == 'truncated_svd':
        U, S, Vh = torch.linalg.svd(W)
        return U[:, :r] @ torch.diag(S[:r]) @ Vh[:r, :]

    elif proj_type == 'partial_isometry':
        U, S, Vh = torch.linalg.svd(W)
        return U[:, :r] @ Vh[:r, :]

    elif proj_type == 'symmetric_lowrank':
        S = 0.5 * (W + W.T)
        eigenvalues, eigenvectors = torch.linalg.eigh(S)
        # Select by magnitude (best rank-r symmetric approximation)
        indices = torch.argsort(eigenvalues.abs(), descending=True)
        Q_r = eigenvectors[:, indices[:r]]
        Lambda_r = eigenvalues[indices[:r]]
        return Q_r @ torch.diag(Lambda_r) @ Q_r.T

    elif proj_type == 'full_projector':
        S = 0.5 * (W + W.T)
        eigenvalues, eigenvectors = torch.linalg.eigh(S)
        indices = torch.argsort(eigenvalues, descending=True)
        Q_r = eigenvectors[:, indices[:r]]
        P = Q_r @ Q_r.T
        return 0.5 * (P + P.T)

    else:
        raise ValueError(f"Unknown projection: {proj_type}")


# ============================================================
# LR schedule
# ============================================================

def cosine_lr(step, total_steps, warmup_steps, base_lr):
    if step < warmup_steps:
        return base_lr * (step / max(warmup_steps, 1))
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, test_loader, train_loader):
    model.eval()
    accs = []
    for loader in [test_loader, train_loader]:
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(next(model.parameters()).device), labels.to(next(model.parameters()).device)
            outputs = model(images)
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
        accs.append(100 * correct / total)
    return accs[0], accs[1]  # test, train


# ============================================================
# Factor helpers for parametrized conditions
# ============================================================

def derive_W_uv(U, V):
    """W = (UV^T + VU^T) / 2"""
    return (U @ V.T + V @ U.T) / 2


def derive_W_qq(Q):
    """W = QQ^T"""
    return Q @ Q.T


def compute_factor_grads_uv(G, U, V):
    """dL/dU = G_sym @ V, dL/dV = G_sym @ U"""
    G_sym = 0.5 * (G + G.T)
    return G_sym @ V, G_sym @ U


def compute_factor_grads_qq(G, Q):
    """dL/dQ = 2 * G_sym @ Q"""
    G_sym = 0.5 * (G + G.T)
    return 2 * G_sym @ Q


# ============================================================
# Main training
# ============================================================

def make_transforms():
    """Training augmentation and test normalization used for CIFAR-10."""
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616))
    ])
    return transform_train, transform_test


def train(args, history):
    transform_train, transform_test = make_transforms()
    if args.smoke:
        generator = torch.Generator().manual_seed(8071)
        train_dataset = TensorDataset(
            torch.randn(16, 3, 32, 32, generator=generator),
            torch.randint(0, 10, (16,), generator=generator))
        test_dataset = TensorDataset(
            torch.randn(8, 3, 32, 32, generator=generator),
            torch.randint(0, 10, (8,), generator=generator))
    else:
        train_dataset = torchvision.datasets.CIFAR10(
            root=args.data_dir, train=True, transform=transform_train, download=True)
        test_dataset = torchvision.datasets.CIFAR10(
            root=args.data_dir, train=False, transform=transform_test, download=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Model
    model = ConstantWidthMLP(
        width=args.width, depth=args.depth, dropout=args.dropout
    ).to(args.device)

    # Separate square vs rect params
    square_params = []
    rect_params = []
    for name, p in model.named_parameters():
        if 'hidden' in name and 'weight' in name:
            assert p.shape[0] == p.shape[1], f"{name}: {p.shape}"
            square_params.append((name, p))
        else:
            rect_params.append(p)

    print(f"Square layers: {len(square_params)}")
    print(f"Rect params: {len(rect_params)}")

    # Initialize ALL square layers on Grassmann (same init for all conditions)
    with torch.no_grad():
        for name, p in square_params:
            p.data = initialize_on_grassmann(p.data, args.rank)
            print(f"  {name} -> Grassmann G_{{1,0,{args.rank}}}")

    # ---- Setup optimizers ----
    is_parametrized = args.projection in ('uv_sym', 'qq_stiefel', 'qq_free')

    # Rect optimizer (always)
    rect_weights = [p for p in rect_params if p.ndim > 1]
    rect_biases = [p for p in rect_params if p.ndim == 1]
    optimizer_rect = AdamW([
        {'params': rect_weights, 'weight_decay': args.wd},
        {'params': rect_biases, 'weight_decay': 0.0}
    ], lr=args.lr)

    factor_data = []
    factor_tensors = []
    optimizer_factors = None
    optimizer_square = None

    if is_parametrized:
        # Extract factors from Grassmann-initialized W
        # factor_rank controls the dimension of U,V (or Q)
        fr = args.factor_rank
        for name, p in square_params:
            Q_r = extract_top_r_eigenvectors(p.data, fr)
            if args.projection == 'uv_sym':
                U = Q_r.clone().requires_grad_(True)
                V = Q_r.clone().requires_grad_(True)
                factor_data.append({
                    'name': name, 'param': p, 'U': U, 'V': V
                })
                factor_tensors.extend([U, V])
            else:  # qq_stiefel or qq_free (same factor; differ only in
                  # whether QR projection is applied after each step)
                Q = Q_r.clone().requires_grad_(True)
                factor_data.append({
                    'name': name, 'param': p, 'Q': Q
                })
                factor_tensors.append(Q)
            print(f"  {name}: factors extracted (factor_rank={fr}, "
                  f"max_rank(W)={2*fr if args.projection=='uv_sym' else fr})")

        optimizer_factors = AdamW(
            factor_tensors, lr=args.lr, weight_decay=0.0
        )
    else:
        # Projection-on-W: AdamW directly on square layer weights
        optimizer_square = AdamW(
            [p for _, p in square_params], lr=args.lr, weight_decay=0.0
        )

    # ---- Training loop ----
    criterion = nn.CrossEntropyLoss()
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    # A reporting cutoff does not change total_steps or the LR schedule.
    observed_epochs = args.stop_after_epoch or args.epochs
    for epoch in range(observed_epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        epoch_step_norm = 0.0
        epoch_proj_norm = 0.0
        norm_count = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(next(model.parameters()).device), labels.to(next(model.parameters()).device)
            step = epoch * len(train_loader) + batch_idx
            lr = cosine_lr(step, total_steps, warmup_steps, args.lr)

            if is_parametrized:
                # ---- PARAMETRIZED PATH ----

                # Derive W from current factors and set as layer weight
                with torch.no_grad():
                    for fd in factor_data:
                        if args.projection == 'uv_sym':
                            W_cur = derive_W_uv(fd['U'].data, fd['V'].data)
                        else:
                            W_cur = derive_W_qq(fd['Q'].data)
                        fd['old_W'] = fd['param'].data.clone()
                        fd['param'].data = W_cur

                # Forward + backward
                model.zero_grad()
                optimizer_factors.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()

                # Transfer gradients: dL/dW -> dL/d(factors)
                with torch.no_grad():
                    for fd in factor_data:
                        G = fd['param'].grad
                        if G is None:
                            continue
                        if args.projection == 'uv_sym':
                            g_U, g_V = compute_factor_grads_uv(
                                G, fd['U'].data, fd['V'].data
                            )
                            fd['U'].grad = g_U
                            fd['V'].grad = g_V
                        else:
                            fd['Q'].grad = compute_factor_grads_qq(
                                G, fd['Q'].data
                            )

                # Clip rect + factor gradients
                torch.nn.utils.clip_grad_norm_(
                    list(rect_params) + factor_tensors, args.grad_clip
                )

                # Step optimizers
                for pg in optimizer_factors.param_groups:
                    pg['lr'] = lr
                optimizer_factors.step()

                # QR projection for qq_stiefel (NOT for qq_free —
                # qq_free leaves Q to drift freely under AdamW; the rank-r
                # bilinear-form structure is preserved by the
                # parametrization but the Stiefel constraint is NOT
                # enforced. This is condition C13: control for the
                # manifold-step contribution beyond rank-k structure).
                if args.projection == 'qq_stiefel':
                    with torch.no_grad():
                        for fd in factor_data:
                            Q_proj, _ = torch.linalg.qr(fd['Q'].data)
                            fd['Q'].data = Q_proj
                # else: args.projection == 'qq_free' — no projection step.

                # Compute step norm in W-space
                with torch.no_grad():
                    for fd in factor_data:
                        if args.projection == 'uv_sym':
                            W_new = derive_W_uv(fd['U'].data, fd['V'].data)
                        else:
                            W_new = derive_W_qq(fd['Q'].data)
                        sn = (W_new - fd['old_W']).norm().item()
                        epoch_step_norm += sn
                        norm_count += 1

            else:
                # ---- PROJECTION PATH ----

                # Save pre-step W
                with torch.no_grad():
                    old_Ws = {n: p.data.clone() for n, p in square_params}

                # Forward + backward
                model.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip
                )

                # AdamW step on square layers
                for pg in optimizer_square.param_groups:
                    pg['lr'] = lr
                optimizer_square.step()

                # Apply projection + measure norms
                with torch.no_grad():
                    for name, p in square_params:
                        pre_proj = p.data.clone()
                        p.data = apply_projection(
                            p.data, args.projection, args.rank
                        )
                        sn = (pre_proj - old_Ws[name]).norm().item()
                        pn = (p.data - pre_proj).norm().item()
                        epoch_step_norm += sn
                        epoch_proj_norm += pn
                        norm_count += 1

            # Rect optimizer step (always)
            for pg in optimizer_rect.param_groups:
                pg['lr'] = lr
            optimizer_rect.step()

            running_loss += loss.item()

        # ---- Epoch summary ----
        elapsed = time.time() - t0
        avg_loss = running_loss / len(train_loader)
        avg_sn = epoch_step_norm / max(norm_count, 1)
        avg_pn = epoch_proj_norm / max(norm_count, 1)
        # For factor conditions, preserve the weight used in the last training
        # forward pass. Do not refresh it after the final factor update.
        test_acc, train_acc = evaluate(model, test_loader, train_loader)

        history['epoch_losses'].append(avg_loss)
        history['test_accs'].append(test_acc)
        history['train_accs'].append(train_acc)
        history['epoch_times'].append(elapsed)
        history['step_norms'].append(avg_sn)
        history['proj_norms'].append(avg_pn)
        if test_acc > history['best_test_acc']:
            history['best_test_acc'] = test_acc

        print(f"Epoch {epoch+1}/{args.epochs}, "
              f"Loss: {avg_loss:.4f}, "
              f"Train: {train_acc:.2f}%, Test: {test_acc:.2f}%, "
              f"Time: {elapsed:.1f}s, LR: {lr:.6f}, "
              f"StepNorm: {avg_sn:.4f}, ProjNorm: {avg_pn:.4f}")

    return history


# ============================================================
# Main
# ============================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="CIFAR-10 C0-C13 projection experiments.")
    parser.add_argument("--projection", required=True, choices=PROJECTION_TYPES)
    parser.add_argument("--condition", default=None, help="Optional C0-C13 identifier for output metadata.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rank", type=int, default=160)
    parser.add_argument("--factor-rank", "--factor_rank", dest="factor_rank", type=int, default=None)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=400, help="Epoch budget used by the LR schedule.")
    parser.add_argument("--stop-after-epoch", type=int, default=None,
                        help="Export an earlier observation without shortening the LR schedule.")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=256)
    parser.add_argument("--warmup-epochs", "--warmup_epochs", dest="warmup_epochs", type=int, default=5)
    parser.add_argument("--grad-clip", "--grad_clip", dest="grad_clip", type=float, default=1.0)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--data-dir", default="data/cifar10")
    parser.add_argument("--output", default=None, help="Output JSON path; default is derived under --output-dir.")
    parser.add_argument("--output-dir", default="results/cifar10")
    parser.add_argument("--smoke", action="store_true", help="Use small generated image tensors, without downloading CIFAR-10.")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)
    if args.factor_rank is None:
        args.factor_rank = args.rank
    if not (1 <= args.rank <= args.width and 1 <= args.factor_rank <= args.width):
        parser.error("rank and factor-rank must lie between 1 and width")
    if args.epochs < 1 or args.batch_size < 1 or args.depth < 1:
        parser.error("epochs, batch-size and depth must be positive")
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs:
        parser.error("stop-after-epoch must be in [1, epochs]")
    return args


def finite_json(value):
    """Keep failed numerical histories valid JSON; status remains failed."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    return value


def main(argv=None):
    args = parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    history = {key: [] for key in ["epoch_losses", "test_accs", "train_accs",
                                  "epoch_times", "step_norms", "proj_norms"]}
    history["best_test_acc"] = 0.0
    record = {
        "schema_version": 1,
        "mode": "smoke" if args.smoke else "cifar10",
        "config": vars(args).copy(),
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "device": args.device},
        "run_status": "failed",
        "history": history,
    }
    print(json.dumps({"configuration": vars(args)}, indent=2), flush=True)
    exit_code = 0
    try:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for a small smoke check.")
        train(args, history)
        if not all(math.isfinite(v) for k, values in history.items()
                   if isinstance(values, list) for v in values):
            raise FloatingPointError("A non-finite value occurred in the recorded history.")
        record["run_status"] = "partial" if len(history["test_accs"]) < args.epochs else "complete"
    except Exception as exc:
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        traceback.print_exc()
        exit_code = 1
    record["completed_epochs"] = len(history["test_accs"])
    record["scheduled_epochs"] = args.epochs
    record["observation_cutoff"] = args.stop_after_epoch
    if history["test_accs"]:
        record["metrics"] = {"best_test_accuracy": history["best_test_acc"],
                             "final_test_accuracy": history["test_accs"][-1]}
    name = f"{args.condition or args.projection}_seed{args.seed}.json"
    output = Path(args.output) if args.output else Path(args.output_dir) / name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(finite_json(record), indent=2, allow_nan=False) + "\n")
    print(f"Saved {record['run_status']} record: {output}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
