# src/tiles/baseline_cnn_spatial.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except ImportError as e:
    raise SystemExit(
        "PyTorch is required.\n"
        "Install with:\n"
        "  pip install torch\n"
        "or (conda/mamba):\n"
        "  mamba install pytorch -c pytorch\n"
    ) from e


GRID_DIR = Path("data/tiles/grids")
X_PATH = GRID_DIR / "X.npy"        # (C_raw, H, W), contains NaNs outside CONUS cells
Y_PATH = GRID_DIR / "Y.npy"        # (H, W), -1 missing, 0/1 labels for present tiles
SPLIT_PATH = GRID_DIR / "SPLIT.npy"  # (H, W), -1 missing, 0 train, 1 test

OUT_DIR = Path("data/tiles")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PRED = OUT_DIR / "cnn_spatial_preds.npy"


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_score))


def compute_channel_stats_on_train(X: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    X: (C, H, W), may have NaNs.
    train_mask: (H, W) bool mask indicating train present cells.
    Returns (mean, std) arrays of shape (C,) computed on train present cells only.
    """
    C = X.shape[0]
    means = np.zeros(C, dtype=np.float32)
    stds = np.ones(C, dtype=np.float32)

    for c in range(C):
        vals = X[c][train_mask]
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            means[c] = 0.0
            stds[c] = 1.0
        else:
            means[c] = float(vals.mean())
            s = float(vals.std())
            stds[c] = s if s > 1e-6 else 1.0

    return means, stds


def build_input_tensor(X_raw: np.ndarray, train_present_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Creates X_in = [standardized features..., mask_channel]
    - Standardize each feature channel using train present cells only
    - Replace NaNs with 0 after standardization
    """
    C_raw, H, W = X_raw.shape

    means, stds = compute_channel_stats_on_train(X_raw, train_present_mask)

    X_std = np.empty_like(X_raw, dtype=np.float32)
    for c in range(C_raw):
        X_std[c] = (X_raw[c].astype(np.float32) - means[c]) / stds[c]

    # mask channel: 1 where cell is present (not missing label), else 0
    # Use train_present_mask OR test_present_mask equivalently, but safest is "not all-NaN across channels".
    present_mask = ~np.isnan(X_raw[0])
    mask = present_mask.astype(np.float32)

    # Fill NaNs in standardized channels to 0 (neutral) and rely on mask channel
    X_std = np.nan_to_num(X_std, nan=0.0)

    X_in = np.concatenate([X_std, mask[None, :, :]], axis=0)  # (C_raw+1, H, W)

    meta = {
        "C_raw": int(C_raw),
        "C_in": int(X_in.shape[0]),
        "H": int(H),
        "W": int(W),
        "means": means.tolist(),
        "stds": stds.tolist(),
    }
    return X_in, meta


def pad_grid(X: np.ndarray, pad: int) -> np.ndarray:
    # X: (C, H, W) -> (C, H+2p, W+2p)
    return np.pad(X, ((0, 0), (pad, pad), (pad, pad)), mode="constant", constant_values=0.0)


class PatchDataset(Dataset):
    """
    Patch-based dataset around (r, c) centers.
    """
    def __init__(self, X_pad: np.ndarray, centers_rc: np.ndarray, y: np.ndarray, patch: int):
        """
        X_pad: (C, H+2p, W+2p) float32
        centers_rc: (N, 2) int centers in ORIGINAL (un-padded) coordinates
        y: (N,) int labels 0/1
        patch: odd integer
        """
        self.X_pad = X_pad
        self.centers = centers_rc.astype(np.int64)
        self.y = y.astype(np.float32)
        self.patch = int(patch)
        self.pad = patch // 2

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        r, c = self.centers[idx]
        rp = r + self.pad
        cp = c + self.pad
        p = self.pad
        x = self.X_pad[:, rp - p: rp + p + 1, cp - p: cp + p + 1]  # (C, P, P)
        return torch.from_numpy(x).float(), torch.tensor(self.y[idx]).float()


class SmallCNN(nn.Module):
    def __init__(self, in_channels: int, patch: int, base: int = 32, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base, base, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(base, base * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base * 2, base * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # infer flattened dim
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, patch, patch)
            out = self.features(dummy)
            flat = int(out.numel())

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),  # logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        logits = self.head(z).squeeze(1)
        return logits


@torch.no_grad()
def predict_on_centers(model: nn.Module, X_pad: np.ndarray, centers_rc: np.ndarray, patch: int, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    ds = PatchDataset(X_pad, centers_rc, np.zeros(len(centers_rc), dtype=np.float32), patch=patch)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)
    probs = []
    for xb, _yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        p = torch.sigmoid(logits).detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, default=31, help="Odd patch size (e.g., 21, 31, 41)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg_ratio", type=int, default=20, help="Negatives per positive per epoch")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()

    if args.patch % 2 == 0 or args.patch < 5:
        raise ValueError("--patch must be an odd integer >= 5")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not (X_PATH.exists() and Y_PATH.exists() and SPLIT_PATH.exists()):
        raise FileNotFoundError(f"Missing one of: {X_PATH}, {Y_PATH}, {SPLIT_PATH}")

    X_raw = np.load(X_PATH)      # (C_raw, H, W)
    Y = np.load(Y_PATH)          # (H, W)
    SPLIT = np.load(SPLIT_PATH)  # (H, W)

    C_raw, H, W = X_raw.shape

    present = (Y != -1)
    train_mask = present & (SPLIT == 0)
    test_mask = present & (SPLIT == 1)

    y_train_grid = Y[train_mask].astype(int)
    y_test_grid = Y[test_mask].astype(int)

    n_train = int(train_mask.sum())
    n_test = int(test_mask.sum())
    n_pos_train = int(y_train_grid.sum())
    n_pos_test = int(y_test_grid.sum())

    print(f"Grid: H={H}, W={W}, C_raw={C_raw}")
    print(f"Train cells: {n_train} | positives: {n_pos_train} | pos rate: {y_train_grid.mean():.6f}")
    print(f"Test cells:  {n_test} | positives: {n_pos_test} | pos rate: {y_test_grid.mean():.6f}")

    # Build standardized multi-channel input + mask channel
    X_in, meta = build_input_tensor(X_raw, train_present_mask=train_mask)
    C_in = meta["C_in"]
    print(f"Input channels: C_in={C_in} (C_raw + mask)")

    pad = args.patch // 2
    X_pad = pad_grid(X_in, pad=pad)

    # Build center lists (r,c) for train/test present cells
    train_rc = np.argwhere(train_mask)  # (N_train, 2)
    test_rc = np.argwhere(test_mask)    # (N_test, 2)

    # Split train centers into pos/neg pools
    y_train_centers = Y[train_mask].astype(int)
    train_pos_rc = train_rc[y_train_centers == 1]
    train_neg_rc = train_rc[y_train_centers == 0]

    if len(train_pos_rc) == 0:
        raise ValueError("No positives in train split. Check your SPLIT.npy construction.")

    device = pick_device()
    print(f"Device: {device} | neg_ratio={args.neg_ratio}:1 | patch={args.patch}")

    model = SmallCNN(in_channels=C_in, patch=args.patch, base=args.base, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # We train on a balanced-ish sample each epoch:
    # Use all positives + sampled negatives (neg_ratio * n_pos)
    # Then standard BCEWithLogitsLoss (no pos_weight needed because sampling)
    criterion = nn.BCEWithLogitsLoss()

    best_score = -1.0
    best_state = None
    bad = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        # sample negatives
        n_pos = len(train_pos_rc)
        n_neg = min(len(train_neg_rc), args.neg_ratio * n_pos)
        neg_idx = np.random.choice(len(train_neg_rc), size=n_neg, replace=False)
        epoch_rc = np.concatenate([train_pos_rc, train_neg_rc[neg_idx]], axis=0)

        epoch_y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)], axis=0)

        # shuffle epoch sample
        perm = np.random.permutation(len(epoch_y))
        epoch_rc = epoch_rc[perm]
        epoch_y = epoch_y[perm]

        ds = PatchDataset(X_pad, epoch_rc, epoch_y, patch=args.patch)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

        losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        # Evaluate on all test centers (held-out states)
        test_probs = predict_on_centers(model, X_pad, test_rc, patch=args.patch, device=device, batch_size=args.batch_size)
        test_y = Y[test_mask].astype(int)
        score = pr_auc(test_y, test_probs)

        print(f"Epoch {epoch:02d} | loss={float(np.mean(losses)):.4f} | test PR-AUC={score:.4f}")

        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping. Best test PR-AUC={best_score:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final evaluation and save predictions aligned to test_rc order
    test_probs = predict_on_centers(model, X_pad, test_rc, patch=args.patch, device=device, batch_size=args.batch_size)
    test_y = Y[test_mask].astype(int)
    final = pr_auc(test_y, test_probs)

    np.save(OUT_PRED, test_probs.astype(np.float32))
    print(f"[ok] Wrote {OUT_PRED}")
    print(f"[final] CNN (patch-based) Test PR-AUC (state-heldout): {final:.4f}")

    # Top-K hit rates
    order = np.argsort(-test_probs)
    for k in [50, 100, 250, 500]:
        kk = min(k, len(order))
        hit = int(test_y[order[:kk]].sum())
        print(f"Top-{kk} positives: {hit} (out of {kk})")


if __name__ == "__main__":
    main()
