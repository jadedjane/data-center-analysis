# src/tiles/baseline_tabular_nn.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Metrics / splitting
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

# Torch
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as e:
    raise SystemExit(
        "PyTorch is required for this script.\n"
        "Install it in your environment, e.g.\n"
        "  pip install torch\n"
        "or (conda/mamba)\n"
        "  mamba install pytorch -c pytorch\n"
    ) from e


DATA_PATH = Path("data/tiles/tile_table_conus_split_v2.parquet")
OUT_PRED_PATH = Path("data/tiles/tabular_nn_preds.parquet")


# ----------------------------
# Dataset
# ----------------------------
class TileTabularDataset(Dataset):
    def __init__(self, X_num: np.ndarray, X_state: np.ndarray, y: np.ndarray):
        self.X_num = torch.from_numpy(X_num).float()
        self.X_state = torch.from_numpy(X_state).long()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X_num[idx], self.X_state[idx], self.y[idx]


# ----------------------------
# Model
# ----------------------------
class TabularMLP(nn.Module):
    def __init__(
        self,
        n_num_features: int,
        n_states: int,
        state_emb_dim: int = 8,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.state_emb = nn.Embedding(n_states, state_emb_dim)

        in_dim = n_num_features + state_emb_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),  # logits
        )

    def forward(self, x_num: torch.Tensor, x_state: torch.Tensor) -> torch.Tensor:
        emb = self.state_emb(x_state)
        x = torch.cat([x_num, emb], dim=1)
        logits = self.net(x).squeeze(1)
        return logits


# ----------------------------
# Utils
# ----------------------------
@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    probs = []
    for x_num, x_state, _y in loader:
        x_num = x_num.to(device)
        x_state = x_state.to(device)
        logits = model(x_num, x_state)
        p = torch.sigmoid(logits).detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # average_precision_score is the standard PR-AUC summary
    return float(average_precision_score(y_true, y_score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--state_emb_dim", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.15)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)
    # add substation distance features
    df["dist_substation_m"] = df["dist_substation_m"].astype(float)
    df["log_dist_substation_m"] = np.log1p(df["dist_substation_m"])
    
    required = {"tile_id","y","split","state_abb","row","col","x0","y0","x1","y1","dist_substation_m"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Columns: {list(df.columns)}")

    # Features:
    # - numeric: row/col and projected coords
    # - categorical: state_abb (embedding)
    # Notes:
    # - exclude geometry (not tabular)
    # - exclude n_dc (label-adjacent; save for later auxiliary tasks)
    num_cols = [
    "row", "col",
    "x0", "y0", "x1", "y1",
    "log_dist_substation_m",
]

    # Split: respects held-out states
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    y_train_full = train_df["y"].astype(int).to_numpy()
    y_test = test_df["y"].astype(int).to_numpy()

    print(f"Data: {DATA_PATH}")
    print(f"Tiles total: {len(df)} | positives: {int(df['y'].sum())} | pos rate: {df['y'].mean():.6f}")
    print(f"Train: {len(train_df)} | positives: {int(y_train_full.sum())} | pos rate: {y_train_full.mean():.6f}")
    print(f"Test:  {len(test_df)} | positives: {int(y_test.sum())} | pos rate: {y_test.mean():.6f}")

    # Encode state_abb to integer IDs based on TRAIN only, plus an UNK token
    train_states = sorted(train_df["state_abb"].unique().tolist())
    UNK = "__UNK__"
    state_vocab = train_states + [UNK]
    state_to_id = {s: i for i, s in enumerate(state_vocab)}

    train_state_ids = train_df["state_abb"].map(state_to_id)
    if train_state_ids.isna().any():
        raise ValueError("Some train states failed to map to IDs (unexpected).")

    test_state_ids = test_df["state_abb"].map(state_to_id).fillna(state_to_id[UNK])

    # Optional: log heldout states
    heldout_states = sorted(set(test_df["state_abb"].unique()) - set(train_states))
    if heldout_states:
        print(f"[info] Heldout test-only states mapped to UNK: {heldout_states}")


    train_state_ids = train_state_ids.astype(int).to_numpy()
    test_state_ids = test_state_ids.astype(int).to_numpy()

    # Numeric arrays
    X_train_full = train_df[num_cols].to_numpy(dtype=np.float32)
    X_test = test_df[num_cols].to_numpy(dtype=np.float32)

    # Create an internal validation split inside TRAIN (stratified on y)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.val_frac, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(X_train_full, y_train_full))

    X_train, X_val = X_train_full[train_idx], X_train_full[val_idx]
    y_train, y_val = y_train_full[train_idx], y_train_full[val_idx]
    s_train, s_val = train_state_ids[train_idx], train_state_ids[val_idx]

    # Standardize numeric features (fit on train only)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Class imbalance handling: pos_weight = (#neg / #pos) on training subset
    n_pos = float(y_train.sum())
    n_neg = float((y_train == 0).sum())
    if n_pos == 0:
        raise ValueError("No positives in training split (unexpected).")
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | pos_weight (neg/pos): {pos_weight.item():.2f}")

    # DataLoaders
    train_ds = TileTabularDataset(X_train, s_train, y_train.astype(np.float32))
    val_ds = TileTabularDataset(X_val, s_val, y_val.astype(np.float32))
    test_ds = TileTabularDataset(X_test_scaled, test_state_ids, y_test.astype(np.float32))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    # Model
    model = TabularMLP(
        n_num_features=len(num_cols),
        n_states=len(state_vocab),
        state_emb_dim=args.state_emb_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    # Loss/optim
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Training with simple early stopping on val PR-AUC
    best_val = -1.0
    best_state = None
    patience = 5
    bad = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x_num, x_state, yb in train_loader:
            x_num = x_num.to(device)
            x_state = x_state.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(x_num, x_state)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Evaluate
        val_probs = predict_proba(model, val_loader, device=device)
        val_score = pr_auc(y_val, val_probs)
        train_loss = float(np.mean(losses))

        print(f"Epoch {epoch:02d} | loss={train_loss:.4f} | val PR-AUC={val_score:.4f}")

        if val_score > best_val + 1e-4:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping (no val improvement in {patience} epochs). Best val PR-AUC={best_val:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final test PR-AUC (held-out states)
    test_probs = predict_proba(model, test_loader, device=device)
    test_score = pr_auc(y_test, test_probs)
    print(f"\nTabular NN (MLP) Test PR-AUC (state-heldout): {test_score:.4f}")

    # Save predictions for mapping and diagnostics
    out = test_df[["tile_id", "state_abb", "split", "y"]].copy()
    out["y_score"] = test_probs
    OUT_PRED_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PRED_PATH, index=False)
    print(f"[ok] Wrote {OUT_PRED_PATH}")

    # Sanity checks: top predicted tiles
    top = out.sort_values("y_score", ascending=False).head(20)
    print("\nTop-20 predicted test tiles:")
    print(top[["tile_id", "state_abb", "y", "y_score"]].to_string(index=False))

    # How many of top-K are actual positives?
    for k in [50, 100, 250, 500]:
        kk = min(k, len(out))
        hit = int(out.sort_values("y_score", ascending=False).head(kk)["y"].sum())
        print(f"Top-{kk} positives: {hit} (out of {kk})")


if __name__ == "__main__":
    main()
