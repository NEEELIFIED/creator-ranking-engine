"""MLP learning-to-rank model (PyTorch)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .metrics import graded_relevance, ndcg_at_k

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


class Standardizer:
    """Zero-mean, unit-variance scaling fitted on training data."""

    def fit(self, X: np.ndarray) -> "Standardizer":
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = flat.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


class MLPRanker(nn.Module):
    """Scores one (brief, creator) pair. A higher score means a better fit."""

    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32), dropout: float = 0.1):
        super().__init__()
        layers, width = [], n_features
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x)).squeeze(-1)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Last hidden layer: a learned representation of the pair (used by Neural-LinUCB)."""
        return self.body(x)


def ranknet_loss(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Pairwise RankNet loss over every candidate pair inside each campaign.

    For each pair where creator i truly did better than creator j, push score_i above score_j:
    loss = log(1 + exp(-(s_i - s_j))).
    """
    ds = scores.unsqueeze(-1) - scores.unsqueeze(-2)
    dy = targets.unsqueeze(-1) - targets.unsqueeze(-2)
    return nn.functional.softplus(-ds[dy > 1e-6]).mean()


@dataclass
class TrainConfig:
    hidden: tuple[int, ...] = (64, 32)
    dropout: float = 0.1
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 40
    batch_groups: int = 16
    loss: str = "ranknet"  # or "mse"
    patience: int = 6
    seed: int = 0


def train_ranker(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                 cfg: TrainConfig | None = None, verbose: bool = False):
    """Train on campaigns shaped (n_campaigns, n_candidates, n_features).

    Uses early stopping on validation NDCG@10 and returns (model, scaler, history).
    """
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    scaler = Standardizer().fit(X_train)
    xt = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
    yt = torch.tensor(np.log1p(y_train), dtype=torch.float32)
    xv = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
    rel_val = [graded_relevance(v) for v in y_val]
    y_mean, y_std = yt.mean(), yt.std()

    model = MLPRanker(X_train.shape[-1], cfg.hidden, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state, waited, history = -1.0, None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(len(xt))
        losses = []
        for start in range(0, len(order), cfg.batch_groups):
            batch = order[start:start + cfg.batch_groups]
            out = model(xt[batch])
            if cfg.loss == "ranknet":
                loss = ranknet_loss(out, yt[batch])
            else:
                loss = nn.functional.mse_loss(out, (yt[batch] - y_mean) / y_std)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_scores = model(xv).numpy()
        val_ndcg = float(np.mean([ndcg_at_k(r, s, 10) for r, s in zip(rel_val, val_scores)]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_ndcg@10": val_ndcg})
        if verbose:
            print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val NDCG@10 {val_ndcg:.4f}")
        if val_ndcg > best + 1e-4:
            best, waited = val_ndcg, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, history


def predict(model: MLPRanker, scaler: Standardizer, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.tensor(scaler.transform(X), dtype=torch.float32)).numpy()


def embed(model: MLPRanker, scaler: Standardizer, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model.embed(torch.tensor(scaler.transform(X), dtype=torch.float32)).numpy()
