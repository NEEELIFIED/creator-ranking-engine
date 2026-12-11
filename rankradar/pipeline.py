"""End-to-end: generate data, build features, train the ranker, evaluate, and rank for a brief."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import Brief, generate_briefs, generate_creators, sample_candidates, true_value
from .features import TextEmbedder, creator_features
from .features import pair_features as _pair_features
from .metrics import evaluate_rankings
from .model import MLPRanker, Standardizer, TrainConfig, predict, train_ranker
from .scoring import HeuristicScorer


@dataclass
class RankingSystem:
    creators: pd.DataFrame
    creator_feats: pd.DataFrame
    creator_emb: np.ndarray
    embedder: TextEmbedder
    heuristic: HeuristicScorer
    model: MLPRanker | None = None
    scaler: Standardizer | None = None
    history: list = field(default_factory=list)
    report: pd.DataFrame | None = None

    def pair_features(self, brief: Brief, idx: np.ndarray | None = None,
                      brief_emb: np.ndarray | None = None) -> pd.DataFrame:
        if idx is None:
            idx = np.arange(len(self.creators))
        return _pair_features(brief, self.creators.iloc[idx], self.creator_feats.iloc[idx],
                              self.creator_emb[idx], self.embedder, brief_emb)

    def build_groups(self, briefs: list[Brief], k: int, rng: np.random.Generator,
                     noisy: bool = True) -> dict[str, np.ndarray]:
        """One candidate list of k creators per brief, with features, outcomes and baseline scores."""
        cols = {"X": [], "values": [], "rule_score": [], "log_followers": [], "engagement_rate": []}
        brief_embs = self.embedder.transform([b.text() for b in briefs])
        for brief, emb in zip(briefs, brief_embs):
            idx = sample_candidates(self.creators, brief, k, rng)
            pf = self.pair_features(brief, idx, emb)
            cols["X"].append(pf.to_numpy(dtype=float))
            cols["values"].append(true_value(brief, self.creators.iloc[idx], rng if noisy else None))
            cols["rule_score"].append(self.heuristic.campaign_scores(pf))
            cols["log_followers"].append(pf["log_followers"].to_numpy())
            cols["engagement_rate"].append(pf["engagement_rate"].to_numpy())
        return {name: np.stack(v) for name, v in cols.items()}


def train_system(seed: int = 7, n_creators: int = 2000, n_briefs: int = 360, k: int = 60,
                 cfg: TrainConfig | None = None, verbose: bool = False) -> RankingSystem:
    rng = np.random.default_rng(seed)
    creators = generate_creators(n_creators, seed)
    briefs = generate_briefs(n_briefs, seed + 1)
    cfeats = creator_features(creators)
    embedder = TextEmbedder().fit(list(creators["bio"]) + [b.text() for b in briefs])
    system = RankingSystem(
        creators=creators,
        creator_feats=cfeats,
        creator_emb=embedder.transform(list(creators["bio"])),
        embedder=embedder,
        heuristic=HeuristicScorer().fit(cfeats),
    )

    # Split by campaign so the test campaigns are never seen in training.
    n_train, n_val = int(0.7 * n_briefs), int(0.15 * n_briefs)
    train = system.build_groups(briefs[:n_train], k, rng)
    val = system.build_groups(briefs[n_train:n_train + n_val], k, rng)
    test = system.build_groups(briefs[n_train + n_val:], k, rng, noisy=False)

    system.model, system.scaler, system.history = train_ranker(
        train["X"], train["values"], val["X"], val["values"], cfg, verbose)
    system.report = evaluate_rankings(test["values"], {
        "Followers only": test["log_followers"],
        "Engagement rate only": test["engagement_rate"],
        "Rule-based creator score": test["rule_score"],
        "MLP ranker (RankNet loss)": predict(system.model, system.scaler, test["X"]),
    })
    return system


def _flags(pf: pd.DataFrame, system: RankingSystem) -> list[list[str]]:
    few_comments = np.quantile(system.creator_feats["comment_like_ratio"], 0.1)
    flags = []
    for over, growth, clr, same, related in pf[
            ["over_budget", "growth_30d", "comment_like_ratio", "niche_same", "niche_related"]].itertuples(index=False):
        row = []
        if over:
            row.append("over budget")
        if growth > 0.15:
            row.append("follower spike")
        if clr < few_comments:
            row.append("few comments per like")
        if not same and not related:
            row.append("different niche")
        flags.append(row)
    return flags


def rank_for_brief(system: RankingSystem, brief: Brief, top_k: int = 10) -> pd.DataFrame:
    """Rank every creator for one brief and return the top ``top_k`` with their scores."""
    pf = system.pair_features(brief)
    fit = predict(system.model, system.scaler, pf.to_numpy(dtype=float))
    rule = system.heuristic.campaign_scores(pf)
    scores = system.heuristic.creator_scores(pf).reset_index(drop=True).round(1)

    out = system.creators[["handle", "niche", "followers", "est_cost"]].reset_index(drop=True)
    out["engagement_rate"] = pf["engagement_rate"].to_numpy()
    out = pd.concat([out, scores], axis=1)
    low = np.quantile(fit, 0.01)
    out["fit_score"] = np.clip(100 * (fit - low) / (fit.max() - low), 0, 100).round(1)
    out["rule_rank"] = np.argsort(np.argsort(-rule)) + 1
    out["flags"] = _flags(pf, system)
    out = out.sort_values("fit_score", ascending=False).head(top_k).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out
