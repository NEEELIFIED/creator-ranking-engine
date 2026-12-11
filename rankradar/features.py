"""Features built only from public creator metrics and the brand's brief."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import Brief, is_related

CREATOR_FEATURES = [
    "log_followers", "engagement_rate", "like_rate", "comment_rate", "share_rate",
    "comment_like_ratio", "view_rate", "posts_per_week", "posting_cv", "growth_30d",
    "india_share", "log_cost",
]
PAIR_FEATURES = [
    "niche_same", "niche_related", "text_similarity", "audience_gap",
    "log_budget_ratio", "over_budget", "awareness",
]
FEATURES = CREATOR_FEATURES + PAIR_FEATURES


def creator_features(creators: pd.DataFrame) -> pd.DataFrame:
    """Per-creator features. Never reads the hidden ``_`` columns."""
    followers = creators["followers"].to_numpy(dtype=float)
    likes = creators["avg_likes"].to_numpy(dtype=float)
    comments = creators["avg_comments"].to_numpy(dtype=float)
    shares = creators["avg_shares"].to_numpy(dtype=float)
    out = pd.DataFrame(index=creators.index)
    out["log_followers"] = np.log10(followers)
    out["engagement_rate"] = (likes + comments + shares) / followers
    out["like_rate"] = likes / followers
    out["comment_rate"] = comments / followers
    out["share_rate"] = shares / followers
    out["comment_like_ratio"] = comments / np.maximum(likes, 1.0)
    out["view_rate"] = creators["avg_views"].to_numpy(dtype=float) / followers
    for col in ["posts_per_week", "posting_cv", "growth_30d", "india_share"]:
        out[col] = creators[col].to_numpy(dtype=float)
    out["log_cost"] = np.log10(creators["est_cost"].to_numpy(dtype=float))
    return out


class TextEmbedder:
    """Small text embedding: TF-IDF over words and word pairs, reduced with SVD (LSA)."""

    def __init__(self, dim: int = 24, seed: int = 0):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=dim, random_state=seed)

    def fit(self, texts: list[str]) -> "TextEmbedder":
        self.svd.fit(self.vectorizer.fit_transform(texts))
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        z = self.svd.transform(self.vectorizer.transform(texts))
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)


def pair_features(brief: Brief, creators: pd.DataFrame, cfeats: pd.DataFrame, cemb: np.ndarray,
                  embedder: TextEmbedder, brief_emb: np.ndarray | None = None) -> pd.DataFrame:
    """Features for each (brief, creator) pair, in the column order of ``FEATURES``."""
    if brief_emb is None:
        brief_emb = embedder.transform([brief.text()])[0]
    niches = creators["niche"].to_numpy()
    out = cfeats.copy()
    out["niche_same"] = (niches == brief.niche).astype(float)
    out["niche_related"] = np.array([is_related(brief.niche, n) for n in niches], dtype=float)
    out["text_similarity"] = cemb @ brief_emb
    out["audience_gap"] = np.abs(out["india_share"].to_numpy() - brief.target_india_share)
    out["log_budget_ratio"] = out["log_cost"].to_numpy() - np.log10(brief.budget)
    out["over_budget"] = (out["log_budget_ratio"].to_numpy() > 0).astype(float)
    out["awareness"] = float(brief.objective == "awareness")
    return out[FEATURES]
