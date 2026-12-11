"""Rule-based creator scores: the transparent baseline the learned ranker has to beat."""
from __future__ import annotations

import numpy as np
import pandas as pd


class HeuristicScorer:
    """Scores from 0 to 100, based on where a creator sits relative to everyone else."""

    _COLS = ["log_followers", "view_rate", "engagement_rate", "comment_like_ratio", "posting_cv", "posts_per_week"]

    def fit(self, cfeats: pd.DataFrame) -> "HeuristicScorer":
        self.ref = {c: np.sort(cfeats[c].to_numpy(dtype=float)) for c in self._COLS}
        return self

    def _pct(self, col: str, x: pd.Series) -> np.ndarray:
        ref = self.ref[col]
        return np.searchsorted(ref, x.to_numpy(dtype=float), side="right") / len(ref)

    def creator_scores(self, feats: pd.DataFrame) -> pd.DataFrame:
        influencer = 100 * (0.6 * self._pct("log_followers", feats["log_followers"])
                            + 0.4 * self._pct("view_rate", feats["view_rate"]))
        engagement = 100 * self._pct("engagement_rate", feats["engagement_rate"])
        # Bought followers show up as sudden growth and many likes with few comments.
        growth_penalty = np.clip((feats["growth_30d"].to_numpy() - 0.08) / 0.3, 0, 1)
        authenticity = 100 * (0.7 * self._pct("comment_like_ratio", feats["comment_like_ratio"])
                              + 0.3 * (1 - growth_penalty))
        consistency = 100 * (0.5 * (1 - self._pct("posting_cv", feats["posting_cv"]))
                             + 0.5 * self._pct("posts_per_week", feats["posts_per_week"]))
        creator = 0.35 * engagement + 0.25 * influencer + 0.25 * authenticity + 0.15 * consistency
        return pd.DataFrame({
            "influencer_score": influencer,
            "engagement_score": engagement,
            "authenticity_score": authenticity,
            "consistency_score": consistency,
            "creator_score": creator,
        }, index=feats.index)

    def campaign_scores(self, pair_feats: pd.DataFrame) -> np.ndarray:
        """Creator score adjusted for niche fit, audience match and budget."""
        creator = self.creator_scores(pair_feats)["creator_score"].to_numpy()
        relevance = np.clip(
            0.25 + 0.6 * pair_feats["niche_same"].to_numpy() + 0.25 * pair_feats["niche_related"].to_numpy()
            + 0.3 * np.clip(pair_feats["text_similarity"].to_numpy(), 0, 1), 0, 1.3)
        audience = 1 - pair_feats["audience_gap"].to_numpy()
        budget = np.where(pair_feats["over_budget"].to_numpy() > 0, 0.3, 1.0)
        return creator * relevance * audience * budget
