"""Synthetic creators and brand briefs.

Everything in this project is generated here; no real creator or brand data is used.
Columns that start with an underscore are hidden ground truth. Only the simulator
(``true_value``) may read them, never the ranking models.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

NICHES = ["fitness", "beauty", "tech", "food", "travel", "gaming", "finance", "fashion"]

NICHE_WORDS = {
    "fitness": ["workout", "gym", "protein", "yoga", "running", "strength", "mobility", "fat loss"],
    "beauty": ["skincare", "makeup", "serum", "glow", "haircare", "lipstick", "spf", "routine"],
    "tech": ["gadgets", "smartphones", "laptops", "unboxing", "ai tools", "coding", "reviews", "desk setup"],
    "food": ["recipes", "street food", "baking", "home cooking", "vegan", "cafes", "snacks", "spicy"],
    "travel": ["backpacking", "mountains", "beaches", "hotels", "itineraries", "road trips", "budget travel", "treks"],
    "gaming": ["esports", "live streams", "fps", "console", "mobile games", "walkthroughs", "speedruns", "pc builds"],
    "finance": ["investing", "stocks", "mutual funds", "budgeting", "credit cards", "taxes", "savings", "crypto"],
    "fashion": ["streetwear", "outfits", "styling", "ethnic wear", "sneakers", "lookbook", "thrift", "trends"],
}

PRODUCTS = {
    "fitness": ["protein bar", "fitness band", "gym wear", "whey protein"],
    "beauty": ["vitamin c serum", "matte lipstick", "sunscreen", "hair oil"],
    "tech": ["wireless earbuds", "budget smartphone", "laptop stand", "smartwatch"],
    "food": ["instant noodles", "cold brew coffee", "spice mix", "healthy snacks"],
    "travel": ["travel backpack", "hotel booking app", "power bank", "cabin luggage"],
    "gaming": ["gaming mouse", "mobile game", "gaming headset", "controller"],
    "finance": ["investing app", "credit card", "budgeting app", "term insurance"],
    "fashion": ["sneakers", "ethnic wear", "denim jacket", "sunglasses"],
}

RELATED_NICHES = {
    frozenset(pair)
    for pair in [
        ("fitness", "food"), ("beauty", "fashion"), ("tech", "gaming"),
        ("finance", "tech"), ("travel", "food"), ("fitness", "fashion"),
    ]
}

GENERIC_WORDS = ["daily", "vlogs", "creator", "tips", "honest", "stories", "shorts", "reels", "community", "weekly"]
_HANDLE_BITS = ["daily", "real", "the", "just", "hey", "its", "with", "by"]


def is_related(a: str, b: str) -> bool:
    return a != b and frozenset((a, b)) in RELATED_NICHES


def niche_affinity(brand_niche: str, creator_niche: str) -> float:
    """How well a creator's niche suits a brand (hidden truth used by the simulator)."""
    if brand_niche == creator_niche:
        return 1.0
    return 0.45 if is_related(brand_niche, creator_niche) else 0.12


@dataclass
class Brief:
    """What a brand tells us about its campaign."""

    niche: str
    product: str
    description: str
    target_india_share: float = 0.8
    budget: float = 100_000.0  # rupees per creator post
    objective: str = "conversions"  # or "awareness"

    def text(self) -> str:
        return f"{self.niche} {self.product} {self.description}"

    def to_dict(self) -> dict:
        return asdict(self)


def _bio(rng: np.random.Generator, niche: str) -> str:
    words = [str(w) for w in rng.choice(NICHE_WORDS[niche], size=int(rng.integers(3, 6)), replace=False)]
    if rng.random() < 0.5:  # many creators post a bit outside their main niche
        other = str(rng.choice([n for n in NICHES if n != niche]))
        words.append(str(rng.choice(NICHE_WORDS[other])))
    words += [str(w) for w in rng.choice(GENERIC_WORDS, size=2, replace=False)]
    rng.shuffle(words)
    return " · ".join(words)


def generate_creators(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    """Generate creators with realistic-looking (but synthetic) public metrics."""
    rng = np.random.default_rng(seed)
    niche = rng.choice(NICHES, size=n)
    followers = np.clip(np.exp(rng.normal(10.6, 1.35, n)), 2_000, 8_000_000).round()

    # Hidden truth: genuine engagement falls as accounts grow; some accounts buy followers.
    er_true = np.clip(0.09 * (followers / 1e4) ** -0.22 * np.exp(rng.normal(0, 0.35, n)), 0.004, 0.3)
    heavy_faker = rng.random(n) < 0.12
    fake_ratio = np.where(heavy_faker, rng.beta(6, 5, n), rng.beta(2, 14, n))
    view_rate = rng.uniform(0.15, 0.9, n)
    real = followers * (1 - fake_ratio)

    # Public metrics: bought likes and views inflate the numbers, comments are harder to fake.
    avg_likes = real * er_true * 0.9 + followers * fake_ratio * rng.uniform(0.0, 0.05, n)
    avg_comments = real * er_true * rng.uniform(0.02, 0.07, n) + followers * fake_ratio * 0.0004
    avg_shares = real * er_true * rng.uniform(0.01, 0.05, n)
    avg_views = real * view_rate + followers * fake_ratio * rng.uniform(0.0, 0.15, n)
    growth = rng.normal(0.025, 0.04, n) + heavy_faker * fake_ratio * rng.uniform(0.0, 0.6, n)
    india_share = np.where(rng.random(n) < 0.8, rng.beta(6, 2, n), rng.beta(2, 5, n))
    posts_per_week = np.clip(rng.gamma(2.0, 1.6, n), 0.2, 14)

    return pd.DataFrame({
        "handle": [f"@{rng.choice(_HANDLE_BITS)}{nch}{i:04d}" for i, nch in enumerate(niche)],
        "niche": niche.astype(str),
        "bio": [_bio(rng, str(nch)) for nch in niche],
        "followers": followers.astype(int),
        "avg_likes": avg_likes.round().astype(int),
        "avg_comments": avg_comments.round().astype(int),
        "avg_shares": avg_shares.round().astype(int),
        "avg_views": avg_views.round().astype(int),
        "posts_per_week": posts_per_week.round(1),
        "posting_cv": rng.uniform(0.1, 1.6, n).round(2),  # variation in gaps between posts
        "growth_30d": growth.round(4),
        "india_share": india_share.round(2),
        "est_cost": np.maximum(np.round(0.6 * followers ** 0.92, -2), 500).astype(int),
        "_er_true": er_true,
        "_fake_ratio": fake_ratio,
        "_view_rate": view_rate,
    })


def generate_briefs(n: int = 360, seed: int = 11) -> list[Brief]:
    """Generate brand campaign briefs."""
    rng = np.random.default_rng(seed)
    briefs = []
    for _ in range(n):
        niche = str(rng.choice(NICHES))
        product = str(rng.choice(PRODUCTS[niche]))
        cues = ", ".join(str(w) for w in rng.choice(NICHE_WORDS[niche], size=3, replace=False))
        briefs.append(Brief(
            niche=niche,
            product=product,
            description=f"Launch campaign for our {product}. Audience into {cues}.",
            target_india_share=float(np.round(rng.uniform(0.4, 0.95), 2)),
            budget=float(np.round(np.exp(rng.normal(11.4, 0.9)), -3)),
            objective=str(rng.choice(["conversions", "awareness"], p=[0.6, 0.4])),
        ))
    return briefs


def sample_candidates(creators: pd.DataFrame, brief: Brief, k: int, rng: np.random.Generator,
                      same_niche_share: float = 0.4) -> np.ndarray:
    """Pick k candidate creators for a brief: some from its niche, the rest from anywhere else."""
    niches = creators["niche"].to_numpy()
    same = np.flatnonzero(niches == brief.niche)
    other = np.flatnonzero(niches != brief.niche)
    n_same = min(len(same), int(round(k * same_niche_share)))
    idx = np.concatenate([rng.choice(same, n_same, replace=False), rng.choice(other, k - n_same, replace=False)])
    rng.shuffle(idx)
    return idx


def true_value(brief: Brief, creators: pd.DataFrame, rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulated campaign outcome for each creator (hidden truth).

    Pass ``rng`` to add the noise you would see in real campaign results.
    """
    aff = np.array([niche_affinity(brief.niche, n) for n in creators["niche"]])
    fake = creators["_fake_ratio"].to_numpy()
    real_followers = creators["followers"].to_numpy() * (1 - fake)
    er = creators["_er_true"].to_numpy()
    reach = real_followers * creators["_view_rate"].to_numpy()
    audience_fit = np.clip(1 - np.abs(creators["india_share"].to_numpy() - brief.target_india_share), 0, 1)
    consistency = 1 / (1 + creators["posting_cv"].to_numpy())
    if brief.objective == "awareness":
        value = (aff ** 1.3 * (np.log1p(reach) / 10) ** 2.2 * (er * 100) ** 0.4
                 * audience_fit ** 2 * consistency ** 0.5)
    else:
        value = (aff ** 1.6 * (er * 100) ** 0.9 * (np.log1p(real_followers) / 10) ** 0.8
                 * audience_fit ** 2.5 * consistency ** 0.6 * (1 - fake) ** 1.5)
    value = np.where(creators["est_cost"].to_numpy() > brief.budget, value * 0.15, value)
    if rng is not None:
        value = value * np.exp(rng.normal(0, 0.12, len(value)))
    return value
