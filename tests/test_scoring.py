from rankradar.data import generate_creators
from rankradar.features import FEATURES, creator_features
from rankradar.scoring import HeuristicScorer


def test_features_never_use_hidden_truth():
    assert not any(name.startswith("_") for name in FEATURES)


def test_scores_are_between_0_and_100():
    feats = creator_features(generate_creators(500, seed=1))
    scores = HeuristicScorer().fit(feats).creator_scores(feats)
    assert scores.min().min() >= 0 and scores.max().max() <= 100


def test_bought_followers_lower_authenticity():
    creators = generate_creators(3000, seed=2)
    feats = creator_features(creators)
    auth = HeuristicScorer().fit(feats).creator_scores(feats)["authenticity_score"].to_numpy()
    fake = creators["_fake_ratio"].to_numpy()
    assert auth[fake > 0.4].mean() < auth[fake < 0.1].mean() - 10
