from rankradar.data import Brief
from rankradar.model import TrainConfig
from rankradar.pipeline import rank_for_brief, train_system


def test_small_end_to_end_run():
    system = train_system(seed=3, n_creators=400, n_briefs=60, k=30, cfg=TrainConfig(epochs=3))
    assert {"NDCG@10", "Precision@10", "Value captured@10"} <= set(system.report.columns)
    ranked = rank_for_brief(system, Brief("tech", "wireless earbuds", "earbuds for mobile gamers"), top_k=5)
    assert len(ranked) == 5
    assert ranked["fit_score"].is_monotonic_decreasing
    assert list(ranked["rank"]) == [1, 2, 3, 4, 5]
