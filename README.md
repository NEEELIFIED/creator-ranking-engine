# 📡 RankRadar: creator ranking for brand campaigns

RankRadar ranks social media creators for a brand's campaign brief. It combines transparent creator scores, a neural learning-to-rank model (PyTorch, RankNet loss) and contextual bandits that keep learning from live campaign results.

![RankRadar app](assets/screenshot_ranking.png)

> All creators, metrics and campaign results are **synthetic**, generated in `rankradar/data.py`. No real creator or brand data is used.

## What it does

- **Scores every creator** from public metrics: influencer score (reach), engagement, authenticity (signs of bought followers and likes) and consistency, combined into one creator score.
- **Ranks creators for a specific brief** (category, product, audience location, budget, objective) with an MLP trained on past campaign outcomes using a pairwise **RankNet** loss.
- **Learns online** with contextual bandits (LinUCB, Thompson sampling, ε-greedy, and Neural-LinUCB on the MLP's learned features) and compares them by cumulative regret.
- **Explains its picks** with score bars, the rule-based rank for comparison, and flags such as `over budget`, `follower spike` or `few comments per like`.

## Results

Held-out campaigns the model never saw, 60 candidate creators each:

| Method | NDCG@10 | Precision@10 | Value captured@10 |
|---|---|---|---|
| Followers only | 0.114 | 0.082 | 0.190 |
| Engagement rate only | 0.364 | 0.289 | 0.433 |
| Rule-based creator score | 0.881 | 0.796 | 0.949 |
| **MLP ranker (RankNet loss)** | **0.978** | **0.929** | **0.993** |

![NDCG comparison](assets/ndcg_comparison.png)

Ranking by follower count alone barely beats chance: big accounts tend to have lower engagement, and follower counts can be inflated by bought followers. The rule-based score is a strong baseline. The MLP improves on it by learning how niche fit, audience location, budget and authenticity signals interact.

### Online learning with contextual bandits

![Cumulative regret](assets/bandit_regret.png)

- Random booking wastes the most (regret of 1,045 after 1,500 campaigns).
- Linear policies learn quickly. Every campaign brings different candidates, so even greedy gets some exploration for free, and LinUCB and Thompson sampling add little on top of a linear model here. This is a known result when contexts are diverse.
- The bigger win is the representation: **Neural-LinUCB**, which runs LinUCB on the MLP's last hidden layer, cuts regret by about 40% compared with the linear bandits.
- With plenty of past data the offline MLP is best. Bandits matter for cold start, new markets and changing behaviour.

## How it works

```mermaid
flowchart LR
  A[Creator metrics] --> B[Feature engineering]
  C[Brand brief] --> D[TF-IDF + SVD text embedding]
  D --> B
  B --> E[Rule-based scores]
  B --> F[MLP ranker<br>RankNet loss]
  E --> G[Ranked creators + flags]
  F --> G
  F -->|last hidden layer| H[Neural-LinUCB]
  B --> I[LinUCB / Thompson / ε-greedy]
```

| Module | What's inside |
|---|---|
| `rankradar/data.py` | Synthetic creators (with hidden fake-follower ratios and true engagement), campaign briefs, simulated campaign outcomes |
| `rankradar/features.py` | Engagement, like, comment and share rates, comment-to-like ratio, view rate, posting consistency, growth, cost; brief-to-creator niche match, text similarity, audience gap, budget fit |
| `rankradar/scoring.py` | Percentile-based influencer, engagement, authenticity, consistency and creator scores |
| `rankradar/model.py` | PyTorch MLP (64 → 32), RankNet pairwise loss (or MSE), early stopping on validation NDCG@10 |
| `rankradar/bandit.py` | LinUCB, linear Thompson sampling, ε-greedy, greedy and random policies; regret simulation |
| `rankradar/metrics.py` | NDCG@k, Precision@k, value captured@k |
| `app.py` | Streamlit app |

## Run it

```bash
git clone https://github.com/NEEELIFIED/creator-ranking-engine.git
cd creator-ranking-engine
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Training takes a few seconds on a laptop CPU. To reproduce the numbers and charts:

```bash
python scripts/train.py            # metrics table and assets/ndcg_comparison.png
python scripts/simulate_bandit.py  # assets/bandit_regret.png
pytest                             # unit and end-to-end tests
```

## Next steps

- Replace TF-IDF with sentence embeddings of each creator's recent captions.
- Try listwise losses (LambdaRank, ListNet) and calibrated fit probabilities.
- Pick a budget-constrained *portfolio* of creators (a knapsack problem) instead of a single list.
- Evaluate bandit policies offline from logged campaign data.

## License

MIT
