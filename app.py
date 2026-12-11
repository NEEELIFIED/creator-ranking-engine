"""RankRadar demo app.

Run:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from rankradar.bandit import run_simulation
from rankradar.data import NICHES, PRODUCTS, Brief
from rankradar.pipeline import rank_for_brief, train_system

st.set_page_config(page_title="RankRadar · creator ranking", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Generating synthetic creators and training the ranker…")
def load_system():
    return train_system()


@st.cache_data(show_spinner="Simulating campaigns…")
def simulate(rounds: int, seed: int) -> pd.DataFrame:
    return run_simulation(load_system(), rounds=rounds, seed=seed)


def human(n: float) -> str:
    for div, suffix in ((1e6, "M"), (1e3, "K")):
        if n >= div:
            return f"{n / div:.1f}{suffix}"
    return f"{n:.0f}"


system = load_system()

st.title("📡 RankRadar")
st.markdown(
    "Find the right creators for a brand campaign. Every creator gets transparent scores for reach, "
    "engagement, authenticity and consistency. A **neural learning-to-rank model** then orders them for "
    "your brief, and **contextual bandits** show how to keep learning from live campaign results. "
    "_All creators and campaigns here are synthetic._"
)

with st.sidebar:
    st.header("🧾 Campaign brief")
    niche = st.selectbox("Brand category", NICHES, index=NICHES.index("fitness"))
    product = st.selectbox("Product", PRODUCTS[niche])
    description = st.text_area(
        "What the brand wants",
        f"Launch campaign for our {product}. We want creators whose audience trusts their recommendations.",
        height=110,
    )
    objective = st.radio("Objective", ["conversions", "awareness"], horizontal=True)
    target = st.slider("Share of audience in India", 0.3, 1.0, 0.8, 0.05)
    budget = st.number_input("Budget per creator post (₹)", min_value=5_000, max_value=1_000_000,
                             value=75_000, step=5_000)
    top_k = st.slider("How many creators to show", 5, 25, 10)

brief = Brief(niche=niche, product=product, description=description, target_india_share=float(target),
              budget=float(budget), objective=objective)

tab_rank, tab_model, tab_rl, tab_data = st.tabs(
    ["🏆 Ranked creators", "📊 Model report", "🎯 Online learning (RL)", "🗂️ Dataset"])

with tab_rank:
    ranked = rank_for_brief(system, brief, top_k=top_k)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Creators scored", f"{len(system.creators):,}")
    m2.metric("Median engagement of picks", f"{ranked['engagement_rate'].median() * 100:.1f}%")
    m3.metric("Cost of all picks", f"₹{ranked['est_cost'].sum():,.0f}")
    m4.metric("Also in the rule-based top list", f"{int((ranked['rule_rank'] <= top_k).sum())} of {len(ranked)}")
    view = ranked.assign(followers=ranked["followers"].map(human),
                         engagement_rate=(ranked["engagement_rate"] * 100).round(2))
    st.dataframe(
        view[["rank", "handle", "niche", "followers", "engagement_rate", "creator_score",
              "authenticity_score", "fit_score", "rule_rank", "est_cost", "flags"]],
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "handle": "Creator",
            "niche": "Niche",
            "followers": "Followers",
            "engagement_rate": st.column_config.NumberColumn("Engagement", format="%.2f%%"),
            "creator_score": st.column_config.ProgressColumn("Creator score", min_value=0, max_value=100, format="%.0f"),
            "authenticity_score": st.column_config.ProgressColumn("Authenticity", min_value=0, max_value=100, format="%.0f"),
            "fit_score": st.column_config.ProgressColumn("Campaign fit (MLP)", min_value=0, max_value=100, format="%.0f"),
            "rule_rank": st.column_config.NumberColumn("Rule-based rank"),
            "est_cost": st.column_config.NumberColumn("Est. cost / post", format="₹%d"),
            "flags": st.column_config.ListColumn("Flags"),
        },
        hide_index=True,
    )
    with st.expander("How are these scores calculated?"):
        st.markdown(
            "- **Influencer score**: reach, from follower count and how many followers actually watch.\n"
            "- **Engagement score**: likes, comments and shares per follower, compared with all creators.\n"
            "- **Authenticity score**: comments per like plus a penalty for sudden follower spikes, two common "
            "signs of bought followers and likes.\n"
            "- **Consistency score**: how often and how regularly the creator posts.\n"
            "- **Creator score**: a weighted mix of the four, the kind of rule a marketing team writes by hand.\n"
            "- **Campaign fit (MLP)**: a neural network trained with a pairwise **RankNet** loss on past campaign "
            "results. It also uses niche match, text similarity between the brief and the creator's bio, audience "
            "location and budget. 100 is the best creator for this brief."
        )

with tab_model:
    st.subheader("Does the learned ranker beat simple rules?")
    st.caption("Held-out campaigns the model never saw, each with 60 candidate creators. Higher is better.")
    st.dataframe(system.report, width="content")
    st.bar_chart(system.report["NDCG@10"], horizontal=True, height=240)
    history = pd.DataFrame(system.history).set_index("epoch")
    c1, c2 = st.columns(2)
    c1.markdown("**Validation NDCG@10 by epoch**")
    c1.line_chart(history[["val_ndcg@10"]], height=220)
    c2.markdown("**Training loss (RankNet)**")
    c2.line_chart(history[["train_loss"]], height=220)
    st.markdown(
        "**NDCG@10** rewards putting the best creators at the very top. **Precision@10** is the share of the "
        "10 picks that are truly in the best 10. **Value captured@10** is the campaign value of the 10 picks as "
        "a share of the best possible 10."
    )

with tab_rl:
    st.subheader("Learning from each campaign result")
    st.markdown(
        "Each simulated campaign offers 20 candidate creators. A policy books one, sees a noisy result and "
        "updates itself. **Regret** is the value lost compared with the best creator in hindsight, so lower "
        "is better. Contextual bandits are one-step reinforcement learning: they balance trying uncertain "
        "creators (exploration) against booking proven ones (exploitation)."
    )
    rounds = st.select_slider("Campaigns to simulate", options=[500, 1000, 1500, 2000, 3000], value=1500)
    regret = simulate(rounds, 3)
    show_random = st.checkbox("Include random booking (much worse, so it squashes the other lines)", value=False)
    st.line_chart(regret if show_random else regret.drop(columns=["Random"]), height=380)
    final = regret.iloc[-1].sort_values().round(1).rename("Cumulative regret").to_frame()
    st.dataframe(final, width="content")
    st.info(
        "What this shows: random booking wastes the most. Linear policies learn fast, and because every "
        "campaign brings different candidates, even greedy gets some exploration for free. The biggest gain "
        "comes from better features: **Neural-LinUCB** runs LinUCB on the MLP's learned representation. "
        "With plenty of past data the offline MLP is best; bandits matter for new markets and changing behaviour."
    )

with tab_data:
    public = system.creators.loc[:, ~system.creators.columns.str.startswith("_")]
    st.dataframe(public.head(300), hide_index=True)
    c1, c2 = st.columns(2)
    c1.markdown("**Creators per niche**")
    c1.bar_chart(public["niche"].value_counts(), height=260)
    scatter = pd.DataFrame({
        "log10 followers": np.log10(public["followers"]),
        "engagement rate %": system.creator_feats["engagement_rate"] * 100,
    })
    c2.markdown("**Engagement falls as accounts grow**")
    c2.scatter_chart(scatter, x="log10 followers", y="engagement rate %", height=260)
