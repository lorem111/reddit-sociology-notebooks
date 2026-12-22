#!/usr/bin/env python3
"""Reproduce all taxonomy prevalence, sensitivity analyses, CSV tables, and figures.

Reads aggregate-only data from data/trpdata-summary.json (zero raw post text,
zero usernames) and writes:
  - figures/01_taxonomy_prevalence.png
  - figures/02_corpus_timeline_quarantine.png
  - figures/03_weighting_sensitivity.png
  - figures/04_quarantine_shift_analysis.png
  - outputs/taxonomy_prevalence.csv
  - outputs/sensitivity_weighting.csv
  - outputs/sensitivity_quarantine.csv
  - outputs/summary_metrics.json

Interactive explorer & methodology:
  https://trpdata.com
  https://trpdata.com/compare
  https://trpdata.com/dataset
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "trpdata-summary.json"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

# Colorblind-safe editorial palette
COLOR_BELIEF = "#1f4e79"   # Deep slate blue
COLOR_METHOD = "#c85a17"   # Burnt amber
COLOR_ACCENT = "#2e7d5b"   # Muted teal-green
COLOR_GRAY = "#6b7280"
COLOR_LIGHT = "#e5e7eb"
COLOR_QUAR = "#b91c1c"     # Quarantine marker crimson

SOURCE_FOOTER = "Source: TRPData aggregate corpus (trpdata.com) | 10,266 posts (>=100 upvotes), 2013–2026 | Aggregate counts only"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#d1d5db",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#eef0f3",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.color": "#374151",
        "ytick.color": "#374151",
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e5e7eb",
        "legend.fontsize": 8.5,
    })


def gini_coefficient(values: np.ndarray) -> float:
    x = np.sort(np.asarray(values, dtype=float))
    x = x[x >= 0]
    if x.size == 0 or x.sum() == 0:
        return 0.0
    n = x.size
    index = np.arange(1, n + 1)
    return float((np.sum((2 * index - n - 1) * x)) / (n * np.sum(x)))


def shannon_entropy_normalized(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    x = x[x > 0]
    if x.size <= 1:
        return 0.0
    p = x / x.sum()
    return float(-np.sum(p * np.log2(p)) / math.log2(x.size))


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg false discovery rate adjusted q-values."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def two_prop_ztest(k1: float, n1: float, k2: float, n2: float) -> Tuple[float, float]:
    """Two-sided pooled z-test comparing two proportions k1/n1 vs k2/n2."""
    if n1 <= 0 or n2 <= 0:
        return 0.0, 1.0
    p_pool = (k1 + k2) / (n1 + n2)
    denom = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-18))
    z = (k1 / n1 - k2 / n2) / denom
    pval = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(z), float(pval)


def load_data() -> Tuple[dict, pd.DataFrame, pd.DataFrame, List[int]]:
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    corpus_posts = raw["stats"]["posts"]
    themes = pd.DataFrame(raw["themes"])
    leaves = pd.DataFrame(raw["leaves"])
    years = sorted({int(y) for yd in themes["years"] for y in yd.keys()})

    themes["post_share_pct"] = (themes["posts"] / corpus_posts) * 100.0
    themes["weight_share_pct"] = (themes["weight"] / themes["weight"].sum()) * 100.0
    themes["avg_score"] = themes["score_sum"] / themes["posts"]
    themes["mean_log10_score"] = themes["weight"] / themes["posts"]
    themes["log10_mean_score"] = np.log10(themes["avg_score"])
    themes["jensen_gap"] = themes["log10_mean_score"] - themes["mean_log10_score"]
    themes["items_per_post"] = themes["items"] / themes["posts"]
    themes["rank_posts"] = themes["posts"].rank(ascending=False, method="average")
    themes["rank_weight"] = themes["weight"].rank(ascending=False, method="average")
    themes["rank_score_sum"] = themes["score_sum"].rank(ascending=False, method="average")
    # Positive delta = moved UP in rank when log10(score)-weighted
    themes["rank_shift_log10"] = themes["rank_posts"] - themes["rank_weight"]

    for label, yr_range in [
        ("pre_excl2018", [y for y in years if y <= 2017]),
        ("pre_incl2018", [y for y in years if y <= 2018]),
        ("y2018", [2018]),
        ("post_2019plus", [y for y in years if y >= 2019]),
    ]:
        themes[label] = themes["years"].apply(lambda d, r=yr_range: sum(int(d.get(str(y), 0)) for y in r))

    return raw, themes, leaves, years


def compute_quarantine_table(themes: pd.DataFrame) -> pd.DataFrame:
    """Compare each theme's share of multi-label theme-post assignments pre vs post quarantine."""
    tot_pre_excl = themes["pre_excl2018"].sum()
    tot_post = themes["post_2019plus"].sum()
    tot_pre_incl = themes["pre_incl2018"].sum()

    rows = []
    for _, row in themes.iterrows():
        k_pre = row["pre_excl2018"]
        k_post = row["post_2019plus"]
        p_pre = k_pre / tot_pre_excl
        p_post = k_post / tot_post
        z_excl, pval_excl = two_prop_ztest(k_post, tot_post, k_pre, tot_pre_excl)

        k_pre_i = row["pre_incl2018"]
        p_pre_i = k_pre_i / tot_pre_incl
        z_incl, pval_incl = two_prop_ztest(k_post, tot_post, k_pre_i, tot_pre_incl)

        # Haldane-Anscombe smoothing for log2 fold change
        eps = 0.5
        log2_fc = math.log2(((k_post + eps) / (tot_post + eps)) / ((k_pre + eps) / (tot_pre_excl + eps)))

        rows.append({
            "id": row["id"],
            "name": row["name"],
            "kind": row["kind"],
            "category": row["category"],
            "origin": row["origin"],
            "posts_total": int(row["posts"]),
            "pre_2013_2017": int(k_pre),
            "y_2018": int(row["y2018"]),
            "post_2019_2026": int(k_post),
            "share_pre_pct": round(p_pre * 100.0, 4),
            "share_post_pct": round(p_post * 100.0, 4),
            "delta_pp_excl2018": round((p_post - p_pre) * 100.0, 4),
            "delta_pp_incl2018": round((p_post - p_pre_i) * 100.0, 4),
            "log2_fc_excl2018": round(log2_fc, 4),
            "z_excl2018": round(z_excl, 4),
            "p_excl2018": pval_excl,
            "z_incl2018": round(z_incl, 4),
            "p_incl2018": pval_incl,
        })

    qdf = pd.DataFrame(rows)
    qdf["q_excl2018"] = bh_fdr(qdf["p_excl2018"].to_numpy())
    qdf["q_incl2018"] = bh_fdr(qdf["p_incl2018"].to_numpy())
    qdf["sig_fdr05_excl2018"] = qdf["q_excl2018"] < 0.05
    qdf["sig_fdr05_incl2018"] = qdf["q_incl2018"] < 0.05
    return qdf.sort_values("delta_pp_excl2018", ascending=False).reset_index(drop=True)


def build_year_table(themes: pd.DataFrame, years: List[int]) -> pd.DataFrame:
    rows = []
    for y in years:
        ys = str(y)
        b_sum = int(themes.loc[themes["kind"] == "belief", "years"].apply(lambda d: d.get(ys, 0)).sum())
        m_sum = int(themes.loc[themes["kind"] == "method", "years"].apply(lambda d: d.get(ys, 0)).sum())
        tot = b_sum + m_sum
        rows.append({
            "year": y,
            "belief_edges": b_sum,
            "method_edges": m_sum,
            "total_edges": tot,
            "belief_share_pct": (b_sum / tot * 100.0) if tot else 0.0,
            "method_share_pct": (m_sum / tot * 100.0) if tot else 0.0,
        })
    return pd.DataFrame(rows)


def shorten(text: str, n: int = 38) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def plot_fig1_prevalence(themes: pd.DataFrame, corpus_posts: int) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 6.4), gridspec_kw={"width_ratios": [1.18, 1.0]})

    top = themes.sort_values("posts", ascending=False).head(16).iloc[::-1]
    colors = [COLOR_BELIEF if k == "belief" else COLOR_METHOD for k in top["kind"]]
    labels = [f"{r.id}: {shorten(r.name, 34)}" for r in top.itertuples()]
    ax1.barh(labels, top["post_share_pct"], color=colors, height=0.72, edgecolor="none")
    for idx, r in enumerate(top.itertuples()):
        ax1.text(r.post_share_pct + 0.18, idx, f"{r.posts:,} ({r.post_share_pct:.1f}%)",
                 va="center", fontsize=8, color="#374151")
    ax1.set_xlim(0, top["post_share_pct"].max() * 1.32)
    ax1.set_xlabel("% of 10,266 Corpus Posts Mentioning Theme")
    ax1.set_title("A. Top 16 Themes by Unweighted Post Prevalence")
    ax1.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor=COLOR_BELIEF, label="Belief (asserted claim)"),
        Patch(facecolor=COLOR_METHOD, label="Method (recommended action)"),
    ], loc="upper center", bbox_to_anchor=(0.48, -0.12), ncol=2, frameon=False)

    cat = themes.groupby(["category", "kind"])["posts"].sum().unstack(fill_value=0)
    cat["total"] = cat.sum(axis=1)
    cat = cat.sort_values("total", ascending=True)
    y_pos = np.arange(len(cat))
    b_vals = cat.get("belief", pd.Series(0, index=cat.index))
    m_vals = cat.get("method", pd.Series(0, index=cat.index))
    ax2.barh(y_pos, b_vals, color=COLOR_BELIEF, height=0.72, label="Belief theme-post links")
    ax2.barh(y_pos, m_vals, left=b_vals, color=COLOR_METHOD, height=0.72, label="Method theme-post links")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cat.index, fontsize=8.7)
    ax2.set_xlabel("Sum of Theme-Post Assignments (Multi-Label)")
    ax2.set_title("B. All 18 Categories: Beliefs vs. Methods")
    ax2.grid(axis="y", visible=False)
    ax2.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))

    fig.suptitle("TRPData Taxonomy Prevalence: 89 Themes Across 10,266 High-Score Posts",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01, SOURCE_FOOTER, ha="center", fontsize=8, color=COLOR_GRAY)
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(FIG_DIR / "01_taxonomy_prevalence.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_timeline(ydf: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 6.8), sharex=True,
                                   gridspec_kw={"height_ratios": [1.35, 1.0]})

    x = ydf["year"]
    ax1.bar(x, ydf["belief_edges"], color=COLOR_BELIEF, width=0.72, label="Belief theme-post assignments")
    ax1.bar(x, ydf["method_edges"], bottom=ydf["belief_edges"], color=COLOR_METHOD, width=0.72,
            label="Method theme-post assignments")
    ax1.axvline(2018.74, color=COLOR_QUAR, linestyle="--", linewidth=1.6, zorder=5)
    ax1.axvspan(2018.74, 2026.5, color=COLOR_QUAR, alpha=0.05, zorder=0)
    ax1.annotate("Sept 28, 2018\nReddit quarantine",
                 xy=(2018.74, ydf["total_edges"].max() * 0.86),
                 xytext=(2019.65, ydf["total_edges"].max() * 0.80),
                 arrowprops=dict(arrowstyle="->", color=COLOR_QUAR, lw=1.2),
                 fontsize=9, fontweight="bold", color=COLOR_QUAR,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec=COLOR_QUAR, lw=0.8))
    ax1.set_ylim(0, ydf["total_edges"].max() * 1.14)
    ax1.set_ylabel("Theme-Post Assignments")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax1.set_title("A. Annual Volume of Theme-Post Assignments (Multi-Label, 2013–2026)")
    ax1.legend(loc="upper right")
    ax1.grid(axis="x", visible=False)

    ax2.plot(x, ydf["belief_share_pct"], marker="o", lw=2.2, color=COLOR_BELIEF, label="Belief share (%)")
    ax2.plot(x, ydf["method_share_pct"], marker="s", lw=2.2, color=COLOR_METHOD, label="Method share (%)")
    ax2.axhline(50.0, color="#9ca3af", linestyle=":", lw=1.0)
    ax2.axvline(2018.74, color=COLOR_QUAR, linestyle="--", linewidth=1.6, zorder=5)
    ax2.axvspan(2018.74, 2026.5, color=COLOR_QUAR, alpha=0.05, zorder=0)
    ax2.set_ylim(30, 70)
    ax2.set_ylabel("Share of Assignments (%)")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.set_xticks(x)
    ax2.set_title("B. Composition Drift: Belief vs. Method Share Over Time (2026 n=17; low-n tail)")
    ax2.legend(loc="upper left")
    ax2.grid(axis="x", visible=False)

    fig.suptitle("The 2018 Quarantine Cliff: Corpus Volume Collapsed While Methods Stayed Resilient",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01, SOURCE_FOOTER, ha="center", fontsize=8, color=COLOR_GRAY)
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(FIG_DIR / "02_corpus_timeline_quarantine.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_weighting(themes: pd.DataFrame, rho_lw: float, rho_ls: float) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8))

    for kind, color, label in [("belief", COLOR_BELIEF, "Belief (n=45)"), ("method", COLOR_METHOD, "Method (n=44)")]:
        sub = themes[themes["kind"] == kind]
        ax1.scatter(sub["rank_posts"], sub["rank_weight"], c=color, alpha=0.82, s=55,
                    edgecolors="white", linewidths=0.5, label=label)
    ax1.plot([1, 89], [1, 89], linestyle="--", color="#9ca3af", lw=1.1, label="Perfect rank agreement")
    ax1.invert_xaxis()
    ax1.invert_yaxis()
    ax1.set_xlabel("Unweighted Post Count Rank (1 = most frequent)")
    ax1.set_ylabel("log₁₀(Upvote Score) Weight Rank (1 = highest weight)")
    ax1.set_title(f"A. Rank Stability: Posts vs. log₁₀ Weight (ρ = {rho_lw:.4f})")

    # Annotate top 4 biggest absolute rank movers with non-overlapping offsets
    movers = themes.reindex(themes["rank_shift_log10"].abs().sort_values(ascending=False).index).head(4)
    offsets = [(10, -14), (-58, 12), (-54, -14), (10, 10)]
    for i, (_, r) in enumerate(movers.iterrows()):
        sign = "+" if r["rank_shift_log10"] > 0 else ""
        ox, oy = offsets[i % len(offsets)]
        ax1.annotate(f"{r['id']} ({sign}{r['rank_shift_log10']:.0f})",
                     xy=(r["rank_posts"], r["rank_weight"]),
                     xytext=(ox, oy),
                     textcoords="offset points", fontsize=7.8, color="#111827",
                     arrowprops=dict(arrowstyle="->", color="#6b7280", lw=0.75))
    ax1.legend(loc="lower right")

    # Right panel: mean(log10(score)) vs log10(mean(score)) demonstrating Jensen's inequality
    for kind, color, label in [("belief", COLOR_BELIEF, "Belief"), ("method", COLOR_METHOD, "Method")]:
        sub = themes[themes["kind"] == kind]
        ax2.scatter(sub["mean_log10_score"], sub["log10_mean_score"], c=color, alpha=0.82, s=55,
                    edgecolors="white", linewidths=0.5, label=label)
    lo = min(themes["mean_log10_score"].min(), themes["log10_mean_score"].min()) - 0.03
    hi = max(themes["mean_log10_score"].max(), themes["log10_mean_score"].max()) + 0.04
    ax2.plot([lo, hi], [lo, hi], linestyle="--", color="#9ca3af", lw=1.1, label="Equality (zero skew)")
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi + 0.015)
    mean_gap = themes["jensen_gap"].mean()
    ax2.text(0.03, 0.96,
             f"Mean Jensen gap:\nlog₁₀(E[s]) − E[log₁₀(s)] = {mean_gap:.3f}\n"
             f"Spearman ρ (posts vs score_sum) = {rho_ls:.4f}",
             transform=ax2.transAxes, va="top", fontsize=8.1,
             bbox=dict(boxstyle="round,pad=0.38", fc="#f9fafb", ec="#d1d5db", lw=0.8))
    ax2.set_xlabel("E[log₁₀(score)]  (weight / posts)")
    ax2.set_ylabel("log₁₀(E[score])  (log₁₀(score_sum / posts))")
    ax2.set_title("B. Upvote Skew & Jensen's Inequality Across 89 Themes")
    ax2.legend(loc="lower right")

    fig.suptitle("Weighting Sensitivity: Rankings Hold Firm Under log₁₀(score) Attenuation",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.01, SOURCE_FOOTER, ha="center", fontsize=8, color=COLOR_GRAY)
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(FIG_DIR / "03_weighting_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_quarantine_shift(qdf: pd.DataFrame) -> None:
    # Select 10 largest post-quarantine risers and 10 largest fallers
    risers = qdf.head(10)
    fallers = qdf.tail(10)
    subset = pd.concat([fallers, risers], ignore_index=True).sort_values("delta_pp_excl2018", ascending=True)

    fig, ax = plt.subplots(figsize=(11.8, 7.6))
    y = np.arange(len(subset))
    colors = [COLOR_ACCENT if d > 0 else COLOR_QUAR for d in subset["delta_pp_excl2018"]]
    ax.barh(y, subset["delta_pp_excl2018"], color=colors, height=0.68, alpha=0.88)
    ax.axvline(0, color="#374151", lw=1.0)

    labels = []
    for r in subset.itertuples():
        star = " *" if r.sig_fdr05_excl2018 else ""
        tag = "B" if r.kind == "belief" else "M"
        labels.append(f"{r.id} [{tag}] {shorten(r.name, 38)}{star}")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6)

    for idx, r in enumerate(subset.itertuples()):
        offset = 0.03 if r.delta_pp_excl2018 >= 0 else -0.03
        ha = "left" if r.delta_pp_excl2018 >= 0 else "right"
        ax.text(r.delta_pp_excl2018 + offset, idx, f"{r.delta_pp_excl2018:+.2f} pp",
                va="center", ha=ha, fontsize=7.6, color="#374151")

    span = max(abs(subset["delta_pp_excl2018"].min()), abs(subset["delta_pp_excl2018"].max()))
    ax.set_xlim(-span * 1.28, span * 1.28)
    ax.set_xlabel("Share Shift: Post-Quarantine (2019–2026) minus Pre-Quarantine (2013–2017), Percentage Points")
    ax.set_title("Largest Theme Share Shifts Across the 2018 Quarantine Boundary (* BH-FDR q < 0.05)",
                 fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", visible=False)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=COLOR_ACCENT, alpha=0.88, label="Higher share post-quarantine (2019–2026)"),
        Patch(facecolor=COLOR_QUAR, alpha=0.88, label="Lower share post-quarantine (2019–2026)"),
    ], loc="lower right")

    fig.text(0.5, 0.01, SOURCE_FOOTER + " | 2018 transition year excluded in primary split (checked in sensitivity table)",
             ha="center", fontsize=8, color=COLOR_GRAY)
    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    fig.savefig(FIG_DIR / "04_quarantine_shift_analysis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw, themes, leaves, years = load_data()
    corpus_posts = raw["stats"]["posts"]
    ydf = build_year_table(themes, years)
    qdf = compute_quarantine_table(themes)

    # Weighting correlations
    sp_post_w = stats.spearmanr(themes["posts"], themes["weight"])
    kd_post_w = stats.kendalltau(themes["posts"], themes["weight"])
    sp_post_s = stats.spearmanr(themes["posts"], themes["score_sum"])
    sp_w_s = stats.spearmanr(themes["weight"], themes["score_sum"])

    # Quarantine belief-vs-method composition test
    pre_b = int(themes.loc[themes["kind"] == "belief", "pre_excl2018"].sum())
    pre_tot = int(themes["pre_excl2018"].sum())
    post_b = int(themes.loc[themes["kind"] == "belief", "post_2019plus"].sum())
    post_tot = int(themes["post_2019plus"].sum())
    z_bm, p_bm = two_prop_ztest(post_b, post_tot, pre_b, pre_tot)

    # Save CSVs
    tax_cols = ["id", "name", "kind", "category", "origin", "posts", "post_share_pct",
                "items", "items_per_post", "leaf_count", "weight", "score_sum", "avg_score"]
    themes[tax_cols].sort_values("posts", ascending=False).to_csv(OUT_DIR / "taxonomy_prevalence.csv", index=False)

    w_cols = ["id", "name", "kind", "category", "posts", "weight", "score_sum",
              "mean_log10_score", "log10_mean_score", "jensen_gap",
              "rank_posts", "rank_weight", "rank_score_sum", "rank_shift_log10"]
    themes[w_cols].sort_values("rank_shift_log10", ascending=False).to_csv(OUT_DIR / "sensitivity_weighting.csv", index=False)
    qdf.to_csv(OUT_DIR / "sensitivity_quarantine.csv", index=False)

    # Sensitivity of quarantine deltas to including vs excluding 2018
    q_excl_incl_corr = stats.spearmanr(qdf["delta_pp_excl2018"], qdf["delta_pp_incl2018"])

    # Inequality / concentration metrics
    summary = {
        "dataset": raw["dataset"],
        "source_url": raw["url"],
        "companion_compare_url": "https://trpdata.com/compare",
        "corpus_stats": raw["stats"],
        "theme_counts": {
            "total": int(len(themes)),
            "belief": int((themes["kind"] == "belief").sum()),
            "method": int((themes["kind"] == "method").sum()),
            "origin_v2": int((themes["origin"] == "v2").sum()),
            "origin_v3": int((themes["origin"] == "v3").sum()),
            "categories": int(themes["category"].nunique()),
            "leaves_total": int(len(leaves)),
        },
        "concentration": {
            "themes_gini_posts": round(gini_coefficient(themes["posts"].to_numpy()), 4),
            "themes_norm_entropy_posts": round(shannon_entropy_normalized(themes["posts"].to_numpy()), 4),
            "leaves_gini_posts": round(gini_coefficient(leaves["posts"].to_numpy()), 4),
            "leaves_norm_entropy_posts": round(shannon_entropy_normalized(leaves["posts"].to_numpy()), 4),
            "top_10_theme_edge_share_pct": round(
                float(themes.sort_values("posts", ascending=False).head(10)["posts"].sum() / themes["posts"].sum() * 100.0), 2
            ),
        },
        "weighting_sensitivity": {
            "spearman_posts_vs_log10weight": round(float(sp_post_w.statistic), 5),
            "kendall_posts_vs_log10weight": round(float(kd_post_w.statistic), 5),
            "spearman_posts_vs_raw_score_sum": round(float(sp_post_s.statistic), 5),
            "spearman_log10weight_vs_raw_score_sum": round(float(sp_w_s.statistic), 5),
            "max_abs_rank_shift_log10": float(themes["rank_shift_log10"].abs().max()),
            "mean_jensen_gap_log10": round(float(themes["jensen_gap"].mean()), 4),
        },
        "quarantine_sensitivity": {
            "pre_2013_2017_edges": pre_tot,
            "transition_2018_edges": int(themes["y2018"].sum()),
            "post_2019_2026_edges": post_tot,
            "pre_belief_share_pct": round(pre_b / pre_tot * 100.0, 2),
            "post_belief_share_pct": round(post_b / post_tot * 100.0, 2),
            "belief_share_delta_pp": round((post_b / post_tot - pre_b / pre_tot) * 100.0, 2),
            "belief_shift_z": round(z_bm, 3),
            "belief_shift_p": float(p_bm),
            "significant_themes_fdr05_excl2018": int(qdf["sig_fdr05_excl2018"].sum()),
            "significant_themes_fdr05_incl2018": int(qdf["sig_fdr05_incl2018"].sum()),
            "delta_stability_spearman_excl_vs_incl2018": round(float(q_excl_incl_corr.statistic), 5),
        },
        "top_risers_post_quarantine": qdf.head(5)[["id", "name", "kind", "delta_pp_excl2018", "q_excl2018"]].to_dict(orient="records"),
        "top_fallers_post_quarantine": qdf.tail(5).sort_values("delta_pp_excl2018")[["id", "name", "kind", "delta_pp_excl2018", "q_excl2018"]].to_dict(orient="records"),
        "top_rank_risers_log10weight": themes.sort_values("rank_shift_log10", ascending=False).head(5)[
            ["id", "name", "kind", "rank_posts", "rank_weight", "rank_shift_log10", "avg_score"]
        ].to_dict(orient="records"),
        "top_rank_fallers_log10weight": themes.sort_values("rank_shift_log10", ascending=True).head(5)[
            ["id", "name", "kind", "rank_posts", "rank_weight", "rank_shift_log10", "avg_score"]
        ].to_dict(orient="records"),
    }
    (OUT_DIR / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Generate all 4 figures
    plot_fig1_prevalence(themes, corpus_posts)
    plot_fig2_timeline(ydf)
    plot_fig3_weighting(themes, float(sp_post_w.statistic), float(sp_post_s.statistic))
    plot_fig4_quarantine_shift(qdf)

    print("Reproduced successfully!")
    print(f"  Corpus: {corpus_posts:,} posts | {len(themes)} themes | {len(leaves)} leaves")
    print(f"  Spearman(posts, log10 weight) = {sp_post_w.statistic:.5f} | Kendall tau = {kd_post_w.statistic:.5f}")
    print(f"  Belief share pre (2013–17): {pre_b/pre_tot*100:.2f}% -> post (2019–26): {post_b/post_tot*100:.2f}% (z={z_bm:.2f}, p={p_bm:.2e})")
    print(f"  FDR-significant theme shifts (q<0.05): {qdf['sig_fdr05_excl2018'].sum()}/89 (excl 2018), {qdf['sig_fdr05_incl2018'].sum()}/89 (incl 2018)")
    print(f"  Quarantine delta stability (excl vs incl 2018): rho = {q_excl_incl_corr.statistic:.5f}")
    print("  Figures saved to figures/ and tables to outputs/.")


if __name__ == "__main__":
    main()
