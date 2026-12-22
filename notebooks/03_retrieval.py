# Databricks notebook source
# MAGIC %md
# MAGIC # 3. How often does an outdated version outrank the latest?

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd())
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import functions as F
from lab import core, finish_plot, load, ratio_ci, save

pd.set_option("display.width", 200, "display.max_columns", None)
marked = load("marked")
queries = save(core.make_queries(marked), "queries")
KINDS = ["title", "shared", "latest", "oldest"]


def evaluate(docs, tag, b=0.75):
    """Rank `docs` for every query; return (version pairs, query outcomes) as saved tables."""
    postings = save(core.build_postings(docs), f"postings_{tag}")
    scores = save(core.bm25(postings, queries, b=b), f"scores_{tag}")
    return (save(core.compare_versions(docs, queries, scores), f"pairs_{tag}"),
            save(core.query_outcomes(docs, queries, scores), f"outcomes_{tag}"))


def rate_table(df, columns):
    """Share of rows where each column is true, per query kind, with page-level 95% intervals."""
    aggs = [F.sum(F.col(c).cast("double")).alias(c) for c in columns]
    per_page = df.groupBy("kind", "page_id").agg(F.count("*").alias("n"), *aggs).toPandas()
    out = {}
    for kind in KINDS:
        g = per_page[per_page.kind == kind]
        out[kind] = {c: "{:.1%} [{:.1%}, {:.1%}]".format(*ratio_ci(g, c, "n")) for c in columns}
    return pd.DataFrame(out).T

# COMMAND ----------

version_pairs, outcomes = evaluate(marked, "all")

# Headline: one stale version against the latest. A fair coin gives 50% (ties aside).
print("One stale version vs the latest\n", rate_table(version_pairs, ["stale_wins", "tie"]), "\n")

# Per query. With k versions, a random order puts some stale version above the latest
# with probability (k-1)/k, so "any_stale_above" means nothing without that baseline.
chance = marked.groupBy("page_id").agg((1 - 1 / F.count("*")).alias("chance_level"))
print("Per query\n", rate_table(outcomes.join(chance, "page_id"),
                                ["stale_first", "latest_first", "any_stale_above", "chance_level"]), "\n")
print("Mean versions of the target page in the top 10")
outcomes.groupBy("kind").agg(F.round(F.avg("own_in_top_k"), 2).alias("slots")).orderBy("kind").show()

# COMMAND ----------

# Why? Stale win rate by how outdated the version is, neutral queries only.
shared = version_pairs.where("kind = 'shared'")
by_age = (shared.groupBy("edits_behind", "page_id")
                .agg(F.sum(F.col("stale_wins").cast("double")).alias("stale_wins"), F.count("*").alias("n"))
                .toPandas())
rows = [(age, *ratio_ci(g, "stale_wins", "n")) for age, g in by_age.groupby("edits_behind")]
age, mid, lo, hi = map(list, zip(*rows))
fig, ax = plt.subplots(figsize=(6.4, 3.8))
x = range(len(age))
ax.errorbar(x, mid, yerr=[[m - l for m, l in zip(mid, lo)], [h - m for m, h in zip(mid, hi)]],
            color="#257de0", marker="o", markersize=8, linewidth=2, capsize=3)
ax.axhline(.5, color="#9c9c9c", linewidth=1, linestyle="--")
ax.text(len(age) - 1, .49, "coin flip", color="#666666", fontsize=9, ha="right", va="top")
ax.set_xticks(list(x), age)
ax.set(ylim=(0, 1), xlabel="Edits behind the latest version", ylabel="Stale version scores higher")
ax.set_title("Neutral queries: how often a stale version beats the latest", loc="left", fontsize=11)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="y", color="#e6e6e6", linewidth=.8); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
finish_plot(fig, "stale_win_rate_by_age"); plt.show()

# And by relative length.
(shared.withColumn("stale_version_is", F.expr(
        "CASE WHEN length_ratio < 0.95 THEN 'shorter' WHEN length_ratio > 1.05 THEN 'longer' ELSE 'similar' END"))
       .groupBy("stale_version_is").agg(F.count("*").alias("pairs"),
            F.round(F.avg(F.col("stale_wins").cast("int")), 3).alias("stale_wins")).orderBy("stale_version_is").show())

# COMMAND ----------

# Causal check: b sets how hard BM25 penalises long documents. b=0 turns that off.
# If length explains the stale wins, they should fall as b goes to 0.
postings = load("postings_all")
neutral = queries.where("kind = 'shared'")
for b in (0.0, 0.25, 0.5, 0.75, 1.0):
    p = core.compare_versions(marked, neutral, core.bm25(postings, neutral, b=b))
    g = p.groupBy("page_id").agg(F.sum(F.col("stale_wins").cast("double")).alias("w"), F.count("*").alias("n")).toPandas()
    print("b={:<5} stale version wins {:.1%} [{:.1%}, {:.1%}]".format(b, *ratio_ci(g, "w", "n")))

# COMMAND ----------

# The fix: index only what the detector did not flag. Same queries as before.
kept = save(marked.where("NOT pred_stale"), "kept")
_, after = evaluate(kept, "kept")
print(f"index size: {marked.count()} -> {kept.count()}")
print("Before\n", rate_table(outcomes, ["stale_first", "latest_first"]), "\n")
print("After\n", rate_table(after, ["stale_first", "latest_first"]), "\n")
lost = marked.where("is_latest AND pred_stale").count()
print(f"latest versions wrongly removed from the index: {lost}")
