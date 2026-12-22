# Databricks notebook source
# MAGIC %md
# MAGIC # 4. Scaling experiments
# MAGIC This notebook uses the most compute quota. Run it last, and start with small `SIZES`.

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd())
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from lab import core, finish_plot, load, median_seconds, save

SIZES = [int(s) for s in os.environ.get("SIZES", "50,100,200,300").split(",")]   # pages
BRUTE_MAX_DOCS = 1500      # brute force is quadratic, so stop it early
docs = load("docs")

# Nested samples: the 50-page sample is inside the 100-page one, so only size changes.
page_order = [r.page_id for r in docs.select("page_id").distinct().orderBy(F.xxhash64("page_id")).collect()]
SIZES = sorted({min(s, len(page_order)) for s in SIZES})


def sample(n_pages, tag):
    d = save(docs.where(F.col("page_id").isin(page_order[:n_pages])), f"scale_docs_{tag}")
    return d, core.shingle_vectors(d)     # lazy, so both methods are timed including their shingling

# COMMAND ----------

# Experiment A: runtime as the corpus grows, LSH against brute force.
rows = []
for n in SIZES:
    d, v = sample(n, "a")
    size = d.count()
    lsh_s = median_seconds(lambda: core.near_duplicate_pairs(v, 0.5, 5).count())
    # One timed run for brute force: it is slow, and quota is limited.
    brute_s = median_seconds(lambda: core.exact_pairs(d, 0.5).count(), repeats=1) if size <= BRUTE_MAX_DOCS else np.nan
    rows.append((n, size, size * (size - 1) // 2, core.count_candidates(v, 5), lsh_s, brute_s))
scale = pd.DataFrame(rows, columns=["pages", "docs", "all_pairs", "lsh_candidates", "lsh_s", "brute_s"])
print(scale.to_string(index=False, float_format="%.2f"))

# Slope on log-log axes: 1 means linear, 2 means quadratic. Overhead flattens small sizes.
for col in ("lsh_candidates", "lsh_s", "brute_s"):
    ok = scale[scale[col] > 0]
    if len(ok) > 1:
        print(f"{col}: grows like docs^{np.polyfit(np.log(ok.docs), np.log(ok[col]), 1)[0]:.2f}")

# COMMAND ----------

fig, ax = plt.subplots(figsize=(6.4, 3.8))
for col, name, colour in (("lsh_s", "MinHashLSH", "#257de0"), ("brute_s", "Brute force", "#f47230")):
    s = scale.dropna(subset=[col])
    if len(s):
        ax.plot(s.docs, s[col], color=colour, marker="o", markersize=8, linewidth=2, label=name)
ax.set(xlabel="Documents", ylabel="Seconds")
ax.set_ylim(bottom=0)
ax.set_title("Time to find all pairs with Jaccard above 0.5", loc="left", fontsize=11)
ax.grid(axis="y", color="#e6e6e6", linewidth=.8); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
finish_plot(fig, "runtime_vs_docs"); plt.show()

# COMMAND ----------

# Experiment B: more hash tables buy recall and cost work.
# Theory: a pair with Jaccard s meets in at least one of L tables with probability 1-(1-s)^L.
fit = [n for n, s in zip(scale.pages, scale.docs) if s <= BRUTE_MAX_DOCS]
d, v = sample(max(fit) if fit else SIZES[0], "b")
truth = save(core.exact_pairs(d, 0.3), "scale_truth")
truth_n = truth.count()
s_vals = truth.select("jaccard").toPandas().jaccard.to_numpy()
rows = []
for L in (1, 2, 3, 5, 10):
    found = save(core.near_duplicate_pairs(v, 0.3, L), "scale_found")
    hit = truth.join(found.select("a", "b"), ["a", "b"], "left_semi").count()
    secs = median_seconds(lambda: core.near_duplicate_pairs(v, 0.3, L).count())
    rows.append((L, hit / truth_n, np.mean(1 - (1 - s_vals) ** L), core.count_candidates(v, L), secs))
print(f"{d.count()} docs, {truth_n} true pairs with Jaccard > 0.3")
print(pd.DataFrame(rows, columns=["tables", "recall", "recall_theory", "candidates", "seconds"])
        .to_string(index=False, float_format="%.3f"))
