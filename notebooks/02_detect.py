# Databricks notebook source
# MAGIC %md
# MAGIC # 2. Find near-duplicates and stale versions

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd())
from pyspark.sql import functions as F
from lab import core, load, save

docs = load("docs")
vectors = core.shingle_vectors(docs)
# Join once at the lowest threshold. Stricter thresholds are then just a filter.
pairs = save(core.near_duplicate_pairs(vectors, min_jaccard=0.3, num_tables=5), "pairs")

# COMMAND ----------

# Which threshold? Precision falls when a page's newest version is wrongly called stale.
for t in (0.3, 0.5, 0.7, 0.9):
    r = core.stale_report(core.mark_stale(docs, pairs.where(F.col("jaccard") > t))).first()
    print(f"jaccard > {t}:  precision {r.precision or 0:.3f}  recall {r.recall or 0:.3f}  (tp {r.tp}, fp {r.fp}, fn {r.fn})")

# COMMAND ----------

marked = save(core.mark_stale(docs, pairs.where("jaccard > 0.5")), "marked")
# Which stale versions are missed? Expect the oldest, most rewritten ones.
(marked.where("NOT is_latest").groupBy("edits_behind")
       .agg(F.count("*").alias("docs"), F.round(F.avg(F.col("pred_stale").cast("int")), 3).alias("recall"))
       .orderBy("edits_behind").show())

# COMMAND ----------

# Pairs from two DIFFERENT pages are the interesting mistakes. Read a few.
ids = docs.select("doc_id", "page_id", "title")
(pairs.join(ids.toDF("a", "page_a", "title_a"), "a").join(ids.toDF("b", "page_b", "title_b"), "b")
      .where("page_a != page_b").orderBy(F.desc("jaccard")).select("title_a", "title_b", "jaccard").show(10, False))
