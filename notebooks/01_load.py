# Databricks notebook source
# MAGIC %md
# MAGIC # 1. Load, tokenize, drop exact duplicates
# MAGIC Before the first run on Databricks, run this once in a SQL cell, then upload `revisions.jsonl.gz` to the volume:
# MAGIC ```sql
# MAGIC CREATE SCHEMA IF NOT EXISTS workspace.stale_wiki;
# MAGIC CREATE VOLUME IF NOT EXISTS workspace.stale_wiki.raw;
# MAGIC ```

# COMMAND ----------

import os, sys
sys.path.insert(0, os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd())
from pyspark.sql import functions as F
from lab import RAW, core, get_spark, save

spark = get_spark()
schema = "doc_id long, page_id long, title string, edits_behind int, ts string, text string"
# One gzip file cannot be split, so it arrives as a single partition. Spread it out.
raw = save(spark.read.schema(schema).json(RAW).repartition(16), "raw")

# COMMAND ----------

docs = save(core.drop_exact_duplicates(core.tokenize(raw)).drop("text"), "docs")
print(f"{raw.count()} revisions read, {docs.count()} left after dropping short and duplicate ones")

# COMMAND ----------

# Do pages grow? Average length as a share of the latest version. Remember this for notebook 3.
latest = docs.where("is_latest").select("page_id", F.col("n_words").alias("latest_words"))
(docs.join(latest, "page_id").groupBy("edits_behind")
     .agg(F.count("*").alias("docs"), F.round(F.avg(F.col("n_words") / F.col("latest_words")), 3).alias("length_vs_latest"))
     .orderBy("edits_behind").show())
