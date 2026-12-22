"""Plumbing shared by the notebooks. Nothing here is specific to the research question."""
import importlib, os, statistics, time
import numpy as np

ON_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ
IMPL = os.environ.get("IMPL", "solution")           # change to "mine" once your tests pass
core = importlib.import_module(IMPL + ".core")

SCHEMA = "workspace.stale_wiki" if ON_DATABRICKS else "default"
RAW = "/Volumes/workspace/stale_wiki/raw/revisions.jsonl.gz" if ON_DATABRICKS \
    else os.path.abspath(os.environ.get("DATA", "data/revisions.jsonl.gz"))
FIGURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def get_spark():
    from pyspark.sql import SparkSession
    if ON_DATABRICKS:
        return SparkSession.builder.getOrCreate()
    spark = SparkSession.builder.remote("local[*]").getOrCreate()   # Spark Connect, like serverless
    spark.conf.set("spark.sql.shuffle.partitions", "8")             # leave this alone on Databricks
    return spark


def save(df, name):
    """Write a table and read it back.

    Spark is lazy: without this, every later action would recompute the whole chain.
    A table replaces df.cache(), which serverless only offers as a preview.
    """
    table = f"{SCHEMA}.{name}"
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    return df.sparkSession.table(table)


def load(name):
    return get_spark().table(f"{SCHEMA}.{name}")


def median_seconds(action, repeats=3):
    """Run once to warm up, then return the median of `repeats` timed runs."""
    action()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        action()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def ratio_ci(per_page, num, den, n_boot=2000, seed=0):
    """sum(num)/sum(den) with a 95% interval from resampling whole PAGES.

    Queries and versions of one page are not independent, so resampling rows
    would give intervals that are far too narrow.
    """
    x = per_page[num].to_numpy(float)
    d = per_page[den].to_numpy(float)
    if d.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    totals = d[idx].sum(1)
    boots = x[idx].sum(1)[totals > 0] / totals[totals > 0]
    return x.sum() / d.sum(), *np.quantile(boots, [.025, .975])


def finish_plot(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, name + ".png"), dpi=150)
