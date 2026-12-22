"""Reference implementation. Try mine/core.py first; GUIDE.md walks through each step.

Everything is DataFrame-only: Databricks Free Edition is serverless (Spark Connect),
so there is no RDD API and no sparkContext.

Input columns: doc_id, page_id, title, edits_behind, ts, text
  doc_id        revision id
  edits_behind  0 for the newest revision of the page, n for "n edits ago"
"""
from pyspark.ml.feature import HashingTF, MinHashLSH, NGram
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window
from pyspark.sql import functions as F

SEED = 42


# ---------- Step 1: tokens and exact duplicates ----------

def tokenize(docs, max_words=2000, min_words=50):
    """Add `tokens` (lowercase alphanumeric words) and `n_words`."""
    words = F.filter(F.split(F.lower("text"), "[^a-z0-9]+"), lambda w: w != "")
    return (docs.withColumn("tokens", F.slice(words, 1, max_words))
                .withColumn("n_words", F.size("tokens"))
                .where(F.col("n_words") >= min_words))


def drop_exact_duplicates(docs):
    """Per page, keep the newest copy of each distinct token sequence, then flag the latest.

    A revert restores old text exactly. That old copy is not outdated content,
    so it must not be counted as a stale version.
    """
    newest_copy = Window.partitionBy("page_id", "_h").orderBy("edits_behind")
    newest_of_page = Window.partitionBy("page_id").orderBy("edits_behind")
    return (docs.withColumn("_h", F.sha2(F.concat_ws(" ", "tokens"), 256))
                .withColumn("_n", F.row_number().over(newest_copy))
                .where("_n = 1")
                .withColumn("is_latest", F.row_number().over(newest_of_page) == 1)
                .drop("_h", "_n"))


# ---------- Step 2: shingles and MinHashLSH ----------

def shingle_vectors(docs, n=3, num_features=2**20):
    """Turn each document into a sparse binary vector: which word n-grams does it contain?"""
    grams = NGram(n=n, inputCol="tokens", outputCol="shingles").transform(docs)
    tf = HashingTF(inputCol="shingles", outputCol="features", binary=True, numFeatures=num_features)
    return tf.transform(grams).select("doc_id", "features")


def fit_lsh(vectors, num_tables=5):
    return MinHashLSH(inputCol="features", outputCol="hashes",
                      numHashTables=num_tables, seed=SEED).fit(vectors)


def near_duplicate_pairs(vectors, min_jaccard=0.5, num_tables=5):
    """Pairs (a < b) that share an LSH bucket and have true Jaccard > min_jaccard."""
    model = fit_lsh(vectors, num_tables)
    # Keep the default name "distCol": Spark Connect (4.0.1) ignores a custom one.
    joined = model.approxSimilarityJoin(vectors, vectors, 1.0 - min_jaccard)
    return (joined.select(F.col("datasetA.doc_id").alias("a"),
                          F.col("datasetB.doc_id").alias("b"),
                          (1 - F.col("distCol")).alias("jaccard"))
                  .where("a < b"))


# ---------- Step 3: stale detection ----------

def mark_stale(docs, pairs):
    """A document is predicted stale if any near-duplicate of it is newer.

    Uses timestamps only. page_id is the answer key, so the detector never reads it.
    """
    ts = docs.select("doc_id", "ts")
    edges = (pairs.select("a", "b")
                  .join(ts.toDF("a", "ts_a"), "a")
                  .join(ts.toDF("b", "ts_b"), "b"))
    stale = (edges.where("ts_a != ts_b")
                  .select(F.when(F.col("ts_a") < F.col("ts_b"), F.col("a"))
                           .otherwise(F.col("b")).alias("doc_id"))
                  .distinct().withColumn("pred_stale", F.lit(True)))
    return docs.join(stale, "doc_id", "left").fillna({"pred_stale": False})


def stale_report(marked):
    """Compare predictions with the truth (is_latest)."""
    truth = ~F.col("is_latest")
    pred = F.col("pred_stale")
    n = lambda cond: F.sum(cond.cast("int"))
    return (marked.agg(n(truth & pred).alias("tp"), n(~truth & pred).alias("fp"),
                       n(truth & ~pred).alias("fn"))
                  .withColumn("precision", F.expr("try_divide(tp, tp + fp)"))
                  .withColumn("recall", F.expr("try_divide(tp, tp + fn)")))


# ---------- Step 4: BM25 as joins ----------

def build_postings(docs):
    """Inverted index rows: (term, doc_id, tf, dl)."""
    return (docs.select("doc_id", F.size("tokens").alias("dl"), F.explode("tokens").alias("term"))
                .groupBy("term", "doc_id", "dl").agg(F.count("*").alias("tf")))


def bm25(postings, query_terms, k1=1.2, b=0.75):
    """Score every document sharing a term with each query (Lucene's BM25 variant).

    query_terms: one row per (query_id, term). Returns (query_id, doc_id, score).
    """
    lengths = postings.select("doc_id", "dl").distinct()
    stats = lengths.agg(F.count("*").alias("N"), F.avg("dl").alias("avgdl"))
    df = postings.groupBy("term").agg(F.count("*").alias("df"))
    idf = F.log(1 + (F.col("N") - F.col("df") + 0.5) / (F.col("df") + 0.5))
    tf_part = F.col("tf") / (F.col("tf") + k1 * (1 - b + b * F.col("dl") / F.col("avgdl")))
    return (query_terms.join(df, "term").join(postings, "term").crossJoin(F.broadcast(stats))
                       .groupBy("query_id", "doc_id").agg(F.sum(idf * tf_part).alias("score"))
                       # identical documents can differ in the 16th digit, because
                       # Spark adds the terms in any order. Round so that they tie.
                       .withColumn("score", F.round("score", 9)))


# ---------- Step 5: queries ----------

def make_queries(docs, terms_per_query=5, queries_per_page=5, max_page_share=0.2):
    """Queries as rows (query_id, kind, page_id, term). Four kinds:

    title   words of the title
    shared  random words found in EVERY version of the page (favours no version)
    latest  random words of the newest version (favours the newest)
    oldest  random words of the oldest version (favours stale ones)
    """
    n_pages = docs.select("page_id").distinct().count()
    page_terms = (docs.select("page_id", "doc_id", "is_latest", "edits_behind",
                              F.explode(F.array_distinct("tokens")).alias("term"))
                      .where(F.length("term") > 2))
    versions = docs.groupBy("page_id").agg(F.count("*").alias("k"),
                                           F.max("edits_behind").alias("oldest"))
    versions = versions.where("k > 1")          # one version means nothing can be stale
    common = (page_terms.groupBy("term").agg(F.countDistinct("page_id").alias("p"))
                        .where(F.col("p") > max(1, max_page_share * n_pages)).select("term"))
    vocab = (page_terms.join(versions, "page_id").join(common, "term", "left_anti")
                       .groupBy("page_id", "term", "k")
                       .agg(F.count("*").alias("in_versions"),
                            F.max("is_latest").alias("in_latest"),
                            F.max(F.col("edits_behind") == F.col("oldest")).alias("in_oldest")))
    pools = (vocab.where("in_versions = k").withColumn("kind", F.lit("shared"))
             .unionByName(vocab.where("in_latest").withColumn("kind", F.lit("latest")))
             .unionByName(vocab.where("in_oldest").withColumn("kind", F.lit("oldest"))))
    # Hash order acts as a random but repeatable shuffle.
    shuffled = Window.partitionBy("page_id", "kind").orderBy(
        F.xxhash64("term", "page_id", "kind", F.lit(SEED)), "term")
    sampled = (pools.withColumn("i", F.row_number().over(shuffled) - 1)
                    .where(F.col("i") < terms_per_query * queries_per_page)
                    .withColumn("q", F.floor(F.col("i") / terms_per_query)))
    title_words = F.filter(F.split(F.lower("title"), "[^a-z0-9]+"), lambda w: w != "")
    titles = (docs.where("is_latest").join(versions, "page_id")
                  .select("page_id", F.explode(F.array_distinct(title_words)).alias("term"),
                          F.lit("title").alias("kind"), F.lit(0).cast("bigint").alias("q")))
    cols = ["page_id", "kind", "q", "term"]
    return (sampled.select(cols).unionByName(titles.select(cols))
            .withColumn("query_id", F.concat_ws("|", "kind", F.col("page_id").cast("string"),
                                                F.col("q").cast("string")))
            .drop("q"))


# ---------- Step 6: does a stale version beat the latest? ----------

def compare_versions(docs, queries, scores):
    """One row per (query, stale version of its page): the stale score against the latest score."""
    q = queries.select("query_id", "kind", "page_id").distinct()
    versions = (q.join(docs.select("page_id", "doc_id", "is_latest", "edits_behind", "n_words"),
                       "page_id")
                 .join(scores, ["query_id", "doc_id"], "left").fillna({"score": 0.0}))
    latest = (versions.where("is_latest")
                      .select("query_id", F.col("score").alias("latest_score"),
                              F.col("n_words").alias("latest_words")))
    return (versions.where("NOT is_latest").join(latest, "query_id")
                    .withColumn("stale_wins", F.col("score") > F.col("latest_score"))
                    .withColumn("tie", F.col("score") == F.col("latest_score"))
                    .withColumn("length_ratio", F.col("n_words") / F.col("latest_words")))


def query_outcomes(docs, queries, scores, k=10):
    """One row per query: who came first, where the latest landed, how the top k was spent."""
    q = queries.select("query_id", "kind", "page_id").distinct()
    # Break ties by hash. Revision ids grow with time, so ordering by doc_id
    # would quietly favour old (or new) versions on every tie.
    order = Window.partitionBy("query_id").orderBy(F.desc("score"), F.xxhash64("doc_id"))
    ranked = (scores.withColumn("rank", F.row_number().over(order))
                    .join(docs.select("doc_id", F.col("page_id").alias("doc_page"), "is_latest"),
                          "doc_id"))
    own = F.col("doc_page") == F.col("page_id")
    hits = q.join(ranked, "query_id", "left")
    return hits.groupBy("query_id", "kind", "page_id").agg(
        F.min(F.when(own & F.col("is_latest"), F.col("rank"))).alias("latest_rank"),
        F.min(F.when(own & ~F.col("is_latest"), F.col("rank"))).alias("best_stale_rank"),
        F.sum(F.when(own & (F.col("rank") <= k), 1).otherwise(0)).alias("own_in_top_k"),
    ).withColumn("latest_first", F.coalesce(F.col("latest_rank") == 1, F.lit(False))
    ).withColumn("stale_first", F.coalesce(F.col("best_stale_rank") == 1, F.lit(False))
    ).withColumn("any_stale_above", F.coalesce(F.col("best_stale_rank"), F.lit(2**31 - 1))
                 < F.coalesce(F.col("latest_rank"), F.lit(2**31 - 1)))


# ---------- Step 7: scaling helpers ----------

def exact_pairs(docs, min_jaccard=0.5, n=3):
    """Brute force: true Jaccard for all N(N-1)/2 pairs. Ground truth for LSH recall."""
    sets = (NGram(n=n, inputCol="tokens", outputCol="sh").transform(docs)
            .select("doc_id", F.array_distinct(F.transform("sh", lambda s: F.xxhash64(s))).alias("s"))
            .withColumn("n", F.size("s")))
    # A small table arrives as one partition, which means one core. Spread one side out.
    a, b = sets.toDF("a", "sa", "na").repartition(16), sets.toDF("b", "sb", "nb")
    shared = F.size(F.array_intersect("sa", "sb"))
    total = F.col("na") + F.col("nb")
    # i / (total - i) > t is the same as i > total * t / (1 + t). Written this way the
    # expensive intersection runs once per pair; Spark would otherwise repeat it.
    return (a.join(b, F.col("a") < F.col("b"))
             .where(shared > total * min_jaccard / (1 + min_jaccard))
             .select("a", "b", (shared / (total - shared)).alias("jaccard")))


def count_candidates(vectors, num_tables=5):
    """How many distinct pairs share a bucket, i.e. how many exact checks LSH has to do."""
    hashed = (fit_lsh(vectors, num_tables).transform(vectors)
              .select("doc_id", F.posexplode("hashes").alias("table", "h"))
              .select("doc_id", "table", vector_to_array("h")[0].alias("h")))
    a = hashed.toDF("a", "table", "h")
    b = hashed.toDF("b", "table", "h")
    return a.join(b, ["table", "h"]).where("a < b").select("a", "b").distinct().count()
