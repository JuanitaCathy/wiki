"""Run against your own code:   IMPL=mine pytest -v
Run against the reference:      IMPL=solution pytest -v
"""
import importlib, math, os, sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
core = importlib.import_module(os.environ.get("IMPL", "mine") + ".core")
from scripts.make_synthetic import make_pages


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession
    s = SparkSession.builder.remote("local[2]").getOrCreate()
    s.conf.set("spark.sql.shuffle.partitions", "4")
    yield s
    s.stop()


@pytest.fixture(scope="session")
def raw(spark):
    return spark.createDataFrame(list(make_pages(12, words=150)))


def tiny(spark, texts):
    """[(doc_id, page_id, edits_behind, ts, text)] -> DataFrame"""
    return spark.createDataFrame([(d, p, "t", e, ts, x) for d, p, e, ts, x in texts],
                                 "doc_id long, page_id long, title string, edits_behind int, ts string, text string")


def test_step1_tokenize(spark):
    r = core.tokenize(tiny(spark, [(1, 1, 0, "3", "Hello, World! 42 -- x")]), min_words=1).first()
    assert r.tokens == ["hello", "world", "42", "x"] and r.n_words == 4


def test_step1_reverted_copy_is_removed(spark):
    d = core.tokenize(tiny(spark, [(3, 1, 0, "3", "good text"), (2, 1, 1, "2", "vandal text"),
                                   (1, 1, 2, "1", "Good text!")]), min_words=1)
    rows = {r.doc_id: r.is_latest for r in core.drop_exact_duplicates(d).collect()}
    assert rows == {3: True, 2: False}


def test_step2_pairs_match_true_jaccard(spark, raw):
    docs = core.drop_exact_duplicates(core.tokenize(raw))
    pairs = core.near_duplicate_pairs(core.shingle_vectors(docs), .5, 10).collect()
    toks = {r.doc_id: r.tokens for r in docs.collect()}
    grams = lambda t: {tuple(t[i:i + 3]) for i in range(len(t) - 2)}
    assert pairs
    for p in pairs:
        A, B = grams(toks[p.a]), grams(toks[p.b])
        assert p.a < p.b and p.jaccard > .5
        assert p.jaccard == pytest.approx(len(A & B) / len(A | B), abs=.02)


def test_step3_newer_neighbour_means_stale(spark):
    docs = tiny(spark, [(1, 1, 2, "2020", "a"), (2, 1, 1, "2021", "b"), (3, 1, 0, "2022", "c"),
                        (4, 2, 0, "2019", "d")]).selectExpr("*", "edits_behind = 0 AS is_latest")
    pairs = spark.createDataFrame([(1, 2, .9), (2, 3, .9)], "a long, b long, jaccard double")
    got = {r.doc_id: r.pred_stale for r in core.mark_stale(docs, pairs).collect()}
    assert got == {1: True, 2: True, 3: False, 4: False}


def test_step4_bm25_matches_plain_python(spark):
    texts = ["the cat sat on the mat", "the dog sat", "cat cat cat", "a bird flew over the mat today"]
    d = core.tokenize(tiny(spark, [(i, i, 0, "1", t) for i, t in enumerate(texts)]), min_words=1)
    q = spark.createDataFrame([("q", "cat"), ("q", "mat")], ["query_id", "term"])
    got = {r.doc_id: r.score for r in core.bm25(core.build_postings(d), q).collect()}
    toks = [t.split() for t in texts]
    N, avg = len(toks), sum(map(len, toks)) / len(toks)
    want = {}
    for i, t in enumerate(toks):
        s = 0
        for w in ("cat", "mat"):
            df = sum(w in u for u in toks)
            s += math.log(1 + (N - df + .5) / (df + .5)) * t.count(w) / (t.count(w) + 1.2 * (.25 + .75 * len(t) / avg))
        if s: want[i] = s
    assert got == pytest.approx(want)


def test_step5_shared_terms_are_in_every_version(spark, raw):
    docs = core.drop_exact_duplicates(core.tokenize(raw))
    q = core.make_queries(docs).collect()
    assert {r.kind for r in q} == {"title", "shared", "latest", "oldest"}
    toks = {}
    for r in docs.collect(): toks.setdefault(r.page_id, []).append(set(r.tokens))
    assert all(r.term in v for r in q if r.kind == "shared" for v in toks[r.page_id])


def test_step6_outcomes(spark):
    docs = tiny(spark, [(1, 1, 5, "1", "a"), (2, 1, 1, "2", "b"), (3, 1, 0, "3", "c")]) \
        .selectExpr("*", "edits_behind = 0 AS is_latest", "10 AS n_words")
    q = spark.createDataFrame([("q1", "title", 1, "a")], "query_id string, kind string, page_id long, term string")
    s = spark.createDataFrame([("q1", 1, 3.0), ("q1", 2, 2.0), ("q1", 3, 2.0)], "query_id string, doc_id long, score double")
    c = {r.doc_id: (r.stale_wins, r.tie) for r in core.compare_versions(docs, q, s).collect()}
    assert c == {1: (True, False), 2: (False, True)}
    o = core.query_outcomes(docs, q, s).first()
    assert o.stale_first and o.any_stale_above and not o.latest_first and o.own_in_top_k == 3


def test_step7_lsh_finds_most_exact_pairs(spark, raw):
    docs = core.drop_exact_duplicates(core.tokenize(raw))
    key = lambda df: {(r.a, r.b) for r in df.select("a", "b").collect()}
    vec = core.shingle_vectors(docs)
    truth, found = key(core.exact_pairs(docs, .5)), key(core.near_duplicate_pairs(vec, .5, 10))
    assert len(truth & found) / len(truth) > .95
    assert core.count_candidates(vec, 10) >= len(found)
