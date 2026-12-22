# Build guide

You write `mine/core.py`, one step at a time. Each step has a test. `solution/core.py` is there for when you are stuck or want to compare.

**How to work:** read the idea, write the functions, run the test, then answer the "check yourself" question before moving on. If you can answer all of them, you can defend this project in an interview.

```bash
pip install -r requirements.txt                 # also needs Java 17 or 21
IMPL=mine python -m pytest -k step1             # then step2, step3, ...
```

Use Python 3.10 to 3.13. On Windows, work inside WSL: local Spark often fails to write tables on plain Windows.

## Three facts that shape the design

1. **Free Edition is serverless only.** You get DataFrames, not RDDs, and no `sparkContext`. Tests run on local Spark Connect, the same style of API, so most mistakes show up on your laptop.
2. **Spark is lazy.** A DataFrame is a recipe, not data. Use it three times and it is computed three times. The usual cure is `cache()`, but on serverless that needs environment version 5 and a preview feature. We write tables instead (`save()` in `lab.py`).
3. **Outbound internet is restricted.** So you download Wikipedia on your laptop and upload one file.

---

## Step 0: Get the data

**Idea.** For each article, keep the versions that are 0, 1, 5, 20, 50, 100, 200 and 400 edits behind. Gaps widen on purpose: this gives both near-identical and heavily rewritten versions from few requests.

Read `scripts/fetch_wikipedia.py`. Notice that it:
- identifies you in the User-Agent, which Wikimedia requires
- sends one request at a time, and waits when told to
- saves the list of sampled titles, so the sample is repeatable
- strips wiki markup before upload

**Check yourself:** why not download the last 8 versions of every page? *(They would be almost identical, so you could never see how staleness changes the result.)*

## Step 1: Tokens and exact duplicates

Write `tokenize` and `drop_exact_duplicates`.

**Idea.** Lowercase, split on anything that is not a letter or digit, drop empty strings. Then remove versions that are word-for-word the same.

**Why exact duplicates first?** Someone vandalises a page and an editor restores it. The version from two edits ago is now *identical* to the latest. Calling it "outdated" would be wrong.

**Spark idea: window functions.** `row_number().over(Window.partitionBy(x).orderBy(y))` numbers the rows inside each group without collapsing them. Keep number 1 to keep the newest.

**Check yourself:** after removing duplicates, why recompute which version is the latest instead of using `edits_behind = 0`? *(Version 0 might have been dropped for being too short, for example a blanked page.)*

## Step 2: Shingles and MinHashLSH

Write `shingle_vectors`, `fit_lsh`, `near_duplicate_pairs`.

**Shingles.** "the cat sat down" becomes {the cat sat, cat sat down}. Order now matters a little, so two pages on the same topic do not look like copies.

**Jaccard similarity** = shared shingles / all distinct shingles. Changing one word touches three shingles, so scores fall faster than you may expect.

**MinHash.** Hash every shingle in a document and keep the smallest value. The useful fact:

> P(two documents have the same minimum) = their Jaccard similarity

The smallest hash over both sets is equally likely to be any shingle, and the minimums match exactly when it is a shared one.

**LSH.** Repeat with `L` hash functions ("tables"). Only compare documents that match in at least one table. A pair with similarity `s` is found with probability `1 - (1 - s)^L`:

| similarity | L=1 | L=5 | L=10 |
|---|---|---|---|
| 0.1 | 10% | 41% | 65% |
| 0.3 | 30% | 83% | 97% |
| 0.5 | 50% | 97% | 99.9% |
| 0.9 | 90% | 99.999% | ~100% |

Read the first row: more tables also drag in *unrelated* pairs. Spark checks each candidate's true Jaccard before returning it, so these cost time but do not cause errors. **LSH here can miss pairs; it does not invent them** (apart from rare hash collisions in `HashingTF`).

**Two traps**
- `approxSimilarityJoin` wants a *distance*. Jaccard above 0.5 means distance below 0.5, but Jaccard above 0.9 means distance below **0.1**.
- When I ran this on Spark Connect 4.0.1, a custom `distCol` name was silently ignored. Keep the default.

**Check yourself:** why `where a < b`? *(A self-join returns every pair twice, plus each document with itself.)*

## Step 3: Detect stale versions

Write `mark_stale`, `stale_report`.

**Rule:** a document is stale if some near-duplicate of it is newer.

Old versions chain together: v1 ~ v2 ~ v3. Even if v1 and v3 are too different to match, v1 falls to v2 and v2 falls to v3. Only the newest survives, and no graph algorithm is needed.

**Do not look at `page_id` here.** On Wikipedia it would give the answer for free. In a real document store, copies have no shared id, which is why you need LSH at all. We use `page_id` only to grade the detector.

**Check yourself:** recall is worst for which versions? *(The most rewritten ones. They have no near-duplicate left, and they are also the most outdated. Keep this in mind for Step 6.)*

## Step 4: BM25 as joins

Write `build_postings`, `bm25`.

For each query word, a document earns:

```
idf(word) * tf / (tf + k1 * (1 - b + b * dl / avgdl))
```

- `idf`: rare words count more
- `tf`: repeats help, with diminishing returns
- `dl / avgdl`: a long document is penalised, and `b` sets how much

An inverted index is just a table `(term, doc_id, tf, dl)`. Scoring is: join the query words to it, compute, sum per document.

**Predict before you run.** Wikipedia articles tend to grow. A shorter old version with the same query words gets a smaller length penalty, so **BM25 may prefer the outdated one**. Write your prediction down.

**Check yourself:** why round scores? *(Spark adds the words in any order, and floating-point sums depend on order. Two identical documents could differ in the last digit and look like a win rather than a tie.)*

## Step 5: Fair queries

Write `make_queries`. This is the step most people get wrong.

If you build queries from the latest text, the latest version wins, and you have proved nothing. So use four kinds:

| Kind | Words come from | Role |
|---|---|---|
| `shared` | words in **every** version | the fair test, and your headline |
| `title` | the title | realistic |
| `latest` | the newest version | biased towards the latest |
| `oldest` | the oldest version | biased towards stale |

Very common words are dropped, since they match everything.

**Spark idea:** ordering by `xxhash64(term, page_id, seed)` is a shuffle that gives the same result on every run. `rand()` may not once data is spread over machines.

## Step 6: Measure it

Write `compare_versions`, `query_outcomes`.

**The trap: base rates.** With 8 versions, a *random* order puts some stale version above the latest 7 times out of 8, or 87.5%. "A stale version won 88% of the time" sounds dramatic and means nothing. So report:

- **Pairwise stale win rate** (headline): take one stale version and the latest. How often does the stale one score higher? No preference is about 50%, a little less when there are ties.
- **stale_first / latest_first**: what the user actually sees at rank 1, next to the chance level.

**Two more details**
- **Ties** break by a hash of `doc_id`. Revision ids grow with time, so sorting by id would favour one side.
- **Confidence intervals** resample whole *pages* (`ratio_ci` in `lab.py`). The 16 queries built from one page are not independent.

**Then test the cause.** Finding stale wins and shorter old versions together is only a correlation. Notebook 3 reruns BM25 with `b` from 0 to 1. If length is the cause, stale wins should shrink as `b` goes to 0.

**Then test the fix.** Remove flagged documents and ask the same queries again. Look closely at who still wins at rank 1.

## Step 7: Scaling

Write `exact_pairs`, `count_candidates`.

**Experiment A, more documents.** Brute force compares N(N-1)/2 pairs. Watch `lsh_candidates` as well as seconds: counts are exact, while serverless timings are noisy.

**Experiment B, more hash tables.** Compare measured recall with `1 - (1 - s)^L`. If theory and measurement disagree badly, suspect a bug.

**Reading the slopes.** The notebook fits `time ~ docs^p`. Brute force should approach 2, but small runs show less because startup time hides the trend.

**A real optimisation to study.** My first `exact_pairs` wrote the Jaccard formula the obvious way, which mentions the intersection several times. Spark recomputed it each time. Rearranging the inequality so the filter uses it once, and spreading one side over 16 partitions, made it much faster. Compare your version using the query profile in Databricks.

**Check yourself:** why can you not test "twice the machines, half the time" here? *(On serverless you do not choose the number of machines. Say so in the README.)*

---

## Run it on Databricks

1. Put this folder in a GitHub repo. In Databricks: **Workspace → Create → Git folder**. Notebooks find `lab.py` by its relative path, so keep the layout.
2. In a SQL cell:
   ```sql
   CREATE SCHEMA IF NOT EXISTS workspace.stale_wiki;
   CREATE VOLUME IF NOT EXISTS workspace.stale_wiki.raw;
   ```
3. In **Catalog**, open that volume and upload `data/revisions.jsonl.gz`. If your catalog is not called `workspace`, change `SCHEMA` and `RAW` in `lab.py`.
4. Open a notebook. In the **Environment** panel choose version **4 or later**, which is where Spark ML support on serverless begins.
5. Run notebooks 1 to 4 in order. To use your own code, set `IMPL` to `"mine"` in `lab.py`.

**Protect your quota.** Going over it stops your compute for the rest of the day, sometimes the month. Debug on your laptop, try 50 pages first, and run notebook 4 last with small `SIZES`.

## Extensions, best first

1. **Banding.** Spark's LSH only offers "match in *any* table". Require 4 matching hashes per band instead: `1 - (1 - s^4)^L`. Unrelated pairs almost vanish. Build it from the hashes in `count_candidates`.
2. **Recency boost.** Multiply BM25 by a decay on age. Does it beat deduplication?
3. **Dense retrieval.** Repeat Step 6 with sentence embeddings. Do they also prefer stale text?
