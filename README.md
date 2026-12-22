# Do search engines prefer outdated documents?

Near-duplicate and stale-version detection on Wikipedia revision histories with PySpark MinHashLSH, and a measurement of how often BM25 ranks an outdated version above the latest one. Runs on Databricks Free Edition.

## Questions

1. Can MinHashLSH find outdated versions from text and timestamps alone, without knowing which page they belong to?
2. With several versions in the index, how often does BM25 score a stale one above the latest?
3. Is BM25's length normalisation the cause?
4. How much does removing detected stale versions help?

## Results

> **TODO: fill in from your own Wikipedia run.** Do not copy numbers from a synthetic run.

| Measure | Value [95% CI] |
|---|---|
| Pages / versions after cleaning | |
| Stale detection precision / recall (Jaccard > 0.5) | |
| Stale version beats latest, neutral queries (no preference: about 50%) | |
| Same, with length normalisation off (`b=0`) | |
| Latest version at rank 1, before / after removing stale versions | |
| Latest versions wrongly removed | |
| LSH / brute-force runtime at the largest shared size | |

<!-- After running notebooks 3 and 4:
![Stale win rate by age](figures/stale_win_rate_by_age.png)
![Runtime](figures/runtime_vs_docs.png)
-->

## Method

```
Wikipedia API -> clean text -> drop exact duplicates -> 3-word shingles -> MinHashLSH pairs
                                                                              |
      BM25 on all versions  vs  BM25 without stale versions  <-  "has a newer near-duplicate"
```

- **Data:** up to 8 versions per article (0, 1, 5, 20, 50, 100, 200 and 400 edits behind), from a seeded sample of Featured Articles. First 2,000 words of each.
- **Detection:** a version is stale if a near-duplicate with a newer timestamp exists. `page_id` is used only for grading.
- **Retrieval:** BM25 (Lucene's formula, k1=1.2, b=0.75) written as DataFrame joins and checked against a plain Python version.
- **Queries:** the headline uses words found in *every* version of a page, so no version is favoured. Title, latest-biased and oldest-biased queries are reported next to it.
- **Statistics:** intervals resample whole pages. Rank-1 results are shown next to their chance level.

## Run it

```bash
pip install -r requirements.txt          # needs Java 17 or 21

# Quick check on generated data, no downloads
python scripts/make_synthetic.py --pages 50
SIZES=20,50 python run_local.py

# Real data
python scripts/fetch_wikipedia.py --contact you@example.com --pages 300
python run_local.py
```

Synthetic data only proves that the pipeline runs: its edits are invented, so its results say nothing about Wikipedia. Both scripts write `data/revisions.jsonl.gz`, so the later one replaces the earlier.

For Databricks, see [GUIDE.md](GUIDE.md#run-it-on-databricks).

```bash
IMPL=solution python -m pytest           # reference code
IMPL=mine python -m pytest               # your code
```

## Layout

| Path | Contents |
|---|---|
| `GUIDE.md` | step-by-step explanation |
| `mine/core.py` | exercise version |
| `solution/core.py` | reference version |
| `notebooks/` | load, detect, retrieve, scale |
| `lab.py` | table saving, timing, confidence intervals |
| `scripts/` | Wikipedia download, synthetic data |

## Limitations

- **Queries are sampled words, not real user searches.** They isolate ranking behaviour; they do not measure user harm.
- **"Stale" means older with different text.** Many edits only fix a comma, so a stale hit is not always a wrong answer.
- **Featured Articles are long and well maintained.** Other pages may behave differently.
- **Text is cut at 2,000 words,** which hides growth beyond that point and may understate the length effect.
- **Heavily rewritten versions escape detection,** and those are the most outdated.
- **No cluster-size experiment.** Free Edition does not let you choose the number of machines, so scaling covers data size and hash tables only.

## Data licence

Wikipedia text is available under CC BY-SA. The data is not committed; if you share it, credit Wikipedia and keep the licence.
