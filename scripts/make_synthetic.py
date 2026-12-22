"""Fake revision histories in the same format as fetch_wikipedia.py.

For testing the pipeline only. Results on this data say nothing about Wikipedia.
"""
import argparse, gzip, json, random
from datetime import datetime, timedelta

OFFSETS = [0, 1, 5, 20, 50, 100, 200, 400]


def make_pages(n_pages, seed=0, words=400):
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(20000)]
    weights = [1 / (i + 10) for i in range(len(vocab))]
    for p in range(n_pages):
        topic = rng.sample(vocab[200:], 60)          # words this page uses a lot
        draw = lambda n: [rng.choice(topic) if rng.random() < .3 else w
                          for w in rng.choices(vocab, weights, k=n)]
        title = " ".join(topic[:2])
        text = topic[:2] + draw(words)
        latest_day = datetime(2026, 1, 1) + timedelta(days=rng.randrange(300))
        history = {max(OFFSETS): list(text)}
        for behind in range(max(OFFSETS) - 1, -1, -1):
            i = rng.randrange(len(text))
            r = rng.random()
            if r < .45:   text[i:i] = draw(rng.randint(1, 6))       # add: pages grow
            elif r < .85: text[i:i + 3] = draw(rng.randint(1, 4))   # rewrite
            else:         del text[i:i + 4]                         # remove
            if behind in OFFSETS:
                history[behind] = list(text)
        if p % 10 == 0:                              # a revert: 1 edit ago equals 20 edits ago
            history[1] = list(history[20])
        for behind, toks in history.items():
            yield {"doc_id": p * 1000 + (999 - behind), "page_id": p, "title": title,
                   "edits_behind": behind,
                   "ts": (latest_day - timedelta(days=3 * behind)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "text": " ".join(toks)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=150)
    ap.add_argument("--out", default="data/revisions.jsonl.gz")
    a = ap.parse_args()
    import os; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for row in make_pages(a.pages):
            f.write(json.dumps(row) + "\n")
    print("wrote", a.out)
