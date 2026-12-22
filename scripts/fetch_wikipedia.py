"""Download a revision-history sample from English Wikipedia. Run this on your laptop.

  pip install requests mwparserfromhell
  python scripts/fetch_wikipedia.py --contact you@example.com --pages 300

For each article: 1 request lists its newest 500 revisions, then we keep the ones
0, 1, 5, 20, 50, 100, 200 and 400 edits behind and download their text in batches.
Safe to stop and rerun: finished pages are skipped.
"""
import argparse, gzip, json, os, random, time

API = "https://en.wikipedia.org/w/api.php"
OFFSETS = [0, 1, 5, 20, 50, 100, 200, 400]


class Wiki:
    def __init__(self, contact, pause, session=None):
        if session is None:
            import requests
            session = requests.Session()
        self.http, self.pause = session, pause
        self.http.headers.update({"User-Agent": f"stale-wiki-study/1.0 ({contact})"})

    def get(self, **params):
        params.update(action="query", format="json", formatversion=2, maxlag=5)
        for attempt in range(8):
            r = self.http.get(API, params=params, timeout=60)
            busy = r.status_code in (429, 500, 502, 503, 504)
            body = {} if busy else (r.raise_for_status() or r.json())
            code = body.get("error", {}).get("code")
            if not busy and code is None:
                time.sleep(self.pause)
                return body
            if code not in (None, "maxlag", "ratelimited"):
                raise RuntimeError(body["error"])
            retry = r.headers.get("Retry-After", "")
            wait = int(retry) if retry.isdigit() else min(5 * 2 ** attempt, 120)
            print(f"  server asked us to slow down, waiting {wait}s")
            time.sleep(wait)
        raise RuntimeError("Wikipedia kept refusing; try again later with a larger --pause")

    def pages(self, **params):
        """Follow the API's `continue` token until the result is complete."""
        extra = {}
        while True:
            body = self.get(**params, **extra)
            yield body
            if "continue" not in body:
                return
            extra = body["continue"]


def category_titles(wiki, category):
    return sorted(m["title"] for body in wiki.pages(list="categorymembers", cmtitle=category,
                                                    cmnamespace=0, cmlimit=500)
                  for m in body["query"]["categorymembers"])


def pick_revisions(wiki, title):
    """[(edits_behind, revision)] for one article. Deliberately a single request."""
    page = wiki.get(prop="revisions", titles=title, rvprop="ids|timestamp", rvlimit=500)["query"]["pages"][0]
    revs = page.get("revisions", [])
    return page, [(o, revs[o]) for o in OFFSETS if o < len(revs)]


def revision_texts(wiki, revids):
    """{revid: wikitext}. Hidden (deleted) revisions are left out."""
    out = {}
    for body in wiki.pages(prop="revisions", revids="|".join(map(str, revids)),
                           rvprop="ids|content", rvslots="main"):
        for page in body["query"].get("pages", []):
            for rev in page.get("revisions", []):
                content = rev.get("slots", {}).get("main", {}).get("content")
                if content is not None:
                    out[rev["revid"]] = content
    return out


def plain_text(wikitext):
    import mwparserfromhell
    return mwparserfromhell.parse(wikitext).strip_code(normalize=True, collapse=True)


def main(a, wiki=None):
    wiki = wiki or Wiki(a.contact, a.pause)
    os.makedirs(a.out_dir, exist_ok=True)
    titles_file = os.path.join(a.out_dir, "titles.json")
    if os.path.exists(titles_file):                       # same pages on every rerun
        titles = json.load(open(titles_file, encoding="utf-8"))
    else:
        everything = category_titles(wiki, a.category)
        titles = random.Random(a.seed).sample(everything, min(a.pages, len(everything)))
        json.dump(titles, open(titles_file, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    parts = os.path.join(a.out_dir, "parts")
    os.makedirs(parts, exist_ok=True)
    for i, title in enumerate(titles):
        part = os.path.join(parts, f"{i:05d}.jsonl")
        if os.path.exists(part):
            continue
        page, picked = pick_revisions(wiki, title)
        texts = revision_texts(wiki, [r["revid"] for _, r in picked]) if picked else {}
        with open(part + ".tmp", "w", encoding="utf-8") as f:
            for behind, r in picked:
                if r["revid"] in texts:
                    f.write(json.dumps({"doc_id": r["revid"], "page_id": page["pageid"], "title": page["title"],
                                        "edits_behind": behind, "ts": r["timestamp"],
                                        "text": plain_text(texts[r["revid"]])}, ensure_ascii=False) + "\n")
        os.replace(part + ".tmp", part)                   # a half-written part never counts as done
        print(f"{i + 1}/{len(titles)} {title}: {len(texts)} versions")

    out = os.path.join(a.out_dir, "revisions.jsonl.gz")
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for i in range(len(titles)):
            f.write(open(os.path.join(parts, f"{i:05d}.jsonl"), encoding="utf-8").read())
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--contact", required=True, help="your email or URL; Wikimedia requires it")
    ap.add_argument("--pages", type=int, default=300)
    ap.add_argument("--category", default="Category:Featured articles")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--out-dir", default="data")
    main(ap.parse_args())
