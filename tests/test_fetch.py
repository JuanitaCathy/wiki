"""The fetcher against a fake Wikipedia: no network needed."""
import argparse, gzip, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import fetch_wikipedia as fw


class Reply:
    def __init__(self, body, status=200, headers=None):
        self.body, self.status_code, self.headers = body, status, headers or {}
    def json(self): return self.body
    def raise_for_status(self): assert self.status_code < 400


class FakeSession:
    def __init__(self): self.headers, self.calls = {}, 0
    def get(self, url, params, timeout):
        self.calls += 1
        if self.calls == 1:
            return Reply({}, 429, {"Retry-After": "0"})
        if params.get("list") == "categorymembers":
            if "cmcontinue" not in params:
                return Reply({"continue": {"cmcontinue": "x", "continue": "-||"},
                              "query": {"categorymembers": [{"title": "B"}]}})
            return Reply({"query": {"categorymembers": [{"title": "A"}]}})
        if "titles" in params:
            base = 1000 if params["titles"] == "A" else 2000
            return Reply({"continue": {"rvcontinue": "older"}, "query": {"pages": [{
                "pageid": base, "title": params["titles"],
                "revisions": [{"revid": base + 60 - i, "timestamp": "2026-01-01T00:00:00Z"} for i in range(60)]}]}})
        ids = [int(x) for x in params["revids"].split("|")]
        revs = [{"revid": i, "slots": {"main": {"content": f"'''Bold''' [[link|text]] {i}"}}} for i in ids]
        revs[-1] = {"revid": ids[-1], "slots": {"main": {"texthidden": True}}}
        return Reply({"query": {"pages": [{"revisions": revs}]}})


def test_fetch_end_to_end(tmp_path):
    a = argparse.Namespace(pages=2, category="c", seed=1, out_dir=str(tmp_path))
    s = FakeSession()
    fw.main(a, fw.Wiki("me@example.com", 0, s))
    rows = [json.loads(l) for l in gzip.open(tmp_path / "revisions.jsonl.gz", "rt")]
    assert "me@example.com" in s.headers["User-Agent"]
    assert sorted({r["edits_behind"] for r in rows}) == [0, 1, 5, 20]      # 50 was hidden
    assert rows[0]["text"].startswith("Bold text")
    before = s.calls
    fw.main(a, fw.Wiki("me@example.com", 0, s))                            # resumes: no new requests
    assert s.calls == before
