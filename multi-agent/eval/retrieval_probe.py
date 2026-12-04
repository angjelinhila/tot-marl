"""Does similarity search find the authority the court actually relied on?

This is the cheap falsification test for the retrieval thesis, run BEFORE
building any retrieval agent. The claim under test:

    Williams v. Cingular Wireless (2004) is about a cell phone seller.
    Oller v. DoorDash (2026) is about a food delivery app. They are lexically
    almost disjoint, yet Williams is the controlling authority. A search over
    the Oller FACTS should miss it; a search over the DOCTRINAL FRAMING should
    find it. The gap between those two numbers is the opportunity.

Two query strategies per case, both scored against ground_truth.citations -
the authorities the real court cited, already in the case files:

  naive      - built automatically from the fact-pattern slices (plaintiff and
               defendant only; the precedent slice is withheld, since in the
               real task we would not have it). This is what a similarity
               system sees.
  doctrinal  - the query a lawyer would type once they have framed the issue.
               An ORACLE upper bound: it encodes the answer we are trying to
               reason our way to, so it is not a fair baseline - it is the
               ceiling that hypothesis-driven retrieval would be aiming at.

If naive recall is already high, the thesis is weak and we should not build the
retrieval agent. If naive is low and doctrinal is high, the gap is real and
worth attacking.

    python -m eval.retrieval_probe
    python -m eval.retrieval_probe --case oller --k 25

REQUIRES a CourtListener API token - their v4 API authenticates every request.
It is free: register at courtlistener.com, then visit your profile's API page
to create one, and put it in .env as

    COURTLISTENER_TOKEN=your-token-here

Free-tier limits are roughly 5 requests/minute, 50/hour, 125/day, so this
script sleeps between calls. A free academic membership raises them.
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()   # same .env as the rest of the project

SEARCH_URL = "https://www.courtlistener.com/api/rest/v4/search/"
SLEEP_SECONDS = 13          # stay under ~5 requests/minute anonymously


# ---------------- citation matching ----------------

_REPORTER = re.compile(r"\b\d+\s+[A-Z][A-Za-z.\d]*(?:\s+[A-Za-z.]+)?\s+\d+\b")


_STATUTE = re.compile(r"(U\.?S\.?C\.?|U\.?C\.?C\.?|C\.?F\.?R\.?|§|Restatement|Rule\s+\d)", re.I)


def is_case_citation(citation: str) -> bool:
    """Only judicial opinions are in the search index. A statutory cite like
    'U.C.C. 2-209(4)' is not findable there, and scoring it would report a
    spurious miss - Wisconsin Knife Works' authorities are all statutory, so
    that case is simply not a valid subject for this probe."""
    if _STATUTE.search(citation):
        return False
    return " v. " in citation or " v " in citation or bool(_REPORTER.search(citation))


def parse_target(citation: str) -> dict:
    """'Webb v. Jarvis, 575 N.E.2d 992 (Ind. 1991)' -> name + reporter cite."""
    name = citation.split(",")[0].strip()
    m = _REPORTER.search(citation)
    return {"raw": citation, "name": name, "reporter": m.group(0) if m else None}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())


def result_matches(target: dict, result: dict) -> bool:
    """A hit if the case name matches (first party surname is enough - 'Webb v.
    Jarvis' vs 'Webb v. Jarvis, M.D.') or any reporter citation matches."""
    name_words = [w for w in _norm(target["name"]).split() if w not in ("v", "in", "re", "the", "of", "inc")]
    cand_name = _norm(result.get("caseName", ""))
    if name_words and all(w in cand_name for w in name_words[:2]):
        return True
    if target["reporter"]:
        tgt = _norm(target["reporter"])
        for c in (result.get("citation") or []):
            if _norm(c) == tgt:
                return True
    return False


# ---------------- query construction ----------------

def naive_query(case: dict, max_chars: int = 350) -> str:
    """Keywords from the FACT slices only - the precedent slice is withheld,
    because in the real retrieval task we would not have been handed it."""
    text = " ".join(s["raw_text"] for s in case["scout_slices"]
                    if "precedent" not in s["role"] and "case_law" not in s["role"])
    words = re.findall(r"[A-Za-z][A-Za-z\-']{3,}", text)
    stop = {"that", "this", "with", "from", "they", "their", "there", "which", "would", "could",
            "been", "were", "have", "has", "had", "the", "and", "for", "but", "not", "any",
            "alleges", "claims", "contends", "argues", "plaintiff", "defendant", "appeal",
            "court", "trial", "facts", "alleged", "complaint", "procedural", "posture", "stage",
            "taken", "true", "granted", "motion", "judgment", "pleadings"}
    seen, keep = set(), []
    for w in words:
        lw = w.lower()
        if lw in stop or lw in seen:
            continue
        seen.add(lw)
        keep.append(w)
    q = " ".join(keep)
    return q[:max_chars]


# ---------------- search ----------------

def search(query: str, k: int = 25, court: str | None = None) -> list[dict]:
    params = {"q": query, "type": "o", "order_by": "score desc"}
    if court:
        params["court"] = court
    url = SEARCH_URL + "?" + urllib.parse.urlencode(params)
    token = os.getenv("COURTLISTENER_TOKEN")
    if not token:
        raise RuntimeError(
            "COURTLISTENER_TOKEN is not set. The v4 API authenticates every request. "
            "Register free at courtlistener.com, create a token on your profile's API page, "
            "and add COURTLISTENER_TOKEN=... to .env")
    req = urllib.request.Request(url, headers={
        "User-Agent": "tot-marl-research-probe",
        "Authorization": f"Token {token}",
    })
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise RuntimeError("401 Unauthorized - COURTLISTENER_TOKEN is set but rejected. "
                               "Check it was copied whole, with no 'Token ' prefix.") from e
        if e.code == 429:
            raise RuntimeError("429 rate limited - free tier is ~5/min, 50/hr, 125/day. "
                               "Wait, or raise SLEEP_SECONDS.") from e
        raise
    return (data.get("results") or [])[:k]


def recall_at_k(targets: list[dict], results: list[dict]) -> dict:
    found, missing = [], []
    for t in targets:
        rank = next((i + 1 for i, res in enumerate(results) if result_matches(t, res)), None)
        (found if rank else missing).append({"citation": t["raw"], "rank": rank})
    return {"recall": round(len(found) / len(targets), 3) if targets else 0.0,
            "found": found, "missing": missing, "n_results": len(results)}


# ---------------- driver ----------------

def probe_case(case_meta: dict, k: int, search_fn=search, verbose: bool = True) -> dict:
    case_id = case_meta["case_id"]
    all_cites = (case_meta.get("ground_truth") or {}).get("citations", [])
    case_cites = [c for c in all_cites if is_case_citation(c)]
    skipped_statutes = [c for c in all_cites if not is_case_citation(c)]
    if not case_cites:
        msg = (f"no case-law targets ({len(skipped_statutes)} statutory citation(s) only) - "
               "the opinion search index cannot be scored on statutes")
        if verbose:
            print(f"  SKIPPED: {msg}")
        return {"case_id": case_id, "skipped": msg, "statutory_citations": skipped_statutes}
    targets = [parse_target(c) for c in case_cites]
    if skipped_statutes and verbose:
        print(f"  (ignoring {len(skipped_statutes)} statutory citation(s): not in the opinion index)")

    queries = {"naive": naive_query(case_meta)}
    for i, q in enumerate(case_meta.get("retrieval_probe", {}).get("doctrinal_queries", []), 1):
        queries[f"doctrinal_{i}"] = q
    court = case_meta.get("retrieval_probe", {}).get("court")

    out = {"case_id": case_id, "n_targets": len(targets), "court_filter": court, "queries": {}}
    for i, (label, q) in enumerate(queries.items()):
        if i:
            time.sleep(SLEEP_SECONDS)
        if verbose:
            print(f"  [{label}] {q[:110]}{'...' if len(q) > 110 else ''}")
        try:
            res = search_fn(q, k=k, court=court)
        except Exception as e:
            out["queries"][label] = {"error": f"{type(e).__name__}: {e}"}
            if verbose:
                print(f"      FAILED: {e}")
            continue
        scored = recall_at_k(targets, res)
        scored["query"] = q
        out["queries"][label] = scored
        if verbose:
            print(f"      recall@{k} = {scored['recall']}  ({len(scored['found'])}/{len(targets)})"
                  f"  results={scored['n_results']}")
            for f in scored["found"]:
                print(f"        HIT  rank {f['rank']:>3}  {f['citation']}")
            for m in scored["missing"]:
                print(f"        MISS           {m['citation']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/pilot_cases")
    ap.add_argument("--case", default=None, help="substring filter on case_id")
    ap.add_argument("--k", type=int, default=25)
    a = ap.parse_args()

    if not os.getenv("COURTLISTENER_TOKEN"):
        raise SystemExit(
            "COURTLISTENER_TOKEN is not set.\n\n"
            "  1. Register free at https://www.courtlistener.com/register/\n"
            "  2. Create a token on your profile's API page\n"
            "  3. Add this line to .env:   COURTLISTENER_TOKEN=your-token-here\n")

    paths = sorted(Path(a.cases).glob("*.json"))
    reports = []
    for p in paths:
        meta = json.loads(p.read_text())
        if a.case and a.case not in meta["case_id"]:
            continue
        if not any(is_case_citation(c) for c in (meta.get("ground_truth") or {}).get("citations", [])):
            print(f"\n=== {meta['case_id']} === SKIPPED: no case-law citations to score (statutes only)")
            continue
        print(f"\n=== {meta['case_id']} ===")
        reports.append(probe_case(meta, a.k))
        time.sleep(SLEEP_SECONDS)

    print("\n" + "=" * 72)
    print(f"{'case':<26} {'query':<14} {'recall@k':>9}")
    print("-" * 72)
    for r in reports:
        for label, q in r.get("queries", {}).items():
            val = q.get("recall", "err")
            print(f"{r['case_id'][:26]:<26} {label:<14} {str(val):>9}")
    print("""
How to read this:
  naive recall HIGH      -> similarity search already finds the controlling
                            authority; the analogical-gap thesis is weak and we
                            should NOT build the retrieval agent on it.
  naive LOW, doctrinal HIGH -> the gap is real. The authority is findable, but
                            only once the issue is framed - which is reasoning,
                            and is what the branches would be for.
  both LOW               -> the authority is not reachable by this index at all;
                            the problem is the corpus, not the query.""")

    out = Path("eval/history/retrieval_probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
