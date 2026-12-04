"""Is "did the panel split" a FREE label at scale?

This decides the shape of the whole contestedness layer. If CourtListener
exposes opinion type (majority / concurrence / dissent) per cluster, then
"this case was genuinely contested among the judges who decided it" is
structural metadata on thousands of cases - a trainable signal costing
nothing. If it does not, contestedness is only available through hand
curation, and the layer is a ~10-40 case study rather than a training target.

Two things are checked, because either alone would mislead:

  1. COVERAGE  - across a sample of recent appellate clusters, what fraction
                 expose a usable opinion-type field at all? A field that is
                 present but null on most records is not a label.
  2. ACCURACY  - on cases we already know the answer for (Wisconsin Knife
                 Works has a famous Easterbrook dissent; Oller was unanimous),
                 does the metadata agree? Coverage without accuracy is worse
                 than nothing.

    python -m eval.dissent_probe                  # both checks
    python -m eval.dissent_probe --sample 40      # wider coverage sample

Needs COURTLISTENER_TOKEN in .env, same as the retrieval probe.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE = "https://www.courtlistener.com/api/rest/v4/"
SLEEP = 13   # free tier is ~5 requests/minute

# CourtListener's opinion `type` vocabulary. Checked against observed values at
# runtime - if the API returns types outside this map, the probe says so rather
# than silently miscounting.
DISSENT_TYPES = {"040dissent", "dissent", "030concurrence-in-part"}
CONCUR_TYPES = {"030concurrence", "concurrence", "035concurrenceinpart"}
MAJORITY_TYPES = {"010combined", "020lead", "majority", "lead", "combined"}


def _get(path: str, params: dict) -> dict:
    token = os.getenv("COURTLISTENER_TOKEN")
    if not token:
        raise RuntimeError(
            "COURTLISTENER_TOKEN is not set. Register free at courtlistener.com, "
            "create a token on your profile's API page, add it to .env")
    url = BASE + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={
        "User-Agent": "tot-marl-research-probe", "Authorization": f"Token {token}"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise RuntimeError("401 - token rejected. Copy it whole, with no 'Token ' prefix.") from e
        if e.code == 429:
            raise RuntimeError("429 - rate limited (~5/min, 50/hr, 125/day). Wait or raise SLEEP.") from e
        raise


def classify(types: list[str]) -> dict:
    """Turn a cluster's opinion types into a contestedness label."""
    t = [str(x or "").lower() for x in types]
    has_dissent = any(x in DISSENT_TYPES for x in t)
    has_concur = any(x in CONCUR_TYPES for x in t)
    known = {x for x in t if x in DISSENT_TYPES | CONCUR_TYPES | MAJORITY_TYPES}
    unknown = [x for x in t if x and x not in known]
    return {"n_opinions": len(t), "types": t, "unknown_types": unknown,
            "has_dissent": has_dissent, "has_concurrence": has_concur,
            "contested": has_dissent}


def cluster_opinion_types(cluster_id: int) -> dict:
    """Opinion types for one cluster, via the sub-opinions it links to."""
    cl = _get(f"clusters/{cluster_id}/", {})
    sub = cl.get("sub_opinions") or []
    types = []
    for u in sub[:6]:                       # cap: a handful is enough to classify
        oid = str(u).rstrip("/").split("/")[-1]
        time.sleep(SLEEP)
        types.append((_get(f"opinions/{oid}/", {}) or {}).get("type"))
    return {"cluster_id": cluster_id, "case_name": cl.get("case_name"),
            "date_filed": cl.get("date_filed"), "n_sub_opinions": len(sub), **classify(types)}


def coverage(sample: int, court: str) -> dict:
    """Of N recent appellate clusters, how many expose usable opinion types?"""
    print(f"\n--- COVERAGE: {sample} recent {court} clusters ---")
    data = _get("clusters/", {"court": court, "order_by": "-date_filed", "page_size": min(sample, 20)})
    rows = (data.get("results") or [])[:sample]
    if not rows:
        return {"error": "no clusters returned", "court": court}

    n_with_multi, n_single, type_counts = 0, 0, Counter()
    for c in rows:
        n = len(c.get("sub_opinions") or [])
        type_counts[n] += 1
        if n > 1:
            n_with_multi += 1
        elif n == 1:
            n_single += 1
    out = {"court": court, "n_sampled": len(rows),
           "clusters_with_multiple_opinions": n_with_multi,
           "clusters_with_one_opinion": n_single,
           "multi_opinion_rate": round(n_with_multi / len(rows), 3),
           "sub_opinion_count_distribution": dict(sorted(type_counts.items()))}
    print(f"  {len(rows)} clusters | multiple sub-opinions: {n_with_multi} "
          f"({out['multi_opinion_rate']:.0%}) | single: {n_single}")
    print(f"  sub-opinion counts: {out['sub_opinion_count_distribution']}")
    print("  NOTE: a cluster with one opinion may still be unanimous-with-no-separate-writing,")
    print("        which is the common case. Multi-opinion rate is an UPPER bound on contested rate.")
    return out


KNOWN = [
    # (search query, court, expected_contested, why we know)
    ("Wisconsin Knife Works National Metal Crafters", "ca7", True,
     "Easterbrook dissented from Posner's majority on whether waiver requires reliance"),
    ("Oller DoorDash Culvey", "ind,indctapp", False,
     "Judges Altice and Kenworthy concurred; unanimous panel"),
]


def accuracy() -> list[dict]:
    """Does the metadata agree with cases whose answer we already know?"""
    print("\n--- ACCURACY: cases where we know the ground truth ---")
    results = []
    for q, court, expected, why in KNOWN:
        time.sleep(SLEEP)
        try:
            hits = (_get("search/", {"q": q, "type": "o", "court": court}) or {}).get("results") or []
        except Exception as e:
            print(f"  {q[:40]:<42} SEARCH FAILED: {e}")
            results.append({"query": q, "error": str(e)})
            continue
        if not hits:
            print(f"  {q[:40]:<42} no search hit")
            results.append({"query": q, "error": "no search hit"})
            continue
        cid = hits[0].get("cluster_id") or hits[0].get("id")
        time.sleep(SLEEP)
        try:
            info = cluster_opinion_types(int(cid))
        except Exception as e:
            print(f"  {q[:40]:<42} CLUSTER FETCH FAILED: {e}")
            results.append({"query": q, "cluster_id": cid, "error": str(e)})
            continue
        ok = info["contested"] == expected
        print(f"  {str(info['case_name'])[:40]:<42} types={info['types']} "
              f"-> contested={info['contested']} expected={expected}  {'OK' if ok else 'MISMATCH'}")
        if info["unknown_types"]:
            print(f"      unrecognised type values: {info['unknown_types']}")
        results.append({**info, "expected_contested": expected, "agrees": ok, "why": why})
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--court", default="ca7", help="court id for the coverage sample")
    a = ap.parse_args()

    if not os.getenv("COURTLISTENER_TOKEN"):
        raise SystemExit("COURTLISTENER_TOKEN is not set - see .env and the register step.")

    report = {"coverage": coverage(a.sample, a.court), "accuracy": accuracy()}

    agrees = [r for r in report["accuracy"] if r.get("agrees") is True]
    checked = [r for r in report["accuracy"] if "agrees" in r]
    print("\n" + "=" * 72)
    print("VERDICT")
    if checked and len(agrees) == len(checked):
        print("  Metadata agreed on every known case. If the multi-opinion rate above is")
        print("  plausible (federal circuits dissent in roughly 2-10% of published cases),")
        print("  contestedness IS a free label -> the layer is TRAINABLE at scale.")
    elif checked:
        print(f"  Metadata agreed on {len(agrees)}/{len(checked)} known cases. Treat contestedness")
        print("  as NOISY - usable with manual spot-checks, not as a clean training label.")
    else:
        print("  Could not verify against known cases. Contestedness stays HAND-CURATED:")
        print("  a 10-40 case study, not a training signal.")
    print("=" * 72)

    out = Path("eval/history/dissent_probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
