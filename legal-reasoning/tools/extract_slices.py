"""Write the training instances of the slices no model gets right, for hand authoring.

    python -m tools.extract_slices --slices "Non-assertive conduct" "Not introduced to prove truth" \
        --out data/hearsay_to_write.txt
"""
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("--train", default="data/legalbench/train.jsonl")
ap.add_argument("--slices", nargs="+", required=True)
ap.add_argument("--out", default="data/hearsay_to_write.txt")
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.train) if l.strip()]
sel = [r for r in rows if r["task"] == "hearsay" and r.get("slice") in a.slices]
with open(a.out, "w") as f:
    for r in sel:
        f.write(f"### {r['id']}  |  {r['slice']}  |  gold {r['gold_elements']}  ->  {r['answer']}\n{r['text']}\n\n")
print(f"{len(sel)} instances -> {a.out}")
for s in a.slices: print(f"  {s:<36} {sum(r['slice']==s for r in sel)}")
