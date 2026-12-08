"""Score a model on LegalBench rule-application instances, both tracks at once.

    # zero-shot via the project's Anthropic client (laptop), smoke test first
    python -m eval.legalbench_baseline --arm zero_shot --limit 20
    python -m eval.legalbench_baseline --arm zero_shot                     # full test split, ~306 calls

    # a local checkpoint (GPU box)
    python -m eval.legalbench_baseline --arm label_grpo --backend hf --model checkpoints/label-grpo

    # score completions produced elsewhere: [{"id":..., "completion":...}]
    python -m eval.legalbench_baseline --arm partner --completions dump.json

Reports Track V (correctness vs the 63.4% majority baseline) and Track N
(element accuracy, coherence, soundness, category counts), plus a per-slice
breakdown for hearsay - the slice is the benchmark's own error taxonomy, so it
tells you WHICH element the model gets wrong.

Also writes eval/history/legalbench/<arm>.json with every completion, so DPO
pair construction can read sound/unsound completions per instance later.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from legal_reasoning.policy.rules import as_text, build_prompt, label_reward, score

OUT_DIR = Path("eval/history/legalbench")
_partial_path = None     # set by main(); gen_many checkpoints raw completions here every 20 batches
SYSTEM = ("You are a careful law student applying a fixed legal rule to a fact pattern. "
          "Work element by element. Your final verdict must follow from your element answers.")


def load(path: str, limit: int | None, official_only: bool) -> list[dict]:
    rows = [json.loads(l) for l in open(path)]
    if official_only:
        rows = [r for r in rows if r.get("orig_split") == "test"]
    return rows[:limit] if limit else rows


# ---------------- backends ----------------

def gen_anthropic(prompt: str) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    from legal_reasoning.llm import get_llm
    resp = get_llm().invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
    return as_text(resp.content)


def make_hf(model_path: str, temperature: float, batch_size: int = 16, adapter: str | None = None,
            max_new_tokens: int = 600):
    """Returns a BATCHED generator: list[str] prompts -> list[str] completions.
    Batching matters on a billed cluster: 581 one-at-a-time generations on a
    4B model is ~45 min of A100 time; 16 at a time is ~10."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()

    def gen_many(prompts: list[str]) -> list[str]:
        import sys, time
        outs = []
        t0 = time.time()
        n_batches = (len(prompts) + batch_size - 1) // batch_size
        for bi, i in enumerate(range(0, len(prompts), batch_size), 1):
            chunk = prompts[i:i + batch_size]
            texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                              {"role": "user", "content": p}],
                                             tokenize=False, add_generation_prompt=True) for p in chunk]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                     max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1]:]
            outs.extend(tok.batch_decode(new, skip_special_tokens=True))
            if bi % 5 == 0 or bi == n_batches:
                el = time.time() - t0
                eta = el / bi * (n_batches - bi)
                print(f"  gen batch {bi}/{n_batches}  ({len(outs)}/{len(prompts)} completions)  "
                      f"elapsed {el/60:.1f}m  eta {eta/60:.1f}m", flush=True)
            if _partial_path and bi % 20 == 0:
                _partial_path.parent.mkdir(parents=True, exist_ok=True)
                _partial_path.write_text(json.dumps(outs))
        return outs
    gen_many.batched = True
    return gen_many


# ---------------- scoring ----------------

def evaluate(rows: list[dict], generate, n: int = 1) -> tuple[dict, list[dict]]:
    """n > 1 samples several completions per instance (for rejection sampling
    and DPO pair construction); each sample is its own record, sharing `id`."""
    records = []
    prompts = [build_prompt(inst) for inst in rows]
    if getattr(generate, "batched", False):
        # expand to n samples per prompt, generate all at once, then regroup
        flat = [p for p in prompts for _ in range(n)]
        done = []
        if _partial_path and _partial_path.exists():
            done = json.loads(_partial_path.read_text())
            print(f"  resuming: {len(done)}/{len(flat)} completions already on disk", flush=True)
        comps_flat = done + generate(flat[len(done):]) if len(done) < len(flat) else done
        comps_by_row = [comps_flat[j * n:(j + 1) * n] for j in range(len(rows))]
    else:
        comps_by_row = None
    for i, (inst, prompt) in enumerate(zip(rows, prompts), 1):
        for k in range(n):
            comp = as_text(comps_by_row[i - 1][k] if comps_by_row else generate(prompt))
            s = score(comp, inst, inst["task"])
            records.append({"id": inst["id"], "sample": k, "task": inst["task"], "slice": inst.get("slice"),
                        "completion": comp, "disposition": s.disposition, "gold": s.gold_disposition,
                        "elements": s.elements, "gold_elements": s.gold, "element_accuracy": s.element_accuracy,
                        "coherent": s.coherent, "correct": s.correct, "sound": s.sound,
                            "category": s.category, "reward": s.reward, "label_reward": label_reward(comp, inst)})
        if i % 25 == 0:
            print(f"  {i}/{len(rows)}")
    return summarize(records), records


def summarize(rec: list[dict]) -> dict:
    n = len(rec) or 1
    gold = Counter(r["gold"] for r in rec)
    maj = max(gold.values()) / n if gold else 0
    missing = [r for r in rec if r["category"] == "gold_missing"]
    scored = [r for r in rec if r["category"] != "gold_missing"]   # Track N rates use only these
    ns = len(scored) or 1
    el = [r["element_accuracy"] for r in scored if r["element_accuracy"] is not None]
    correct = [r for r in scored if r["correct"]]
    s = {
        "n": len(rec),
        "n_scored_track_n": len(scored),
        "gold_missing": len(missing),
        # Track V
        "correctness": round(sum(1 for r in rec if r["correct"]) / n, 4),
        "majority_baseline": round(maj, 4),
        "mean_label_reward": round(sum(r["label_reward"] for r in rec) / n, 4),
        # Track N
        "format_ok": round(sum(1 for r in scored if r["category"] != "no_premise") / ns, 4),
        "element_accuracy": round(sum(el) / len(el), 4) if el else None,
        "coherence": round(sum(1 for r in scored if r["coherent"]) / ns, 4),
        "soundness": round(sum(1 for r in scored if r["sound"]) / ns, 4),
        "earned_given_correct": round(sum(1 for r in correct if r["sound"]) / len(correct), 4) if correct else None,
        "mean_reward": round(sum(r["reward"] for r in scored) / ns, 4),
        "categories": dict(Counter(r["category"] for r in rec)),
    }
    # per-slice (hearsay) and per-task element accuracy - the error taxonomy
    by = defaultdict(list)
    for r in rec:
        key = r["slice"] if r["slice"] else r["task"]
        by[key].append(r)
    s["by_slice_or_task"] = {
        k: {"n": len(v),
            "correct": round(sum(1 for r in v if r["correct"]) / len(v), 3),
            "sound": round(sum(1 for r in v if r["sound"]) / len(v), 3)}
        for k, v in sorted(by.items())}
    # which ELEMENT is most often wrong
    wrong = Counter()
    seen = Counter()
    for r in rec:
        if r["gold_elements"] and r["elements"]:
            for e, g in r["gold_elements"].items():
                seen[e] += 1
                if r["elements"].get(e) != g:
                    wrong[e] += 1
    s["element_error_rate"] = {e: round(wrong[e] / seen[e], 3) for e in seen}
    return s


def render(s: dict, arm: str) -> str:
    L = [f"\n=== {arm}  (n={s['n']}) ==="]
    if s.get("gold_missing"):
        L.append(f"  !! {s['gold_missing']} instance(s) have NO gold elements and are EXCLUDED from every Track N "
                 f"number below (scored on Track N: {s['n_scored_track_n']}). Fix the data before trusting Track N.")
    L += ["TRACK V  (verifiable)",
         f"  correctness           {s['correctness']:.3f}   majority baseline {s['majority_baseline']:.3f}"
         f"   {'BEATS' if s['correctness'] > s['majority_baseline'] else 'does NOT beat'} baseline",
         "TRACK N  (reasoning)",
         f"  format ok             {s['format_ok']:.3f}",
         f"  element accuracy      {s['element_accuracy']}",
         f"  coherence             {s['coherence']:.3f}   (verdict follows from the model's own elements)",
         f"  soundness             {s['soundness']:.3f}   (all elements right AND coherent)  <- primary",
         f"  earned | correct      {s['earned_given_correct']}   (of right answers, share soundly reasoned)",
         f"  categories            {s['categories']}",
         f"  element error rate    {s['element_error_rate']}   <- which element the model gets wrong",
         "  by slice / task       (correct / sound)"]
    for k, v in s["by_slice_or_task"].items():
        L.append(f"    {k[:34]:<36} n={v['n']:<4} {v['correct']:.2f} / {v['sound']:.2f}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--data", default="data/legalbench/test.jsonl")
    ap.add_argument("--official-only", action="store_true", help="only rows from LegalBench's own test split")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--task", default=None, help="restrict to one task, e.g. hearsay")
    ap.add_argument("--prompt-variant", default="base", choices=["base", "definition"],
                    help="definition: prepend the rule's text (diagnostic; not comparable to base arms)")
    ap.add_argument("--backend", choices=["anthropic", "hf"], default="anthropic")
    ap.add_argument("--model", default=None, help="hf: base model id or path")
    ap.add_argument("--adapter", default=None, help="hf: LoRA adapter dir to merge onto --model (a trained checkpoint)")
    ap.add_argument("--batch-size", type=int, default=16, help="hf: prompts per generate() call")
    ap.add_argument("--max-new-tokens", type=int, default=600, help="hf: cap per completion; 400 is enough for tags + short rationale")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=1, help="samples per instance (use >1 with temperature>0 for pair building)")
    ap.add_argument("--completions", default=None)
    ap.add_argument("--rescore", default=None, help="re-score the saved completions of this ARM with the current scorer; no generation")
    a = ap.parse_args()

    rows = load(a.data, a.limit, a.official_only)
    if a.task:
        rows = [r for r in rows if r["task"] == a.task]
    global build_prompt
    if a.prompt_variant != "base":
        _bp = build_prompt
        build_prompt = lambda inst, _v=a.prompt_variant: _bp(inst, variant=_v)
    print(f"arm={a.arm}  n={len(rows)}  tasks={dict(Counter(r['task'] for r in rows))}  prompt={a.prompt_variant}")

    if a.rescore:
        prev = json.loads((OUT_DIR / f"{a.rescore}.json").read_text())["records"]
        by_id = {r["id"]: r for r in rows}
        rows = [by_id[r["id"]] for r in prev if r["id"] in by_id]
        comps = {build_prompt(by_id[r["id"]]): r["completion"] for r in prev if r["id"] in by_id}
        generate = lambda prompt, _c=comps: _c.get(prompt, "")
        print(f"re-scoring {len(rows)} saved completions from {a.rescore} - no API calls")
    elif a.completions:
        dump = {d["id"]: d["completion"] for d in json.loads(Path(a.completions).read_text())}
        by_id = {r["id"]: r for r in rows}
        rows = [by_id[i] for i in dump if i in by_id]
        generate = lambda prompt, _m={build_prompt(by_id[i]): dump[i] for i in dump if i in by_id}: _m.get(prompt, "")
    elif a.backend == "hf":
        if not a.model:
            raise SystemExit("--backend hf needs --model")
        global _partial_path
        _partial_path = OUT_DIR / f"{a.arm}.partial.json"
        generate = make_hf(a.model, a.temperature, a.batch_size, a.adapter, a.max_new_tokens)
    else:
        generate = gen_anthropic

    summary, records = evaluate(rows, generate, n=a.n)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{a.arm}.json").write_text(json.dumps({"arm": a.arm, "summary": summary, "records": records}, indent=2))
    if _partial_path and _partial_path.exists():
        _partial_path.unlink()
    print(render(summary, a.arm))
    print(f"\nsaved -> {OUT_DIR / (a.arm + '.json')}")


if __name__ == "__main__":
    main()
