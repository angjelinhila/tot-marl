# Running the pipeline on TACC Lonestar6

Follows the INF 385T HW0 conventions exactly: reusable environment and caches
under `$WORK/inf385t`, the project under `$SCRATCH/tot-marl`, nothing large in
`$HOME`. If you did HW0, every step here will look familiar.

**Budget first.** The class shares one allocation and HW1/HW2 fine-tuning draws
on it too. Every job below has a bounded wall time, and the sequence is designed
so you never request a GPU until software, data and weights are already in place.
Estimated total for the whole pipeline, one seed: **~15–25 SU**. Check the
current rate for `gpu-a100-small` in the Lonestar6 queue table before you start
and put it in the table in §7.

---

## 1. Transfer the project

On your laptop, from the directory containing `lrp_v3.zip`:

```bash
unzip -o lrp_v3.zip -d lrp_staging
scp -r lrp_staging/lrp_v3/. {USERNAME}@ls6.tacc.utexas.edu:/scratch/{GROUP}/{USERNAME}/tot-marl/
rm -rf lrp_staging
```

Get `{YOUR_SCRATCH_PATH}` from `echo $SCRATCH` on the login node; it looks like
`/scratch/12345/username`. Do **not** transfer `data/legalbench/` or anything
under `eval/history/` — the setup script rebuilds data on the cluster.

If you set up the `ls6` SSH alias in HW0, `scp -r lrp_staging/lrp_v3/. ls6:$SCRATCH/tot-marl/` works.

## 2. One-time setup — login node, 0 SU

```bash
ssh {USERNAME}@ls6.tacc.utexas.edu
cd $SCRATCH/tot-marl
bash tacc/setup_env.sh
```

This creates a **separate venv** (`$WORK/inf385t/venv-totmarl`) so TRL and PEFT
cannot disturb your HW0 environment, redirects both caches to `$WORK`, builds the
dataset (1,935 rows, needs internet — fine on a login node), downloads
Qwen3-4B-Instruct-2507 (~8 GB) into the shared HF cache, and runs the 35 tests.

**Check:** ends with `35 passed` and `Setup complete`. If the HF cache is already
warm from HW0 you'll see `du -sh` barely change — that's fine, Qwen2.5-0.5B and
Qwen3-4B are different models.

Record your allocation from `/usr/local/etc/taccinfo` (under *Project balance*)
and substitute it for `{ALLOCATION}` in every `tacc/*.slurm` file:

```bash
sed -i 's/{ALLOCATION}/YOUR_ALLOCATION_HERE/' tacc/*.slurm
grep "^#SBATCH -A" tacc/p0_baseline.slurm        # confirm
```

## 3. Smoke test — idev, ~15 min, ≤0.5 SU

Exactly HW0 Part 2. Catches path, cache, CUDA and TRL-version problems on a
tiny scale before any batch job.

```bash
cd $SCRATCH/tot-marl
script logs/idev-smoke.txt
idev -A {ALLOCATION} -p gpu-a100-small -N 1 -n 1 -t 00:15:00
# wait for the node...
bash tacc/smoke.sh
exit      # leaves the compute node - do this the moment you see SMOKE OK
exit      # leaves script
```

`smoke.sh` runs Phase 0 on 16 instances and 2 GRPO steps on 8 rows. **Check:**
prints `SMOKE OK`. If the GRPO step throws a TRL constructor error, that's the
one known-untested seam — paste the traceback; the fix is a renamed keyword.

An idev session bills from the moment it starts. Don't leave it open.

## 4. Phase 0 — zero-shot floor

```bash
cd $SCRATCH/tot-marl
sbatch tacc/p0_baseline.slurm
squeue -u $USER
tail -f logs/p0_baseline-{JOBID}.out      # Ctrl-C to stop following
```

~10–15 min with batched generation. **Read the summary block** at the end of
the `.out` file. The three numbers that decide what happens next:

| Qwen zero-shot | Meaning | Next |
|---|---|---|
| `format ok` < 0.8 | model isn't emitting the tags | run SFT **before** GRPO (see §6, SFT on the base model) |
| soundness well below correctness | right-answer-wrong-path present | proceed to Phase 1 as planned |
| soundness ≈ correctness ≈ 0.98 | saturated at 4B | skip to harder tasks (REPRODUCE.md future work) |

## 5. Phase 1 — GRPO on the verdict

```bash
sbatch tacc/p1_grpo.slurm
```

2–4 h. The job trains, copies the adapter to `$WORK/inf385t/tot-marl-keep/`
(because `$SCRATCH` purges), then evaluates it. **Gate:** `correctness` in the
`p1_label_grpo` block must be clearly above 0.548.

If the reward curve in the `.out` log is flat, most GRPO groups have identical
rewards and no gradient — raise `--temperature` to 1.2 in the script, or lower
`--group` to 4 if memory is tight.

## 6. Phase 2 — SFT then DPO

```bash
sbatch tacc/p2_sample.slurm           # 1354 x 8 samples from the Phase 1 model + pair building, ~1 h
# read the pair counts in the .out: you want hundreds of pairs, high "minimal" fraction
sbatch tacc/p2_sft_dpo.slurm          # SFT -> DPO -> evaluate, ~1-2 h
```

Compare `p2_dpo` against `p1_label_grpo` with the pre-registered criteria in
`REPRODUCE.md` §7. For a second round, edit `p2_sample.slurm` to use
`--adapter checkpoints/p2b-dpo` and `p2_sft_dpo.slurm` to `--init-from
checkpoints/p2b-dpo` with new `--out` names.

## 7. Cost accounting

For every job, pull the scheduler record the HW0 way:

```bash
sacct -j {JOBID} --format=JobIDRaw,Partition,Submit,Start,End,Elapsed,ElapsedRaw,AllocNodes,State,ExitCode
```

SU = nodes × max(elapsed hours, 0.25) × rate. Fill in the rate from the
current queue table:

| Job | Wall-time cap | Expected elapsed | SU at rate *r* |
|---|---|---|---|
| idev smoke | 0:15 | 0:10–0:15 | 0.25 × r |
| p0_baseline | 0:30 | 0:10–0:15 | 0.25 × r |
| p1_grpo | 4:00 | 2–4 h | 2–4 × r |
| p2_sample | 1:30 | ~1 h | 1 × r |
| p2_sft_dpo | 2:00 | 1–2 h | 1–2 × r |
| **total, one seed** | | | **~5–8 × r** |

At r = 3 SU/node-hour that's ~15–25 SU; if `gpu-a100-small` is charged at a
fraction of the full-node rate it's less. Three seeds triple Phase 1 and 2.

## 8. Where everything lives

```
$WORK/inf385t/
├── venv-totmarl/              project venv (separate from HW0's venv)
├── hf/                        shared HF cache - Qwen3-4B weights live here
├── pip/
└── tot-marl-keep/             adapters + eval JSONs copied here after each job (survives purge)

$SCRATCH/tot-marl/             the project; may be purged - rebuild from the zip + setup_env.sh
├── data/legalbench/           built by setup_env.sh
├── checkpoints/               adapters (also copied to $WORK)
├── eval/history/legalbench/   per-arm results (also copied to $WORK)
├── logs/                      SLURM .out/.err, idev transcript
└── tacc/                      these scripts
```

## 9. Retrieve results

From your laptop:

```bash
scp -r {USERNAME}@ls6.tacc.utexas.edu:/work/{GROUP}/{USERNAME}/inf385t/tot-marl-keep ./tot-marl-results
```

That gets the adapters (~100 MB each) and every arm's JSON. The eval JSONs are
what the slides and the report read from.

## 10. If something goes wrong

| Symptom | Cause | Fix |
|---|---|---|
| `Disk quota exceeded` during pip or download | something wrote to `$HOME` | `echo $HF_HOME $PIP_CACHE_DIR` — both must be under `$WORK`; re-source `tacc/env.sh` |
| Job dies in seconds, `.err` says model not found | `HF_HUB_OFFLINE=1` and weights not cached | run the download line from `setup_env.sh` on a **login** node, then resubmit |
| CUDA out of memory in `p1_grpo` | 8 generations × 600 tokens on a 40 GB card | `--group 4` and/or `--max-new-tokens 400` in the script; gradient checkpointing is already on |
| `TypeError: unsupported operand type(s) for \|` at import | Python 3.9 (TACC default) and code used 3.10 syntax | fixed in v4: every module has `from __future__ import annotations`. If you see it, you have v3 |
| `unexpected keyword` from a TRL trainer | TRL version differs from the one the script was written against | `pip show trl`; the usual renames are `processing_class`↔`tokenizer`, `max_length`↔`max_seq_length` |
| Phase 0 `format ok` low | base model ignores the tag instruction | SFT first: run `p2_sample` with `--model` only (no adapter) on the base, then `p2_sft_dpo`'s SFT line with no `--init-from`, then Phase 1 from that |
| `$SCRATCH/tot-marl` gone | purge | re-scp the zip, re-run `setup_env.sh` (venv and HF cache are on `$WORK` and survive); adapters are in `tot-marl-keep` |

Post on Canvas before resubmitting if a job fails twice — it's a shared budget.
