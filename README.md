# tot-marl

Two related projects on legal reasoning with language models.

| Directory | What it is | Status |
|---|---|---|
| **[`legal-reasoning/`](legal-reasoning/)** | **Post-training a 4B model for sound legal reasoning on LegalBench rule-application tasks.** The subject of the INF 385T final report. Single model, verifiable element-level rewards, GRPO / SFT / DPO. | Delivered. Paper, code, results, figures. |
| [`multi-agent/`](multi-agent/) | ToT-MARL: a Tree-of-Thoughts multi-agent pipeline for appellate case reasoning (Scouts → Reasoners → Critic → Synthesis) with a learned planner over configurations. | Pilot. Two cases, five ablation configurations. Ongoing. |

**If you are here for the report, go to [`legal-reasoning/README.md`](legal-reasoning/README.md).**

The second project came out of the first. The multi-agent pilot found that on curated single-case inputs a single model call matched the full pipeline at a tenth the cost, and that the pipeline's memos were right for the wrong reasons at high rates — coherent-looking, with an element the court actually decided left unaddressed. That observation became the question in `legal-reasoning/`: can post-training make a model's reasoning *sound*, not just its answer correct, and can that be measured without a judge?
