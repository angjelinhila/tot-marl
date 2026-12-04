# ToT-MARL — multi-agent legal reasoning (pilot)

A LangGraph pipeline for US appellate case reasoning: Scouts extract from asymmetric source slices into a shared blackboard; Reasoners propose doctrinal hypotheses along assigned lenses; a Critic scores, prunes and backtracks; Synthesis writes a cited memo. A 36-parameter planner (GRPO) learns which configuration to run — from one call to the full pipeline — per case.

**Status: pilot, not the delivered project.** The delivered work is in [`../legal-reasoning/`](../legal-reasoning/), and the pilot's findings are what motivated it.

## What the pilot found

Two real cases (Oller v. DoorDash, Ind. Ct. App. 2026; Wisconsin Knife Works v. National Metal Crafters, 7th Cir. 1986), five configurations, seventeen memos, a per-case checklist judge audited against the opinions.

- A single model call matched or beat the full pipeline on both an outcome gate and a reasoning checklist, at roughly a tenth the calls.
- The one component with evidence *for* it: the asymmetric source split. Remove it and checklist coverage collapsed to 0.17.
- No configuration ever asserted the controlling rule the majority articulated; six of seven memos on one case deferred a question of law the court decides de novo. Outcome accuracy could not see this.
- The planner recovered a planted contextual optimum in simulation; it was never run on a real reward.
- Our own free-form judge failed an audit (asymmetric scrutiny across conditions) and was replaced by a structured checklist; a checklist item that could not score positive was found and demoted.

The conclusion we drew: on inputs that fit one context window, decomposition does not pay, and the memos' failures were about *soundness of reasoning* — right verdict, wrong path — which neither accuracy nor architecture addressed. That became the question in `legal-reasoning/`.

## What's here

The pipeline (`tot_marl/`), the ablation harness and judges (`eval/`), the planner and training loop (`tot_marl/policy/`, `eval/train.py`), the two curated cases and their checklists (`data/pilot_cases/`), the retrieval and dissent probes (never run; CourtListener token required), the case builder for COLD opinions (`tools/build_cases.py`), the checkpoint deck, and the demo page.

Some files from `legal-reasoning/` were merged into this tree during development and may remain here as duplicates; `legal-reasoning/` is authoritative for that project.

## Where it goes next

Retrieval-grounded precedent finding is the task where the multi-agent hypothesis has a plausible mechanism: branches propose different doctrinal framings, each drives a different search, the Critic prunes framings that fail to retrieve controlling authority. The probe scripts and the design are in `docs/`.
