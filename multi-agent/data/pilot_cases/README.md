
## Case selection policy: mostly obscure

Frontier models have very likely seen every casebook case. A well-known case
therefore tests **recall** as much as reasoning, and its deductive score is a
contaminated upper bound. Policy:

- Keep **one** well-known anchor case (`wisconsin_knife_works`) because its
  holding is the most transparent, established check we have, and the
  Posner/Easterbrook split makes the deductive/inductive distinction concrete.
- Everything else should be **obscure or recent** - ideally decided after the
  model's training data (`oller_v_doordash`, Sept. 2026, is the template).
- Every file carries `well_known: true|false` and a `memorization_note`.
  Report deductive accuracy for the two groups separately; a gap between them
  is the memorization effect.
