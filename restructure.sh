#!/bin/bash
# Run from the ROOT of your local tot-marl clone. One commit; nothing is deleted from history.
#   bash restructure.sh
set -euo pipefail
test -d .git || { echo "run this from the repo root (no .git here)"; exit 1; }

# 1. everything currently at root -> multi-agent/   (git mv keeps history)
mkdir -p multi-agent
for f in $(git ls-files | grep -vE '^(multi-agent|legal-reasoning)/' | cut -d/ -f1 | sort -u); do
  [ -e "$f" ] && git mv "$f" multi-agent/ 2>/dev/null || true
done
# untracked leftovers (logs, caches) - move too so root is clean
for f in $(ls -A | grep -vE '^(\.git|multi-agent|legal-reasoning|restructure\.sh|README\.md|NEW_)$'); do
  mv "$f" multi-agent/ 2>/dev/null || true
done

# 2. drop the legal-reasoning files that leaked into the multi-agent tree during development
(cd multi-agent && rm -rf tacc train_legalbench.py tools/legalbench_loader.py tools/build_pairs.py \
   eval/legalbench_baseline.py eval/classification_metrics.py tot_marl/policy/rules.py \
   tests/test_rules.py tests/test_legalbench_baseline.py tests/test_build_pairs.py \
   tests/test_train_plumbing.py tests/test_classification_metrics.py REPRODUCE.md TACC.md \
   MERGE_NOTES.md requirements-train.txt data/legalbench data/phase2 2>/dev/null || true)

# 3. the new trees from the zip
cp -r NEW_legal-reasoning legal-reasoning
cp NEW_README.md README.md
cp NEW_multi-agent_README.md multi-agent/README.md
rm -rf NEW_legal-reasoning NEW_README.md NEW_multi-agent_README.md

# 4. .gitignore for things that must not be committed
cat >> .gitignore << 'GI'
.env
legal-reasoning/data/
legal-reasoning/checkpoints/
legal-reasoning/eval/history/
multi-agent/eval/history/training/
__pycache__/
*.pyc
.pytest_cache/
paper/*.aux
paper/*.log
paper/*.bbl
paper/*.blg
paper/*.fls
paper/*.fdb_latexmk
GI

git add -A
git status --short | head -30
echo
echo "Review the status above, then:"
echo "  git commit -m 'Split into legal-reasoning/ (delivered) and multi-agent/ (pilot)'"
echo "  git push"
