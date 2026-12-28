#!/usr/bin/env python3
"""Embedding vocabulary: every unique string any semantic configuration embeds, over all conditions of
00_inventory (P0 three sources, the matched factors, the budget and Human-100 blocks).

Strings (frozen-normalized, see ANALYSIS_PLAN.md section 2): concept terms (E1 keys; the term part of N0c keys is the
same string), relation triple strings "s | p | o" and their subject, predicate and object components (N0c keys).
Writes the PRIVATE file $SEMANTIC_WORK/embeddings/vocab.json (model-output text; not under version control) and the
aggregate counts to analysis/semantic/VOCABULARY_COUNTS.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

C = S.harness()
strings, counts = set(), {}
for an, m, t, lab, coh, idx, p in S.conditions(C):
    for name in ({"E1", "N0c"} if t == "concepts" else {"N0c"}):
        for v in S.make_sets(C, idx, t, name).values():
            for k in v or ():
                for role, txt in S.texts_for_key(t, name, k).items():
                    if role != "category":
                        strings.add(txt)
                        counts.setdefault(f"{C.TL[t]}:{role}", set()).add(txt)
vocab = sorted(strings)
S.EMB_DIR.mkdir(parents=True, exist_ok=True)
(S.EMB_DIR / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
summary = {"n_unique_strings": len(vocab), "n_empty_string": int("" in strings),
           "by_role": {k: len(v) for k, v in sorted(counts.items())}}
(S.HERE / "VOCABULARY_COUNTS.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
