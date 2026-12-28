"""Normalization robustness of the source-versus-model comparisons (full cohort, final outputs, no inference).

Variants (deterministic, lexical; none is a claim of semantic equivalence):
  N0_exact_frozen                 frozen v3 rule (the primary metric)
  N0c_componentwise_check         frozen text rule applied per component with explicit boundaries (sanity check)
  N1_conservative_lexical         Unicode/accent folding; symbols, Greek letters, minus signs and decimal points kept as words;
                                  spacing/hyphen-insensitive keys; possessive 's; US/UK spelling list; leading 'the'/'an'.
                                  Negation, numbers, modifiers and relation direction are preserved; no stop-word removal.
  N2_lemmatized                   N1 + rule-based inflectional lemmatization (plurals / 3rd-person -s; irregular list)
  N3_abbrev_expanded_EXPLORATORY  N2 + case-sensitive expansion of 23 short forms defined verbatim in the course transcripts
                                  (Schwartz-Hearst; NOT human-verified; no unverified synonym annotations are used)
  E1_term_only_concepts_N0        ENDPOINT variant (not a normalization): concept identity = term only, category ignored.
Every row: 3 source contrasts x 6 comparators x 6 cells, lecture-cluster bootstrap (seed 20260821, B = 10,000).
Writes results/NORMALIZATION_ROBUSTNESS.csv, results/NORMALIZATION_MERGE_AUDIT.csv,
results/ABBREVIATION_DICTIONARY_AUTOEXTRACTED.csv, logs/12_normalization_log.json."""
import json
from collections import Counter, defaultdict
from functools import lru_cache

import cclib as C

Wm = C.boot_weights()
IDX = {(m, t, s): C.final_idx(m, t, s) for m in C.MODELS for t in C.TASKS for s in ("MM", "TX", "IMG")}
VARIANTS = {"N0_exact_frozen": (None, False), "N0c_componentwise_check": (C.frozen_text, False),
            "N1_conservative_lexical": (C.n1, False), "N2_lemmatized": (C.n2, False),
            "N3_abbrev_expanded_EXPLORATORY": (C.n3, False), "E1_term_only_concepts_N0": (C.frozen_text, True)}
STATUS = {"N0_exact_frozen": "PRIMARY (frozen metric)", "N0c_componentwise_check": "SANITY CHECK",
          "N1_conservative_lexical": "ROBUSTNESS", "N2_lemmatized": "ROBUSTNESS",
          "N3_abbrev_expanded_EXPLORATORY": "EXPLORATORY (dictionary auto-extracted, not human-verified)",
          "E1_term_only_concepts_N0": "ENDPOINT VARIANT (category ignored; concepts only)"}

rows, log = [], {"set_size_change": {}}
base = {}
for name, (f, term_only) in VARIANTS.items():
    g = lru_cache(maxsize=None)(f) if f else None
    SETS = {k: C.set_index(v, k[1], g, term_only) for k, v in IDX.items()}
    # how much does the variant shrink the item sets? (items that merge within one output)
    tot0 = totN = 0
    for k, v in IDX.items():
        for key, r in v.items():
            if C.is_valid(r):
                tot0 += len(C.item_set(k[1], r.get("parsed_output")))
                totN += len(SETS[k][key])
    log["set_size_change"][name] = {"items_N0": tot0, "items_variant": totN}
    res, _ = C.contrasts(SETS, Wm)
    for r in res:
        if term_only and r["cell"].endswith("relations"):
            continue
        key = (r["source_contrast"], r["comparator"], r["cell"])
        if name == "N0_exact_frozen":
            base[key] = r
        b = base[key]
        rows.append({"normalization": name, "status": STATUS[name], **r,
                     "delta_change_vs_N0": C.r4(r["delta_source_minus_model"] - b["delta_source_minus_model"]),
                     "verdict_N0": b["verdict"], "verdict_changed_vs_N0": r["verdict"] != b["verdict"]})
    print(name, "done", flush=True)

C.write_csv(C.RES / "NORMALIZATION_ROBUSTNESS.csv", rows)

# ----- check N0 against the previously filed recount (CORE_RECOUNT.json)
core = json.load(open(C.AV / "publication_evidence/results/CORE_RECOUNT.json"))["comparator_grid"]
mapk = {"all_pairs_mean": "all_pairs_mean", "extremal_sensitivity": "extremal_sensitivity", "mean_focal_pairs": "mean_focal_pairs",
        "pair_IG": "pair_IG", "pair_IQ": "pair_IQ", "pair_GQ": "pair_GQ"}
mism = [r for r in rows if r["normalization"] == "N0_exact_frozen" and
        (core[f"{r['source_contrast']}|{mapk[r['comparator']]}|{r['cell']}"]["delta"] != r["delta_source_minus_model"] or
         core[f"{r['source_contrast']}|{mapk[r['comparator']]}|{r['cell']}"]["ci"] != [r["ci95_low"], r["ci95_high"]])]
log["N0_reproduces_CORE_RECOUNT"] = {"rows_checked": sum(r["normalization"] == "N0_exact_frozen" for r in rows), "mismatches": len(mism)}

# ----- verdict tallies S:M:U per variant x contrast x comparator
tally = defaultdict(Counter)
for r in rows:
    tally[(r["normalization"], r["source_contrast"], r["comparator"])][r["verdict"]] += 1
log["SMU"] = {" | ".join(k): f"{v['SOURCE']}:{v['MODEL']}:{v['UNRESOLVED']}" for k, v in sorted(tally.items())}
log["verdict_changes_vs_N0"] = {n: sum(r["verdict_changed_vs_N0"] for r in rows if r["normalization"] == n) for n in VARIANTS}

# ----- merge audit: distinct frozen keys that a variant maps to one key (top 60 per variant, by record frequency)
audit = []
for name in ("N1_conservative_lexical", "N2_lemmatized", "N3_abbrev_expanded_EXPLORATORY"):
    f = lru_cache(maxsize=None)(VARIANTS[name][0])
    groups = defaultdict(Counter)
    for (m, t, s), v in IDX.items():
        for r in v.values():
            if not C.is_valid(r) or not isinstance(r.get("parsed_output"), dict):
                continue
            lst = r["parsed_output"].get("concepts" if t == "concepts" else "triples")
            for it in lst if isinstance(lst, list) else []:
                if not isinstance(it, dict):
                    continue
                parts = ("term", "category") if t == "concepts" else ("subject", "predicate", "object")
                if not all(it.get(p) for p in parts[:1 if t == "concepts" else 3]):
                    continue
                k0 = C.frozen_text("|".join(str(it.get(p, "")) for p in parts))
                kn = "|".join(f(str(it.get(p, ""))) for p in parts)
                groups[(t, kn)][k0] += 1
    merged = [(t, kn, c) for (t, kn), c in groups.items() if len(c) > 1]
    log["set_size_change"][name]["distinct_variant_keys_that_merge_frozen_keys"] = len(merged)
    for t, kn, c in sorted(merged, key=lambda x: -sum(x[2].values()))[:60]:
        audit.append({"normalization": name, "task": t, "variant_key": kn, "n_distinct_frozen_keys": len(c),
                      "frozen_keys_merged": " || ".join(f"{k} ({n})" for k, n in c.most_common(6)), "n_items": sum(c.values())})
C.write_csv(C.RES / "NORMALIZATION_MERGE_AUDIT.csv", audit)
_, abbr_rows = C.build_abbreviation_dictionary()
C.write_csv(C.RES / "ABBREVIATION_DICTIONARY_AUTOEXTRACTED.csv", abbr_rows)
(C.LOGS / "12_normalization_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps({k: log[k] for k in ("N0_reproduces_CORE_RECOUNT", "verdict_changes_vs_N0", "set_size_change")}, indent=1))
