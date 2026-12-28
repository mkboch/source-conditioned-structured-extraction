#!/usr/bin/env python3
"""Worked example for written reports of the study: deterministic selection of ONE slide and export of its items (DEVIATIONS.md D4).
Analysis/export only; no generation.

    SEMANTIC_WS=... SEMANTIC_WORK=... python3 14_worked_example.py DATASET_CHECKOUT OCR_DIR [WORDLIST]

DATASET_CHECKOUT  the dataset at the pinned commit 30a7e5b0 (dataset/DATASET.md).
OCR_DIR           tesseract text of every slide image, one file <Lecture_N>__Slide<k>.txt per slide, made with
                  `tesseract "Lectures/Lecture N/Images/Slide<k>.JPG" OCR_DIR/Lecture_N__Slide<k>` (default settings;
                  the version used is recorded in WORKED_EXAMPLE_SELECTION.json).
WORDLIST          proper-noun source, default /usr/share/dict/american-english (its SHA-256 is recorded).

Selection rule (fixed before the slide was known; README of the private export repeats it):
  1. all 18 P0 greedy records (3 models x MM/TX/IMG x 2 tasks; concepts at 512 new tokens, relations at 1,024) valid
     and with a non-empty published item set;
  2. (removed in version 2: the first version also excluded Lecture 10, a restriction with no documented
     methodological justification; see DEVIATIONS.md D4 and WORKED_EXAMPLE_SELECTION_v1_L10_excluded.json;
     the step numbers below are kept so that both versions read alike)
  3. no e-mail address, URL, phone number, copyright/permission notice, institution name or course code in the
     transcript, the slide text (OCR) or any of the 18 raw outputs (patterns PAT below, applied in that order);
  4. no person name: no token of the dataset name list (every name marked by an honorific or degree, or introduced
     by "my name is", anywhere in the transcripts or slide OCR) and no honorific, degree or "et al";
  5. no capitalized word that is a capitalized-only entry of WORDLIST (given names, surnames incl. eponyms, places);
  6. the slide whose Qwen3-VL-32B-Instruct concept MM-IMG lexical J is closest to the cohort median of that cell
     (median over the eligible slides of the published per-slide map); ties: lowest manifest row.
Outputs
  PRIVATE (model-output text; never committed): $SEMANTIC_WORK/private/paper_example/{example.json, selection.json,
          name_tokens.json}. The name list holds personal names and stays private.
  PUBLIC  (numbers only): analysis/semantic/WORKED_EXAMPLE_SELECTION.json: candidate counts per step, the chosen
          slide, and per pair the lexical and semantic J and the match counts, plus the sanity checks."""
import csv
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_SEM = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_SEM))
import semlib as S  # noqa: E402

DATA = Path(sys.argv[1])
OCR = Path(sys.argv[2])
WORDLIST = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/usr/share/dict/american-english")
OUT = S.WORK / "private" / "paper_example"
(OUT / "_work").mkdir(parents=True, exist_ok=True)

C = S.harness()
import rlib  # noqa: E402  (frozen per-slide map of the published analysis)

M_ = C.MODELS
SRC = ("MM", "TX", "IMG")
IDX = {(m, t, s): C.final_idx(m, t, s) for m in M_ for t in C.TASKS for s in SRC}
N0 = {k: C.set_index(v, k[1]) for k, v in IDX.items()}                     # published lexical item sets
PRIM = {k: S.make_sets(C, v, k[1], S.ITEM_TEXT[(k[1], "primary")]) for k, v in IDX.items()}  # semantic primary
U = list(C.UNIVERSE)

# manifest order check
man = [(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(REPO_SEM.parents[1] / "dataset/MANIFEST_1117_RELEASE_PATHS.csv"))]
assert man == U, "UNIVERSE order differs from manifest order"
row = {k: i + 1 for i, k in enumerate(man)}

steps = [("all slides of the 1,117 cohort", list(U))]

# ---- step 1: all nine P0 greedy records valid and non-empty for BOTH tasks (concepts 512, relations 1,024)
def budget_ok(rec, t):
    return rec["generation_config"]["max_new_tokens"] == (512 if t == "concepts" else 1024) and rec["generation_config"].get("do_sample") is False

cand = [s for s in U if all(rlib.is_valid(IDX[(m, t, x)].get(s)) and budget_ok(IDX[(m, t, x)][s], t) and N0[(m, t, x)].get(s)
                            for m in M_ for t in C.TASKS for x in SRC)]
steps.append(("all 18 records (3 models x MM/TX/IMG x 2 tasks) valid, non-empty, P0 greedy at 512/1,024", cand))

# ---- step 2: removed in version 2 (the first version excluded Lecture 10; DEVIATIONS.md D4)


# ---- texts screened per slide: transcript, OCR of the slide image, raw output of all 18 records
def lec_dir(lec):
    return DATA / "Lectures" / f"Lecture {lec.replace('Lecture', '')}"


def texts(s):
    tr = (lec_dir(s[0]) / "Texts" / f"{s[1]}.txt").read_text(encoding="utf-8", errors="replace")
    oc = (OCR / f"Lecture_{s[0].replace('Lecture', '')}__{s[1]}.txt").read_text(encoding="utf-8", errors="replace")
    outs = "\n".join(str(IDX[(m, t, x)][s].get("raw_output", "")) for m in M_ for t in C.TASKS for x in SRC)
    return {"transcript": tr, "slide_ocr": oc, "outputs": outs}


PAT = {
    "e-mail address": re.compile(r"[A-Za-z0-9._%+-]+\s*@\s*[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\be-?mail\b", re.I),
    "URL": re.compile(r"https?:|www\.|\b[a-z0-9-]+\.(com|org|edu|gov|net|io|ac\.[a-z]{2}|co\.[a-z]{2})\b|\bdoi\b", re.I),
    "phone number": re.compile(r"(\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b|\b(phone|tel|fax)\b", re.I),
    "copyright/permission notice": re.compile(r"©|\(c\)|copyright|permission|courtesy|reprinted|all rights reserved|"
                                              r"adapted from|used with|licen[cs]e|\bsource\s*:", re.I),
    "institution name": re.compile(
        r"\b(universit(y|ies)|institute|college|hospital|clinic|school|laborator(y|ies)|department|dept\.?|"
        r"foundation|inc\.?|corp\.?|corporation|company|ltd|gmbh|nih|nsf|fda|ieee|"
        r"mayo|siemens|philips|toshiba|canon medical|ge healthcare|general electric|harvard|stanford|mit)\b", re.I),
    "course code": re.compile(r"\b[A-Z]{3,4}-\d{4}\b"),
}
# The dataset's own institution, centre, course prefix and course number are screened too. They are given as SHA-256
# hashes of the lower-case word, so that this public script does not name them. A hash list matches a whole \w+ token
# of the lower-cased text, which is what \bword\b matches for an alphanumeric word.
HASHED = {"institution name": {"dc720ef91da6c6fd1b5f07b27595bf33f044c6f22fbe761f0509f07fcac50c4d",
                                "f4e6f4dc80f8552d36c37f7aa97e3ec002179fd34aabf4cd8b7d301bc5c2e1b8",
                                "698a9144df7a54782fd2a0e3392cefb83b3469a2f25fd66b97f3281e8297518f",
                                "1b40b92d9f4fd82164931f07bb92b372fb1264f62b235f1506eb59d8090b3224"},
          "course code": {"992e16b0b588fdf8fc79962eb99359118fb2c11b8c8c6c0858125288f3180e7f"}}
_hcache = {}


def hashed_hit(lab, txt):
    hs = HASHED.get(lab)
    if not hs:
        return False
    for tok in set(re.findall(r"\w+", txt.lower())):
        h = _hcache.get(tok)
        if h is None:
            h = _hcache[tok] = hashlib.sha256(tok.encode()).hexdigest()
        if h in hs:
            return True
    return False
# person names listed in the dataset: every name marked by an honorific or degree in any transcript or slide (OCR),
# found with the pattern below over the whole dataset, plus self-introductions ("my name is").
HON = re.compile(r"\b(?:Prof(?:essor)?\.?|Dr\.|Mr\.|Mrs\.|Ms\.)\s+((?:[A-Z][a-zA-Z-]+\s?){1,3})|"
                 r"\b([A-Z][a-z]+(?:\s[A-Z]\.)?(?:\s[A-Z][a-zA-Z-]+){1,2}),?\s+(?:Ph\.?\s?D|M\.?D)\b|my name is\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
NOT_NAMES = {"Professor", "Biochemistry", "This", "The", "In", "You", "Yes", "When", "We", "Together", "Typical",
             "Understanding", "First", "From", "Our"}
name_tokens = set()
all_slide_texts = {s: texts(s) for s in U}
for s, d in all_slide_texts.items():
    for src in ("transcript", "slide_ocr"):
        for mt in HON.finditer(d[src]):
            g = next(x for x in mt.groups() if x)
            for tok in re.findall(r"[A-Z][a-zA-Z-]+", g):
                if tok not in NOT_NAMES and len(tok) > 1:
                    name_tokens.add(tok)
NAME_RX = re.compile(r"\b(" + "|".join(sorted(map(re.escape, name_tokens))) + r")\b")
HON_ANY = re.compile(r"\b(Prof(essor)?\.?\s+[A-Z]|Dr\.\s*[A-Z]|Mr\.\s*[A-Z]|Mrs\.\s*[A-Z]|Ms\.\s*[A-Z]|Ph\.?\s?D\b|et al)")

# proper-noun lexicon: capitalized entries of /usr/share/dict/american-english whose lower-case form is not an entry
words = [w.strip() for w in open(WORDLIST, encoding="utf-8", errors="replace")]
wl = set(words)
PROPER = {w for w in words if w[:1].isupper() and "'" not in w and w.lower() not in wl and len(w) > 2}
CAPTOK = re.compile(r"\b[A-Z][a-z]{2,}\b")

screen_log = {}
for lab, rx in PAT.items():
    keep = []
    for s in cand:
        hit = [src for src, txt in all_slide_texts[s].items() if rx.search(txt) or hashed_hit(lab, txt)]
        if not hit:
            keep.append(s)
    screen_log[lab] = len(cand) - len(keep)
    cand = keep
    steps.append((f"no {lab} in transcript, slide text (OCR) or any of the 18 outputs", cand))

keep = [s for s in cand if not any(NAME_RX.search(t) or HON_ANY.search(t) for t in all_slide_texts[s].values())]
cand = keep
steps.append((f"no person name from the dataset list ({len(name_tokens)} name tokens) and no honorific, degree or 'et al'", cand))

keep = [s for s in cand if not any(tok in PROPER for t in all_slide_texts[s].values() for tok in CAPTOK.findall(t))]
cand = keep
steps.append((f"no proper noun from the dictionary lexicon ({len(PROPER)} capitalized-only entries: given names, "
              "surnames incl. eponyms, places, organizations)", cand))

# ---- selection: Qwen concept MM-IMG lexical J closest to the cohort median of that cell
Q = "Qwen3-VL-32B-Instruct"
cell_map = C.jmap_sets(N0[(Q, "concepts", "MM")], N0[(Q, "concepts", "IMG")])
med = float(np.median(list(cell_map.values())))
assert cand, "no candidate left"
chosen = min(cand, key=lambda s: (abs(cell_map[s] - med), row[s]))
ties = [s for s in cand if abs(cell_map[s] - med) == abs(cell_map[chosen] - med)]

# ---- export
E = S.Emb("mpnet")
tau = S.thresholds("mpnet", "p99")
cap = {}


def rec_cb(A, B, sim, allowed, r, c):
    cap["v"] = (A, B, sim, allowed, r, c)


MATCH = {t: S.SemanticMatcher(E, t, "primary", tau[t], S.ITEM_TEXT[(t, "primary")], record=rec_cb) for t in C.TASKS}
s = chosen
records = []
for m in M_:
    for t in C.TASKS:
        for x in SRC:
            rec = IDX[(m, t, x)][s]
            po = rec["parsed_output"]
            if t == "concepts":
                raw = [{"term": it.get("term"), "category": it.get("category")} for it in po["concepts"] if isinstance(it, dict)]
            else:
                raw = [{"subject": it.get("subject"), "predicate": it.get("predicate"), "object": it.get("object")}
                       for it in po["triples"] if isinstance(it, dict)]
            records.append({"model": m, "task": C.TL[t], "source": x, "max_new_tokens": rec["generation_config"]["max_new_tokens"],
                            "n_raw_items": len(raw), "n_lexical_items": len(N0[(m, t, x)][s]),
                            "n_semantic_primary_items": len(PRIM[(m, t, x)][s]),
                            "raw_items": raw,
                            "lexical_items_N0": sorted(N0[(m, t, x)][s]),
                            "semantic_primary_items": sorted(PRIM[(m, t, x)][s])})

pairs = []
spec = [(f"{a}-{b}", "source", m, (m, a), (m, b)) for m in M_ for a, b in (("MM", "TX"), ("MM", "IMG"), ("TX", "IMG"))]
spec += [(f"{C.SHORT[p]}-{C.SHORT[q]}", "model pair (MM)", None, (p, "MM"), (q, "MM")) for p, q in itertools.combinations(M_, 2)]
pubmap = {}
for t in C.TASKS:
    for lab, kind, m, (ma, xa), (mb, xb) in spec:
        La, Lb = N0[(ma, t, xa)][s], N0[(mb, t, xb)][s]
        Pa, Pb = PRIM[(ma, t, xa)][s], PRIM[(mb, t, xb)][s]
        jl = rlib.jacc(La, Lb)
        js = MATCH[t](Pa, Pb)
        A, B, sim, allowed, r, c = cap["v"]
        matched = [(A[i], B[j], float(sim[i, j])) for i, j in zip(r, c) if allowed[i, j]]
        pairs.append({"task": C.TL[t], "kind": kind, "pair": lab, "model": m,
                      "a": {"model": ma, "source": xa}, "b": {"model": mb, "source": xb},
                      "J_lexical": jl, "J_semantic_mpnet_p99_primary": js,
                      "lexical_exact_matches_N0": sorted(La & Lb),
                      "semantic_exact_matches": [{"a": a, "b": b, "cosine": 1.0} for a, b, v in sorted(matched) if a == b],
                      "semantic_only_matches": [{"a": a, "b": b, "cosine": round(v, 4)} for a, b, v in sorted(matched, key=lambda z: -z[2]) if a != b],
                      "n_a_lexical": len(La), "n_b_lexical": len(Lb), "n_a_semantic": len(Pa), "n_b_semantic": len(Pb),
                      "m_semantic": len(matched)})
        # published per-slide values: frozen rlib.jmap on the records, and cclib.jmap_sets as used by script 13
        pubmap[(t, lab, m)] = (rlib.jmap(IDX[(ma, t, xa)], IDX[(mb, t, xb)], t).get(s),
                               C.jmap_sets(N0[(ma, t, xa)], N0[(mb, t, xb)]).get(s))

# ---- sanity checks
checks = []
for p in pairs:
    ra = next(r for r in records if r["model"] == p["a"]["model"] and r["source"] == p["a"]["source"] and r["task"] == p["task"])
    rb = next(r for r in records if r["model"] == p["b"]["model"] and r["source"] == p["b"]["source"] and r["task"] == p["task"])
    A, B = set(ra["lexical_items_N0"]), set(rb["lexical_items_N0"])
    j_export = len(A & B) / len(A | B)
    t = "concepts" if p["task"] == "concepts" else "triples"
    j_rlib, j_cclib = pubmap[(t, p["pair"], p["model"])]
    checks.append({"task": p["task"], "pair": p["pair"], "model": p["model"], "J_from_exported_sets": j_export,
                   "J_published_rlib_jmap": j_rlib, "J_published_cclib_jmap_sets": j_cclib,
                   "equal": j_export == j_rlib == j_cclib == p["J_lexical"]})
# the per-slide maps are the published ones: their means reproduce the published J_source / J_model (PRIMARY_COMPARATOR_RESULTS.csv)
pub = {(r["source_contrast"], r["cell"]): r for r in csv.DictReader(open(REPO_SEM.parents[1] / "results/cohort_1117/computational_evidence/results/PRIMARY_COMPARATOR_RESULTS.csv"))
       if r["comparator"] == "all_pairs_mean"}
table_checks = []
for t in C.TASKS:
    mp = [C.point(C.jmap_sets(N0[(p, t, "MM")], N0[(q, t, "MM")])) for p, q in itertools.combinations(M_, 2)]
    for m in M_:
        for a, b in (("MM", "TX"), ("MM", "IMG"), ("TX", "IMG")):
            r = pub[(f"{a}-{b}", f"{C.SHORT[m]}-{C.TL[t]}")]
            js = C.r4(C.point(C.jmap_sets(N0[(m, t, a)], N0[(m, t, b)])))
            table_checks.append({"cell": f"{a}-{b} {C.SHORT[m]}-{C.TL[t]}", "J_source_map_mean": js, "published": float(r["J_source"]),
                                 "J_model_map_mean": C.r4(float(np.mean(mp))), "published_J_model": float(r["J_model"]),
                                 "equal": js == float(r["J_source"]) and C.r4(float(np.mean(mp))) == float(r["J_model"])})

sel = {"steps": [{"step": d, "remaining": len(v)} for d, v in steps],
       "removed_by_pattern": screen_log, "dataset_name_tokens": len(name_tokens), "proper_noun_lexicon_size": len(PROPER),
       "cohort_median_Q_concepts_MM_IMG": med, "cohort_N": len(cell_map),
       "chosen": {"lecture": s[0], "slide_id": s[1], "manifest_row": row[s], "J_Q_concepts_MM_IMG": cell_map[s],
                  "abs_distance_to_median": abs(cell_map[s] - med), "n_tied_candidates": len(ties)},
       "candidates_final": [{"lecture": k[0], "slide_id": k[1], "manifest_row": row[k], "J": cell_map[k]} for k in cand]}
(OUT / "_work" / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
(OUT / "_work" / "name_tokens.json").write_text(json.dumps(sorted(name_tokens), indent=0) + "\n")
ex = {"slide": {"lecture": s[0], "slide_id": s[1], "manifest_row": row[s], "topic": None},
      "configuration": {"lexical": "published N0 frozen item sets (v3_metrics.item_set), set Jaccard",
                        "semantic": "all-mpnet-base-v2 @ e8c3b32e, tau = p99 of the different-lecture null "
                                    f"(concepts {tau['concepts']['item']}, triples {tau['triples']['item']}), primary item text "
                                    "(concept term; 's | p | o'), Hungarian one-to-one matching"},
      "records": records, "pairs": pairs, "sanity_check": {"per_slide": checks, "all_equal": all(c["equal"] for c in checks),
                                                         "map_means_equal_published_table": all(c["equal"] for c in table_checks),
                                                         "table_cells_checked": len(table_checks)}}
(OUT / "example.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False) + "\n")
import hashlib  # noqa: E402
import subprocess  # noqa: E402
try:
    tess = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
except Exception:  # noqa: BLE001
    tess = "not available"
pub = {"rule": "see the docstring of 14_worked_example.py", "selection_rule_version": 2,
       "change_from_version_1": "Lecture 10 exclusion removed (no documented methodological justification); version 1 is WORKED_EXAMPLE_SELECTION_v1_L10_excluded.json",
       "steps": sel["steps"], "removed_by_pattern": screen_log,
       "dataset_name_tokens_count": len(name_tokens), "proper_noun_lexicon_size": len(PROPER),
       "wordlist_sha256": hashlib.sha256(WORDLIST.read_bytes()).hexdigest(), "ocr_engine_at_export": tess,
       "cohort_median_Q_concepts_MM_IMG": med, "cohort_N": len(cell_map), "chosen": sel["chosen"],
       "pairs": [{k: p[k] for k in ("task", "kind", "pair", "model", "J_lexical", "J_semantic_mpnet_p99_primary",
                                    "n_a_lexical", "n_b_lexical", "n_a_semantic", "n_b_semantic", "m_semantic")}
                 | {"n_lexical_exact_matches": len(p["lexical_exact_matches_N0"]),
                    "n_semantic_identical_item_matches": len(p["semantic_exact_matches"]),
                    "n_semantic_only_matches": len(p["semantic_only_matches"])} for p in pairs],
       "record_item_counts": [{k: r[k] for k in ("model", "task", "source", "n_raw_items", "n_lexical_items",
                                                  "n_semantic_primary_items")} for r in records],
       "sanity_check": {"per_slide_lexical_J_equal_published_maps": ex["sanity_check"]["all_equal"],
                        "map_means_equal_published_table": ex["sanity_check"]["map_means_equal_published_table"],
                        "pairs_checked": len(checks), "table_cells_checked": len(table_checks)}}
(REPO_SEM / "WORKED_EXAMPLE_SELECTION.json").write_text(json.dumps(pub, indent=1) + "\n")
print(json.dumps({k: v for k, v in sel.items() if k != "candidates_final"}, indent=1))
print("sanity per-slide equal:", ex["sanity_check"]["all_equal"], " table means equal:", ex["sanity_check"]["map_means_equal_published_table"])
