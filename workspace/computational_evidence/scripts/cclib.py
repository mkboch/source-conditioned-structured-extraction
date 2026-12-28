"""Shared helpers for the final CPU-only analyses (scripts 10-14).

Everything here is READ-ONLY with respect to the frozen study. Validity, the frozen item-set rule, the
union-non-empty Jaccard and the lecture-cluster bootstrap (seed 20260821, B = 10,000) come from the frozen
`experiment_v3_main/code/v3_metrics.py` through `analysis_recovery_2026_11/scripts/rlib.py` (imported, not modified).

This module adds only:
  * component-wise item construction under alternative, deterministic lexical normalizations (N1-N3);
  * a strict, deterministic, transcript-defined abbreviation dictionary (exploratory; NOT human-verified).
No model inference, no annotation, and no synonym annotations of unverified provenance are used.
"""
from __future__ import annotations

import csv
import itertools
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "@@MILU_ROOT@@/analysis_recovery_2026_11/scripts")
from rlib import (AV, V2, MODELS, TASKS, TL, SHORT, LECTURES, UNIVERSE, boot_weights, boot_mean, pct_ci, point,  # noqa: E402,F401
                  final_idx, cond_paths, load_index, is_valid, item_set, jacc, verdict, read_jsonl)

PKG = Path(__file__).resolve().parents[1]
RES = PKG / "results"
LOGS = PKG / "logs"
S3 = AV / "stage3_expansion_2026_11"
H100 = [(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(S3 / "manifests/HUMAN100_FROZEN_MANIFEST.csv"))]
SOURCE_PAIRS = ("MM-TX", "MM-IMG", "TX-IMG")
# Fixed extremal comparator pair, extremal_sensitivity (it equals the full-sample minimum, i.e. data-informed).
SUB = {("InternVL3-14B", "concepts"): "Qwen3-VL-32B-Instruct", ("InternVL3-14B", "triples"): "Qwen3-VL-32B-Instruct",
       ("Gemma-4-31B", "concepts"): "Qwen3-VL-32B-Instruct", ("Gemma-4-31B", "triples"): "Qwen3-VL-32B-Instruct",
       ("Qwen3-VL-32B-Instruct", "concepts"): "InternVL3-14B", ("Qwen3-VL-32B-Instruct", "triples"): "Gemma-4-31B"}
r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)


def cell_name(m, t):
    return f"{SHORT[m]}-{TL[t]}"


# ============================================================== lexical normalizations
def frozen_text(s: str) -> str:
    """Frozen v3 normalize_text (verbatim rule)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()


GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta",
         "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "µ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho",
         "σ": "sigma", "ς": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega"}
SYMBOLS = {"≥": " geq ", "≤": " leq ", ">": " gt ", "<": " lt ", "=": " eq ", "%": " percent ", "±": " plusminus ",
           "°": " degree ", "→": " to ", "∝": " proportional ", "≈": " approx ", "×": " times ", "∞": " infinity ", "√": " sqrt "}
SPELLING = {"colour": "color", "centre": "center", "tumour": "tumor", "tumours": "tumors", "haemoglobin": "hemoglobin",
            "oedema": "edema", "oesophagus": "esophagus", "anaesthesia": "anesthesia", "haemorrhage": "hemorrhage",
            "grey": "gray", "fibre": "fiber", "fibres": "fibers", "litre": "liter", "modelling": "modeling",
            "labelled": "labeled", "labelling": "labeling", "analyse": "analyze", "behaviour": "behavior"}
SUFFIX_SPELLING = (("isation", "ization"), ("isations", "izations"), ("metre", "meter"), ("metres", "meters"))
LEADING_DROP = {"the", "an"}  # "a" is NOT dropped: it is meaningful in A-mode, vitamin A, a priori, ...


def _pre(s: str) -> str:
    """Character-level steps shared by N1-N3. Meaning-bearing symbols become words instead of being deleted."""
    s = unicodedata.normalize("NFKC", s)
    s = "".join(" " + GREEK[ch.lower()] + " " if ch.lower() in GREEK else ch for ch in s)
    for k, v in SYMBOLS.items():
        s = s.replace(k, v)
    s = re.sub(r"(?<![A-Za-z0-9])[-−–](?=\d)", " minus ", s)          # leading minus sign before a number
    s = re.sub(r"(?<=\d)\.(?=\d)", " point ", s)                        # decimal point kept distinct (1.5 != 15)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)                           # thousands separator
    s = re.sub(r"['’]s\b", "", s)                                       # possessive
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))  # accents
    return s


def _tokens(s: str) -> list[str]:
    toks = frozen_text(s).split()
    toks = [SPELLING.get(t, t) for t in toks]
    out = []
    for t in toks:
        for a, b in SUFFIX_SPELLING:
            if t.endswith(a) and len(t) > len(a) + 1:
                t = t[: -len(a)] + b
                break
        out.append(t)
    if len(out) > 1 and out[0] in LEADING_DROP:
        out = out[1:]
    return out


def _join(toks: list[str]) -> str:
    """Spacing-insensitive key (x ray == x-ray == xray; 3 d == 3d) that never merges two adjacent numbers (1 2 != 12)."""
    out = ""
    for i, t in enumerate(toks):
        if i and out[-1].isdigit() and t[0].isdigit():
            out += "_"
        out += t
    return out


IRREG = {"matrices": "matrix", "indices": "index", "vertices": "vertex", "appendices": "appendix", "analyses": "analysis",
         "diagnoses": "diagnosis", "hypotheses": "hypothesis", "theses": "thesis", "prostheses": "prosthesis",
         "syntheses": "synthesis", "parentheses": "parenthesis", "phenomena": "phenomenon", "criteria": "criterion",
         "spectra": "spectrum", "maxima": "maximum", "minima": "minimum", "optima": "optimum", "nuclei": "nucleus",
         "foci": "focus", "radii": "radius", "stimuli": "stimulus", "bacteria": "bacterium", "teeth": "tooth",
         "feet": "foot", "men": "man", "women": "woman", "children": "child", "mice": "mouse", "leaves": "leaf",
         "halves": "half", "lives": "life", "apices": "apex", "cortices": "cortex", "vortices": "vortex",
         "sinuses": "sinus", "viruses": "virus", "biases": "bias", "lenses": "lens", "gases": "gas", "axes": "axis",
         "echoes": "echo", "focuses": "focus", "statuses": "status", "atlases": "atlas", "aliases": "alias",
         "data": "data", "media": "medium", "curricula": "curriculum", "quanta": "quantum", "ellipses": "ellipse"}
KEEP_S = {"physics", "mathematics", "dynamics", "kinetics", "optics", "acoustics", "electronics", "genomics", "radiomics",
          "proteomics", "statistics", "mechanics", "thermodynamics", "hemodynamics", "electrodynamics", "pharmacokinetics",
          "biomechanics", "economics", "ethics", "graphics", "robotics", "photonics", "informatics", "series", "species",
          "means", "news", "lens", "bias", "gas", "atlas", "alias", "corpus", "status", "thus", "plus", "minus", "versus",
          "sinus", "virus", "focus", "radius", "stimulus", "apparatus", "calculus", "nucleus", "fetus", "uterus",
          "pancreas", "iris", "pelvis", "basis", "axis", "gauss", "this", "always", "perhaps", "whereas", "across",
          "unless", "less", "process", "mass", "cross", "loss", "glass", "class", "access", "stress", "thickness",
          "brightness", "sharpness", "tesla", "plusminus", "chaos", "cosmos", "canvas", "whereas", "pathos", "kudos", "ethos"}
_SING_S = ("ss", "us", "is", "ics")


def lemma(t: str) -> str:
    """Rule-based inflectional lemmatizer: nominal plurals and 3rd-person -s only (no -ed/-ing; 'imaging' stays)."""
    if t in IRREG:
        return IRREG[t]
    if not t.isalpha() or len(t) < 4 or t in KEEP_S or t.endswith(_SING_S):
        return t
    if t.endswith("ies") and len(t) >= 5:
        return t[:-3] + "y"
    if t.endswith(("sses", "shes", "ches", "xes")):
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def n1(s: str) -> str:
    return _join(_tokens(_pre(s)))


def n2(s: str) -> str:
    return _join([lemma(t) for t in _tokens(_pre(s))])


# ============================================================== transcript-defined abbreviations (exploratory)
def _sh_long_form(sf: str, lf: str):
    """Schwartz & Hearst (2003) best-long-form search, verbatim algorithm (case-insensitive character alignment)."""
    s_idx, l_idx = len(sf) - 1, len(lf) - 1
    while s_idx >= 0:
        c = sf[s_idx].lower()
        if not c.isalnum():
            s_idx -= 1
            continue
        while (l_idx >= 0 and lf[l_idx].lower() != c) or (s_idx == 0 and l_idx > 0 and lf[l_idx - 1].isalnum()):
            l_idx -= 1
        if l_idx < 0:
            return None
        l_idx -= 1
        s_idx -= 1
    l_idx = lf.rfind(" ", 0, l_idx + 1) + 1
    return lf[l_idx:]


def build_abbreviation_dictionary():
    """Strict, deterministic extraction of 'long form (SF)' definitions from the course transcripts (model inputs).
    Kept only if: SF 2-8 chars with >= 2 capitals; long form passes Schwartz-Hearst; every content word's initial
    occurs in SF order (first letters strictly match); unambiguous across the whole course after N2 normalization.
    Returns (usable dict SF -> long form, full audit rows). NOT human-verified."""
    pat = re.compile(r"([A-Za-z][A-Za-z0-9\- ]{2,80}?)\s*\(([A-Za-z][A-Za-z0-9]{1,7})\)")
    found = defaultdict(lambda: defaultdict(set))
    for lec in LECTURES:
        for f in sorted((AV / lec / "Texts").glob("*.txt")):
            txt = f.read_text(encoding="utf-8", errors="replace")
            for sent in re.split(r"[.;:!?\n]", txt):
                for m in pat.finditer(sent + " "):
                    sf = m.group(2)
                    core = sf[:-1] if sf.endswith("s") and sf[:-1].isupper() else sf
                    if sum(ch.isupper() for ch in core) < 2 or len(core) < 2:
                        continue
                    words = m.group(1).split()
                    cand = " ".join(words[-min(len(words), len(core) + 3):])
                    lf = _sh_long_form(core, cand)
                    if not lf:
                        continue
                    lw = [w for w in re.split(r"[\s\-]+", lf) if w]
                    if not lw or lw[0][0].lower() != core[0].lower() or len(lw) > len(core) + 2:
                        continue
                    found[core][n2(lf)].add((lec, f.stem, lf.strip()))
    rows, usable = [], {}
    for sf, lfs in sorted(found.items()):
        amb = len(lfs) > 1
        for key, occ in sorted(lfs.items()):
            surface = sorted({o[2] for o in occ})[0]
            rows.append({"short_form": sf, "long_form_example": surface, "long_form_key_N2": key, "n_occurrences": len(occ),
                         "lectures": ";".join(sorted({o[0] for o in occ})), "ambiguous_short_form": amb,
                         "used_in_N3": not amb, "status": "AUTO-EXTRACTED, NOT HUMAN-VERIFIED"})
            if not amb:
                usable[sf] = surface
    return usable, rows


_ABBR = None


def n3(s: str) -> str:
    """N2 after case-sensitive whole-word expansion of transcript-defined short forms (MAP is expanded, 'map' is not)."""
    global _ABBR
    if _ABBR is None:
        d, _ = build_abbreviation_dictionary()
        _ABBR = [(re.compile(r"(?<![A-Za-z0-9])" + re.escape(sf) + r"s?(?![A-Za-z0-9])"), lf) for sf, lf in
                 sorted(d.items(), key=lambda x: -len(x[0]))]
    for rx, lf in _ABBR:
        s = rx.sub(" " + lf + " ", s)
    return n2(s)


NORMS = {"N0_exact_frozen": None, "N1_conservative_lexical": n1, "N2_lemmatized": n2,
         "N3_abbrev_expanded_EXPLORATORY": n3}


def items_norm(task: str, parsed, f, term_only=False) -> set:
    """Component-wise item set (component boundaries and relation direction preserved). f=None -> frozen rule."""
    if f is None and not term_only:
        return item_set(task, parsed)
    f = f or frozen_text
    if not isinstance(parsed, dict):
        return set()
    if task == "concepts":
        v = parsed.get("concepts")
        if not isinstance(v, list):
            return set()
        return {f(str(it.get("term", ""))) + ("" if term_only else "|" + f(str(it.get("category", ""))))
                for it in v if isinstance(it, dict) and it.get("term")}
    v = parsed.get("triples")
    if not isinstance(v, list):
        return set()
    return {"|".join(f(str(it.get(x, ""))) for x in ("subject", "predicate", "object"))
            for it in v if isinstance(it, dict) and it.get("subject") and it.get("predicate") and it.get("object")}


def jmap_sets(A: dict, B: dict, universe=None) -> dict:
    """A, B: key -> item set (None if record invalid). Frozen eligibility: both valid and union non-empty."""
    out = {}
    for k in universe or UNIVERSE:
        a, b = A.get(k), B.get(k)
        if a is None or b is None:
            continue
        j = jacc(a, b)
        if j is not None:
            out[k] = j
    return out


def set_index(idx: dict, task: str, f=None, term_only=False) -> dict:
    return {k: (items_norm(task, r.get("parsed_output"), f, term_only) if is_valid(r) else None) for k, r in idx.items()}


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def contrasts(SETS: dict, Wm: np.ndarray, comparators=("all_pairs_mean", "extremal_sensitivity", "mean_focal_pairs",
                                                       "pair_IG", "pair_IQ", "pair_GQ")):
    """SETS[(model, task, source)] -> key -> item set|None. Returns rows for every source pair x comparator x cell,
    plus the bootstrap arrays (for simultaneous inference)."""
    st = lambda mp: (point(mp), boot_mean(mp, Wm), len(mp))
    rows, boots = [], {}
    for t in TASKS:
        MP = {frozenset(p): st(jmap_sets(SETS[(p[0], t, "MM")], SETS[(p[1], t, "MM")])) for p in itertools.combinations(MODELS, 2)}
        lab = {frozenset(p): "pair_" + "".join(SHORT[x] for x in p) for p in itertools.combinations(MODELS, 2)}
        allp = (np.mean([v[0] for v in MP.values()]), np.mean([v[1] for v in MP.values()], axis=0))
        for m in MODELS:
            others = [o for o in MODELS if o != m]
            f = {o: MP[frozenset((m, o))] for o in others}
            Md = {"all_pairs_mean": (allp[0], allp[1], "/".join(str(MP[p][2]) for p in MP)),
                  "extremal_sensitivity": (f[SUB[(m, t)]][0], f[SUB[(m, t)]][1], str(f[SUB[(m, t)]][2])),
                  "mean_focal_pairs": ((f[others[0]][0] + f[others[1]][0]) / 2, (f[others[0]][1] + f[others[1]][1]) / 2,
                                       "/".join(str(f[o][2]) for o in others))}
            for p, v in MP.items():
                Md[lab[p]] = (v[0], v[1], str(v[2]))
            for sp in SOURCE_PAIRS:
                a, b = sp.split("-")
                smap = jmap_sets(SETS[(m, t, a)], SETS[(m, t, b)])
                sp_pt, sp_b = point(smap), boot_mean(smap, Wm)
                for mk in comparators:
                    mp_pt, mp_b, n_m = Md[mk]
                    lo, hi = pct_ci(sp_b - mp_b)
                    rows.append({"source_contrast": sp, "comparator": mk, "cell": cell_name(m, t), "J_source": r4(sp_pt),
                                 "J_model": r4(mp_pt), "delta_source_minus_model": r4(sp_pt - mp_pt), "ci95_low": r4(lo),
                                 "ci95_high": r4(hi), "verdict": verdict(lo, hi), "N_source_pair": len(smap),
                                 "N_model_pairs": n_m})
                    boots[(sp, mk, cell_name(m, t))] = (sp_pt - mp_pt, sp_b - mp_b)
    return rows, boots
