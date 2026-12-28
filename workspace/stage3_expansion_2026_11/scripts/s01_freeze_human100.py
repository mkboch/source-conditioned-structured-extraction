"""Freeze the 100-slide independent human-reference sample (BEFORE any new model output exists).

Inputs used: frozen cohort manifest, slide numbering, transcript files (emptiness + word count only),
the 30-slide historical audit manifest, and the 24-slide A3 packet manifest. NO model output is read.

Design (prespecified):
  eligible  = 1,062 cohort pairs - 30 historical audit slides - 3 empty-transcript slides  (= 1,029)
  allocation= 100 slots over 22 lectures, proportional to eligible counts (largest remainder),
              with a floor of 3 per lecture
  core      = the 24 A3 slides (already sampled with seed 20261124, one per lecture + 2) are kept
  fill      = remaining slots per lecture drawn without replacement, stratified by within-lecture
              position tertile (early/middle/late), always drawing from the currently least-represented
              tertile, ties broken at random (v2; v1 broke ties toward "early" and was discarded before use); seed 20261125
  weights   = lecture design weight w_l = eligible_l / sampled_l (for lecture-weighted estimates)
"""
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
V3 = AV / "experiment_v3_main"
S = AV / "stage3_expansion_2026_11"
MAN = V3 / "manifests/milu1062_manifest.csv"
A3 = AV / "analysis_recovery_2026_11/addons/A3_reference_annotation_packet/sampling_manifest.csv"
SEED = 20261125
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

rows = list(csv.DictReader(open(MAN)))
audit = {(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(V3 / "human_eval/frozen_30_slide_manifest.csv"))}
a3 = [(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(A3))]
num = lambda s: int(re.sub(r"\D", "", s))
by_lec = defaultdict(list)
info = {}
for r in rows:
    k = (r["lecture"], r["slide_id"])
    txt = Path(r["text_path"]).read_text(encoding="utf-8", errors="replace").strip()
    info[k] = {"row": r, "words": len(txt.split()), "empty": not txt}
    by_lec[r["lecture"]].append(k)
for l in by_lec:
    by_lec[l].sort(key=lambda k: num(k[1]))
# position tertile within the FULL lecture (by slide order)
tert = {}
for l, ks in by_lec.items():
    n = len(ks)
    for i, k in enumerate(ks):
        tert[k] = ["early", "middle", "late"][min(2, 3 * i // n)]
edge = sorted(k for k in info if info[k]["empty"])
elig = {l: [k for k in ks if k not in audit and not info[k]["empty"]] for l, ks in by_lec.items()}
N = sum(len(v) for v in elig.values())
lecs = sorted(elig, key=num)
# allocation: floor 3, then largest remainder on the rest
alloc = {l: 3 for l in lecs}
rest = 100 - sum(alloc.values())
quota = {l: rest * len(elig[l]) / N for l in lecs}
for l in lecs:
    alloc[l] += int(quota[l])
rem = 100 - sum(alloc.values())
for l in sorted(lecs, key=lambda l: (-(quota[l] - int(quota[l])), num(l)))[:rem]:
    alloc[l] += 1
assert sum(alloc.values()) == 100
rng = random.Random(SEED)
chosen = defaultdict(list)
for k in a3:
    assert k in elig[k[0]], k
    chosen[k[0]].append((k, "A3_core_seed20261124"))
for l in lecs:
    need = alloc[l] - len(chosen[l])
    assert need >= 0, l
    pool = {t: [k for k in elig[l] if tert[k] == t and k not in [c for c, _ in chosen[l]]] for t in ("early", "middle", "late")}
    for t in pool:
        rng.shuffle(pool[t])
    while need > 0:
        have = Counter(tert[c] for c, _ in chosen[l])
        order = sorted(("early", "middle", "late"), key=lambda t: (have[t], rng.random()))  # v2: random tie-break
        for t in order:
            if pool[t]:
                chosen[l].append((pool[t].pop(), f"stratified_fill_seed{SEED}")); need -= 1
                break
out = []
codes = random.Random(SEED + 1)
idx = 0
for l in lecs:
    for k, src in sorted(chosen[l], key=lambda x: num(x[0][1])):
        idx += 1
        r = info[k]["row"]
        out.append({"h100_id": f"H{idx:03d}", "anon_slide_code": "S" + "".join(codes.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6)),
                    "lecture": l, "slide_id": k[1], "slide_number": num(k[1]), "lecture_size": len(by_lec[l]),
                    "position_tertile": tert[k], "transcript_words": info[k]["words"], "selection_source": src,
                    "lecture_eligible_n": len(elig[l]), "lecture_sampled_n": alloc[l],
                    "design_weight": round(len(elig[l]) / alloc[l], 6),
                    "image_path": r["image_path"], "text_path": r["text_path"],
                    "image_sha256": sha(r["image_path"]), "text_sha256": sha(r["text_path"])})
assert len(out) == 100 and len({(o["lecture"], o["slide_id"]) for o in out}) == 100
assert len({o["anon_slide_code"] for o in out}) == 100
assert not any((o["lecture"], o["slide_id"]) in audit for o in out)
(S / "manifests").mkdir(exist_ok=True)
p = S / "manifests/HUMAN100_FROZEN_MANIFEST.csv"
with open(p, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
with open(S / "manifests/HUMAN100_EDGE_CASES_EMPTY_TRANSCRIPTS.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["lecture", "slide_id", "reason"])
    for k in edge:
        w.writerow([k[0], k[1], "empty transcript file (0 bytes of text); excluded from primary paired evaluation"])
# selection manifest in runner format (for batches B and E)
with open(S / "manifests/HUMAN100_runner_selection.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
    for o in out:
        w.writerow(info[(o["lecture"], o["slide_id"])]["row"])
summ = {"frozen_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "seed_fill": SEED, "seed_codes": SEED + 1, "eligible_total": N, "allocation": alloc,
        "position_tertiles": dict(Counter(o["position_tertile"] for o in out)),
        "selection_source": dict(Counter(o["selection_source"] for o in out)),
        "lectures_covered": len({o["lecture"] for o in out}),
        "transcript_words_min_median_max": [min(o["transcript_words"] for o in out), sorted(o["transcript_words"] for o in out)[50], max(o["transcript_words"] for o in out)],
        "manifest_sha256": sha(p), "runner_selection_sha256": sha(S / "manifests/HUMAN100_runner_selection.csv"),
        "model_outputs_read": False}
(S / "manifests/HUMAN100_FREEZE_SUMMARY.json").write_text(json.dumps(summ, indent=2) + "\n")
print(json.dumps(summ, indent=1))
