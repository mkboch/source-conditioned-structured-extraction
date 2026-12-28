"""Lecture 20 recovery and dataset compatibility check (CPU only, read-only w.r.t. all existing records).

Inputs
  * frozen manifest  experiment_v2/manifests/milu1062_manifest.csv (sha256 818bfc29...1e3e; NOT modified)
  * published MEDI-SLATE tree listing at commit 30a7e5b0677e95421e4ff56d13ed9a75ac9e4008
    (supporting/MEDI_SLATE_TREE_30a7e5b0.json, fetched from the GitHub API)
  * the 55 Lecture 20 image/transcript pairs downloaded from that commit into
    @@MILU_ROOT@@/MEDI_SLATE_PUBLISHED_LECTURE20/Lecture20 (read-only)

Outputs
  * DATASET_COMPATIBILITY_CHECK.csv  one row per (slide, file kind) for all 1,117 slides
  * EXPANDED_MANIFEST.csv            1,062 original rows copied verbatim + 55 Lecture 20 rows
  * supporting/LECTURE20_SELECTION_MANIFEST.csv   the 55 new rows only (runner --selection-manifest)
  * logs/01_lecture20_recovery.json

Compatibility is tested at two levels:
  (1) bytes: git blob SHA-1 of each local file vs the published blob;
  (2) model input: the frozen runners read transcripts with open(..., encoding="utf-8", errors="replace")
      (universal newlines) and build_prompt() applies .strip(); we apply exactly that read to the local
      bytes and to the published bytes and compare the resulting strings.
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image

AV = Path("@@MILU_ROOT@@")
OUT = Path(__file__).resolve().parents[1]
MANIFEST = AV / "experiment_v2/manifests/milu1062_manifest.csv"
MANIFEST_SHA = "818bfc2900b6da99604499a55c2a294988ee8ee66a251a4ce3675dd41bed1e3e"
L20 = AV / "MEDI_SLATE_PUBLISHED_LECTURE20/Lecture20"
COMMIT = "30a7e5b0677e95421e4ff56d13ed9a75ac9e4008"
REPO = "https://github.com/ANONYMIZED-OWNER/MEDI-SLATE"

sha256 = lambda b: hashlib.sha256(b).hexdigest()
blob = lambda b: hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def runner_text(b: bytes) -> str:
    """Exactly what run_structured_extraction_v2.read_text() + build_prompt()'s .strip() yields."""
    return io.TextIOWrapper(io.BytesIO(b), encoding="utf-8", errors="replace").read().strip()


assert sha256(MANIFEST.read_bytes()) == MANIFEST_SHA, "frozen manifest changed"
tree = {t["path"]: t["sha"] for t in json.load(open(OUT / "supporting/MEDI_SLATE_TREE_30a7e5b0.json"))["tree"]
        if t["type"] == "blob"}

rows, comp = list(csv.DictReader(open(MANIFEST, newline=""))), []
summary = {"image_identical_bytes": 0, "text_identical_bytes": 0, "text_identical_after_crlf_to_lf": 0,
           "text_other_difference": 0, "text_runner_input_identical": 0, "missing_in_release": 0}
for r in rows:
    L = r["lecture"].replace("Lecture", "")
    for kind, col, hcol, ext in (("image", "image_path", "image_sha256", "JPG"), ("text", "text_path", "text_sha256", "txt")):
        pub = f"Lectures/Lecture {L}/{'Images' if kind == 'image' else 'Texts'}/{r['slide_id']}.{ext}"
        b = Path(r[col]).read_bytes()
        assert sha256(b) == r[hcol], f"local file drifted from frozen manifest: {r[col]}"
        rec = {"lecture": r["lecture"], "slide_id": r["slide_id"], "file_kind": kind, "cohort": "MILU-1062 (original)",
               "local_sha256": r[hcol], "local_crlf": (b"\r\n" in b) if kind == "text" else "",
               "published_path": pub, "published_git_blob_sha1": tree.get(pub, ""), "published_sha256": ""}
        if pub not in tree:
            rec["status"] = "MISSING_IN_RELEASE"; summary["missing_in_release"] += 1
        elif blob(b) == tree[pub]:
            rec["status"] = "identical_bytes"; rec["published_sha256"] = r[hcol]
            summary[f"{kind}_identical_bytes"] += 1
            if kind == "text":
                summary["text_runner_input_identical"] += 1
        elif kind == "text" and blob(b.replace(b"\r\n", b"\n")) == tree[pub]:
            pb = b.replace(b"\r\n", b"\n")
            rec["status"] = "identical_after_CRLF_to_LF"; rec["published_sha256"] = sha256(pb)
            summary["text_identical_after_crlf_to_lf"] += 1
            if runner_text(b) == runner_text(pb):
                summary["text_runner_input_identical"] += 1
        else:
            rec["status"] = "DIFFERENT"; summary[f"{kind}_other_difference" if kind == "text" else "image_other"] = 1
        rec["model_input_equivalent"] = rec["status"] in ("identical_bytes", "identical_after_CRLF_to_LF")
        comp.append(rec)

new_rows, l20 = [], {"image_blob_match": 0, "text_blob_match": 0, "empty_transcripts": [], "image_sizes": {}}
for i in range(1, 56):
    sid = f"Slide{i}"
    ip, tp = L20 / "Images" / f"{sid}.JPG", L20 / "Texts" / f"{sid}.txt"
    ib, tb = ip.read_bytes(), tp.read_bytes()
    for kind, b, pub in (("image", ib, f"Lectures/Lecture 20/Images/{sid}.JPG"), ("text", tb, f"Lectures/Lecture 20/Texts/{sid}.txt")):
        assert blob(b) == tree[pub], f"download does not match published blob: {pub}"
        l20[f"{kind}_blob_match"] += 1
        comp.append({"lecture": "Lecture20", "slide_id": sid, "file_kind": kind, "cohort": "Lecture 20 (recovered)",
                     "local_sha256": sha256(b), "local_crlf": (b"\r\n" in b) if kind == "text" else "",
                     "published_path": pub, "published_git_blob_sha1": tree[pub], "published_sha256": sha256(b),
                     "status": "downloaded_from_release_blob_verified", "model_input_equivalent": "n/a (no earlier local copy)"})
    im = Image.open(ip); im.verify(); im = Image.open(ip)
    l20["image_sizes"][f"{im.size[0]}x{im.size[1]} {im.mode}"] = l20["image_sizes"].get(f"{im.size[0]}x{im.size[1]} {im.mode}", 0) + 1
    tb.decode("utf-8")
    if not runner_text(tb):
        l20["empty_transcripts"].append(sid)
    new_rows.append({"lecture": "Lecture20", "slide_id": sid, "image_path": str(ip), "text_path": str(tp),
                     "image_sha256": sha256(ib), "text_sha256": sha256(tb)})

fields = list(rows[0].keys())
assert fields == ["lecture", "slide_id", "image_path", "text_path", "image_sha256", "text_sha256"]
for path, data in ((OUT / "EXPANDED_MANIFEST.csv", rows + new_rows), (OUT / "supporting/LECTURE20_SELECTION_MANIFEST.csv", new_rows)):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(data)
with open(OUT / "DATASET_COMPATIBILITY_CHECK.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(comp[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(comp)

# the expanded manifest must reproduce the frozen manifest's rows exactly, in order
exp = list(csv.DictReader(open(OUT / "EXPANDED_MANIFEST.csv", newline="")))
assert exp[:1062] == rows and len(exp) == 1117 and len({(r["lecture"], r["slide_id"]) for r in exp}) == 1117
assert len({r["lecture"] for r in exp}) == 23
empty_orig = [f"{r['lecture']}/{r['slide_id']}" for r in rows if not runner_text(Path(r["text_path"]).read_bytes())]

log = {"repository": REPO, "commit": COMMIT, "frozen_manifest_sha256": MANIFEST_SHA,
       "expanded_manifest_sha256": sha256((OUT / "EXPANDED_MANIFEST.csv").read_bytes()),
       "lecture20_selection_manifest_sha256": sha256((OUT / "supporting/LECTURE20_SELECTION_MANIFEST.csv").read_bytes()),
       "original_1062": summary, "lecture20": l20, "empty_transcripts_in_original_1062": empty_orig,
       "expanded_rows": len(exp), "expanded_lectures": 23}
json.dump(log, open(OUT / "logs/01_lecture20_recovery.json", "w"), indent=1)
print(json.dumps(log, indent=1))
