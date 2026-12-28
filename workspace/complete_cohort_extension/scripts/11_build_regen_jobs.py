"""Build the job lists consumed by 10_regenerate.py (the stored jobs_*.json are left unchanged as run evidence).

  generation/regen_jobs_canary.json         the 59-condition canary (5 Pilot-100 slides), reference = original records
  generation/regen_jobs_lecture20.json      the 41 Lecture 20 jobs, reference = the Lecture 20 records generated 2026-12-21
  generation/regen_jobs_repeatability.json  P6 matched final-budget repeatability (InternVL, Gemma; Pilot-100; 2 sessions)

Each job keeps the ORIGINAL interpreter, script and arguments; only the output location becomes the placeholder @@OUT@@
(10_regenerate.py substitutes a directory below a new, empty --out-root).

Reference mapping: four original run files are released only as task-filtered parts of the merged files
experiment_v3_main/results/final_task_specific/merged/<model>.jsonl. Those merged parts were verified to be
whole-record identical to the run files (3,186/3,186 records each; logs/11_merged_equivalence.json), so the
references point to the merged file plus a task filter. The same job files therefore work in the private study tree
and in the public release workspace.
"""
import json
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
PKG = Path(__file__).resolve().parents[1]
GEN = PKG / "generation"
FTS = AV / "experiment_v3_main/results/final_task_specific"
PILOT = AV / "experiment_v3_main/manifests/pilot100_manifest.csv"
FROZEN = AV / "experiment_v3_main/manifests/milu1062_manifest.csv"
MERGED = {
    str(FTS / "stageB_internvl3_14b_P0_relations1024/records.jsonl"): (str(FTS / "merged/InternVL3-14B.jsonl"), "triples"),
    str(FTS / "stageB_gemma4_31b_P0_relations1024/records.jsonl"): (str(FTS / "merged/Gemma-4-31B.jsonl"), "triples"),
    str(FTS / "stageE_qwen3vl_32b_P0_concepts512/records.jsonl"): (str(FTS / "merged/Qwen3-VL-32B-Instruct.jsonl"), "concepts"),
    str(FTS / "stageE_qwen3vl_32b_P0_relations1024/records.jsonl"): (str(FTS / "merged/Qwen3-VL-32B-Instruct.jsonl"), "triples"),
}


def ref_of(path):
    p, t = MERGED.get(str(path), (str(path), None))
    return [{"path": p, "task": t}]


def convert(j, reference, selection=None, manifest=None, name=None, gpu=None):
    args = list(j["args"])
    flag = "--output-root" if j["runner"] == "v2" else "--output-dir"
    i = args.index(flag)
    args[i + 1] = "@@OUT@@"
    if selection:
        args[args.index("--selection-manifest") + 1] = str(selection)
    if manifest:
        args[args.index("--manifest") + 1] = str(manifest)
    sel = args[args.index("--selection-manifest") + 1]
    n_sel = sum(1 for _ in open(sel)) - 1
    return {"name": name or j["name"], "model": j["model"], "condition": j["condition"], "runner": j["runner"],
            "python": j["python"], "script": j["script"], "args": args, "modes": j["modes"], "tasks": j["tasks"],
            "v2_phase": "full1062" if j["runner"] == "v2" else None, "selection_manifest": sel,
            "n_expected": n_sel * len(j["modes"]) * len(j["tasks"]), "gpu": j["gpu"] if gpu is None else gpu,
            "reference": reference}


eq = {}
for stage, (merged, task) in MERGED.items():
    rd = lambda p: {(r["lecture"], r["slide_id"], r["mode"], r["task"]): r for r in map(json.loads, open(p)) if r}
    S, M = rd(stage), {k: v for k, v in rd(merged).items() if k[3] == task}
    eq[stage] = {"merged": merged, "task": task, "n_stage": len(S), "n_merged_task": len(M), "same_keys": set(S) == set(M),
                 "whole_record_identical": sum(M.get(k) == v for k, v in S.items())}
    assert eq[stage]["same_keys"] and eq[stage]["whole_record_identical"] == len(S)
json.dump(eq, open(PKG / "logs/11_merged_equivalence.json", "w"), indent=1)

canary = [convert(j, ref_of(j["original_records"])) for j in json.load(open(GEN / "jobs_canary.json"))]
l20 = [convert(j, [{"path": j["records_path"], "task": None}]) for j in json.load(open(GEN / "jobs_lecture20.json"))]

# P6: matched final-budget repeatability for InternVL3-14B and Gemma-4-31B on the frozen Pilot-100 subset.
# Final configurations: concepts = P0 512 (v2 runner; the same invocation also yields P0 relations at 512),
# relations = P0 1,024 (v3 runner). All three evidence configurations (MM, TX, IMG). Two new sessions, each its own
# process and model load on its own GPU; the August 2026 full-cohort records are session 0.
rep = []
gpus = {("InternVL3-14B", "S1"): (0, 0), ("InternVL3-14B", "S2"): (1, 1),
        ("Gemma-4-31B", "S1"): (2, 3), ("Gemma-4-31B", "S2"): (4, 5)}
for j in json.load(open(GEN / "jobs_lecture20.json")):
    if j["model"] in ("InternVL3-14B", "Gemma-4-31B") and j["condition"] in ("v2_full1062_P0_512", "final_P0_rel1024"):
        for sess in ("S1", "S2"):
            g2, g3 = gpus[(j["model"], sess)]
            rep.append(convert(j, ref_of(j["original_records"]), selection=PILOT, manifest=FROZEN,
                               name=f"{j['name']}__REPEAT_{sess}", gpu=g2 if j["runner"] == "v2" else g3))
assert len(rep) == 8 and sum(r["n_expected"] for r in rep) == 2 * 2 * (600 + 300)
for kind, js in (("canary", canary), ("lecture20", l20), ("repeatability", rep)):
    json.dump(js, open(GEN / f"regen_jobs_{kind}.json", "w"), indent=1)
    print(kind, len(js), "jobs", sum(j["n_expected"] for j in js), "generations")
