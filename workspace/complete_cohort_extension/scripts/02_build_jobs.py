"""Build the GPU job lists for (a) the reproducibility canary and (b) the Lecture 20 extension.

Every job re-uses the ORIGINAL producing code, interpreter and arguments of the 1,062-slide condition it
extends (taken verbatim from experiment_v3_main/configs/queue_*.txt, the Qwen axis-completion run headers,
and stage3_expansion_2026_11/manifests/STAGE3_GPU_JOB_MANIFEST.json). Only the slide selection
(--selection-manifest / --manifest) and the output location change. Stage-2 / Stage-4 jobs are restricted to
--tasks concepts because only their concept records enter the analyses (the per-record seed is
sha256(base_seed|lecture|slide|mode|task), so the concept records do not depend on whether relations were
generated in the same invocation).

Writes generation/jobs_canary.json and generation/jobs_lecture20.json.
"""
import csv
import json
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
PKG = Path(__file__).resolve().parents[1]
GEN = PKG / "generation"
V2, V3, S3 = AV / "experiment_v2", AV / "experiment_v3_main", AV / "stage3_expansion_2026_11"
BASE_PY = "@@BASE_PYTHON@@"
GEMMA_PY = str(V2 / ".venv_gemma4/bin/python")
FROZEN = V3 / "manifests/milu1062_manifest.csv"
EXPANDED = PKG / "EXPANDED_MANIFEST.csv"
L20SEL = PKG / "supporting/LECTURE20_SELECTION_MANIFEST.csv"
CANARY_SEL = GEN / "canary5_selection_manifest.csv"

IV = ("internvl", "OpenGVLab/InternVL3-14B", "419aa10d2db7da6c64382ad3124f79a60cec42aa", BASE_PY, "InternVL3-14B")
GM = ("gemma4", "google/gemma-4-31b-it", "145dc2508c480a64b47242f160d286cff94a2343", GEMMA_PY, "Gemma-4-31B")
QW = ("qwen3vl", "Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb", BASE_PY, "Qwen3-VL-32B-Instruct")
R, FTS, QAX = V3 / "results", V3 / "results/final_task_specific", V3 / "results/qwen_axis_completion_20260903"


def v3(model, cond, modes, tasks, prefix, tokens, original, sample_seed=None, runner="v3"):
    fam, mid, rev, py, mname = model
    args = ["--family", fam, "--model-id", mid, "--revision", rev, "--modes", modes, "--tasks", tasks,
            "--prompt-prefix", prefix, "--condition-name", cond, "--max-new-tokens", str(tokens)]
    if sample_seed:
        args += ["--do-sample", "--temperature", "0.7", "--top-p", "1.0", "--seed", str(sample_seed)]
    else:
        args += ["--seed", "20260815"]
    script = str(V3 / "code/v3_runner.py") if runner == "v3" else str(S3 / "scripts/stage3_runner.py")
    return dict(model=mname, condition=cond, runner=runner, python=py, script=script, args=args,
                modes=modes.split(","), tasks=tasks.split(","), original_records=str(original))


def v2(model, original):
    fam, mid, rev, py, mname = model
    script = V2 / ("code/run_structured_extraction_v2.py" if fam == "internvl" else "code/run_structured_extraction_gemma4_v2.py")
    return dict(model=mname, condition="v2_full1062_P0_512", runner="v2", python=py, script=str(script),
                args=["--model-id", mid, "--revision", rev, "--max-new-tokens", "512", "--seed", "20260815"],
                modes=["MM", "TX", "IMG"], tasks=["concepts", "triples"], original_records=str(original))


def jobs_for(model):
    fam, *_ , mname = model
    J = []
    if fam in ("internvl", "gemma4"):
        sh = "internvl3_14b" if fam == "internvl" else "gemma4_31b"
        J.append(v2(model, V2 / f"results_full1062_{sh}/full1062/records.jsonl"))
        J.append(v3(model, "final_P0_rel1024", "MM,TX,IMG", "triples", "v2", 1024, FTS / f"stageB_{sh}_P0_relations1024/records.jsonl"))
        for p in (1, 2):
            J.append(v3(model, f"p{p}_mm", "MM", "concepts", f"p{p}", 512, R / f"stage2_full1062/{sh}_p{p}_MM/records.jsonl"))
            J.append(v3(model, f"final_P{p}_rel1024", "MM", "triples", f"p{p}", 1024, FTS / f"stageC_{sh}_P{p}_relations1024_MM/records.jsonl"))
        for s in (20260821, 20260822, 20260823):
            J.append(v3(model, f"stoch_seed{s}", "MM", "concepts", "v2", 512, R / f"stage4_full1062/{sh}_seed{s}_MM/records.jsonl", s))
            J.append(v3(model, f"final_stoch_s{s}_rel1024", "MM", "triples", "v2", 1024, FTS / f"stageD_{sh}_seed{s}_relations1024_MM/records.jsonl", s))
    else:
        J.append(v3(model, "final_P0_con512", "MM,TX,IMG", "concepts", "v2", 512, FTS / "stageE_qwen3vl_32b_P0_concepts512/records.jsonl"))
        J.append(v3(model, "final_P0_rel1024", "MM,TX,IMG", "triples", "v2", 1024, FTS / "stageE_qwen3vl_32b_P0_relations1024/records.jsonl"))
        for task, tok, suf in (("concepts", 512, "concepts512_MM"), ("triples", 1024, "relations1024_MM")):
            for p in (1, 2):
                J.append(v3(model, f"qwen_P{p}_{suf}", "MM", task, f"p{p}", tok, QAX / f"qwen_P{p}_{suf}/records.jsonl"))
            for s in (20260821, 20260822, 20260823):
                J.append(v3(model, f"qwen_S{s}_{suf}", "MM", task, "v2", tok, QAX / f"qwen_S{s}_{suf}/records.jsonl", s))
            J.append(v3(model, f"qwen_P0_repeat_{suf}", "MM", task, "v2", tok, QAX / f"qwen_P0_repeat_{suf}/records.jsonl"))
        for m in ("MM", "TX", "IMG"):
            J.append(v3(model, f"A_qwen_rel512_{m}", m, "triples", "v2", 512, S3 / f"experiments/A_qwen512/{m}/records.jsonl", runner="stage3"))
    return J


ALL = jobs_for(IV) + jobs_for(GM) + jobs_for(QW)
assert len(ALL) == 12 + 12 + 17  # 41 invocations; v2 job = 6 conditions, P0 jobs = 3 -> 19 + 19 + 21 = 59 analysed conditions
assert sum(len(j["modes"]) * len(j["tasks"]) for j in ALL) == 59

# GPU allocation (balanced on the original per-generation timings; Qwen rerun after Qwen P0 on the same GPU)
def gpu_of(j):
    m, c = j["model"], j["condition"]
    if m == "InternVL3-14B":
        return 0
    if m == "Gemma-4-31B":
        return 1 if (j["runner"] == "v2" or c in ("final_P0_rel1024", "final_P1_rel1024", "final_P2_rel1024")) else 2
    if c.startswith("A_qwen_rel512") or c in ("final_P0_con512",) or ("concepts512" in c and ("_P1_" in c or "_P2_" in c or "repeat" in c)):
        return 3
    if c == "final_P0_rel1024" or ("relations1024" in c and ("_P1_" in c or "_P2_" in c or "repeat" in c)):
        return 4
    return 5


def materialise(kind):
    out = []
    for j in ALL:
        j = dict(j)
        tag = f"{j['model']}__{j['condition']}"
        if kind == "canary":
            # canary: same jobs on the first 5 Pilot-100 slides (as D-005.3); v3 jobs keep the frozen manifest
            sel, man = CANARY_SEL, FROZEN
            if j["runner"] in ("v3", "stage3") and len(j["modes"]) == 1 and j["condition"].startswith(("A_qwen_rel512_TX", "A_qwen_rel512_IMG")):
                continue  # one 512 mode suffices for the stage3 wrapper path
        else:
            sel, man = L20SEL, EXPANDED
        outdir = GEN / kind / tag
        if j["runner"] == "v2":
            j["args"] = ["--phase", "full1062", "--manifest", str(man), "--selection-manifest", str(sel),
                         "--output-root", str(outdir)] + j["args"]
            j["records_path"] = str(outdir / "full1062/records.jsonl")
        else:
            j["args"] = j["args"] + ["--selection-manifest", str(sel), "--manifest", str(man), "--output-dir", str(outdir)]
            j["records_path"] = str(outdir / "records.jsonl")
        j["n_slides"] = 5 if kind == "canary" else 55
        j["n_expected"] = j["n_slides"] * len(j["modes"]) * len(j["tasks"])
        j["gpu"] = gpu_of(j)
        j["name"] = tag
        out.append(j)
    return out


GEN.mkdir(exist_ok=True)
rows = list(csv.DictReader(open(V3 / "manifests/pilot100_manifest.csv", newline="")))[:5]
with open(CANARY_SEL, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
for kind in ("canary", "lecture20"):
    js = materialise(kind)
    json.dump(js, open(GEN / f"jobs_{kind}.json", "w"), indent=1)
    print(kind, len(js), "jobs,", sum(j["n_expected"] for j in js), "generations;",
          {g: sum(j["n_expected"] for j in js if j["gpu"] == g) for g in range(6)})
