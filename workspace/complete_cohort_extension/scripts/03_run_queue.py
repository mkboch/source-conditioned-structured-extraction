"""Run one GPU's share of a job list sequentially: python3 03_run_queue.py <jobs.json> <gpu>.

Each job is launched exactly as the original (same interpreter, script, arguments) with
CUDA_VISIBLE_DEVICES=<gpu> (one GPU per job, as originally), PYTHONDONTWRITEBYTECODE=1 and HF offline mode.
Logs go to generation/logs/<kind>/<job>.log; a queue log records start/end/return code.
"""
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

jobs_file, gpu = Path(sys.argv[1]), int(sys.argv[2])
kind = jobs_file.stem.replace("jobs_", "")
logdir = jobs_file.parent / "logs" / kind
logdir.mkdir(parents=True, exist_ok=True)
qlog = logdir / f"queue_gpu{gpu}.log"
env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
for j in json.load(open(jobs_file)):
    if j["gpu"] != gpu:
        continue
    cmd = [j["python"], j["script"]] + j["args"]
    with open(qlog, "a") as q:
        q.write(f"{now()} START {j['name']} :: {' '.join(cmd)}\n")
    with open(logdir / f"{j['name']}.log", "a") as lf:
        rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd="@@MILU_ROOT@@/experiment_v3_main")
    with open(qlog, "a") as q:
        q.write(f"{now()} END {j['name']} rc={rc}\n")
with open(qlog, "a") as q:
    q.write(f"{now()} QUEUE COMPLETE gpu{gpu}\n")
