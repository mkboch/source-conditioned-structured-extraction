#!/usr/bin/env python3
"""Download both encoders at their pinned commits (ANALYSIS_PLAN.md section 3) into $SEMANTIC_WORK/hf/<name>, without the
ONNX/OpenVINO exports, and record the SHA-256 of every downloaded file in analysis/semantic/ENCODERS.json."""
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

out = {}
for name, (repo, rev) in S.ENCODERS.items():
    info = HfApi().model_info(repo, revision=rev)
    assert info.sha == rev, (repo, info.sha)
    d = Path(snapshot_download(repo, revision=rev, local_dir=S.WORK / "hf" / name,
                               ignore_patterns=["onnx/*", "openvino/*", "*.onnx", "pytorch_model.bin", "train_script.py"]))
    files = {str(f.relative_to(d)): hashlib.sha256(f.read_bytes()).hexdigest()
             for f in sorted(d.rglob("*")) if f.is_file() and ".cache" not in f.parts}
    out[name] = {"repo": repo, "revision": rev, "license": (info.card_data or {}).get("license"), "files_sha256": files}
    print(name, repo, rev, len(files), "files")
(S.HERE / "ENCODERS.json").write_text(json.dumps(out, indent=1) + "\n")
