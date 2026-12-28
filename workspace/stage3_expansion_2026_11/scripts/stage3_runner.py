"""Stage-3 wrapper around the FROZEN experiment_v3_main/code/v3_runner.py (loaded, not copied, not edited).

Adds exactly one thing: it records the FULLY RESOLVED HF GenerationConfig actually used by generate()
(after merging the passed kwargs with the checkpoint/library defaults) into
<output-dir>/RESOLVED_GENERATION_CONFIG.jsonl - the first call and every call whose resolved
config differs from the previous one. Generation behaviour is unchanged (the hook only reads).
Run with PYTHONDONTWRITEBYTECODE=1 so no bytecode is written into the frozen code tree.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1", "set PYTHONDONTWRITEBYTECODE=1"
sys.dont_write_bytecode = True
FROZEN = Path("@@MILU_ROOT@@/experiment_v3_main/code/v3_runner.py")
out_dir = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
LOG = out_dir / "RESOLVED_GENERATION_CONFIG.jsonl"

from transformers.generation.utils import GenerationMixin  # noqa: E402
import transformers  # noqa: E402

_orig = GenerationMixin._prepare_generation_config
_state = {"last": None, "calls": 0}
KEYS = ["do_sample", "temperature", "top_p", "top_k", "min_p", "typical_p", "repetition_penalty",
        "no_repeat_ngram_size", "num_beams", "max_new_tokens", "max_length", "eos_token_id", "pad_token_id"]


def _hook(self, *a, **k):
    res = _orig(self, *a, **k)
    cfg = res[0] if isinstance(res, tuple) else res
    snap = {key: getattr(cfg, key, None) for key in KEYS}
    _state["calls"] += 1
    if snap != _state["last"]:
        with LOG.open("a") as fh:
            fh.write(json.dumps({"call_index": _state["calls"], "model_class": type(self).__name__,
                                 "transformers": transformers.__version__, "resolved": snap}, default=str) + "\n")
        _state["last"] = snap
    return res


GenerationMixin._prepare_generation_config = _hook
spec = importlib.util.spec_from_file_location("frozen_v3_runner", FROZEN)
mod = importlib.util.module_from_spec(spec)
sys.modules["frozen_v3_runner"] = mod
spec.loader.exec_module(mod)
sys.argv = [str(FROZEN)] + sys.argv[1:]
rc = mod.main()
with LOG.open("a") as fh:
    fh.write(json.dumps({"final_generate_calls": _state["calls"]}) + "\n")
sys.exit(rc)
