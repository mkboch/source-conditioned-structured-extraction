#!/usr/bin/env python3
"""Embed the vocabulary with one encoder (run with the encoder interpreter, which has sentence-transformers).

    SEMANTIC_WORK=... python 03_embed.py ENCODER_NAME

Loads the snapshot downloaded by 02 (the repository's own module, pooling and max-sequence-length configuration),
encodes with normalize_embeddings=True, float32, batch size 256, no instruction prefix, and writes
$SEMANTIC_WORK/embeddings/<name>/{vocab.json, embeddings.npy, meta.json} (private)."""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sentence_transformers
import torch
import transformers
from sentence_transformers import SentenceTransformer

ENC = {"mpnet": ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130"),
       "bge": ("BAAI/bge-large-en-v1.5", "d4aa6901d3a41ba39fb536a557fa166f842b0e09")}  # = semlib.ENCODERS
name = sys.argv[1]
WORK = Path(os.environ["SEMANTIC_WORK"])
vocab = json.loads((WORK / "embeddings/vocab.json").read_text())
t0 = time.time()
model = SentenceTransformer(str(WORK / "hf" / name), device="cuda")
X = model.encode(vocab, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
assert X.dtype == np.float32 and X.shape[0] == len(vocab) and np.isfinite(X).all()
d = WORK / "embeddings" / name
d.mkdir(parents=True, exist_ok=True)
np.save(d / "embeddings.npy", X)
(d / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
meta = {"repo": ENC[name][0], "revision": ENC[name][1], "n_strings": len(vocab), "dim": int(X.shape[1]),
        "max_seq_length": model.max_seq_length, "modules": [type(m).__name__ for m in model],
        "pooling": {k: v for k, v in model[1].get_config_dict().items() if v} if len(model) > 1 else None,
        "seconds": round(time.time() - t0, 1), "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
        "numpy": np.__version__, "device": torch.cuda.get_device_name(0), "dtype": "float32", "batch_size": 256,
        "normalize_embeddings": True, "instruction_prefix": None}
(d / "meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
