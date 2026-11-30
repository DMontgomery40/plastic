# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=1.32"]
# ///
"""HF Jobs runner for Phase-0 24-Fact Sleep v2 Consolidation on `ttt_mlp_760m_chat_v1`."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time


def sh(cmd: str) -> None:
    print(f"+ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("PIP_BREAK_SYSTEM_PACKAGES", "1")
    src = os.environ["SRC_DIR"]
    out = os.environ.get("OUT_DIR", "/out")
    steps = os.environ.get("STEPS", "100")
    arms = os.environ.get("ARMS", "all")
    work = "/w"
    sh(f"cp -r {shlex.quote(src)} {work}")
    os.chdir(work)
    py = os.environ.get("PYBIN") or next(
        (c for c in ("/opt/conda/bin/python", "/usr/local/bin/python", "/usr/bin/python3") if os.path.exists(c)),
        sys.executable,
    )
    sh(f"{py} -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'")
    sh(f"{py} -m pip install -q 'transformers==5.17.0' 'datasets>=3' safetensors 'huggingface_hub>=1.32' numpy")
    dest = f"{out}/exp_v2_sleep_760m_{int(t0)}"
    os.makedirs(dest, exist_ok=True)
    env = f"PYTHONPATH={work} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    sh(f"{env} {py} -u -m experiments.exp_v2_sleep.run_760m_phase0 --device cuda --steps {shlex.quote(steps)} --arms {shlex.quote(arms)} --out {shlex.quote(dest)}")
    sh(f"ls -la {shlex.quote(dest)}")
    print(f"[job] done in {round(time.time() - t0)} s -> {dest}", flush=True)


if __name__ == "__main__":
    main()
