import json, sys
SP = "/private/tmp/claude-501/s/141389470887/scratchpad/"
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})
bench = open(SP + "bench_multi.py").read().split("\n", 1)[1]

md("""
# H100 peak test: Gemma 4 26B-A4B decision adapter, vLLM

One test: the fastest setup from the A100 runs (**options first, shared prefix aligned to 128-token blocks**, prefix caching on, LoRA on) at **1, 5 and 20 questions per message**, in **bf16** and **FP8** weights.

**Before running**, upload the adapter to this machine (JupyterLab file browser → upload, or `scp`):
- from Google Drive `My Drive/decider-26b-a4b`: the **`best`** folder and **`demo_train.jsonl`**, **`demo_dev.jsonl`** (zips are fine; Drive zips folders on download).

Then *Run all*. ~20 min: install ~3 min, model download ~5 min (48 GB), two engine starts ~3 min each, runs ~1 min each.

**A100 80 GB result (bf16)** to compare against:

| Questions per message | Messages/s | Questions/s | GPU util | p50 / p90 per message |
|---|---|---|---|---|
| 1 (26 options, 1,146 tokens) | 454.4 | 454.4 | 62% | 27.9 / 30.4 ms |
| 5 (1,742 tokens) | 109.4 | 547.0 | 72% | 55.4 / 60.4 ms |
| 20 (91 options, 3,456 tokens) | 24.9 | 498.1 | 64% | 74.5 / 170.9 ms |

FP8 here is speed only: FP8 accuracy is not measured by this test.
""")

md("## 1. Machine and Python environment\nvLLM goes into its own Python 3.12 environment (`~/vllm-env`, made with `uv`), so the system's preinstalled torch is not touched.")
code("""
import os, subprocess, shutil
HOME = os.path.expanduser("~")
ENV, PY = f"{HOME}/vllm-env", f"{HOME}/vllm-env/bin/python"
DATA = f"{HOME}/decider"                         # adapter/ + demo_*.jsonl end up here
sh = lambda c: print(subprocess.run(c, shell=True, capture_output=True, text=True, executable="/bin/bash").stdout)
sh("nvidia-smi --query-gpu=name,memory.total,power.limit,driver_version --format=csv")
sh("lscpu | grep -E 'Model name|^CPU\\\\(s\\\\)'")
print(f"free disk {shutil.disk_usage(HOME).free / 2**40:.1f} TiB")
""")
code("""
!python3 -m pip install -q --user uv 2>/dev/null || python3 -m pip install -q --user --break-system-packages uv
!~/.local/bin/uv venv -q --python 3.12 ~/vllm-env
!~/.local/bin/uv pip install -q --python ~/vllm-env/bin/python "vllm==0.35.0" nvidia-ml-py
sh(f"{PY} -c 'import vllm, torch; print(\\"vllm\\", vllm.__version__, \\"| torch\\", torch.__version__, \\"| GPU\\", torch.cuda.get_device_name(0))'")
""")

md("## 2. Adapter and data\nFinds the uploaded files anywhere under the home folder (unzipping first), copies them to `~/decider`, and rewrites `target_modules` in that copy to the plain list vLLM expects.")
code("""
import glob, json, zipfile
for z in glob.glob(f"{HOME}/**/*.zip", recursive=True):
    with zipfile.ZipFile(z) as f:
        if any(n.endswith(("adapter_model.safetensors", ".jsonl")) for n in f.namelist()):
            f.extractall(f"{HOME}/uploads"); print("unzipped", z)
def find(name):
    hits = [p for p in glob.glob(f"{HOME}/**/{name}", recursive=True) if "/vllm-env/" not in p and not p.startswith(DATA)]
    hits.sort(key=lambda p: ("/best/" not in p, len(p)))          # prefer best/ over last/
    if not hits: raise FileNotFoundError(f"{name} not found under {HOME}: upload it first (see the top)")
    return hits[0]
os.makedirs(DATA, exist_ok=True)
shutil.copytree(os.path.dirname(find("adapter_model.safetensors")), f"{DATA}/adapter", dirs_exist_ok=True)
for f in ("demo_train.jsonl", "demo_dev.jsonl"):
    shutil.copy(find(f), DATA)
cfg = json.load(open(f"{DATA}/adapter/adapter_config.json"))
cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
json.dump(cfg, open(f"{DATA}/adapter/adapter_config.json", "w"), indent=1)
print(sorted(os.listdir(DATA)), f"adapter {os.path.getsize(f'{DATA}/adapter/adapter_model.safetensors') / 2**20:.1f} MB")
""")

md("## 3. Hugging Face token and model download (~48 GB)")
code("""
import getpass
if not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = getpass.getpass("Hugging Face token (needs access to google/gemma-4-26B-A4B-it): ")
sh(f"{PY} -c 'from huggingface_hub import snapshot_download as d; print(d(\\"google/gemma-4-26B-A4B-it\\", allow_patterns=[\\"*.json\\", \\"*.safetensors\\", \\"*.jinja\\", \\"tokenizer*\\"]))' 2>&1 | tail -1")
""")

md("## 4. Benchmark script\nSame script as the A100 run (`bench_multi.py`), with `--quant fp8` added.")
code("%%writefile bench_multi.py\n" + bench)

md("## 5. Peak test: bf16, then FP8")
code("""
import re, datetime
KEEP = re.compile(r"^(k=|prompt tokens|====)")
with open(f"{DATA}/h100_results.txt", "a") as log:
    for quant in ("none", "fp8"):
        cmd = f"DECIDER_DIR={DATA} {PY} bench_multi.py --quant {quant} --ks 1,5,20 --layouts aligned"
        log.write(f"\\n# {datetime.datetime.now():%Y-%m-%d %H:%M} | {cmd}\\n")
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail = []
        for line in p.stdout:
            tail = (tail + [line])[-40:]
            if KEEP.match(line):
                print(line, end="", flush=True); log.write(line)
        if p.wait():
            print("".join(tail)); log.write("".join(tail)); print(f"FAILED: {cmd}")
print(f"\\nsaved to {DATA}/h100_results.txt")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print(sys.argv[1], len(cells), "cells")
