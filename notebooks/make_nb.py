import json, sys
SP = "/private/tmp/claude-501/s/141389470887/scratchpad/"
cells = []
def md(src): cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)})
def code(src): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(True)})
def script(name): return open(SP + name).read()   # starts with %%writefile

md("""
# G4 (RTX PRO 6000 Blackwell) serving benchmark: Gemma 4 26B-A4B decision adapter

Re-runs the A100 serving tests from the training notebook on a **G4** runtime, in **bf16 and FP8**, using the LoRA adapter trained there.
Nothing is trained here: the adapter is read from Google Drive (`MyDrive/decider-26b-a4b/best`) and the base model is downloaded from Hugging Face.

**Before *Run all***
1. *Runtime → Change runtime type →* **G4 GPU**, High-RAM on.
2. **Mount Drive from the Files sidebar** (folder icon → *Mount Drive*). `drive.mount()` in a cell fails when the notebook is driven remotely.
3. A Hugging Face token with access to `google/gemma-4-26B-A4B-it` in Colab *Secrets* as **`HF_TOKEN`**.

**What runs** (every vLLM engine start takes ~2.5–4 min; the whole notebook ~45–60 min)

| Section | Test | Runs |
|---|---|---|
| 1 | Accuracy check vs the training notebook + throughput, 3,000 BANKING77 prompts (240 tokens, 16 options) | bf16 · FP8 · FP8 without LoRA |
| 2 | Prompt length (577 / 1,149 / 2,163 tokens) × order (state first vs options first) with prefix caching | bf16 · FP8 |
| 3 | 1 / 3 / 5 questions per message × 3 layouts, and 20 questions (best layout) | bf16 · FP8 |

Every result line is printed and appended to `MyDrive/decider-26b-a4b/g4_results/*.txt`.

**A100 80 GB reference (bf16, LoRA on)**

| Test | A100 result |
|---|---|
| Accuracy check (test half) | 86.4%, NLL 0.357 (notebook: 87.0%, 0.354) |
| 240-token prompts, state first | 100.0 req/s · no LoRA 110.1 req/s |
| 577 / 1,149 / 2,163 tokens, state first | 39.1 / 18.0 / 8.8 req/s |
| 577 / 1,149 / 2,163 tokens, options first + cache | 262.0 / 109.4 / 136.8 req/s |
| 1 question (26 options, 1,146 tokens), aligned | 454.4 msg/s · p50 27.9 ms · p90 30.4 ms |
| 5 questions, aligned | 109.4 msg/s · 547.0 q/s · p50 55.4 ms · p90 60.4 ms |
| 20 questions (91 options, 3,456 tokens), aligned | 24.9 msg/s · 498.1 q/s · p50 74.5 ms · p90 170.9 ms |

On the A100, state-first runs were **GPU-bound** (~100% util) and aligned options-first runs were **CPU-bound** (GPU 62–72%, ~2 ms of vLLM work per request). Expect the G4 to help the first group most (bf16 ~1.5×, FP8 ~2.5–3×) and the second group less, unless its CPU is faster.
""")

md("## 0. Settings")
code("""
MODEL_ID     = "google/gemma-4-26B-A4B-it"
VLLM_VERSION = "0.35.0"
DRIVE_DIR    = "/content/drive/MyDrive/decider-26b-a4b"    # written by the training notebook
RESULTS_DIR  = f"{DRIVE_DIR}/g4_results"
LOCAL_DIR    = "/content/decider"                          # adapter + data copied here
QUANTS       = ["none", "fp8"]                             # "none" = bf16 weights
""")

md("## 1. Hardware\nThe CPU matters as much as the GPU for the fastest (CPU-bound) configurations, so it is recorded too.")
code("""
import os, subprocess, shutil, psutil
q = "name,memory.total,compute_cap,power.limit,driver_version"
print(subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv"], capture_output=True, text=True).stdout)
cpu = [l for l in open("/proc/cpuinfo") if l.startswith("model name")]
print(f"CPU: {cpu[0].split(':', 1)[1].strip() if cpu else 'unknown'} x {os.cpu_count()} threads")
print(f"RAM {psutil.virtual_memory().total / 2**30:.0f} GB | free disk {shutil.disk_usage('/content').free / 2**30:.0f} GB")
name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout
if "RTX PRO 6000" not in name:
    print(f"WARNING: this runtime has {name.strip() or 'no GPU'}, not the G4's RTX PRO 6000. Change the runtime type.")
""")

md("## 2. Install vLLM\nvLLM brings its own torch and transformers. The pip warnings about cudf, cuml, numba or google-adk do not matter here. The benchmarks run as subprocesses, so no kernel restart is needed.")
code("""
%pip install -q "vllm==0.35.0"
import subprocess
print(subprocess.run("python -c 'import vllm, torch, transformers; print(\\"vllm\\", vllm.__version__, \\"| torch\\", torch.__version__, \\"| transformers\\", transformers.__version__, \\"| CUDA arch\\", torch.cuda.get_device_capability())'",
                     shell=True, capture_output=True, text=True).stdout)
""")

md("## 3. Adapter and data from Drive\nCopies `best/` (adapter + `decision_config.json`) and the demo data to local disk. vLLM matches LoRA modules by name, so the local copy's `target_modules` is rewritten from PEFT's regex to a plain list; the copy on Drive is not changed.")
code("""
import os, json, shutil
if not os.path.isdir("/content/drive/MyDrive"):
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        raise RuntimeError("Mount Drive from the Files sidebar (folder icon -> Mount Drive), then run this cell again.") from e
assert os.path.exists(f"{DRIVE_DIR}/best/adapter_model.safetensors"), f"No adapter in {DRIVE_DIR}/best: run the training notebook first."
os.makedirs(LOCAL_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
shutil.copytree(f"{DRIVE_DIR}/best", f"{LOCAL_DIR}/adapter", dirs_exist_ok=True)
for f in ("demo_dev.jsonl", "demo_train.jsonl"):
    shutil.copy(f"{DRIVE_DIR}/{f}", LOCAL_DIR)
cfg_path = f"{LOCAL_DIR}/adapter/adapter_config.json"
cfg = json.load(open(cfg_path))
cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
json.dump(cfg, open(cfg_path, "w"), indent=1)
dc = json.load(open(f"{LOCAL_DIR}/adapter/decision_config.json"))
print("adapter:", sorted(os.listdir(f"{LOCAL_DIR}/adapter")), f"{os.path.getsize(f'{LOCAL_DIR}/adapter/adapter_model.safetensors') / 2**20:.1f} MB")
print("decision_config:", {k: v for k, v in dc.items() if not isinstance(v, (list, dict)) or len(str(v)) < 200})
""")

md("## 4. Download the base model (~48 GB)\nDone once up front so the engine start-up times below do not include the download. The token is passed to the benchmark subprocesses through `HF_TOKEN`.")
code("""
import os, time
from google.colab import userdata
from huggingface_hub import snapshot_download
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
t = time.time()
path = snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"])
print(f"{path} in {time.time() - t:.0f} s")
""")

md("## 5. Benchmark scripts\nThe same scripts as the A100 runs in the training notebook (section 14), plus `--quant fp8` (weights quantized to FP8 while loading).")
code(script("bench.py"))
code(script("bench_prefix.py"))
code(script("bench_multi.py"))
code("""
# Runs one benchmark in a subprocess, prints the result lines as they come and appends them to RESULTS_DIR/<log>.txt.
import datetime, re, subprocess
KEEP = re.compile(r"^(===|====|target |k=|prompt tokens|throughput on|   GPU \\[|   (all|banking77|boolq|mnli|yelp)|check against)")
def run(cmd, log):
    with open(f"{RESULTS_DIR}/{log}.txt", "a") as f:
        f.write(f"\\n# {datetime.datetime.now():%Y-%m-%d %H:%M} | {cmd}\\n")
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail = []
        for line in p.stdout:
            tail = (tail + [line])[-40:]
            if KEEP.match(line) and "jit_monitor" not in line:
                print(line, end="", flush=True); f.write(line)
        p.wait()
        if p.returncode:
            f.write("".join(tail)); print("".join(tail))
            print(f"FAILED (exit {p.returncode}): {cmd}")
""")

md("""
## 6. Accuracy check and throughput (240-token prompts, 16 options)
Checks the adapter on the 1,000 held-out rows (test half compared with the training notebook's 87.0% / NLL 0.354), then pushes 3,000 unique BANKING77 prompts through at once. **The FP8 run's accuracy check shows what FP8 costs in quality.**
""")
code("""
run("python /content/bench.py --quant none", "1_check_throughput")
run("python /content/bench.py --quant fp8", "1_check_throughput")
run("python /content/bench.py --quant fp8 --skip-check --no-lora", "1_check_throughput")
""")

md("## 7. Prompt length × order with prefix caching (500 / 1,000 / 2,000-token targets)")
code("""
for q in QUANTS:
    run(f"python /content/bench_prefix.py --quant {q}", "2_prefix")
""")

md("## 8. Several questions per message (1 / 3 / 5 × three layouts, then 20 with the best layout)\nLatency is per message with its questions sent together, engine time without HTTP or other load.")
code("""
for q in QUANTS:
    run(f"python /content/bench_multi.py --quant {q} --ks 1,3,5", "3_multi")
    run(f"python /content/bench_multi.py --quant {q} --ks 20 --layouts aligned", "3_multi")
""")

md("## 9. All results\nEverything collected above, from the files on Drive. Compare with the A100 table at the top.")
code("""
import glob
for path in sorted(glob.glob(f"{RESULTS_DIR}/*.txt")):
    print(f"==================== {os.path.basename(path)} ====================")
    print(open(path).read())
from google.colab import drive
drive.flush_and_unmount()
print("Drive flushed")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = sys.argv[1]
json.dump(nb, open(out, "w"), indent=1)
print(out, len(cells), "cells")
