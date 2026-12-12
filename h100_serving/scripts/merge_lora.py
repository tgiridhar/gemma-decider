# Merge the decider LoRA into the base Gemma 4 26B-A4B weights: W += (alpha / r) * B @ A, computed in fp32.
# Writes a full checkpoint to ~/merged on local disk only (never to Drive).
import glob, json, os, shutil, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

S = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/*"))[0]
A_DIR, OUT = os.path.expanduser("~/decider/adapter"), os.path.expanduser("~/merged")
os.makedirs(OUT, exist_ok=True)
cfg = json.load(open(f"{A_DIR}/adapter_config.json"))
assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("fan_in_fan_out")
scale = cfg["lora_alpha"] / cfg["r"]

lora = {}
with safe_open(f"{A_DIR}/adapter_model.safetensors", "pt") as f:
    for k in f.keys():
        mod, ab = k.rsplit(".lora_", 1)
        lora.setdefault(mod.removeprefix("base_model.model.") + ".weight", {})[ab[0]] = f.get_tensor(k)
idx = json.load(open(f"{S}/model.safetensors.index.json"))["weight_map"]
missing = [k for k in lora if k not in idx]
assert not missing, f"adapter modules with no base weight: {missing[:5]}"
print(f"{len(lora)} LoRA modules, scale {scale}", flush=True)

done = 0
for shard in sorted({idx[k] for k in idx}):
    t = time.time()
    tensors = load_file(f"{S}/{shard}")
    for k in [k for k in tensors if k in lora]:
        W, A, B = tensors[k], lora[k]["A"], lora[k]["B"]
        assert W.shape == (B.shape[0], A.shape[1]), (k, W.shape, A.shape, B.shape)
        tensors[k] = (W.float() + scale * (B.float() @ A.float())).to(W.dtype)
        done += 1
    save_file(tensors, f"{OUT}/{shard}", metadata={"format": "pt"})
    print(f"{shard}: {time.time() - t:.0f} s", flush=True)
    del tensors
assert done == len(lora), (done, len(lora))
for f in os.listdir(S):
    if not f.endswith(".safetensors") and os.path.isfile(f"{S}/{f}"):
        shutil.copy(f"{S}/{f}", f"{OUT}/{f}")
print(f"merged {done} modules into {OUT}:", sorted(os.listdir(OUT)))
