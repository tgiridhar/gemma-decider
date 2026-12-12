# vLLM benchmark for the Gemma 4 26B-A4B decision adapter.
#   check:   scores the held-out rows and compares accuracy / NLL with the notebook (same prompts, same readout)
#   offline: pushes N unique routing prompts through the engine at once -> the throughput ceiling
import argparse, json, math, os, random, string, threading, time
import pynvml

# ---- GPU monitor: samples utilization and memory every 100 ms; phases are reported separately ----
pynvml.nvmlInit()
_gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
_samples, _stop = [], threading.Event()
def _sample():
    while not _stop.is_set():
        u = pynvml.nvmlDeviceGetUtilizationRates(_gpu)
        m = pynvml.nvmlDeviceGetMemoryInfo(_gpu)
        _samples.append((time.perf_counter(), u.gpu, m.used / 2**30))
        time.sleep(0.1)
threading.Thread(target=_sample, daemon=True).start()
_t_start = time.perf_counter()

def gpu_report(name, t0, t1):
    xs = [s for s in _samples if t0 <= s[0] <= t1]
    if not xs:
        print(f"   GPU [{name}]: no samples"); return
    util = sorted(s[1] for s in xs)
    print(f"   GPU [{name}] {t1 - t0:6.1f} s: utilization mean {sum(util) / len(util):5.1f}%  median {util[len(util) // 2]:3d}%  "
          f"max {util[-1]:3d}%  | memory peak {max(s[2] for s in xs):.1f} GB  ({len(xs)} samples)", flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/content/decider/demo_dev.jsonl")
ap.add_argument("--train-data", default="/content/decider/demo_train.jsonl")
ap.add_argument("--adapter", default="/content/decider/adapter")
ap.add_argument("--no-lora", action="store_true")
ap.add_argument("--quant", default="none", choices=["none", "fp8"])
ap.add_argument("--prefix-cache", action="store_true")
ap.add_argument("--n", type=int, default=3000, help="routing prompts for the offline throughput run")
ap.add_argument("--task", default="banking77", help="rows used for the throughput run ('all' for every task)")
ap.add_argument("--max-num-seqs", type=int, default=256)
ap.add_argument("--max-batched-tokens", type=int, default=16384)
ap.add_argument("--skip-check", action="store_true")
ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
args = ap.parse_args()

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.lora.request import LoRARequest

MODEL_ID = args.model
LETTERS = string.ascii_uppercase
SYSTEM_PROMPT = ("You are a decision model. Read the state, then answer the question by choosing exactly one of the "
                 "listed options. Reply with the letter of that option.")
ANSWER_PREFIX = "Answer: ("

tok = AutoTokenizer.from_pretrained(MODEL_ID)
_S = "<<<USER_CONTENT>>>"
HEAD, TAIL = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": _S}],
                                     tokenize=False, add_generation_prompt=True).split(_S)


def render(state, instructions, texts):
    options = "\n".join(f"({LETTERS[i]}) {t}" for i, t in enumerate(texts))
    return HEAD + f"# State\n{state}\n\n# Question\n{instructions}\n\n# Options\n{options}" + TAIL + ANSWER_PREFIX


_probe = render("s", "q", ["a", "b"])
_pid = tok(_probe, add_special_tokens=False).input_ids
LETTER_IDS = []
for L in LETTERS:
    ids = tok(_probe + L, add_special_tokens=False).input_ids
    assert ids[:len(_pid)] == _pid and len(ids) == len(_pid) + 1
    LETTER_IDS.append(ids[-1])


def describe(v):
    if v in (None, ""):
        return ""
    if isinstance(v, dict):
        return "; ".join(f"{k}: {x}" for k, x in v.items() if x not in (None, ""))
    return str(v)


def build(row):
    # Same rendering as the notebook's build_question / build_target for the demo rows.
    q = row["question"]; qtype = q["type"]; instr = (q.get("instructions") or "").strip(); crit = q.get("criteria")
    if qtype == "choice":
        if isinstance(crit, dict):
            ids = list(crit); texts = [f"{i}: {describe(d)}" if describe(d) else str(i) for i, d in crit.items()]
        else:
            ids = list(crit); texts = [str(i) for i in ids]
        target = [1.0 if i == row["target"] else 0.0 for i in ids]
    elif qtype == "noul":
        crit = crit or {}
        y, n = describe(crit.get("true")), describe(crit.get("false"))
        texts = [f"Yes: {y}" if y else "Yes", f"No: {n}" if n else "No"]
        p = float(row["target"]); target = [p, 1 - p]
    else:
        texts = [f"Level {i}: {describe(c)}" for i, c in enumerate(crit)]
        target = [1.0 if i == int(row["target"]) else 0.0 for i in range(len(crit))]
    state = row["state"].strip() if isinstance(row["state"], str) else json.dumps(row["state"], ensure_ascii=False, indent=1)
    ids = tok(render(state, instr, texts), add_special_tokens=False).input_ids     # the template already has <bos>
    return {"task": row.get("task", "default"), "ids": ids, "n": len(texts), "target": target}


def load(path):
    with open(path) as f:
        return [build(json.loads(line)) for line in f if line.strip()]


llm = LLM(
    model=MODEL_ID, dtype="bfloat16", quantization=None if args.quant == "none" else args.quant,
    enable_lora=not args.no_lora, max_lora_rank=32, max_loras=1,
    max_model_len=2048, max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_batched_tokens,
    enable_prefix_caching=args.prefix_cache, gpu_memory_utilization=0.90,
    limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
    max_logprobs=26, logprobs_mode="processed_logprobs",
)
lora = None if args.no_lora else LoRARequest("decider", 1, args.adapter)
gpu_report("startup: load weights + compile", _t_start, time.perf_counter())


def params(n):
    # One token; only the letters in use are allowed, so the processed log-probs are a softmax over exactly those letters.
    return SamplingParams(max_tokens=1, temperature=1.0, top_p=1.0, logprobs=n, detokenize=False,
                          allowed_token_ids=LETTER_IDS[:n])


def run(rows):
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["ids"]) for r in rows], [params(r["n"]) for r in rows],
                        lora_request=lora, use_tqdm=False)
    probs = []
    for r, o in zip(rows, outs):
        lp = o.outputs[0].logprobs[0]
        p = [math.exp(lp[LETTER_IDS[i]].logprob) if LETTER_IDS[i] in lp else 0.0 for i in range(r["n"])]
        s = sum(p); probs.append([x / s for x in p])
    return probs


import torch
print(f"\n=== vLLM on {torch.cuda.get_device_name(0)} | lora={'off' if args.no_lora else 'on'} | weights={args.quant} | prefix cache={'on' if args.prefix_cache else 'off'} "
      f"| max_num_seqs={args.max_num_seqs} | max_batched_tokens={args.max_batched_tokens} ===", flush=True)

if not args.skip_check:
    dev = load(args.data)
    _t = time.perf_counter(); probs = run(dev); gpu_report("accuracy check, 1000 rows", _t, time.perf_counter())
    split = list(range(len(dev))); random.Random(42).shuffle(split)
    test = set(split[len(split) // 2:])            # the notebook's test half of the held-out rows

    def score(idx):
        acc = sum(max(range(dev[i]["n"]), key=probs[i].__getitem__) == max(range(dev[i]["n"]), key=dev[i]["target"].__getitem__) for i in idx) / len(idx)
        nll = -sum(sum(t * math.log(max(p, 1e-12)) for t, p in zip(dev[i]["target"], probs[i])) for i in idx) / len(idx)
        return acc, nll

    print("check against the notebook (test half; notebook 'trained' column: 87.0% acc, NLL 0.354)")
    for name, idx in [("all (test half)", sorted(test))] + [(t, sorted(i for i in test if dev[i]["task"] == t))
                                                           for t in sorted({r["task"] for r in dev})]:
        acc, nll = score(idx)
        print(f"   {name:18s} n={len(idx):4d}  acc {100 * acc:5.1f}%  nll {nll:.3f}")

# ---- throughput: unique prompts, all submitted at once ----
pool = load(args.train_data) + load(args.data)
if args.task != "all":
    pool = [r for r in pool if r["task"] == args.task]
random.Random(0).shuffle(pool)
rows = (pool * math.ceil(args.n / len(pool)))[:args.n]
run(rows[:64])                                       # warm-up
t0 = time.perf_counter()
run(rows)
dt = time.perf_counter() - t0
tokens = sum(len(r["ids"]) for r in rows)
gpu_report("throughput run", t0, t0 + dt)
print(f"throughput on {len(rows)} '{args.task}' prompts (mean {tokens / len(rows):.0f} tokens): "
      f"{len(rows) / dt:.1f} requests/s, {tokens / dt:,.0f} prompt tokens/s, {dt:.1f} s total", flush=True)
_stop.set()
