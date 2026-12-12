%%writefile /content/bench_prefix.py
# Throughput of routing prompts of ~500 / 1000 / 2000 tokens: a fixed menu of 26 intents with descriptions + one message.
# One vLLM engine with prefix caching on; for each length, state-first vs options-first prompt order.
# State-first shares only the system prompt (< one 128-token cache block), so it runs effectively uncached.
# Throughput only: the adapter was trained on state-first prompts with 16 options, so accuracy here is not meaningful.
import argparse, json, math, random, string, threading, time
import pynvml

pynvml.nvmlInit()
_gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
_samples, _stop = [], threading.Event()
def _sample():
    while not _stop.is_set():
        _samples.append((time.perf_counter(), pynvml.nvmlDeviceGetUtilizationRates(_gpu).gpu))
        time.sleep(0.1)
threading.Thread(target=_sample, daemon=True).start()

ap = argparse.ArgumentParser()
ap.add_argument("--lengths", default="500,1000,2000")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--no-lora", action="store_true")
ap.add_argument("--quant", default="none", choices=["none", "fp8"], help="fp8: weights quantized to FP8 when loading (needs Hopper/Blackwell for a speed-up)")
args = ap.parse_args()

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.lora.request import LoRARequest

MODEL_ID = "google/gemma-4-26B-A4B-it"
LETTERS = string.ascii_uppercase
SYSTEM_PROMPT = ("You are a decision model. Read the state, then answer the question by choosing exactly one of the "
                 "listed options. Reply with the letter of that option.")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
_S = "<<<USER_CONTENT>>>"
HEAD, TAIL = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": _S}],
                                     tokenize=False, add_generation_prompt=True).split(_S)
_probe = HEAD + "x" + TAIL + "Answer: ("
LETTER_IDS = [tok(_probe + L, add_special_tokens=False).input_ids[-1] for L in LETTERS]

messages, intents = [], set()
for path in ("/content/decider/demo_train.jsonl", "/content/decider/demo_dev.jsonl"):
    for line in open(path):
        r = json.loads(line)
        if r["task"] == "banking77":
            messages.append(r["state"].strip()); intents.update(r["question"]["criteria"])
random.Random(0).shuffle(messages)
menu = sorted(intents)[:26]
FILLER = ["Includes questions, complaints and requests for help with it.",
          "Route here when the customer describes this situation in any words.",
          "Covers follow-ups on earlier tickets about the same topic.",
          "Also applies when the customer is unsure but this is the most likely need.",
          "Does not cover general account questions that belong to another intent."]


def question_block(k):
    # k filler sentences per option description: k sets the prompt length.
    lines = [f"({LETTERS[i]}) {name}: customer messages about {name.replace('_', ' ')}. " + " ".join(FILLER[j % 5] for j in range(k))
             for i, name in enumerate(menu)]
    return "# Question\nWhich intent does this customer message express?\n\n# Options\n" + "\n".join(lines)


def ids(msg, q, order):
    state = f"# State\n{msg}"
    user = f"{state}\n\n{q}" if order == "state_first" else f"{q}\n\n{state}"
    return tok(HEAD + user + TAIL + "Answer: (", add_special_tokens=False).input_ids


def question_for(target):
    k = 0
    while sum(len(ids(m, question_block(k), "state_first")) for m in messages[:50]) / 50 < target:
        k += 1
    return question_block(k)


llm = LLM(model=MODEL_ID, dtype="bfloat16", quantization=None if args.quant == "none" else args.quant,
          enable_lora=not args.no_lora, max_lora_rank=32, max_loras=1,
          max_model_len=4096, max_num_seqs=256, max_num_batched_tokens=16384, enable_prefix_caching=True,
          gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
          max_logprobs=26, logprobs_mode="processed_logprobs")
lora = None if args.no_lora else LoRARequest("decider", 1, "/content/decider/adapter")
sp = SamplingParams(max_tokens=1, temperature=1.0, logprobs=26, detokenize=False, allowed_token_ids=LETTER_IDS)


def run(batch):
    return llm.generate([TokensPrompt(prompt_token_ids=r) for r in batch], sp, lora_request=lora, use_tqdm=False)


def cache_counters():
    hits = queries = 0
    try:
        for m in llm.get_metrics():
            if m.name == "vllm:prefix_cache_hits":
                hits += m.value
            elif m.name == "vllm:prefix_cache_queries":
                queries += m.value
    except Exception:
        return None
    return hits, queries


results = []
for target in map(int, args.lengths.split(",")):
    q = question_for(target)
    for order in ("state_first", "options_first"):
        rows = [ids(m, q, order) for m in (messages * math.ceil(args.n / len(messages)))[:args.n]]
        shared = 0
        while shared < min(len(rows[0]), len(rows[1])) and rows[0][shared] == rows[1][shared]:
            shared += 1
        run([ids(m, q, order) for m in messages[-300:]])       # warm-up with other messages: compiles shapes, fills cache
        c0 = cache_counters()
        t0 = time.perf_counter(); run(rows); dt = time.perf_counter() - t0
        c1 = cache_counters()
        hit = f"{100 * (c1[0] - c0[0]) / max(1, c1[1] - c0[1]):.0f}%" if c0 and c1 else "n/a"
        util = [u for t, u in _samples if t0 <= t <= t0 + dt]
        tokens = sum(map(len, rows))
        line = (f"target {target:4d} | {order:13s} | prompt {tokens / len(rows):5.0f} tok, shared prefix {shared:4d} | "
                f"{len(rows) / dt:7.1f} req/s | {tokens / dt:9,.0f} prompt tok/s | cache hit {hit:>4s} | GPU util {sum(util) / max(1, len(util)):3.0f}%")
        print(line, flush=True); results.append(line)

import torch
print(f"\n==== summary ({torch.cuda.get_device_name(0)}, weights {'bf16' if args.quant == 'none' else args.quant}, LoRA " + ("off" if args.no_lora else "on") + ", prefix caching on) ====")
print("\n".join(results))
_stop.set()
