# Several questions per message (up to 20): throughput and per-message latency with vLLM prefix caching.
# Layouts:  state_first   [system][message][question + options]           message shared by the k questions of one message
#           options_first [system][question + options][message]           each question's options shared by every message
#           aligned       options_first with the shared part padded to whole 128-token cache blocks
# Throughput/latency only: the adapter was trained on state-first prompts, so accuracy on these prompts is not meaningful.
import argparse, json, math, os, random, statistics, string, threading, time
DATA = os.environ.get("DECIDER_DIR", "/content/decider")   # adapter/ + demo_*.jsonl
import pynvml

pynvml.nvmlInit()
_gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
_samples, _stop = [], threading.Event()
import psutil
_me, _cpu = psutil.Process(), []          # (t, main process %, vLLM child processes %)
def _sample():
    procs = {}
    while not _stop.is_set():
        t = time.perf_counter()
        _samples.append((t, pynvml.nvmlDeviceGetUtilizationRates(_gpu).gpu))
        main = _me.cpu_percent()
        kids = 0.0
        for c in _me.children(recursive=True):
            procs.setdefault(c.pid, c)
            try: kids += procs[c.pid].cpu_percent()
            except psutil.Error: pass
        _cpu.append((t, main, kids))
        time.sleep(0.1)
threading.Thread(target=_sample, daemon=True).start()

ap = argparse.ArgumentParser()
ap.add_argument("--ks", default="1,3,5")
ap.add_argument("--messages", type=int, default=1000, help="messages for the throughput run")
ap.add_argument("--latency-messages", type=int, default=100)
ap.add_argument("--block", type=int, default=128)
ap.add_argument("--layouts", default="state_first,options_first,aligned")
ap.add_argument("--no-lora", action="store_true")
ap.add_argument("--passes", type=int, default=1, help="timed passes over the same requests; the last one is reported (the first pays one-time compiles)")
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
TAIL = TAIL + "Answer: ("
_probe = HEAD + "x" + TAIL
LETTER_IDS = [tok(_probe + L, add_special_tokens=False).input_ids[-1] for L in LETTERS]
PAD_ID = tok(" .", add_special_tokens=False).input_ids[-1]
enc = lambda text: tok(text, add_special_tokens=False).input_ids

messages, intents = [], set()
for path in (f"{DATA}/demo_train.jsonl", f"{DATA}/demo_dev.jsonl"):
    for line in open(path):
        r = json.loads(line)
        if r["task"] == "banking77":
            messages.append(r["state"].strip()); intents.update(r["question"]["criteria"])
random.Random(0).shuffle(messages)

EXTRA = "Includes questions, complaints and requests for help with it. Route here when the customer describes this situation in any words."
def block(instructions, options):
    return f"# Question\n{instructions}\n\n# Options\n" + "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(options))

QUESTIONS = [
    block("Which intent does this customer message express?",
          [f"{n}: customer messages about {n.replace('_', ' ')}. {EXTRA}" for n in sorted(intents)[:26]]),
    block("Which team should handle this message?",
          ["Cards: card delivery, activation, PIN, lost, stolen or swallowed cards, and card payments.",
           "Transfers: sending and receiving money, transfer fees, delays, declines and wrong recipients.",
           "Top-ups: adding money by card, bank transfer or cash, and failed or pending top-ups.",
           "Identity: verification, documents, age limits and source of funds checks.",
           "Exchange: currencies, exchange rates and exchange charges.",
           "Account: personal details, passcodes, closing the account and anything else."]),
    block("How urgent is this message?",
          ["Level 0: no action needed; general information.", "Level 1: answer within a day; inconvenience only.",
           "Level 2: answer within an hour; money is blocked or missing.", "Level 3: answer now; fraud, theft or a locked account."]),
    block("Is the customer asking for money back?", ["Yes: a refund, reversal or chargeback is requested.", "No"]),
    block("How does the customer feel?",
          ["Level 0: very negative, angry or threatening to leave.", "Level 1: negative or frustrated.",
           "Level 2: neutral, just asking.", "Level 3: positive.", "Level 4: very positive or thankful."]),
]
YES_NO = [("Is the customer reporting possible fraud or unauthorised activity?", "Yes: transactions, logins or changes the customer did not make."),
          ("Does the message mention a specific amount of money?", "Yes: an amount, price or fee is stated."),
          ("Is the customer threatening to close the account or leave?", "Yes: closing, cancelling or moving to another bank is mentioned."),
          ("Is this a follow-up to an earlier message or ticket?", "Yes: refers to a previous contact, ticket or promise."),
          ("Will the customer need to provide documents?", "Yes: identity, address or proof-of-funds documents are needed."),
          ("Is the issue about a physical or virtual card?", "Yes: a card is involved."),
          ("Is the customer travelling or abroad?", "Yes: a foreign country, currency or travel is mentioned."),
          ("Does the message contain personal data that should be redacted?", "Yes: names, numbers, addresses or account details.")]
for instr, yes in YES_NO:
    QUESTIONS.append(block(instr, [yes, "No"]))
QUESTIONS += [
    block("Which channel should answer this message?",
          ["Chat agent: quick questions an agent can resolve now.", "Phone callback: urgent, sensitive or complex issues.",
           "Email: needs documents or a written record.", "Self-service article: a help page fully answers it."]),
    block("Which product is this about?",
          ["Debit card", "Virtual card", "Current account", "Mobile app", "Transfers", "Top-ups", "Currency exchange"]),
    block("What does the customer want?",
          ["Information: how something works or what happened.", "Action: something done on the account.",
           "Complaint: unhappy with something that happened.", "Feedback: suggestions or praise."]),
    block("Which regulatory region applies?", ["United Kingdom", "European Union", "United States", "Other or unknown"]),
    block("How complex is resolving this?",
          ["Level 0: answered from a help article.", "Level 1: one agent action.", "Level 2: several steps or teams.",
           "Level 3: investigation needed."]),
    block("How likely is the customer to leave?",
          ["Level 0: no sign.", "Level 1: mild annoyance.", "Level 2: clear frustration.", "Level 3: mentions alternatives.",
           "Level 4: says they are leaving."]),
    block("How much detail did the customer give?",
          ["Level 0: almost none.", "Level 1: some context.", "Level 2: enough to act.", "Level 3: everything needed, with specifics."]),
]
N_OPTIONS = [26, 6, 4, 2, 5] + [2] * 8 + [4, 7, 4, 4, 4, 5, 4]
assert len(QUESTIONS) == len(N_OPTIONS) == 20


def prompt_ids(msg, qi, layout):
    q = QUESTIONS[qi]
    if layout == "state_first":
        return enc(HEAD + f"# State\n{msg}\n\n{q}" + TAIL)
    shared = enc(HEAD + f"{q}\n\n# State\n")
    pad = [PAD_ID] * ((-len(shared)) % args.block) if layout == "aligned" else []
    return shared + pad + enc(msg + TAIL)


llm = LLM(model=MODEL_ID, dtype="bfloat16", quantization=None if args.quant == "none" else args.quant,
          enable_lora=not args.no_lora, max_lora_rank=32, max_loras=1,
          max_model_len=4096, max_num_seqs=256, max_num_batched_tokens=16384, enable_prefix_caching=True,
          gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
          max_logprobs=26, logprobs_mode="processed_logprobs")
lora = None if args.no_lora else LoRARequest("decider", 1, f"{DATA}/adapter")
SP = [SamplingParams(max_tokens=1, temperature=1.0, logprobs=n, detokenize=False, allowed_token_ids=LETTER_IDS[:n])
      for n in N_OPTIONS]


def run(reqs):   # reqs: list of (ids, question index)
    return llm.generate([TokensPrompt(prompt_token_ids=i) for i, _ in reqs], [SP[q] for _, q in reqs],
                        lora_request=lora, use_tqdm=False)


print(f"prompt tokens per question (message ~{statistics.mean(len(enc(m)) for m in messages[:200]):.0f} tokens): "
      + ", ".join(f"Q{qi + 1} {len(prompt_ids(messages[0], qi, 'state_first'))}" for qi in range(len(QUESTIONS))), flush=True)

lines = []
for k in map(int, args.ks.split(",")):
    for layout in args.layouts.split(","):
        warm = [(prompt_ids(m, qi, layout), qi) for m in messages[-200:] for qi in range(k)]
        run(warm)                                                     # compile shapes, fill the cache with the shared parts
        pool = messages[:-200 - args.latency_messages]                  # never used for warm-up or latency
        assert args.passes * args.messages <= len(pool), f"only {len(pool)} distinct messages for the timed passes"
        for p in range(args.passes):                                    # each pass: messages not seen before
            msgs = pool[p * args.messages:(p + 1) * args.messages]
            reqs = [(prompt_ids(m, qi, layout), qi) for m in msgs for qi in range(k)]
            t0 = time.perf_counter(); run(reqs); dt = time.perf_counter() - t0
            if args.passes > 1:
                print(f"  pass {p + 1}: {len(reqs) / dt:7.1f} requests/s ({dt:.2f} s)", flush=True)
        util = [u for t, u in _samples if t0 <= t <= t0 + dt]
        cpu = [(m, c) for t, m, c in _cpu if t0 <= t <= t0 + dt]
        cpu_s = f"CPU main {statistics.mean(m for m, _ in cpu):3.0f}% vLLM procs {statistics.mean(c for _, c in cpu):3.0f}% | " if cpu else ""
        lat = []
        for m in messages[-200 - args.latency_messages:-200]:          # one message at a time, its k questions together
            batch = [(prompt_ids(m, qi, layout), qi) for qi in range(k)]
            s = time.perf_counter(); run(batch); lat.append(1000 * (time.perf_counter() - s))
        lat.sort()
        pct = lambda p: lat[min(len(lat) - 1, int(round(p / 100 * (len(lat) - 1))))]
        line = (f"k={k} | {layout:13s} | {len(msgs) / dt:7.1f} messages/s | {len(reqs) / dt:7.1f} questions/s | "
                f"GPU util {sum(util) / max(1, len(util)):3.0f}% | {cpu_s}latency per message (n={len(lat)}) p50 {pct(50):6.1f} ms, "
                f"p90 {pct(90):6.1f} ms")
        print(line, flush=True); lines.append(line)

import torch
print(f"\n==== summary ({torch.cuda.get_device_name(0)}, weights {'bf16' if args.quant == 'none' else args.quant}, LoRA " + ("off" if args.no_lora else "on") + ", prefix caching on) ====")
print("\n".join(lines))
_stop.set()
