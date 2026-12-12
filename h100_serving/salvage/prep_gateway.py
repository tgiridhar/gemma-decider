# Builds gateway_config.json for the Rust gateway: per options menu its cached prefix token ids (system + options,
# padded to whole 128-token cache blocks), the per-request question format, answer tail, letter ids and temperatures.
# Question definitions are taken verbatim from bench_multi.py so the gateway serves exactly the benchmarked prompts.
import json, os, random, string
from transformers import AutoTokenizer

HOME = os.path.expanduser("~")
SRC = open(f"{HOME}/bench_multi.py").read()
seg = SRC[SRC.index("messages, intents = [], set()"):SRC.index("def prompt_ids")]
g = {"json": json, "random": random, "DATA": f"{HOME}/decider", "LETTERS": string.ascii_uppercase}
exec(seg, g)
QUESTIONS, N_OPTIONS, messages = g["QUESTIONS"], g["N_OPTIONS"], g["messages"]

MERGED = f"{HOME}/merged"
dc = json.load(open(f"{HOME}/decider/adapter/decision_config.json"))
tok = AutoTokenizer.from_pretrained(MERGED)
_S = "<<<USER_CONTENT>>>"
HEAD, TAIL = tok.apply_chat_template([{"role": "system", "content": dc["system_prompt"]}, {"role": "user", "content": _S}],
                                     tokenize=False, add_generation_prompt=True).split(_S)
TAIL = TAIL + dc["answer_prefix"]
enc = lambda t: tok(t, add_special_tokens=False).input_ids
LETTER_IDS = [enc(HEAD + "x" + TAIL + L)[-1] for L in string.ascii_uppercase]
PAD_ID = enc(" .")[-1]
BLOCK = 128

def qtype(q, n):   # calibration group: "Level k" options are scores, everything else a choice
    return "score" if "(A) Level 0" in q else "choice"

menus, examples = [], []
for i, (q, n) in enumerate(zip(QUESTIONS, N_OPTIONS)):
    instr, opts = q.removeprefix("# Question\n").split("\n\n# Options\n")
    shared = enc(HEAD + f"# Options\n{opts}\n\n")
    menus.append({"id": f"m{i + 1}", "type": qtype(q, n), "n_options": n,
                  "prefix_ids": shared + [PAD_ID] * ((-len(shared)) % BLOCK)})
    examples.append({"menu": f"m{i + 1}", "text": instr})
QUESTION_FMT = "# Question\n{text}\n\n# State\n"      # per request, after the cached menu
cfg = {"model": "decider", "tail_text": TAIL, "question_format": QUESTION_FMT, "letter_ids": LETTER_IDS, "block": BLOCK,
       "temperature_by_type": dc["temperature_by_type"], "menus": menus}
json.dump(cfg, open(f"{HOME}/gateway/gateway_config.json", "w"))
json.dump(examples, open(f"{HOME}/gateway/questions_example.json", "w"))

# tokenizer test vectors: every text the gateway tokenizes (message + tail, and each question part)
with open(f"{HOME}/gateway/tokenizer_cases.jsonl", "w") as f:
    for t in [m + TAIL for m in messages] + [QUESTION_FMT.format(text=e["text"]) for e in examples]:
        f.write(json.dumps({"text": t, "ids": enc(t)}) + "\n")
with open(f"{HOME}/gateway/messages.jsonl", "w") as f:
    for m in messages:
        f.write(json.dumps({"message": m}) + "\n")
qs = menus
print(f"{len(qs)} menus, prefix lengths {[len(q['prefix_ids']) for q in qs]}, types {[q['type'] for q in qs]}")
print(f"tail {TAIL!r}, letters {LETTER_IDS[:4]}..., pad {PAD_ID}, {len(messages)} messages")
