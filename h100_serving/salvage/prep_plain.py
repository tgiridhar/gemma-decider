# Plain prompt format (no chat template) for performance testing. Writes two gateway configs:
#   A  gateway_plain_A.json: cached [bos + system + options menu]; per request "Q: {question}\nQuery: {term}\nAnswer: ("
#   B  gateway_plain_B.json: cached [bos + system + options menu + question]; per request "Query: {term}\nAnswer: ("
# Also adds menu "router" (fast / RAG / agentic search) for the 1-question test.
# The current adapter was trained on the chat template, so answers in this format are not meaningful (speed only).
import json, os, random, string
from transformers import AutoTokenizer

HOME = os.path.expanduser("~")
SRC = open(f"{HOME}/bench_multi.py").read()
seg = SRC[SRC.index("messages, intents = [], set()"):SRC.index("def prompt_ids")]
g = {"json": json, "random": random, "DATA": f"{HOME}/decider", "LETTERS": string.ascii_uppercase}
exec(seg, g)
QUESTIONS, N_OPTIONS = g["QUESTIONS"], g["N_OPTIONS"]
dc = json.load(open(f"{HOME}/decider/adapter/decision_config.json"))
tok = AutoTokenizer.from_pretrained(f"{HOME}/merged")
enc = lambda t: tok(t, add_special_tokens=False).input_ids
BLOCK, PAD_ID = 128, enc(" .")[-1]
HEAD = tok.bos_token + dc["system_prompt"] + "\n\n"
TAIL = "\nAnswer: ("
LETTER_IDS = [enc("x" + TAIL + L)[-1] for L in string.ascii_uppercase]
pad = lambda ids: ids + [PAD_ID] * ((-len(ids)) % BLOCK)
qtype = lambda q: "score" if "(A) Level 0" in q else "choice"

parts = []
for q in QUESTIONS:
    instr, opts = q.removeprefix("# Question\n").split("\n\n# Options\n")
    parts.append((instr, opts, qtype(q)))
# the intent router: which search should handle a grocery query (used alone in the 1-question test)
ROUTER = ("Which search should handle this query?",
          "(A) Fast search: a product name or simple keyword lookup, e.g. milk, organic bananas.\n"
          "(B) RAG search: a question that needs recipes, advice or explanations, e.g. help me plan for taco night.\n"
          "(C) Agentic search: an action on the cart, orders, coupons, deals, pickup or delivery, e.g. find deals this week.",
          "choice")
parts.append(ROUTER)
N_OPTIONS = list(N_OPTIONS) + [3]
for variant in ("A", "B"):
    menus, examples = [], []
    for i, ((instr, opts, t), n) in enumerate(zip(parts, N_OPTIONS)):
        cached = HEAD + f"Options:\n{opts}\n\n" + (f"Q: {instr}\n" if variant == "B" else "")
        menus.append({"id": f"m{i + 1}", "type": t, "n_options": n, "prefix_ids": pad(enc(cached))})
        examples.append({"menu": f"m{i + 1}", "text": instr if variant == "A" else ""})
    cfg = {"model": "decider", "tail_text": TAIL, "letter_ids": LETTER_IDS, "block": BLOCK,
           "question_format": "Q: {text}\nQuery: " if variant == "A" else "Query: ",
           "temperature_by_type": dc["temperature_by_type"], "menus": menus}
    menus[-1]["id"], examples[-1]["menu"] = "router", "router"
    json.dump(cfg, open(f"{HOME}/gateway/gateway_plain_{variant}.json", "w"))
    json.dump(examples[:20], open(f"{HOME}/gateway/questions_plain_{variant}.json", "w"))      # the 20 questions
    json.dump(examples[20:], open(f"{HOME}/gateway/questions_router_{variant}.json", "w"))     # the router alone
    ex_q = cfg["question_format"].replace("{text}", examples[1]["text"])
    per = len(enc(ex_q)) + len(enc("my card payment was declined at the shop (ref 123456)" + TAIL))
    print(f"{variant}: prefix lengths {sorted({len(m['prefix_ids']) for m in menus})}, ~{per} tokens computed per question")
print("letters", LETTER_IDS[:4], "bos", tok.bos_token)
