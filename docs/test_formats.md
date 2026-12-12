# Test formats: A20, B20, B1

> **Terms.** *Query*: the user's text, sent in the API field `message`. *Question*: what the model is asked about the query, with a fixed list of *options*; in the API a question and its options form a `menu`, and the question's wording is `text`. *Request*: one query plus 1 to 20 questions.

Three load tests of the **plain prompt format**, with no Gemma chat template, on 1 H100 with 1 vLLM engine (FP8, merged LoRA, CUDA graphs and steps up to 8,192 tokens). They measure **speed only**. The adapter was trained on the chat-template format, so its answers in this format are not meaningful until it is retrained on it.

Configs are built by `h100_serving/scripts/prep_plain.py`; traffic by `h100_serving/scripts/make_grocery_terms.py`.

![Prompt layout](img/prompt_layout.svg)

## Traffic (all three tests)

Each request carries one grocery search query, drawn from 5,000 synthetic queries, sent as-is with no random suffix:

| Share | Kind | Examples |
|---|---|---|
| ~80% | Short search query, 1–5 words | `milk`, `organic bananas`, `ground beef 2 lb` |
| ~10% | Long-tail / AI-search question | `help me plan for taco night`, `what do i need for taco tuesday for 6 people` |
| ~10% | Agentic request | `find deals this week`, `add milk and eggs to my cart`, `schedule pickup for tomorrow morning` |

Query length in tokens: mean 3.2, median 2, p90 6, max 11.

Arrivals are Poisson (open loop) at each target rate for 20 s; the first rate of each sweep is a warm-up and is discarded. Latency is measured from the scheduled send time to the full answer.

## Prompt structure

Every question is one prompt of two parts:
- **Cached part:** identical across requests. It's padded to a multiple of 128 tokens so vLLM's prefix cache reuses it whole.
- **Computed part:** new per request.

The model's next-token logprobs for the option letters are the answer.

### A20: 20 questions per request, question wording sent with every request

Models the case where the question wording can change per request.

```
╭─ cached: 128–1,152 tokens per menu (incl. padding) ─────────────────────────────────────────────╮
<bos>You are a decision model. Read the state, then answer the question by choosing exactly one
of the listed options. Reply with the letter of that option.

Options:
(A) Cards: card delivery, activation, PIN, lost, stolen or swallowed cards, and card payments.
(B) Transfers: sending and receiving money, transfer fees, delays, declines and wrong recipients.
(C) Top-ups: adding money by card, bank transfer or cash, and failed or pending top-ups.
(D) Identity: verification, documents, age limits and source of funds checks.
(E) Exchange: currencies, exchange rates and exchange charges.
(F) Account: personal details, passcodes, closing the account and anything else.

<pad × 98>
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ computed per request: ~21 tokens ─────────────────╮
Q: Which team should handle this message?             ← 11–19 tokens (mean 14), incl. "Q:" and "Query:"
Query: taco shells                                    ← the query, mean 3.2 tokens
Answer: (                                             ← 4 tokens; next token = the answer letter
╰────────────────────────────────────────────────────╯
```

×20 per request, one per menu `m1`…`m20`. Menu prefix sizes: 1 × 1,152 (26-option intent list), 1 × 256, 18 × 128 tokens. **~430 tokens computed per request.**

The 20 questions are the banking-support questions the adapter was trained on (intent, team, urgency, refund, fraud and so on), reused unchanged against grocery queries. They have the right lengths and option counts for a speed test; their answers on grocery queries are meaningless.

### B20: 20 questions per request, question wording cached with its options

A question's wording never changes, so it goes into the cached prefix after the options and only the query is computed.

```
╭─ cached ─────────────────────────────────────────────────────────────────────╮
<bos>You are a decision model. … Reply with the letter of that option.

Options:
(A) Cards: …
…
(F) Account: …

Q: Which team should handle this message?
<pad × 88>
╰───────────────────────────────────────────────────────────────────────────────╯
╭─ computed per request: ~10 tokens ─╮
Query: taco shells                    ← 3-token label + the query
Answer: (                             ← 4
╰─────────────────────────────────────╯
```

×20 per request, same 20 menus. **~205 tokens computed per request.**

### B1: 1 question per request, the search intent router

Same structure as B20, but a single menu: which search backend should handle the query.

```
╭─ cached: 256 tokens ──────────────────────────────────────────────────────────────────────────────╮
<bos>You are a decision model. Read the state, then answer the question by choosing exactly one
of the listed options. Reply with the letter of that option.

Options:
(A) Fast search: a product name or simple keyword lookup, e.g. milk, organic bananas.
(B) RAG search: a question that needs recipes, advice or explanations, e.g. help me plan for taco night.
(C) Agentic search: an action on the cart, orders, coupons, deals, pickup or delivery, e.g. find deals this week.

Q: Which search should handle this query?
<pad × 124>
╰────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ computed per request: ~10 tokens ─╮
Query: taco shells
Answer: (
╰─────────────────────────────────────╯
```

**~10 tokens computed per request.**

## Gateway call (the same for all three)

```http
POST /decide
{"message": "taco shells",
 "questions": [{"menu": "m1", "text": "Which intent does this customer message express?"}, … ×20]}   // A20
 "questions": [{"menu": "m1", "text": ""}, … ×20]                                                    // B20 (text is in the cached part)
 "questions": [{"menu": "router", "text": ""}]                                                       // B1
```

The gateway turns this into one vLLM call with 20 (or 1) token-id prompts. The response is the answer letter plus probabilities over that menu's options, for each question.

## Compared with the chat-template baseline

The earlier runs used the training format: banking messages with a random `(ref NNNNNN)` suffix (~19 tokens), and the chat-template tail `<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Answer: (`.

| Test | Questions / request | Computed tokens / question | Computed tokens / request | Max req/s, p95 ≤ 100 ms | Max req/s, p95 ≤ 125 ms |
|---|---|---|---|---|---|
| Chat template, banking messages (baseline) | 20 | ~37 | ~740 | 30 (p95 85 ms) | 45 (p95 119 ms) |
| **A20** | 20 | ~21 | ~430 | **80** (p50 58, p95 89 ms) | **90** (p50 66, p95 109 ms) |
| **B20** | 20 | ~10 | ~205 | **100** (p50 63, p95 98 ms) | **~100–110** (120 gave p95 146 ms) |
| **B1** | 1 | ~10 | ~10 | **2,000** (p50 61, p95 84 ms) | **2,500** (p50 88, p95 123 ms); saturates ~2,800 |

**B1 beyond capacity:** the first run's errors above 2,800 req/s came from the 1,024 open-files limit on the gateway and load generator (vLLM logged none). Re-run with `ulimit -n 65536`: 2,000 req/s p95 81–86 ms; 2,500 p95 123–134 ms (two runs; 5 errors in 50k requests in the second); 2,800 p95 179 ms; 3,000 p95 634 ms. True capacity is ~2,800–2,950 req/s. At 3,500+ the queue grows without bound, latency reaches seconds and requests time out at 30 s. Production needs `ulimit -n` raised and load shedding (429) before this point.

![A20 and B20 vs baseline](img/chart_formats_20q.svg)

![B1 router latency vs load](img/chart_router_b1.svg)

Raw outputs: `h100_serving/results/plain_results.txt`. Charts and diagrams are regenerated by `docs/diagrams/make_charts.py` and `docs/diagrams/make_diagrams.py`.
