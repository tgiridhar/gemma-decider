# gemma-decider

A fine-tuned Gemma 4 26B-A4B that answers multiple-choice questions about a user's text, served by vLLM behind a 230-line Rust gateway. The model never generates text: each answer is the next-token distribution over the option letters, read from a single forward pass, and comes back as a calibrated probability for every option.

Three terms are used throughout:

- **Query:** the user's text, different on every request. Example: `taco shells`.
- **Question:** what the model is asked about the query, with a fixed list of options. Example: `Which search should handle this query?` with options (A) fast search, (B) RAG search, (C) agentic search. In the API, a question and its options are called a *menu*.
- **Request:** one query plus 1 to 20 questions.

What the model sees for one question, here the search router with the question's wording cached:

```
<bos>You are a decision model. Read the state, then answer the question    ┐
by choosing exactly one of the listed options. Reply with the letter …     │
                                                                           │  cached: identical on every
Options:                                                                   │  request, computed once
(A) Fast search: a product name or simple keyword lookup, e.g. milk, …     │
(B) RAG search: a question that needs recipes, advice or explanations, …   │
(C) Agentic search: an action on the cart, orders, coupons, deals, …       │
                                                                           │
Q: Which search should handle this query?                                  │
<pad> × 124   (fills the 128-token cache block)                            ┘
Query: taco shells                                                         ┐  computed per request:
Answer: (                                                                  ┘  ~10 tokens
```

vLLM runs each prompt with `max_tokens=1` and returns the logprobs of the 26 letter tokens. The gateway keeps the question's options (`A` to `C` here), divides by the temperature fitted for that type of question (1.13 for choice, 1.17 for yes/no, 1.14 for scores) and applies softmax. When the wording is *sent with every request* instead, the `Q: …` line moves below the padding and is computed each time, about 14 more tokens per question.

On one H100:

| Workload (grocery search queries, ~3 tokens, unless noted) | Requests/s at p95 ≤ 100 ms | p50 / p95 |
|---|---|---|
| 1 question: route the query to fast, RAG or agentic search | **2,000** | 60 / 84 ms |
| 20 questions, wording of each question cached with its options | **100** (2,000 answers/s) | 63 / 98 ms |
| 20 questions, wording of each question sent with every request | **80** | 58 / 89 ms |
| 20 questions, wording sent, original chat-template prompt; queries were banking support messages (~19 tokens vs ~3) | **30** | 52 / 85 ms |

The first three rows use a plain prompt format that the current adapter was not trained on, so they measure speed only. The last row is the format the adapter was trained and validated on. Retraining for the plain format is the next step (see [Status](#status)).

![Serving architecture](docs/img/architecture.svg)

## Why it is fast

After change 3, the GPU is the bottleneck under load. Throughput then depends on one number: the new tokens that the GPU computes per request. Changes 1 and 2 decrease this number, from ~740 to ~205 for a 20-question request and to ~10 for the router. Changes 3 and 4 make each token faster. Change 5 decreases the work outside the GPU.

![What each change bought](docs/img/chart_ladder.svg)

### 1. Shared text first, aligned to 128 tokens

**Problem.** Each question repeats the system prompt and options: 128 to 1,152 tokens. vLLM reuses cached KV only for an exact prefix, and only in full 128-token blocks.\
**Change.** Put the options first. Pad them to the next multiple of 128. Put the query last. Without the padding, the last block changes on each request, and the GPU computes up to 127 option tokens again.\
**Result.** 83.4% of prompt tokens come from the cache. Each question computes 37 tokens. On the A100, throughput increased 6 to 15 times.

![Prompt layout](docs/img/prompt_layout.svg)

### 2. Question wording in the cache, no chat template

**Problem.** After change 1, each question still computed its wording (~14 tokens), the query, and the chat-template tail `<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Answer: (` (~12 tokens).\
**Change.** Put the question wording in the cached prefix, after the options. Replace the chat-template tail with `\nAnswer: (` (4 tokens).\
**Result.** Computed tokens per 20-question request: ~740 to ~205. Requests/s at p95 ≤ 100 ms: 30 to 100.\
**Limits.** Part of the gain comes from shorter queries: 3 tokens, not 19. The adapter must be retrained for this format.

### 3. CUDA graphs for the real step size

**Problem.** By default, vLLM captures CUDA graphs only for steps of 512 tokens or fewer. One 20-question request puts ~740 tokens in a step. All steps under load ran without graphs.\
**Change.** Set `max_cudagraph_capture_size` to 8,192. Set `--max-num-batched-tokens` to 8,192, so that no step is larger than the captured range.\
**Result.** One request (graphs to 4,096): 55 ms to 38 ms. Requests/s at p95 ≤ 100 ms: none (p95 was 117 ms at 10 requests/s) to 30. Requests/s at p95 ≤ 125 ms: 10 to 40 (graphs to 4,096), then 45 (graphs and steps to 8,192).\
**Cost.** 65 s more startup time. 3.8 GiB of GPU memory.

### 4. Merged LoRA, FP8 weights

**Problem.** A LoRA adapter adds two small matmuls to each adapted layer in each step. On the A100, this decreased throughput by 10% (100 vs 110 requests/s).\
**Change.** Merge the adapter into the base weights (`W += B·A` in fp32, 205 modules). Quantize the merged model to FP8 when vLLM loads it.\
**Result.** Accuracy stays the same: 86.8% (merged, FP8) vs 87.0% (bf16, LoRA). FP8 increased answers/s by 9% at 20 questions per request.\
**Limits.** The FP8 gain is less than expected. We did not profile the cause. We store only the 149 MB adapter and merge on the serving machine.

### 5. Rust gateway

**Problem.** vLLM's API servers are Python processes that tokenize each prompt. One call per question adds one HTTP round trip and one JSON parse per question.\
**Change.**
- Tokenize in Rust. Send token ids to vLLM. The Rust output is identical to Python's on 3,270 test strings.
- Send all questions of a request in one call.
- Route by question set, so that the same questions go to the engine that has them in its cache.
- At startup, send every question to every engine to fill the caches.

**Result.** Not measured separately.

## What did not help

**Two engines on one GPU (MPS).** In an offline test, the engine's scheduler thread used 100% of one CPU core while the GPU was 78% busy. A second engine looked like a way to add scheduler capacity. Under the real load, the GPU was the bottleneck. Capacity stayed at ~72 requests/s, p95 increased, and each engine got 1/8 of the KV cache. Use one engine per GPU.

![Engine settings](docs/img/chart_tuning_20q.svg)

## Results

The router holds p95 under 100 ms up to 2,000 requests/s and saturates at 2,800 to 2,950. Past that the queue grows without bound: at 3,500 requests/s, p95 reached 8 s and requests began timing out.

![Router latency](docs/img/chart_router_b1.svg)

For 20-question requests, cutting computed tokens moves the knee of the latency curve to the right:

![Formats](docs/img/chart_formats_20q.svg)

All load tests use open-loop Poisson arrivals and measure latency from each request's scheduled send time, so a slow server cannot hide its queue. Every request carries a different query, so vLLM's full-prompt cache cannot serve repeats. The client ran on the GPU machine, so network time to your services comes on top. Raw output is in `h100_serving/results/`, and prompt layouts for each test are in [docs/test_formats.md](docs/test_formats.md).

## How it was built

![Offline pipeline](docs/img/pipeline.svg)

The adapter was trained on an A100 80 GB in Colab: bf16, one epoch, 750 steps, LoRA on the attention and MLP projections of every language layer. On the held-out test half it scores 87.0% accuracy at NLL 0.354, against 81.4% at NLL 2.30 for the base model. The A100 also ran the first serving experiments that found the prompt layout (change 1). Serving was then tuned on a Lambda H100 80 GB SXM5 with vLLM 0.35.0, torch 2.14 and CUDA 12.8.

## Status

- **Retrain for the plain format** (options, then question, then query, then `\nAnswer: (`) and rerun `scripts/bench.py`. Until then, only the chat-template row's answers are validated.
- **Harden the gateway before production.** User text is tokenized with special tokens live, so a query containing `<turn|>` becomes a real control token. There are no limits on questions per request or query length, and no authentication. Error replies pass vLLM's error text to the client. There is no load shedding either, so past capacity latency climbs to seconds instead of returning 429.
- **Raise `ulimit -n`.** At 1,024 open files, the gateway and load generator ran out of sockets near 3,000 requests/s.

## Layout

```
checkpoint/adapter/      adapter config + decision_config.json (prompt format, letter ids, temperatures)
                         weights: gh release download adapter-v1 -D checkpoint/adapter
data/                    demo_train.jsonl, demo_dev.jsonl
a100/                    A100 benchmarks: single question, prefix caching, multi-question layouts
h100_serving/gateway/    Rust gateway (src/main.rs) and open-loop load generator (src/bin/loadgen.rs)
h100_serving/scripts/    merge, prompt builders, vLLM launch scripts, accuracy check, traffic generator
h100_serving/results/    raw sweep output
h100_serving/salvage/    everything copied off the H100: server logs, configs, scripts as run, versions
docs/                    architecture.md, test_formats.md, img/ (SVG), diagrams/ (generators)
notebooks/               Colab and Lambda notebooks and the scripts that generate them
```

## Run

On a GPU machine with vLLM 0.35 (Python 3.12) and Rust:

```bash
python h100_serving/scripts/merge_lora.py       # base from Hugging Face + adapter -> ~/merged (local disk)
python h100_serving/scripts/prep_plain.py       # options (+ question wording) -> token ids, padded to 128 -> gateway configs
./h100_serving/scripts/serve1_final.sh          # vLLM on :8001
cd h100_serving/gateway && cargo build --release
ulimit -n 65536
./target/release/decider-gateway --backends http://127.0.0.1:8001 --config ~/gateway/gateway_plain_B.json
./target/release/loadgen --messages ~/gateway/messages_grocery.jsonl --no-ref \
    --questions ~/gateway/questions_router_B.json --rates 400,1000,2000,2500 --duration 20
```

The first rate of each sweep warms the cache; discard it. Paths assume the Lambda layout (`~/merged`, `~/decider`, `~/gateway`). Diagrams and charts regenerate with `python3 docs/diagrams/make_diagrams.py` and `make_charts.py`.
