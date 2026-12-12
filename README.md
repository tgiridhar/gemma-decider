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

The answer is the model's probability for the next token being `A`, `B` or `C`. When the wording is *sent with every request* instead, the `Q: …` line moves below the padding and is computed each time, about 14 more tokens per question.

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

Once the engine was configured properly, the GPU was the bottleneck, and throughput tracked one number: how many new tokens the GPU computes per customer request. That number fell from about 740 to about 205 for a 20-question request, and to about 10 for the one-question router. Everything below either shrinks it or stops the engine from wasting GPU time around it.

![What each change bought](docs/img/chart_ladder.svg)

### 1. Read the answer from one forward pass

The prompt ends with `Answer: (`, so the next token is the option letter. vLLM runs with `max_tokens=1` and returns the logprobs of the 26 letter tokens. The gateway keeps the first n letters (the menu size), divides by a temperature fitted per question type (1.13 for choice, 1.17 for yes/no, 1.14 for scores) and applies softmax. On held-out data this scores 87.0% accuracy at NLL 0.354; the untrained base model scored 81.4% at NLL 2.30.

Letting the model reason first would cost tens to hundreds of sequential decode steps per question. It would also break the calibration: the temperatures were fitted to the single-pass distribution, and after a reasoning trace the final letter is usually close to certain.

### 2. Put the shared text first and align it to the cache block

Every question's prompt starts with the same system prompt and options, 128 to 1,152 tokens. vLLM reuses cached KV only for an exact prefix, and only in whole 128-token blocks. The prompt therefore puts the options first, pads them with a neutral token to the next multiple of 128, and puts the text that changes per request last:

![Prompt layout](docs/img/prompt_layout.svg)

Without the padding, the last options share a block with the text after them. That block's hash changes on every request, so up to 127 option tokens are recomputed each time. With it, 83.4% of prompt tokens in a measured batch came from cache, and only 37 tokens per question were computed. On the A100, moving from query-first to options-first prompts raised throughput 6 to 15 times.

### 3. Cache the question's wording too, and drop the chat template

After step 2, each question still computed its wording (~14 tokens), the query, and Gemma's chat-template tail `<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Answer: (` (~12 tokens). A question's wording never changes between requests, so it can join the cached prefix after the options, leaving only the query to compute. A plain `\nAnswer: (` (4 tokens) replaces the chat tail. Computed tokens per 20-question request fell from ~740 to ~205, and throughput at p95 ≤ 100 ms rose from 30 to 100 requests/s.

Part of that gain comes from the traffic rather than the format. The plain-format tests used grocery search queries averaging 3.2 tokens; the chat-template baseline used banking support messages of about 19 tokens as queries. Accuracy in the plain format is unmeasured until the adapter is retrained on it.

### 4. CUDA graphs that cover the real batch size

vLLM captures CUDA graphs only for steps of up to 512 tokens by default. One 20-question request already puts ~740 new tokens into a step, so every step under load ran without graphs, paying kernel-launch overhead for each of the model's layers. Raising `max_cudagraph_capture_size` to 4,096 cut a single request from 55 to 38 ms. Under load it moved the 100 ms limit from unreachable (p95 was 117 ms at 10 requests/s) to 30 requests/s.

Graphs up to 8,192 tokens, with steps capped at 8,192 by `--max-num-batched-tokens` so no step falls outside the captured range, added about 5 requests/s at the 125 ms limit. Capture takes 65 s at startup and 3.8 GiB of GPU memory.

### 5. Merge the LoRA, then quantize to FP8

Serving the adapter as a LoRA adds extra low-rank matmuls to every adapted layer in every step; on the A100 that cost about 10% (100 vs 110 requests/s). Merging it into the base weights (`W += B·A` in fp32, 205 modules) removes them and lets vLLM quantize the whole model to FP8 at load time. Merged FP8 scored 86.8% at NLL 0.352, against 87.0% at 0.354 for the bf16 LoRA. Only the 149 MB adapter is stored; the merge is rebuilt on the serving machine.

FP8 gained less than its arithmetic advantage suggests: 9% more answers/s at 20 questions per request. Our reading is that this is a mixture-of-experts model with 128 experts, so each expert sees a small matmul per step, and steps are bound by memory traffic and overheads more than by arithmetic. We did not profile this.

### 6. A gateway that keeps a customer's request together

The gateway does four things vLLM does not:

- **Tokenizes in Rust.** The Hugging Face `tokenizers` crate runs in-process, so vLLM receives token ids and its Python API servers skip tokenization. The output matched Python's on all 3,270 test strings.
- **Sends one call per customer request.** All 20 prompts go in one completions request: one HTTP round trip and one JSON parse instead of twenty, and all 20 prompts reach the scheduler together.
- **Routes by question set.** A hash of the request's questions picks a home engine, so the same questions keep landing on the engine that has their options cached. vLLM's own data parallelism spreads a request's prompts across engines and assumes one GPU per engine.
- **Warms every engine at startup** with every question, so early traffic does not pay for cache misses.

We did not benchmark the gateway against vLLM's own tokenizing endpoint in isolation.

## What did not help

**Two engines on one GPU.** vLLM's engine runs its scheduler on one CPU thread. In an early offline test (about 440 computed tokens per request), that thread sat at 100% while the GPU was 78% busy, so two engines sharing the GPU under MPS looked like a way to double the scheduler. In the load test each request computed about 740 tokens, and the GPU became the bottleneck. Capacity stayed at about 72 requests/s with two engines, p95 got slightly worse, and each engine got an eighth of the single engine's KV cache. Scale out with one engine per GPU instead.

![Engine settings](docs/img/chart_tuning_20q.svg)

## Results

The router holds p95 under 100 ms up to 2,000 requests/s and saturates at 2,800 to 2,950. Past that the queue grows without bound: at 3,500 requests/s, p95 reached 8 s and requests began timing out.

![Router latency](docs/img/chart_router_b1.svg)

For 20-question requests, cutting computed tokens moves the knee of the latency curve to the right:

![Formats](docs/img/chart_formats_20q.svg)

All load tests use open-loop Poisson arrivals and measure latency from each request's scheduled send time, so a slow server cannot hide its queue. Every request carries a different query, so vLLM's full-prompt cache cannot serve repeats. The client ran on the GPU machine, so network time to your services comes on top. Raw output is in `h100_serving/results/`, and prompt layouts for each test are in [docs/test_formats.md](docs/test_formats.md).

## How it was built

![Offline pipeline](docs/img/pipeline.svg)

The adapter was trained on an A100 80 GB in Colab: bf16, one epoch, 750 steps, LoRA on the attention and MLP projections of every language layer. The A100 also ran the first serving experiments that found the prompt layout (step 2). Serving was then tuned on a Lambda H100 80 GB SXM5 with vLLM 0.35.0, torch 2.14 and CUDA 12.8.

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
