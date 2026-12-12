# Gemma decider: a fast multiple-choice router on vLLM

A LoRA-tuned `google/gemma-4-26B-A4B-it` answers multiple-choice questions about a user message: intent routing, yes/no checks and 0–N scores. For each question it returns a **calibrated probability for every option**, read from a single forward pass. It is served by vLLM behind a small Rust gateway.

Target workload: **20 questions per customer request, p95 latency ≤ 100 ms (≤ 125 ms acceptable), as many requests/s as possible.**

Work so far: training on an A100 80 GB (Colab), then serving tests on a Lambda **1× H100 80 GB SXM5**. Status as of 2026-12-12.

**Docs:** [architecture](docs/architecture.md) (Rust gateway, tokenization, engine, prompt layout) · [test formats](docs/test_formats.md) (A20, B20, B1 prompt structure and results)

![Serving architecture](docs/img/architecture.png)

## Headline: single-question search router on 1 H100

![B1 router latency vs load](docs/img/chart_router_b1.png)

**2,000 requests/s at p50 60 ms, p95 81–86 ms, 0 errors** (two runs). One question per request: route a grocery search query to fast, RAG or agentic search.

| Load (req/s) | p50 | p95 | p99 |
|---|---|---|---|
| 200 | 25 ms | 31 ms | 34 ms |
| 1,000 | 36 ms | 45 ms | 57 ms |
| **2,000** | **60 ms** | **81–86 ms** | 92–100 ms |
| 2,500 | 88 ms | 123–134 ms (two runs) | 146–164 ms |
| ~2,800–2,950 | capacity: beyond this the queue grows without bound | | |

What this includes and assumes:
- **Full path:** Rust gateway → vLLM → calibrated answer, measured from each request's scheduled send time with open-loop Poisson arrivals. The load generator ran on the same machine; network time between your services and the GPU box comes on top.
- **Queries:** grocery search terms averaging ~3 tokens (80% short terms, 10% long-tail questions, 10% agentic requests). The options menu and question are cached, so ~10 tokens are computed per request.
- **Speed only:** the plain prompt format; the current adapter was trained on the chat template, so answers aren't valid until it's retrained on this format. Retraining doesn't change the prompt shape, so speed is unaffected.
- **Settings:** 1 vLLM engine, merged LoRA in FP8, prefix caching, CUDA graphs and steps up to 8,192 tokens, `ulimit -n 65536` on the gateway.
- **Planning:** about 2,000 req/s per H100 for p95 ≤ 100 ms; for lower p50, run 1,000–1,500 req/s per GPU and add GPUs. About $0.68 per million decisions at $4.89/hr, at 2,000 req/s.
- Prompt layout: [docs/test_formats.md](docs/test_formats.md#b1-1-question-per-request-the-search-intent-router). Raw output: `h100_serving/results/plain_results.txt` (rows `B1` and `B1-ulimit`).

## Contents

| Path | What it is |
|---|---|
| `checkpoint/adapter/` | Adapter config and `decision_config.json` (prompt format, letter readout, calibration temperatures). The weights, `adapter_model.safetensors` (149 MB), are attached to the GitHub release **adapter-v1**: `gh release download adapter-v1 -D checkpoint/adapter` |
| `data/` | `demo_train.jsonl`, `demo_dev.jsonl`: training and held-out data |
| `notebooks/` | Colab and Lambda notebooks plus the scripts that generate them (`make_nb*.py`) |
| `a100/` | A100 benchmark scripts: single-question, prefix-caching and multi-question layouts |
| `h100_serving/gateway/` | Rust gateway (`src/main.rs`) and open-loop load generator (`src/bin/loadgen.rs`) |
| `h100_serving/scripts/` | LoRA merge, gateway config builders, vLLM launch scripts, accuracy check, traffic generator |
| `h100_serving/results/` | Raw outputs of every H100 run quoted below |
| `h100_serving/salvage/` | Everything copied off the H100 before shutdown: server logs, configs, traffic files, scripts as run, machine and software versions |
| `docs/` | [architecture](docs/architecture.md), [test formats](docs/test_formats.md), images in `docs/img/`, generators in `docs/diagrams/` |

## Architecture

```
client ──POST /decide {message, questions:[{menu, text}] × 20}──▶ Rust gateway (axum + tokio)
                                                                  │ 1. tokenize message once, each question once (HF tokenizers, Rust)
                                                                  │ 2. build 20 token-id prompts: [cached menu prefix][question][message][tail]
                                                                  │ 3. pick ONE engine (cache-affinity hash on the menu set, spill if overloaded)
                                                                  │ 4. ONE batched /v1/completions call, max_tokens=1, logprobs for the 26 letters
                                                                  ▼
                                                        vLLM 0.35 engine (H100)
                                                        merged LoRA, FP8 weights, prefix cache,
                                                        CUDA graphs up to 8,192 tokens
                                                                  │
                                       ◀── per question: softmax over its n options, temperature by type ──┘
response {answers:[{menu, answer:"B", probs:[…]}], engine}
```

**Prompt layout** (per question):

```
[bos + system + options menu, padded to a 128-token boundary]   ← identical across requests: served from vLLM's prefix cache
# Question\n{question text}\n\n# State\n{message}                ← computed per request
<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Answer: (   ← chat-template tail; next token is the answer letter
```

- **One token per question, no reasoning.** The thinking channel is opened and closed empty. The answer is the probability of each option letter after `Answer: (`. One forward pass gives the full distribution, which is what the calibration was fitted on.
- **Readout:** `logprob_token_ids` = the 26 letter ids plus `return_tokens_as_token_ids`. The gateway renormalizes over the question's n options and applies the per-type temperature: choice 1.13, yes/no 1.17, score 1.14.
- **The gateway's job:**
  - Tokenize in Rust, so vLLM's Python front end only parses token ids.
  - Keep a customer's 20 questions together in one call to one engine, so they share a scheduler step and the cached menus.
  - Route by menu set so each engine's prefix cache stays warm.
  - Warm every engine at startup.

## Training (A100 80 GB, Colab)

- LoRA on attention and MLP projections of all language layers (205 modules), bf16, 1 epoch, 750 steps on `demo_train.jsonl`.
- Held-out test half:

  | | Accuracy | NLL | ECE |
  |---|---|---|---|
  | Base model, untrained | 81.4% | 2.30 | 0.18 |
  | Trained | **87.0%** | **0.354** | 0.03 |

- Only the adapter is stored (Google Drive `MyDrive/decider-26b-a4b`, and this repo's release adapter-v1). Base and merged weights are never stored; the merge is rebuilt on the serving machine.

## A100 serving results (bf16, LoRA on, offline vLLM)

| Setup | Result |
|---|---|
| Message first, then question (240-token prompts) | 100 req/s with LoRA, 110 without |
| **Options first + prefix caching** | 6–15× more |
| Options first, prefix aligned to 128-token blocks, 1 question/message | 454 messages/s, p50 28 ms |
| Same, 5 questions/message | 109 messages/s = **547 questions/s**, p50 55 ms |
| Same, 20 questions/message | 25 messages/s = 498 questions/s, p50 75 ms |

Above that the A100 was **CPU-bound**: the GPU was only 62–72% busy, because vLLM's scheduler is one Python thread.

## H100 serving results

### Offline engine throughput (LoRA on, options first, aligned)

| Questions/message | bf16 questions/s, p50 / p90 | FP8 questions/s, p50 / p90 |
|---|---|---|
| 1 | 1,098 (long run), 17 / 18 ms | 197, 15 / 15 ms (short run, startup stall) |
| 5 | 1,228, 33 / 36 ms | 919, 28 / 31 ms |
| 20 | 1,346, 41 / 96 ms | **1,465**, 35 / 98 ms |

**Accuracy check of the served model:** the LoRA was merged into the weights (`merge_lora.py`, W += B·A in fp32) and served in FP8. It scored **86.8% / NLL 0.352**, the same as the notebook's 87.0% / 0.354.

### Online, through the gateway

Workload: 20 questions per request, 20 fixed menus, a unique message per request, Poisson arrivals, latency measured from the scheduled arrival time, and 20–30 s per rate.

| Setup | Max req/s, p95 ≤ 100 ms | Max req/s, p95 ≤ 125 ms | Capacity |
|---|---|---|---|
| 1 engine, default CUDA graphs (≤ 512 tokens) | none (p95 117 ms already at 10) | ~10 (p95 117 ms) | — |
| 1 engine, CUDA graphs ≤ 4,096 tokens | **30** (p50 55, p95 89 ms) | ~38 | ~71 req/s |
| 2 engines on one GPU (MPS), graphs ≤ 4,096 | 30 (p95 93 ms) | ~38 | ~73 req/s |
| **1 engine, graphs ≤ 8,192 + 8,192-token step cap (final)** | **30–35** (p95 85 / 101 ms) | **45** (p50 66, p95 119 ms) | ≥ 59 req/s (not pushed further) |

![p95 vs load for each engine setting](docs/img/chart_tuning_20q.png)

**Best so far: 45 customer requests/s = 900 questions/s at p95 ≤ 125 ms on one H100.** That's about $30 per million customer requests at $4.89/hr.

### Plain prompt format and grocery traffic (speed only)

These runs drop the chat-template tail (`prep_plain.py`) and send grocery search queries (`make_grocery_terms.py`): 80% short terms such as "milk", 10% long-tail questions such as "help me plan for taco night", and 10% agentic requests such as "find deals this week". The current adapter never saw this format, so **answers are not meaningful; these tests measure speed only.** Exact prompt layouts are in [docs/test_formats.md](docs/test_formats.md).

![Prompt layout: cached vs computed](docs/img/prompt_layout.png)

![Plain format vs chat template](docs/img/chart_formats_20q.png)

| Test | Computed tokens / request | Max req/s, p95 ≤ 100 ms | Max req/s, p95 ≤ 125 ms |
|---|---|---|---|
| Chat-template baseline (above) | ~740 | 30 | 45 |
| **A20:** 20 questions, question text sent per request | ~430 | **80** (p95 89 ms) | **90** (p95 109 ms) |
| **B20:** 20 questions, question cached per menu, only the query computed | ~205 | **100** (p95 98 ms) | ~100–110 |
| **B1:** 1 question, search intent router (fast / RAG / agentic) | ~10 | **2,000** (p50 61, p95 84 ms) | **2,500** (p50 88, p95 123 ms) |

## Learnings

1. **Put what's shared first and align it to the cache block.** vLLM's prefix cache works in whole blocks: 128 tokens for this model on these GPUs. Options and instructions go first, padded to a 128-token multiple, and the per-request text goes last. That alone gave 6–15× on the A100. In the menu test, 83.4% of prompt tokens came from the cache.
2. **Raise the CUDA graph size.** vLLM captures graphs only up to 512 tokens per step by default. A 20-question request is ~740 new tokens, so every step ran without graphs. Raising `max_cudagraph_capture_size` cut single-request latency from 55 to 38 ms and moved the p95-under-100-ms rate from none (even 10 req/s missed) to 30 req/s. Going to 8,192 and capping steps at 8,192 tokens added ~5 req/s at the 125 ms limit.
3. **The bottleneck depends on tokens computed per request.**
   - Few computed tokens (fixed questions, ~440 per request): the engine's single Python scheduler thread is the limit (one core at 100%, GPU ~75%).
   - Question text computed per request (~740 tokens): the GPU is the limit.
   - So the best lever now is **fewer computed tokens per question**: shorter wrapping, and caching the question text when it's fixed per menu.
4. **More engines on one GPU didn't help once the GPU was the limit.** Two vLLM engines under MPS reached the same capacity as one (~72 req/s) with slightly worse tail latency. MPS beats MIG for this, since both engines share all compute, but neither creates GPU time. Scale with more GPUs, one engine each, behind the same gateway.
5. **Keep a customer's questions together.** One batched call per customer request to one engine keeps the 20 questions in the same scheduler step and on the engine whose cache holds their menus. vLLM's built-in data parallelism spreads prompts across engines and assumes one GPU per engine.
6. **The MoE model is far from peak FLOPs.** It has 128 experts with a few active per token. A step of a few thousand tokens gives each expert a small matrix multiply, so FP8 helps less than you'd expect (+9% at 20 questions). Bigger steps are more efficient but break the latency target.
7. **Benchmark hygiene matters.**
   - Use open-loop arrivals with latency measured from the scheduled send time.
   - Use a unique message per request; repeated prompts hit vLLM's full-prompt cache and inflate results.
   - Discard the first rate (warm-up).
   - Don't trust short runs: a one-off ~4 s stall made one test look 4× slower.
8. **Merge the LoRA for serving.** Merged FP8 matched the LoRA's accuracy and avoids LoRA kernels in every step.

## Next steps

1. **Retrain for the serving layout:** options → question → message, with a short plain tail (`\nAnswer: (`) instead of the chat template. Options-first accuracy is currently unmeasured, and the plain format cuts computed tokens per question by about a third.
2. **Re-run the accuracy check** (`scripts/bench.py`) on the retrained, merged FP8 model, then the same gateway sweep.
3. **Scale out:** N GPUs × 1 engine behind the gateway, which already supports several backends.

## Before production

The gateway is a benchmark build. Two gaps to close first:
- **Special-token smuggling:** user text is tokenized with special tokens enabled in the vocabulary, so a message containing `<turn|>` or `<|turn>` would become real control tokens and could steer the answer. Fix: reject or strip added-token strings in `message` and question `text`, or return 400 if any special-token id appears after encoding.
- **No limits or auth:** it listens on `0.0.0.0:9000` without authentication and accepts any number of questions and any message length, and `/health` returns backend URLs. Fix: cap questions per request (for example 20) and message length, reject duplicate menus, bind to localhost or add auth, and drop backend URLs from `/health`.
- **Error detail leaks:** 502 replies pass vLLM's error text and the engine index back to the client. Fix: return a generic error and log the detail on the server.
- **Overload:** no load shedding; past capacity, latency grows to seconds. Fix: return 429 above an in-flight limit, and raise `ulimit -n` (the 1,024 default caused errors at ~3,000 req/s).

## Running it

On a GPU machine with vLLM 0.35 (Python 3.12) and Rust:

```bash
python scripts/merge_lora.py                        # base from Hugging Face + checkpoint/adapter → ~/merged (local disk only)
python scripts/prep_gateway.py                      # menus, letter ids, temperatures → gateway_config.json
./scripts/serve1_final.sh                           # vLLM on :8001
cd gateway && cargo build --release
./target/release/decider-gateway --backends http://127.0.0.1:8001          # :9000
./target/release/loadgen --rates 30,20,30,40,50 --duration 30            # first rate is warm-up
```

Paths in the scripts assume the Lambda layout (`~/merged`, `~/decider`, `~/gateway`).
