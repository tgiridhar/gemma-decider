# Architecture

> **Terms.** *Query*: the user's text, sent in the API field `message`. *Question*: what the model is asked about the query, with a fixed list of *options*; in the API a question and its options form a `menu`, and the question's wording is `text`. *Request*: one query plus 1 to 20 questions.

A Rust gateway in front of vLLM serves a LoRA-tuned **Gemma 4 26B-A4B** (MoE: 26B parameters, ~4B active per token) as a **multiple-choice decision engine**. A request carries one user message, such as a search query, and up to 20 questions. Each question picks one option from a fixed menu. The answer to every question comes back as **calibrated probabilities over its options**, from **one forward pass**, with no text generation and no reasoning.

![Serving architecture](img/architecture.svg)

## Components

Text version:

```
 ┌──────────┐  POST /decide                    ┌─────────────────────────────────────────────┐
 │  client  │  {message,                       │  Rust gateway  (axum + tokio, one binary)   │
 │ (search  │   questions:[{menu,text}]×N} ───▶│                                             │
 │  front   │                                  │  ① tokenize: HF `tokenizers` crate, in-proc │
 │  end)    │ ◀─── {answers:[{menu,answer,     │  ② assemble N token-id prompts              │
 └──────────┘        probs:[…]}], engine}      │  ③ choose ONE engine (cache affinity)       │
                                               │  ④ ONE batched HTTP call per request        │
                                               │  ⑤ softmax over each question's options,    │
                                               │     temperature by question type            │
                                               └────────────────────┬────────────────────────┘
                                                                    │ POST /v1/completions
                                                                    │ prompt = [[ids…], [ids…], …]   (N lists)
                                                                    │ max_tokens 1, logprobs of the 26 letter ids
                                                                    ▼
                                      ┌──────────────────────────────────────────────────────────┐
                                      │  vLLM 0.35 server (one per GPU)                          │
                                      │                                                          │
                                      │  API server processes ×4 ── parse JSON, detokenize-free  │
                                      │            │ (ZMQ)                                       │
                                      │  EngineCore (1 process): scheduler loop, one CPU thread  │
                                      │   • continuous batching, chunked prefill                 │
                                      │   • prefix cache: 128-token blocks, hash-matched         │
                                      │   • ≤ 8,192 tokens per step                              │
                                      │            │                                             │
                                      │  GPU (H100 80 GB):                                       │
                                      │   • merged LoRA weights, FP8 (online quantization)       │
                                      │   • CUDA graphs for steps up to 8,192 tokens             │
                                      │   • KV cache ≈ 190k tokens                               │
                                      └──────────────────────────────────────────────────────────┘
```

### 1. Gateway (Rust): `h100_serving/gateway/src/main.rs`, ~230 lines

| Step | What it does | Why |
|---|---|---|
| **Startup** | Loads `gateway_config.json`: each menu's **pre-tokenized, block-aligned prefix ids**, the letter token ids, per-type temperatures and the prompt format strings. Loads `tokenizer.json` into the Rust `tokenizers` crate. Then **warms every engine** with one request that touches every menu. | No per-request work on the fixed parts. Menus are in each engine's prefix cache before traffic arrives. |
| **Tokenization** | The query is tokenized **once** per request; each question's wording once. Menu prefixes are already ids. A `--selftest` mode checks the Rust tokenizer against Python's ids (3,270 cases, 0 mismatches). | vLLM receives token ids only, so its Python API servers skip tokenization, which is otherwise a CPU cost per prompt. |
| **Prompt assembly** | For each question: `prefix_ids(menu) ++ ids(question_format(text)) ++ ids(message + tail)`. The JSON body is written as strings directly; menu prefixes are pre-serialized at startup. | Minimal allocation; no JSON tree for ~20 × 300 ids. |
| **Engine choice** | Hash of the request's menu set → "home" engine. Spill to the least-loaded engine if home has more than `--spill-slack` (40) more questions in flight. In-flight counts are atomics, released by a drop guard. | **Request-aware:** all of a customer's questions go to one engine in one call and share a scheduler step. **Cache-aware:** the same menu set keeps landing where its prefixes are cached. |
| **Engine call** | One `POST /v1/completions` with `prompt` as a list of N id lists, `max_tokens: 1`, `temperature: 0`, `logprobs: 1`, `logprob_token_ids: [26 letter ids]`, `return_tokens_as_token_ids: true`. One pooled keep-alive client with `TCP_NODELAY`. | One round trip per customer request. vLLM batches the N prompts internally. |
| **Readout** | For each question, take the logprobs of its first n letters, divide by the type's temperature (choice 1.13, yes/no 1.17, score 1.14) and apply softmax. The answer is the argmax letter. | Calibrated probabilities over the valid options only; letters beyond n can't win. |
| **API** | `POST /decide`, `GET /health` (in-flight per engine). | |

The **load generator** (`src/bin/loadgen.rs`) sends open-loop Poisson arrivals at fixed rates and measures latency from each request's *scheduled* send time, so a slow server can't hide queueing. It reports achieved rate, errors and p50/p90/p95/p99/max per rate.

### 2. vLLM engine: `h100_serving/scripts/serve1_final.sh`

| Setting | Value | Reason |
|---|---|---|
| Weights | Base + LoRA **merged** (`merge_lora.py`, W += B·A in fp32), served with `--quantization fp8` | No LoRA kernels per step; FP8 is faster. Accuracy matched the LoRA (86.8% vs 87.0%). |
| `--enable-prefix-caching` | on | Menus (≥ 83% of prompt tokens) are computed once and reused. |
| `--compilation-config {"max_cudagraph_capture_size": 8192}` + `--max-num-batched-tokens 8192` | | Default graphs stop at 512 tokens; a 20-question step is ~740 tokens. Every step now runs as a CUDA graph. |
| `--api-server-count 4` | | Front-end JSON parsing spread over 4 processes. |
| `--max-num-seqs 256`, `--max-model-len 4096`, `--gpu-memory-utilization 0.90` | | |
| `--max-logprobs 26`, `--limit-mm-per-prompt` all 0 | | Allow letter logprobs; text only. |
| Access log off, uvicorn log level warning | | Less per-request CPU. |

**One engine per GPU.** Two engines sharing one H100 under MPS gave the same capacity with worse tail latency, because the GPU, not the engine thread, was the limit. Scale out with one engine per GPU, all behind the same gateway (`--backends a,b,c`).

### 3. Prompt: the key to throughput

![Prompt layout](img/prompt_layout.svg)

```
┌──────────────── cached (identical across requests) ───────────────┐┌──── computed per request ────┐
<bos> system prompt  Options: (A)…(B)…(C)…  [Q: question]  pad→128k ││ [Q: question] Query: {term}  │ \nAnswer: (  → next-token logprobs of A, B, C…
└───────────────────────────────────────────────────────────────────┘└──────────────────────────────┘
```

- **Shared content first, variable content last.** vLLM reuses cached KV only for an exact prefix match.
- **Pad the shared part to a multiple of 128 tokens.** The prefix cache works in whole 128-token blocks; a partial block is recomputed every time.
- **Cost per request ≈ computed tokens only:** 20 questions × (question wording, if sent per request, + query + 4-token tail). Exact layouts of the tested variants are in [`test_formats.md`](test_formats.md).

### 4. Offline pieces (not in the request path)

![Offline pipeline](img/pipeline.svg)

| Piece | Where |
|---|---|
| LoRA training (A100 80 GB, Colab) | notebook on Google Drive; adapter in release `adapter-v1` |
| Merge adapter into base (on the GPU box, local disk only) | `scripts/merge_lora.py` |
| Build menu prefixes and gateway config | `scripts/prep_gateway.py` (chat-template format), `scripts/prep_plain.py` (plain format) |
| Accuracy check of the served model | `scripts/bench.py` |
| Test traffic | `scripts/make_grocery_terms.py` |

## Where a request's time goes

Only end-to-end latency was measured; the stages were not timed separately.

- A single 20-question request on an idle engine takes 38 ms end to end (chat-template format, CUDA graphs up to 4,096 tokens). Almost all of that is the engine's forward pass over the request's ~740 new tokens; the gateway's tokenization and JSON work are small strings and integer lists.
- Under load, latency grows because requests wait for the next scheduler step and steps get bigger. At 30 requests/s the same request takes p50 52 ms and p95 85 ms.
- The router's single question takes 25 ms p50 at 200 requests/s, which bounds the fixed per-request cost of the whole path (HTTP, gateway, vLLM front end, one small forward pass).
