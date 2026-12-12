#!/bin/bash
# One vLLM engine on the whole H100: FP8 weights (merged LoRA), prefix caching, token-id prompts from the gateway.
exec ~/vllm-env/bin/vllm serve ~/merged --served-model-name decider --port 8001 \
  --quantization fp8 --dtype bfloat16 --max-model-len 4096 \
  --max-num-seqs 256 --max-num-batched-tokens 16384 --enable-prefix-caching \
  --gpu-memory-utilization 0.90 --limit-mm-per-prompt "{\"image\":0,\"audio\":0,\"video\":0}" \
  --max-logprobs 26 --api-server-count 4 \
  --compilation-config "{\"max_cudagraph_capture_size\": 4096}" \
  --disable-uvicorn-access-log --uvicorn-log-level warning
