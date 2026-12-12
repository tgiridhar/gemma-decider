#!/bin/bash
# Waits for the vLLM install and the HF token, downloads the model, runs the peak test in bf16 then FP8.
LOG=~/decider/run.log; RES=~/decider/h100_results.txt; PY=~/vllm-env/bin/python
exec >> $LOG 2>&1
echo "STATUS waiting for install and token"
until ! pgrep -f "uv pip install" >/dev/null && $PY -c "import vllm" 2>/dev/null; do
  if ! pgrep -f "uv pip install" >/dev/null && ! $PY -c "import vllm" 2>/dev/null; then echo "STATUS FAILED install; see ~/install.log"; tail -20 ~/install.log; exit 1; fi
  sleep 10; done
echo "STATUS install done: $($PY -c 'import vllm, torch; print("vllm", vllm.__version__, "torch", torch.__version__)')"
until [ -s ~/.cache/huggingface/token ]; do sleep 5; done
echo "STATUS token found; downloading model"
t=$(date +%s)
$PY -c 'from huggingface_hub import snapshot_download as d; print(d("google/gemma-4-26B-A4B-it", allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"]))' || { echo "STATUS FAILED download"; exit 1; }
echo "STATUS model downloaded in $(( $(date +%s) - t )) s"
for q in none fp8; do
  echo "STATUS starting run quant=$q"
  echo "# $(date -u +%F' '%H:%M) quant=$q" >> $RES
  DECIDER_DIR=~/decider $PY ~/bench_multi.py --quant $q --ks 1,5,20 --layouts aligned > ~/decider/bench_$q.log 2>&1
  rc=$?
  grep -E "^(k=|prompt tokens|====)" ~/decider/bench_$q.log | tee -a $RES | sed 's/^/RESULT /'
  [ $rc -ne 0 ] && { echo "STATUS FAILED quant=$q (exit $rc)"; grep -v jit_monitor ~/decider/bench_$q.log | tail -25; }
done
echo "STATUS ALL DONE"
