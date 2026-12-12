#!/bin/bash
PY=~/vllm-env/bin/python; OUT=~/decider/steady.log
for cfg in "--quant none" "--quant fp8" "--quant fp8 --no-lora"; do
  name=$(echo $cfg | tr -d " -")
  echo "STATUS start $cfg" >> $OUT
  DECIDER_DIR=~/decider $PY ~/bench_multi.py $cfg --ks 20 --layouts aligned --passes 2 > ~/decider/steady_$name.log 2>&1
  rc=$?
  grep -E "^  pass|^k=" ~/decider/steady_$name.log | sed "s|^|RESULT [$cfg] |" | sort -u >> $OUT
  [ $rc -ne 0 ] && { echo "STATUS FAILED $cfg"; grep -v jit_monitor ~/decider/steady_$name.log | tail -15; } >> $OUT
done
echo "STATUS STEADY DONE" >> $OUT
