#!/bin/bash
# Waits for the running sweep, then runs the plain-format tests with grocery queries:
#   A20: 20 questions, question text computed per request   B20: 20 questions, only the query computed
#   B1 : 1 question (intent router: fast / RAG / agentic search), only the query computed
OUT=~/plain_results.txt; : > $OUT
while pgrep -x loadgen >/dev/null || ! grep -q "^    60.0" ~/sweep_final.txt 2>/dev/null; do sleep 5; done
echo "STATUS chat-template sweep done" >> $OUT
cd ~/gw && ~/.cargo/bin/cargo build --release -q 2>&1 | grep -E "^error" >> $OUT
~/vllm-env/bin/python ~/prep_plain.py 2>&1 | grep -v Warning >> $OUT
run() {  # config questions rates label
  pkill -x decider-gateway; sleep 1
  nohup setsid ~/gw/target/release/decider-gateway --backends http://127.0.0.1:8001 --config ~/gateway/$1 > ~/gateway.log 2>&1 < /dev/null &
  for i in $(seq 1 30); do grep -q listening ~/gateway.log && break; sleep 1; done
  echo "STATUS $4 ($(head -c 200 ~/gateway.log | tr "\n" " "))" >> $OUT
  ~/gw/target/release/loadgen --messages ~/gateway/messages_grocery.jsonl --no-ref --questions ~/gateway/$2 --rates $3 --duration 20 2>&1 | sed "s|^|$4 |" >> $OUT
}
run gateway_plain_A.json questions_plain_A.json 40,30,40,50,60,70,80,90 "A20"
run gateway_plain_B.json questions_plain_B.json 60,40,60,80,100,120,140 "B20"
run gateway_plain_B.json questions_router_B.json 400,200,400,600,800,1000,1200,1500,2000 "B1"
echo "STATUS PLAIN DONE" >> $OUT
