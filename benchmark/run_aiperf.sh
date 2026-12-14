#!/bin/bash
# 官方 benchmark 的 aiperf 指令。ROUTER_ADDR 是 router 的 host:port，N 是併發數。
# 輸入固定 4000 token、輸出固定 200 token；goodput 的 SLO 為 TTFT 3000 ms、ITL 20 ms。
umask 077
ROUTER_ADDR="${ROUTER_ADDR:-<ROUTER_HOST>:<ROUTER_PORT>}"
N="${N:-<CONCURRENCY>}"
MODEL=qwen3-235b

aiperf profile \
  --url "http://${ROUTER_ADDR}" \
  --endpoint-type chat \
  --endpoint /v1/chat/completions \
  --model "${MODEL}" \
  --tokenizer Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --streaming \
  -H 'Accept: text/event-stream' \
  --concurrency "${N}" \
  --workers-max "${N}" \
  --api-key NOT_USED \
  --warmup-duration 60 \
  --benchmark-duration 120 \
  --benchmark-grace-period 30 \
  --synthetic-input-tokens-mean 4000 \
  --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 200 \
  --output-tokens-stddev 0 \
  --extra-inputs min_tokens:200 \
  --extra-inputs max_tokens:200 \
  --extra-inputs ignore_eos:true \
  --extra-inputs temperature:0.0 \
  --extra-inputs repetition_penalty:1.0 \
  --num-dataset-entries 12800 \
  --random-seed 2026 \
  --cache-bust first_turn_prefix \
  --goodput "time_to_first_token:3000 inter_token_latency:20" \
  --ui simple
