#!/bin/bash
# PD disaggregation 啟動流程的骨架：prefill workers、decode worker、router 三步。
# 只列公開 SGLang 的參數；<> 內是佔位符，不能直接執行。
# 最終配置是 13P:3D（13 張 prefill GPU、3 張 decode GPU）；
# 這裡的迴圈與 TP 大小只示意結構，實際數字依拓樸而定。
umask 077
MODEL_PATH="<MODEL_PATH>"          # Qwen3-235B FP8 checkpoint
PREFILL_HOST="<PREFILL_HOST>"
DECODE_HOST="<DECODE_HOST>"
ROUTER_HOST="<ROUTER_HOST>"

# 步驟 1：prefill workers（每個 worker 佔一組 GPU，各用自己的 port 與 bootstrap port）
for i in $(seq 0 $((<NUM_PREFILL> - 1))); do
  CUDA_VISIBLE_DEVICES="<GPU_SET_$i>" python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --disaggregation-mode prefill \
    --disaggregation-bootstrap-port "<BOOTSTRAP_PORT_$i>" \
    --tp-size "<PREFILL_TP>" \
    --host 0.0.0.0 --port "<PREFILL_PORT_$i>" &
done

# 步驟 2：decode worker
python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --disaggregation-mode decode \
  --tp-size "<DECODE_TP>" \
  --host 0.0.0.0 --port "<DECODE_PORT>" &

# 步驟 3：router。等所有 worker 的 /health 回應後再啟動。
# 每個 prefill 端點要附上它的 bootstrap port。
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --policy round_robin \
  --prefill "http://$PREFILL_HOST:<PREFILL_PORT_0>" "<BOOTSTRAP_PORT_0>" \
  --decode "http://$DECODE_HOST:<DECODE_PORT>" \
  --host 0.0.0.0 --port "<ROUTER_PORT>" &

wait
# 之後執行 run_aiperf.sh，ROUTER_ADDR 指向 router。
