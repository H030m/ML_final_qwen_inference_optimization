#!/bin/bash
# 錯開啟動多個 server，避免同時載入權重時互相搶 CPU、磁碟與共享記憶體。
# 每個指令寫成檔案裡的一行，依序啟動，前一個的 /health 回應後才啟動下一個。
# 用法: bash staggered_start.sh commands.txt port1 port2 ...
#   commands.txt 第 N 行對應第 N 個 port。TIMEOUT 可用環境變數調整 (秒)。
CMDS="${1:-}"; shift
TIMEOUT="${TIMEOUT:-1800}"
[ -f "$CMDS" ] || { echo "用法: bash staggered_start.sh commands.txt port1 port2 ..."; exit 1; }
LINES=$(grep -c . "$CMDS")
[ "$LINES" = "$#" ] || { echo "指令有 $LINES 行，port 有 $# 個，數量不同"; exit 1; }

PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
I=0
while IFS= read -r CMD <&3; do
  [ -n "$CMD" ] || continue
  I=$((I + 1)); PORT="${!I}"
  bash -c "$CMD" > "server_$I.log" 2>&1 &
  PID=$!; PIDS+=("$PID")
  T0=$SECONDS
  until curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
    kill -0 "$PID" 2>/dev/null || { echo "server $I 已結束，見 server_$I.log"; cleanup; exit 1; }
    [ $((SECONDS - T0)) -lt "$TIMEOUT" ] || { echo "server $I 超過 $TIMEOUT 秒沒有回應"; cleanup; exit 1; }
    sleep 2
  done
  echo "server $I ready: port $PORT，$((SECONDS - T0)) 秒"
done 3< "$CMDS"
echo "全部啟動完成"
wait
