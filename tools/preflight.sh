#!/bin/bash
# 啟動多節點 LLM 服務前的環境檢查。每個節點各跑一次，只讀取資訊，不修改系統。
# 目的是在載入模型權重之前先找出環境問題。
# 用法: bash preflight.sh [預期的 GPU 數]
WANT_GPUS="${1:-}"
FAIL=0
pass() { echo "[ok]   $*"; }
warn() { echo "[warn] $*"; }
bad()  { echo "[fail] $*"; FAIL=1; }

# 1. 編譯器: FP8 的 GEMM kernel 會在執行時即時編譯
for c in g++ nvcc; do
  if command -v "$c" >/dev/null 2>&1; then pass "$c: $(command -v "$c")"; else bad "找不到 $c，即時編譯會失敗"; fi
done

# 2. 執行庫
for lib in libcudart.so libstdc++.so.6; do
  if { ldconfig -p || /sbin/ldconfig -p; } 2>/dev/null | grep -q "$lib" || ls ${LD_LIBRARY_PATH//:/ } 2>/dev/null | grep -q "$lib"; then
    pass "$lib"
  else
    warn "ldconfig 與 LD_LIBRARY_PATH 都沒有 $lib，請確認環境有自帶"
  fi
done

# 3. GPU 數量
if command -v nvidia-smi >/dev/null 2>&1; then
  N=$(nvidia-smi -L 2>/dev/null | wc -l)
  if [ -n "$WANT_GPUS" ] && [ "$N" != "$WANT_GPUS" ]; then bad "GPU 數 $N，預期 $WANT_GPUS"; else pass "GPU 數 $N"; fi
else
  bad "找不到 nvidia-smi"
fi

# 4. 鎖定記憶體上限: RDMA 註冊記憶體時需要，太小會在跨節點傳輸時才失敗
M=$(ulimit -l)
if [ "$M" = unlimited ]; then pass "max locked memory: unlimited"; else warn "max locked memory: $M KB，RDMA 註冊大塊記憶體可能失敗"; fi

# 5. InfiniBand
if [ -d /sys/class/infiniband ]; then
  ACTIVE=$(cat /sys/class/infiniband/*/ports/*/state 2>/dev/null | grep -c ACTIVE)
  if [ "$ACTIVE" -gt 0 ]; then pass "InfiniBand active port: $ACTIVE"; else bad "沒有 active 的 InfiniBand port"; fi
else
  warn "沒有 InfiniBand 裝置"
fi

# 6. 共享記憶體
echo "[info] /dev/shm: $(df -h /dev/shm 2>/dev/null | awk 'NR==2 {print $4 " 可用，共 " $2}')"

if [ "$FAIL" = 0 ]; then echo "preflight: ok"; else echo "preflight: 有項目沒通過"; fi
exit "$FAIL"
