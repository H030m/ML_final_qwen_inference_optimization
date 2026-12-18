# run-example

一套能完整跑起來的 PD disaggregation 部署腳本，加上一次完整執行的 log。腳本和 log 取自競賽主辦方的公開 repo
[hpcac/2026-APAC-HPC-AI](https://github.com/hpcac/2026-APAC-HPC-AI) 的 `3.1-firmus-logs/09-25013/` (commit `b4df529`)，內容沒有修改。

部署方式是 2 x 8 張 H200，一個節點跑 2 個 prefill worker (TP=4)，另一個節點跑 2 個 decode worker (TP=4、EP=4)，KV cache 用 NIXL 傳，前面接一個 SGLang router。benchmark 用 `official-aiperf.sh`，和 `benchmark/run_aiperf.sh` 是同一個 aiperf 指令，這次的併發數 N = 48。

## 執行

```
sbatch --export=ALL,N=48 firmus-09-official.sbatch
```

腳本假設 Slurm 加 enroot/pyxis，container image 和模型權重已經放在腳本開頭寫的路徑。換機器時改這幾個路徑就好。

## 檔案

- `firmus-09-official.sbatch`: 整個 job。起 4 個 worker、等 `/health`、起 router、跑 aiperf。
- `worker.sh`: 單一 SGLang worker 的啟動指令。
- `official-aiperf.sh`: aiperf 指令。
- `prefill-*.log`、`decode-*.log`、`router.log`: server 端的 log。
- `25013.out`、`25013.err`: Slurm 的輸出。
- `artifacts/qwen-openai-chat-concurrency48/`: aiperf 的輸出。`profile_export_console.txt` 是終端機上的摘要，`profile_export_aiperf.json` 是完整數字，`phases/` 把 warmup 和正式量測分開存。

## 這次執行的結果

數字來自 `profile_export_aiperf.json`。1,165 個請求裡有 1,134 個達到 SLO，good_request_fraction 0.973。goodput 9.16 req/s，每個請求輸出 200 token，換算成 good-token throughput 約 1,832 tok/s。TTFT 平均 1,541 ms，ITL 平均 17.5 ms。
