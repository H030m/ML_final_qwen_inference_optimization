# runs

兩次正式量測的 log，都在 2 x 8 張 H200 上用官方的 aiperf 指令跑，SLO 是 TTFT 3000 ms、ITL 20 ms。

| 資料夾 | 版本 | 配置 | 併發數 N | 達標請求 | good tok/s |
| --- | --- | --- | ---: | ---: | ---: |
| `final/` | 最終版 | 13P:3D | 304 | 7,259 / 7,449 | 11,678 |
| `basic/` | Basic，未修改的官方 SGLang 加上我們訓練的 DFlash2 drafter | 12P:4D | 144 | 4,503 / 4,557 | 7,311.4 |

good tok/s 是 `profile_export_aiperf.json` 裡的 goodput 乘上每個請求的 200 個輸出 token。帳號、路徑、節點名和 job id 換成了 `<path>`、`<node>`、`<job>` 這類佔位符，Basic 的啟動參數、啟動階段的 log，以及 batch log 裡的 token 與記憶體欄位也拿掉了，其他內容沒有改。

## 每個資料夾裡有什麼

- `aiperf/`: aiperf 的完整輸出。`profile_export_console.txt` 是終端機摘要，`profile_export_aiperf.json` 是完整數字，`phases/` 把 warmup 和正式量測分開存，`aiperf.log` 是 aiperf 自己的 log。
- `correctness/`: 送固定的 28 個 prompt，`summary.json` 記下每個輸出的 sha256。`basic/` 有 benchmark 前後各一次的結果，`final/` 只有一次。`basic/correctness/diff_pre_post.txt` 是前後兩次的比對結果，28 個全部相同。比對腳本在 `verification/pd-correctness/`。
- `basic/workers/`: 7 個 SGLang worker 的運行 log，只留版本、啟動完成，以及每個 batch 的請求數、接受長度和 throughput。`worker_N.info` 是這個 worker 的角色、所在節點和用到的 GPU。啟動參數沒有公開。
- `basic/gpu_telemetry/`: 量測期間每張 GPU 的 nvidia-smi 取樣，包括功耗、時脈、使用率和溫度。

最終版的 server log 含有我們修改過的部分，因此沒有放。
