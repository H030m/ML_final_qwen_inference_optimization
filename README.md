# Qwen3-235B 推論最佳化（HPC-AI 2026）

這個 repo 整理一個學生團隊在 HPC-AI 2026 競賽 Qwen3-235B 推論題的做法、執行方式與驗證方式，作為機器學習課第 1 組期末專案的補充材料。`run-example/` 是能完整跑起來的腳本和執行 log，其他資料夾是說明、片段與量測資料。`kernels/` 有兩個附程式碼的 kernel 修改。完整的 SGLang 修改與 drafter 的訓練程式屬於競賽成果，沒有公開，需要的話可以另外私下提供。

題目是在 2 x 8 張 H200 (共 16 張 GPU) 上用 SGLang 服務 Qwen3-235B (FP8 checkpoint，不重新量化)，輸入 4000 token、輸出 200 token。要求 TTFT <= 3000 ms、ITL <= 20 ms，至少 90% 的請求達標，成績是 good-token throughput (只計達標請求的輸出 token)。

## 結果

| 項目 | good tok/s |
| --- | --- |
| 主辦方共同 baseline | 1,832 |
| 我們的 Basic (未修改的官方 SGLang 加上我們訓練的 DFlash2 drafter) | 7,311.4 |
| 最終版 | 11,678 |

最終版約為 baseline 的 6.37 倍、Basic 的 1.60 倍。準確度相對未修改的 SGLang 是 MATH-500 100.42%、MMLU-Pro 100.11%。

本組成員來自清大的 Fable 6.7 和 TODO 兩支隊伍。Fable 6.7 獲得 1st Place 與 Best HPC Performance Award，TODO 獲得 3rd Place 與 Best AI Performance Award。

四項優化有 PD disaggregation (最終 13P:3D)、pipelined prefill (最多 +15.1%)、kernel 微調 (每項 +1.0 到 1.3%)，還有 speculative decoding (自訓 DFlash2 drafter 取代 EAGLE3，每個 token 19.9 ms 降到 13.6 ms)。各項的提升是分別量的，彼此有重疊，不能相加或相乘推回 1.60 倍。

## 目錄

- `report/`: 書面報告的 PDF 與 LaTeX 原始檔。
- `run-example/`: 能完整跑起來的 PD 部署腳本 (2 個 prefill worker、2 個 decode worker、router 加 aiperf)，附一次完整執行的 log。
- `runs/`: 最終版與 Basic 兩次正式量測的 aiperf 輸出、輸出比對結果，以及 Basic 的 server log 和 GPU 取樣。
- `benchmark/`: 官方 benchmark 的 aiperf 指令，以及 PD 啟動流程的骨架腳本 (含佔位符)。
- `verification/`: accuracy gate 與各科結果、28 個 prompt 的輸出比對腳本、bit-exact 比對流程、paired bootstrap 腳本、SLO 判定方式。
- `kernels/`: kernel 微調的簡單例子 (說明加短片段)，以及兩個附程式碼的修改 (softmax 的 exp2、KV cache 寫入) 和一個移植到 SGLang 0.5.19 的相容性修復。
- `drafter/`: DFlash2 訓練流程示意，以及只改 gamma 的離線實驗 (腳本、數據、圖)。
- `data/key_results.csv`: 報告裡用到的幾個主要數字 (和書面報告一致)。
- `figures/`: 簡報的圖，對應 PD disaggregation (p.8 到 p.10) 與 speculative decoding (p.14、p.15)。

## 與書面報告的對應

書面報告的驗證方法一節對應 `verification/`，各項優化的數字與說明對應 `kernels/`、`drafter/` 與 `figures/`，實驗設定對應 `benchmark/`。報告與 repo 的數字以報告為準。
