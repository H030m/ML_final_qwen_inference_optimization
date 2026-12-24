# Qwen3-235B 推論最佳化（HPC-AI 2026）

## 輸出速度對照

![左邊是官方 baseline，右邊是我們加上 DFlash2 drafter 的 Basic](media/baseline-vs-basic.gif)

同一個 prompt、同樣的輸出，兩邊同時開始，原速播放。

| | 左: 官方 baseline | 右: 我們的 Basic (自訓 DFlash2 drafter) |
| --- | ---: | ---: |
| 寫完這段文字的時間 | 10.84 s | 5.50 s |
| 輸出速度 | 46.1 tok/s | 90.9 tok/s (1.97 倍) |
| 官方 benchmark 的 good-token throughput | 1,832 tok/s | 7,311 tok/s (3.99 倍) |

baseline 沒有用 speculative decoding，每一步只產生 1 個 token。Basic 先由 DFlash2 一次猜出好幾個 token，再讓 Qwen3-235B 一起驗證，所以每一步能輸出更多 token。good-token throughput 的差距除了 DFlash2，也包含 P:D 比例和啟動參數的調整。原始影片: [baseline](media/baseline.mp4)、[Basic](media/basic-dflash2.mp4)。

這個 repo 整理一個學生團隊在 HPC-AI 2026 競賽 Qwen3-235B 推論題的做法、執行方式與驗證方式，作為機器學習課第 1 組期末專案的補充材料。`run-example/` 是能完整跑起來的腳本和執行 log，其他資料夾是說明、片段與量測資料。完整的 SGLang 修改與 drafter 的訓練程式屬於競賽成果，沒有公開，需要的話可以另外私下提供。

題目是在 2 x 8 張 H200 (共 16 張 GPU) 上用 SGLang 服務 Qwen3-235B (FP8 checkpoint，不重新量化)，輸入 4000 token、輸出 200 token。要求 TTFT <= 3000 ms、ITL <= 20 ms，至少 90% 的請求達標，成績是 good-token throughput (只計達標請求的輸出 token)。

## 結果

| 項目 | good tok/s |
| --- | --- |
| 主辦方共同 baseline | 1,832 |
| 我們的 Basic (未修改的官方 SGLang 加上我們訓練的 DFlash2 drafter) | 7,311.4 |
| 最終版 | 11,678 |

最終版約為 baseline 的 6.37 倍、Basic 的 1.60 倍。準確度相對未修改的 SGLang 是 MATH-500 100.42%、MMLU-Pro 100.11%。

本組成員來自清大的 Fable 6.7 和 TODO 兩支隊伍。依照[主辦方的結果公告](https://www.hpcadvisorycouncil.com/pdf/9th-apac-hpc-ai-competition.pdf) (2026-11-16)，Fable 6.7 獲得 Champion 與 Best HPC Performance，TODO 獲得 Third Place 與 Best AI Performance。

四項優化有 PD disaggregation (最終 13P:3D)、pipelined prefill (最多 +15.1%)、kernel 微調 (每項 +1.0 到 1.3%)，還有 speculative decoding (自訓 DFlash2 drafter 取代 EAGLE3，每個 token 19.9 ms 降到 13.6 ms)。各項的提升是在不同配置下分別量的，沒有從 Basic 開始逐項累加，所以不能把它們相乘推回 1.60 倍。

## 不需要 GPU 就能執行的部分

只需要 Python 3，不用安裝套件:

```
python3 verification/check_results.py                      # 從原始輸出重算主要成績
python3 demo/spec_decode_toy.py                            # speculative decoding 示範
python3 demo/pd_ratio_sim.py --accept 2                    # P:D 比例模擬
python3 verification/bitdiff.py --self-test                # 逐位元比對工具
python3 kernels/moe-align-single-cta/reference_check.py    # MoE 分組的版面檢查
```

## 執行方式

`run-example/` 是一套可以跑起來的部署腳本，步驟如下。需要 2 個節點，每個節點 8 張 H200，中間接 InfiniBand，並且有 Slurm 加 enroot/pyxis。

1. 下載 FP8 checkpoint:

   ```
   hf download Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 --local-dir <模型目錄>
   ```

2. 準備兩個 container image，一個裝 [SGLang](https://docs.sglang.io/get_started/install.html) (要包含 sglang_router 和 NIXL)，一個裝 [aiperf](https://github.com/ai-dynamo/aiperf) (`pip install aiperf`)。
3. 把 `run-example/firmus-09-official.sbatch` 開頭的 partition、`SGLANG`、`AIPERF`、`MODEL` 改成自己的設定。
4. 送出 job:

   ```
   cd run-example
   mkdir -p runs
   sbatch --export=ALL,N=48 firmus-09-official.sbatch
   ```

5. 結果在 `runs/<job id>/` 底下的 `profile_export_console.txt`。goodput (req/s) 乘上 200 就是 good-token throughput。

測資不用下載。aiperf 會用固定的 seed (2026) 產生 12,800 筆 4000 token 的輸入，參數都寫在 `run-example/official-aiperf.sh`。

想試 speculative decoding，可以用公開的 EAGLE3 drafter [lmsys/SGLang-EAGLE3-Qwen3-235B-A22B-Instruct-2507-SpecForge-Meituan](https://huggingface.co/lmsys/SGLang-EAGLE3-Qwen3-235B-A22B-Instruct-2507-SpecForge-Meituan)，model card 裡有 SGLang 的啟動指令。那組指令和報告表 4 的量測條件不同，數字不能直接比較。

## 目錄

- `docs/`: PD disaggregation、pipelined prefill、speculative decoding 的原理說明，以及試過但沒有採用的方向。
- `media/`: baseline 與 Basic 的輸出速度對照影片。
- `demo/`: 用小模型和假設參數做的示範程式。
- `kernels/`: kernel 微調的例子、三個附程式碼的修改，以及移植到 SGLang 0.5.19 的相容性修復。
- `drafter/`: DFlash2 訓練流程示意，以及只改 gamma 的離線實驗 (腳本、數據、圖)。
- `verification/`: 重算成績的腳本、accuracy gate 與各科結果、輸出比對與逐位元比對工具、paired bootstrap 腳本。
- `runs/`: 最終版與 Basic 兩次正式量測的 aiperf 輸出、輸出比對結果，以及 Basic 的運行 log 和 GPU 取樣。
- `run-example/`: 能完整跑起來的 PD 部署腳本 (2 個 prefill worker、2 個 decode worker、router 加 aiperf)，附一次完整執行的 log。
- `benchmark/`: 官方 benchmark 的 aiperf 指令，以及 PD 啟動流程的骨架腳本 (含佔位符)。
- `tools/`: 啟動服務前的環境檢查，以及錯開啟動多個 server 的腳本。
- `data/key_results.csv`: 報告裡用到的幾個主要數字。
- `figures/`: 簡報的圖，對應 PD disaggregation (p.8 到 p.10) 與 speculative decoding (p.14、p.15)。

## 與書面報告的對應

| 報告 | repo |
| --- | --- |
| 2.2、3.1 PD disaggregation 與 P:D 比例 | `docs/pd-disaggregation.md`、`demo/pd_ratio_sim.py` |
| 3.2 Pipelined prefill | `docs/pipelined-prefill.md` |
| 3.3 Kernel 微調 | `kernels/README.md` |
| 2.3、3.4、5.2 Speculative decoding 與 DFlash2 | `docs/speculative-decoding.md`、`demo/spec_decode_toy.py`、`drafter/` |
| 4.1 環境 | `benchmark/`、`run-example/` |
| 4.2 怎麼驗證 | `verification/` |
| 5.1 整體 | `runs/`、`verification/check_results.py` |
| 6.2 gamma 實驗 | `drafter/experiments/` |
| 8 心得裡的啟動問題 | `tools/` |

## 沒有公開的部分

server 調整過的啟動參數、完整的 SGLang 修改、drafter 的權重與訓練程式都沒有放。只靠這個 repo 不能重現最終版或 Basic 的成績。
