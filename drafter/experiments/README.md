# drafter 離線實驗

在 4 張 H200 (TP=4) 上用未修改的 SGLang 0.5.19 跑 offline decode，batch 64，每筆輸入 4000 token、輸出 200 token，greedy。
drafter 權重固定，只改 gamma，也就是每一步送去 verify 的 draft token 數。每個設定跑兩輪，兩輪的 step time 差不到 0.2%，accept length 差不超過 0.01。

這組實驗只量 decode，和書面報告表 2 的 serving 量測條件不同，因此 step time 和每個 token 時間的數值不一樣。accept length 兩邊很接近，EAGLE3 是 1.52 對 1.50，DFlash2 是 2.54 對 2.56。

## 結果

- `gamma_sweep.csv`: 每個設定的 accept length、step time 和每個 token 時間 (`itl_ms = step_ms / accept_len`)。DFlash2 在 gamma = 4 時每個 token 最快，12.9 ms。gamma 再加大，accept length 停在 2.7 到 2.8，step time 卻繼續變長，因此最後用 gamma = 4。
- `step_breakdown.csv`: 用 torch profiler 的 GPU trace 把一步拆成 draft 和 verify。draft 只占一步的 2% 到 4%，時間幾乎都花在 target 的 verify。gamma 從 4 加到 8，verify 裡的 all-reduce 從 5.0 ms 變成 9.8 ms，attention 只多 10%。trace 量到的時間比 log 的 step time 高一些，這張表只用來看比例。
- `figures/`: 上面兩個表的圖，由 `plot.py` 產生。

![gamma sweep](figures/gamma-sweep.svg)

![step breakdown](figures/step-breakdown.svg)

## 腳本

`run_arm.py` 一次跑一個設定:

```
SGLANG_TORCH_PROFILER_DIR=<trace 目錄> python run_arm.py --algo dflash2 --block-size 4 \
  --model <target 權重> --draft <drafter 權重> --eval-jsonl <prompts.jsonl> --out <輸出目錄>
```

`prompts.jsonl` 每行一筆: `{"id": ..., "conversations": [{"role": "user", "content": ...}]}`。
accept length 寫在 `summary.json`。step time 從 engine log 裡 `Decode batch` 那幾行取穩態區間的中位數。
