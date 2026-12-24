# verification

優化後的系統要證明兩件事，輸出品質沒有變差，SLO 也有達標。

## 重算主要成績

`check_results.py` 從 `runs/`、`run-example/` 和 `accuracy/` 的原始輸出重算 good-token throughput、倍數、達標比例、ITL 和準確度，並和報告的數字比對:

```
python3 verification/check_results.py
```

## accuracy gate

評估 MATH-500 與 MMLU-Pro，要求優化後的系統相對未修改的 SGLang 維持 99% 以上的正確題數。兩邊用同一個 FP8 checkpoint、temperature 0。完整 13P:3D 配置的結果如下:

| 資料集 | 相對未修改 SGLang |
| --- | --- |
| MATH-500 | 100.42% |
| MMLU-Pro | 100.11% |

每項各跑 1 次。有些調整只改變浮點累加順序，輸出不會逐位元相同，因此用這個門檻補足 bit-exact 比對。

## bit-exact 比對流程

對一個只應該改變執行方式、不應該改變計算結果的優化:

1. A 端是未修改的 SGLang，B 端是加上該優化的版本，兩邊用同一組輸入與權重。
2. 分別在 eager 模式與 CUDA graph 模式下執行，各自先看同一版本重跑的輸出是否相同 (確定性對照)，否則比對沒有意義。
3. 逐位元比較 A 與 B 的輸出張量或生成的 token。全部相同記為 bit-exact。張量可以用 `bitdiff.py` 比較，它會列出不同的元素數和最大 ULP 差距。
4. 不是逐位元相同的優化，改用 accuracy gate 判定是否可接受。
5. 效能用 paired A/B，同一平台、同一組節點，每次只改一個變數，A 與 B 交錯量測。

## paired_bootstrap.py

兩次執行在同一批 prompt 上的平均接受長度 (completion token 數除以 verify 次數) 之比，做 paired bootstrap (2000 次重抽、固定 seed) 後給 95% 信賴區間。輸入是兩份 jsonl，每行含 `id`、`completion_tokens`、`spec_verify_ct`。用來比較兩個 drafter 版本是否真的有差別。

```
python3 paired_bootstrap.py responses_a.jsonl responses_b.jsonl <id_prefix> [exclude_prefix]
```

## SLO 判定

由 aiperf 的 `--goodput "time_to_first_token:3000 inter_token_latency:20"` 完成，TTFT <= 3000 ms 且 ITL <= 20 ms 的請求才算 good request。一次執行要至少 90% 的請求達標才有效。最終版的 good request 比例是 97.45%。

## accuracy 原始數據

`accuracy/` 是上表的各科結果。每個 csv 列出每個科目的正確題數、總題數和 accuracy，unparsed 欄是抓不到答案的題數。MATH-500 的最大輸出長度設為 16384 token。

| 資料夾 | 版本 | MATH-500 正確題數 | MMLU-Pro 正確題數 |
| --- | --- | ---: | ---: |
| `accuracy/reference/` | 未修改的 SGLang | 481 / 500 | 2,701 / 3,060 |
| `accuracy/final/` | 最終版 | 483 / 500 | 2,704 / 3,060 |
| `accuracy/basic/` | Basic | 478 / 500 | 2,723 / 3,060 |

最終版和 Basic 都跟同一份 reference 比。

## 28 個 prompt 的輸出比對

`pd-correctness/pd_correctness_probe.py` 對 router 送固定的 prompt，temperature 0，存下每個輸出和它的 sha256。`pd-correctness/pd_correctness_diff.py` 逐筆比對兩次的輸出。在 benchmark 前後各跑一次，就能看出同一套系統跑完 benchmark 後輸出有沒有改變。`runs/basic/` 有前後兩次的結果，`runs/final/` 只有一次。結果放在 `runs/*/correctness/`。

```
python3 pd_correctness_probe.py --url http://<router> --eval-jsonl <prompts.jsonl> --out <dir> --n 28
python3 pd_correctness_diff.py <dir_before> <dir_after>
```
