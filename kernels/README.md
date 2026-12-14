# kernels

三個簡單的例子，用來說明我們做的 kernel 微調是哪一類。這些是說明用的片段，不是完整 patch。
每一項端到端只貢獻 +1.0 到 1.3%，彼此不一定可以相加。

## 1. FlashAttention-3 tile 寬度改成 128

FlashAttention-3 的 FP8、head dim 128 設定，預設 kBlockN 是 224。
改成 128 之後，KV cache 的 page size 256 可以被 tile 整除，kernel 就能用 TMA 搬資料。
`hopper/tile_size.h` 裡的改動大致如下：

```cpp
// before
return {128, paged_kv_non_TMA ? 160 : (v_colmajor || (softcap && is_local) ? 192 : 224), true, true};
// after
return {128, 128, true, true};
```

decode 用的 tile 也從 96 改成 128（`{64, 96, ...}` 改為 `{64, 128, ...}`）。
單獨量測，attention kernel 時間少 9.14%；整個服務的 good-token throughput 約增加 1.3%（單次量測）。
這個改動不是 bit-exact，因為累加順序改變，所以靠 accuracy gate 驗證。

## 2. V 轉置搬到寫入端

attention 的 P x V 需要 V 以特定排列讀取。做法一是每次 attention 時在讀取端轉置；
做法二是在 KV cache 寫入時就存成轉置後的排列，讀取時直接用。V 只寫一次、卻會被每個 decode step 讀很多次，
所以把轉置放在寫入端，總搬運量比較少。這裡只說明概念，沒有附程式。

## 3. MoE padding 補零

MoE 每個 expert 分到的 token 數不固定，grouped GEMM 的 tile 對齊要求使得某些 token 數會走比較慢的路徑。
概念是把 token 數補零到對齊的大小，讓 kernel 保持在快的路徑上。補的是零，不影響其他 token 的結果。
這裡只說明概念，沒有附程式。
