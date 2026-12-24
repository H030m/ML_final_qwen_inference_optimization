# kernels

下面三個簡單的例子，用來說明我們做的 kernel 微調是哪一類。這些是說明用的片段，不是完整 patch。每一項端到端只貢獻 +1.0 到 1.3%，彼此不一定可以相加。

## 1. FlashAttention-3 tile 寬度改成 128

FlashAttention-3 的 FP8、head dim 128 設定，預設 kBlockN 是 224。改成 128，KV cache 的 page size 256 就可以被 tile 整除，kernel 因此能用 TMA 搬資料。
`hopper/tile_size.h` 裡的改動大致如下:

```cpp
// before
return {128, paged_kv_non_TMA ? 160 : (v_colmajor || (softcap && is_local) ? 192 : 224), true, true};
// after
return {128, 128, true, true};
```

單獨量測，attention kernel 時間少 9.14%，整個服務的 good-token throughput 約增加 1.3% (單次量測)。
這個改動不是 bit-exact，累加順序改變，因此靠 accuracy gate 驗證。

## 2. V 轉置搬到寫入端

attention 的 P x V 需要 V 以特定排列讀取。做法一是每次 attention 時在讀取端轉置，做法二是在 KV cache 寫入時就存成轉置後的排列，讀取時直接用。V 只寫一次，卻會被每個 decode step 讀很多次，因此把轉置放在寫入端，總搬運量比較少。這裡只講概念，沒有附程式。

## 3. MoE padding 補零

MoE 每個 expert 分到的 token 數不固定，grouped GEMM 為了對齊 tile 會補上空白列。概念是把這些空白列的內容改寫為 0，減少資料切換造成的功耗，讓 GPU 在功耗上限下維持較高的時脈。改的只有空白列，不影響其他 token 的結果。這裡只講概念，沒有附程式。

## 附程式碼的例子

- [`exp2-emulation/`](exp2-emulation/): 在 FlashAttention-3 的 softmax 用多項式計算一部分 exp2 (CUDA)。
- [`store-kv-fp8/`](store-kv-fp8/): 寫入 KV cache 時在同一支 kernel 內把 bf16 轉成 fp8 (Triton)。
- [`moe-align-single-cta/`](moe-align-single-cta/): 在一個 CTA 裡完成 MoE token 的計數、補齊和排序 (CUDA)，附 CPU 參考實作。

## 移植到 SGLang 0.5.19 時的相容性修復

我們把自己寫的 `ep_scatter` Triton kernel 從 SGLang 0.5.17 移到 0.5.19 時，遇到 CUDA illegal memory access。壞的是我們自己的 kernel，不是 SGLang。

原因是 0.5.19 的 `ep_scatter` 改了和下游之間的約定:

- expert 編號要先減掉 `expert_start`，從全域編號轉成本地編號。
- 編號要同時檢查上下界。padding 和不屬於這張卡的 expert 都算無效。
- 無效的位置要在 `output_index` 寫入 -1。

我們的 kernel 照舊版的約定寫，無效的位置沒有寫入任何值，後面的步驟就讀到未初始化的記憶體。少量請求的暖機沒有出現問題，正式負載才發生錯誤，因為無效的位置要到那時才出現。

修改的部分如下 (節錄，不是完整 kernel):

```python
# before
eids = tl.load(recv_topk + token_id * recv_topk_stride0 + ks)
valid = eids >= 0
dests = tl.atomic_add(expert_start_loc + eids, ones, mask=valid)
tl.store(output_index + token_id * output_index_stride0 + ks, dests, mask=valid)

# after
global_eids = tl.load(recv_topk + token_id * recv_topk_stride0 + ks * recv_topk_stride1)
eids = global_eids - expert_start
valid = (eids >= 0) & (eids < num_experts)
out_idx = output_index + token_id * output_index_stride0 + ks * output_index_stride1
tl.store(out_idx, -1)
safe_eids = tl.where(valid, eids, 0)
dests = tl.atomic_add(expert_start_loc + safe_eids, ones, mask=valid)
tl.store(out_idx, dests, mask=valid)
```
