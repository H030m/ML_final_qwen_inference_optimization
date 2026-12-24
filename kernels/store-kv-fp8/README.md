# KV cache 寫入時直接轉成 fp8

KV cache 用 fp8 儲存，模型算出來的 K 和 V 是 bf16，寫入前要先轉型。SGLang 的 `set_kv_buffer` 把轉型和寫入分成兩步，這份程式把兩步放進同一支 Triton kernel。

## 程式在做什麼

原本的流程:

1. `cache_k.to(fp8)` 和 `cache_v.to(fp8)` 各產生一個中間張量。
2. 依照 `loc` 把中間張量寫到 KV pool 的對應位置。

`ap_store_kv_fp8.py` 的 kernel 對每個 token 的每個 head 讀取 bf16 的 K 和 V，在 kernel 內轉成 fp8，再直接寫到 `loc` 指定的位置，不產生中間張量。

`ap_store_kv_fp8_ok` 會先檢查 dtype、形狀和 stride。條件不符，或有使用 scale、mask、HND 佈局時，走 SGLang 原本的路徑。

## 理論上針對的部分

針對 KV cache 寫入時中間張量的讀寫，以及轉型和寫入分開呼叫 kernel 的次數。

## 檔案

- `ap_store_kv_fp8.py`: Triton kernel 和條件檢查。
- `apply_ap_store_kv.py`: 把 kernel 接到 SGLang 0.5.19 的 `memory_pool.py`，用環境變數 `SGLANG_AP_STORE_KV_FP8=1` 開啟。

## 參考

- vLLM 的 [triton_reshape_and_cache_flash.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_reshape_and_cache_flash.py) 也在同一支 kernel 內轉型並寫入。
- SGLang 的 [PR #31652](https://github.com/sgl-project/sglang/pull/31652) 是類似的修改，沒有合併。
- 被修改的原始碼來自 [SGLang](https://github.com/sgl-project/sglang) (Apache 2.0)。
