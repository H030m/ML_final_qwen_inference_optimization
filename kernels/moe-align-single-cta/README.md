# MoE token 分組的單一 CTA 版本

MoE 的每個 token 會被分到幾個 expert。做 grouped GEMM 之前，要先把 token 依 expert 排在一起，並把每個 expert 的數量補齊到 block size 的倍數。SGLang 用兩支 kernel 完成，第一支算補齊後的版面，第二支計數並排序。這份程式把兩步放進同一支 CUDA kernel。

## 程式在做什麼

`moe_align_single_cta.cuh` 在一個 CTA 裡依序執行:

1. 把輸出填成 padding 值。
2. 用 shared memory 的 atomic 計算每個 expert 的 token 數。
3. 把數量補齊到 block size，再用兩層 warp scan 算 exclusive prefix sum。
4. 寫出每個 block 對應的 expert 編號和總長度。
5. 依 prefix sum 把每個 token 的位置寫到對應的區段。

同一個 expert 內的順序由 atomic 決定，每次執行可能不同，和原本的 kernel 一樣。

## 理論上針對的部分

針對兩支 kernel 之間的啟動與同步，以及第二支 kernel 重新讀取輸入的部分。只用一個 CTA，所以只適合 token 數較少的情況。

這是一項實驗，沒有用在最終版。

## 檔案

- `moe_align_single_cta.cuh`: CUDA kernel，使用 SGLang `sgl_kernel` 的標頭檔，要放進它的原始碼樹編譯。
- `reference_check.py`: CPU 參考實作和版面檢查，不需要 GPU。

## 參考

- SGLang 的 [PR #50718](https://github.com/sgl-project/sglang/pull/50718) 也在單一 thread block 內完成計數、補齊和排序。
- vLLM 的 [moe_align_sum_kernels.cu](https://github.com/vllm-project/vllm/blob/main/csrc/moe/moe_align_sum_kernels.cu) 有給小 batch 用的單一 kernel 版本。
- 介面與標頭檔來自 [SGLang](https://github.com/sgl-project/sglang) (Apache 2.0)。
