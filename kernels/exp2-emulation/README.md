# 用多項式計算 softmax 的 exp2

FlashAttention-3 的 softmax 對每個 attention 分數計算一次 2^x，這個運算由 GPU 的 MUFU (特殊函數單元) 執行。這份程式把其中一部分改成用 FMA (一般的乘加指令) 計算。

## 程式在做什麼

`ap_ex2_emu` 分三步計算 2^x:

1. 把 x 拆成整數 n 和小數 f，f 落在 [0, 1)。
2. 用三次多項式近似 2^f。
3. 把 n 加到浮點數的 exponent 欄位，等於乘上 2^n。

編譯選項 `AP_EXP2_EMU_MOD` 和 `AP_EXP2_EMU_CNT` 決定每一列有哪些欄位用多項式，其餘欄位仍用 `exp2f`。設成 -2 時改用 `ex2.approx.f16x2`，兩個元素一組計算。修改只對 FP8 且 `kBlockM == 128` 的 kernel 生效。

## 理論上針對的部分

針對 softmax 的指數運算。MUFU 和 FMA 是不同的執行單元，這個做法是把原本都由 MUFU 執行的工作分給兩種單元。多項式是近似值，輸出不會和原版逐位元相同。

這是一項實驗，沒有用在最終版。

## 檔案

- `apply_exp2emu.py`: 修改 FlashAttention-3 的 `softmax.h` 和 `flash_fwd_kernel_sm90.h`。
- `test_ex2emu.cu`: 比較多項式、`exp2f` 和雙精度 `exp2` 的誤差，並檢查 -inf。

## 參考

- 做法和多項式係數來自 FlashAttention-4: [論文](https://arxiv.org/abs/2603.05451)、[程式碼](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/utils.py) 的 `POLY_EX2`。
- 被修改的原始碼來自 [FlashAttention](https://github.com/Dao-AILab/flash-attention) (BSD 3-Clause)。
