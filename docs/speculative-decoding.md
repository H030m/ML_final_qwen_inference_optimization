# Speculative decoding

drafter 先猜幾個 token，target 用一次 forward 檢查全部猜測，收下猜對的前綴，並補上自己算出的一個 token。每個輸出的 token 都由 target 決定，所以在 greedy 且數值計算相同的條件下，輸出和一般 decode 一樣。

每個 token 的時間大約是:

```
time per token = step time / tokens per step
```

猜得越多，每步得到的 token 可能越多，但 target 要驗證的位置也越多，step time 會變長。兩者的平衡點要用實驗找。

## 兩類 drafter

- **autoregressive** (例如 EAGLE): 一次猜一個 token，下一個猜測以前一個為條件。猜得越長，draft 的次數越多，前面的錯誤也會影響後面。
- **block diffusion** (例如 DFlash): 一次 forward 猜出整個 block，draft 的成本不隨長度等比例增加。

`demo/spec_decode_toy.py` 用很小的模型示範這兩類做法，並檢查輸出和 greedy decode 相同:

```
python3 demo/spec_decode_toy.py
```

真實 drafter 的 gamma 實驗在 `drafter/experiments/`。

## 參考

- [Speculative Decoding](https://arxiv.org/abs/2211.17192)、[EAGLE-3](https://arxiv.org/abs/2503.01840)、[DFlash](https://arxiv.org/abs/2602.06036)
