# Pipelined prefill

tensor parallel 把每一層切給多張 GPU，每層都要做一次 all-reduce。pipeline parallel 把模型依層切成幾段，每張 GPU 負責連續的幾層，段與段之間只傳一次中間結果。

prefill 適合 pipeline parallel，因為輸入很長，每一段都有足夠的計算量，而且不同 batch 可以同時在不同段上執行:

```
time     0        1        2        3
stage 0  batch A  batch B  batch C  batch D
stage 1           batch A  batch B  batch C
```

## 容易出問題的地方

- **排程的同步**: 兩段都要知道這個 batch 有哪些請求。如果每個 batch 都要兩段來回確認，後面的段會停下來等控制訊息。我們改成由第一段決定，其他段照著執行。
- **負載平衡**: 每段的時間不同時，整體速度由最慢的一段決定，所以切分的位置會影響結果。
- **請求分配**: 有多個 prefill worker 時，router 要考慮每個 worker 剩餘的容量。

這裡只說明原理，修改過的排程程式沒有公開。

## 參考

- [GPipe](https://arxiv.org/abs/1811.06965)、[PipeDream](https://arxiv.org/abs/1806.03377)
- SGLang 的 `--pp-size` 參數
