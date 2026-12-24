# PD disaggregation 與 P:D 比例

prefill 一次處理整個 prompt，瓶頸通常在算力。decode 每一步只產生少量 token，卻要讀過整份權重和 KV cache，瓶頸通常在記憶體頻寬。PD disaggregation 把兩者放在不同的 GPU 上，兩邊可以用不同的平行方式和 batch 設定。

## 比例怎麼影響結果

GPU 總數固定時，多給 prefill 一張就少給 decode 一張:

- prefill 太少，請求排隊，TTFT 變長，decode 沒有足夠的請求可以處理。
- decode 太少，同一張 GPU 上的請求變多，每一步變慢，ITL 變長。

可行的範圍由兩項 SLO 決定。speculative decoding 讓每一步得到更多 token，ITL 下降，decode 就能用較少的 GPU 維持同樣的 SLO，比例可以往 prefill 移動。

`demo/pd_ratio_sim.py` 用假設的參數模擬這件事。比較下面兩個指令，可以看到每步的 token 數增加後，符合 SLO 的最佳比例往 prefill 移動:

```
python3 demo/pd_ratio_sim.py --accept 1
python3 demo/pd_ratio_sim.py --accept 2
```

競賽中的 P:D 比例由 8P:8D 移到 12P:4D，再移到 13P:3D。server 的詳細設定沒有放在這個 repo。

## 參考

- [DistServe](https://arxiv.org/abs/2401.09670)、[Splitwise](https://arxiv.org/abs/2311.18677)、[Mooncake](https://arxiv.org/abs/2407.00079)
