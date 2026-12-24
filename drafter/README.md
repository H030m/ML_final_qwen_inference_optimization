# drafter

speculative decoding 用的 drafter 是自己訓練的 DFlash2。EAGLE3 一次猜一個 token，DFlash2 一次猜一整個 block。
下面是訓練流程的示意 (虛擬碼，不是實際使用的程式):

```
target = Qwen3-235B                       # 固定不動
drafter = DFlash2 初始模型
best = 目前最好的 drafter 版本

repeat:
    prompts = 一批 prompt
    answers = target.generate(prompts)    # 讓 235B 自己生成回答
    for each (prompt, answer):
        h = target 在 answer 上的中間 hidden states
        drafter 學著預測 answer 的下一段 token（以 h 為條件）
    candidate = 本輪訓練完的 drafter

    # 離線量測：每個 verify step 平均接受幾個 token
    accept_new  = measure_accept_length(target, candidate, 固定的評測 prompt)
    accept_best = measure_accept_length(target, best,      固定的評測 prompt)

    # 兩個版本差距用 paired bootstrap 判斷是否真的更好
    if accept_new 顯著優於 accept_best:
        best = candidate                  # 比較好才換上去
```

選版本只看每步接受的 token 數與端到端的每個 token 時間。最終 DFlash2 對 EAGLE3，step time 30.2 到 34.7 ms (慢 15%)，每步接受的 token 1.50 到 2.56 (1.7 倍)，每個 token 時間 19.9 到 13.6 ms (少 32%)。

`experiments/` 是固定 drafter、只改 gamma 的離線實驗，附量測腳本、數據和圖。
