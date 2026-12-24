# 試過但沒有用在最終版的方向

| 方向 | 想法 | 沒有採用的原因 |
| --- | --- | --- |
| n-gram drafter | 不用神經網路，從前文找相同的片段來猜 | 接受率提高後 ITL 幾乎沒有改變，驗證本身有固定成本 |
| MoE 權重無損壓縮 | 減少 decode 讀取的 bytes | decode 讀權重時頻寬已接近上限，沒有空間放解壓縮的計算 |
| 多項式 exp2 | 把一部分指數運算從 MUFU 移到 FMA | 在 H200 的這個設定下 MUFU 不是瓶頸，見 `kernels/exp2-emulation/` |
| 單一 CTA 的 MoE 分組 | 把兩支 kernel 合成一支 | 原本的 kernel 已經分散在多個 SM 上，見 `kernels/moe-align-single-cta/` |
