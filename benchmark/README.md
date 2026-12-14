# benchmark

- `run_aiperf.sh`：官方 benchmark 使用的 aiperf 指令。輸入 4000 token、輸出 200 token，
  暖機 60 秒、量測 120 秒，併發數 N 由參數決定。`--goodput` 設定 TTFT 3000 ms 與 ITL 20 ms，
  兩項都達標的請求才算 good request，good-token throughput 只計這些請求的輸出 token。
- `pd_launch_skeleton.sh`：PD disaggregation 的三步啟動骨架（prefill workers、decode worker、router）。
  只保留公開 SGLang 的參數，是結構示意，不含我們修改的部分，也不能直接執行。

最終結果的拓樸是 2 x 8 張 H200 上的 13P:3D（13 張 prefill GPU、3 張 decode GPU）。
