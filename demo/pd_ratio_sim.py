#!/usr/bin/env python3
"""PD disaggregation 的 P:D 比例模擬，只用 Python 標準函式庫。

固定數量的 client 送出請求，收到完整回答後立刻送下一個 (closed-loop)。
  prefill: 每張 GPU 一次處理一個請求，佇列先進先出
  decode:  每張 GPU 同時處理多個請求，一步的時間 = base + slope * 同時處理的請求數，
           每步每個請求得到 accept 個 token
輸出每種比例的 throughput、平均 TTFT、平均 ITL，以及同時符合兩項 SLO 的請求比例。

所有參數的預設值都是示範用的整數，不是競賽的量測，結果也不能用來推估真實系統。

用法: python3 pd_ratio_sim.py [--gpus 8] [--clients 48] [--accept 1.0]
"""
import argparse
import heapq
import itertools


def simulate(n_p, n_d, a):
    seq = itertools.count()
    events = []                       # (時間, 序號, 種類, 資料)
    queue, idle_p = [], n_p
    active = [dict() for _ in range(n_d)]   # 每張 decode GPU: 請求編號 -> 剩餘 token
    waiting = [[] for _ in range(n_d)]
    stepping = [False] * n_d
    sent, first, done = {}, {}, []
    ids = itertools.count()

    def push(t, kind, data):
        heapq.heappush(events, (t, next(seq), kind, data))

    def start_step(d, t):
        for r in waiting[d]:
            active[d][r] = a.osl - 1
        waiting[d].clear()
        if active[d]:
            stepping[d] = True
            push(t + a.step_base + a.step_slope * len(active[d]), "step", d)
        else:
            stepping[d] = False

    for _ in range(a.clients):
        push(0.0, "send", next(ids))
    while events:
        t, _, kind, x = heapq.heappop(events)
        if t > a.duration:
            break
        if kind == "send":
            sent[x] = t
            queue.append(x)
        elif kind == "prefilled":
            first[x] = t
            idle_p += 1
            d = min(range(n_d), key=lambda i: len(active[i]) + len(waiting[i]))
            waiting[d].append(x)
            if not stepping[d]:
                start_step(d, t)
        else:
            for r in list(active[x]):
                active[x][r] -= a.accept
                if active[x][r] <= 0:
                    del active[x][r]
                    done.append((r, t))
                    push(t, "send", next(ids))
            start_step(x, t)
        while idle_p and queue:
            idle_p -= 1
            push(t + a.prefill_ms, "prefilled", queue.pop(0))

    rows = [(first[r] - sent[r], (t - first[r]) / (a.osl - 1)) for r, t in done if t > a.duration * 0.2]
    if not rows:
        return 0.0, float("nan"), float("nan"), 0.0
    n = len(rows)
    good = sum(ttft <= a.slo_ttft and itl <= a.slo_itl for ttft, itl in rows)
    tput = n * a.osl / (a.duration * 0.8 / 1000)
    return tput, sum(r[0] for r in rows) / n, sum(r[1] for r in rows) / n, good / n


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--clients", type=int, default=48)
    ap.add_argument("--osl", type=int, default=100, help="每個請求的輸出 token 數")
    ap.add_argument("--prefill-ms", type=float, default=200.0)
    ap.add_argument("--step-base", type=float, default=20.0)
    ap.add_argument("--step-slope", type=float, default=1.0)
    ap.add_argument("--accept", type=float, default=1.0, help="每步每個請求得到的 token 數")
    ap.add_argument("--slo-ttft", type=float, default=2000.0)
    ap.add_argument("--slo-itl", type=float, default=40.0)
    ap.add_argument("--duration", type=float, default=120000.0, help="模擬時間 (ms)")
    a = ap.parse_args()
    print("%-6s %10s %10s %9s %9s" % ("P:D", "tok/s", "TTFT ms", "ITL ms", "in SLO"))
    for n_p in range(1, a.gpus):
        tput, ttft, itl, good = simulate(n_p, a.gpus - n_p, a)
        print("%-6s %10.0f %10.0f %9.1f %8.0f%%" % ("%d:%d" % (n_p, a.gpus - n_p), tput, ttft, itl, good * 100))


if __name__ == "__main__":
    main()
