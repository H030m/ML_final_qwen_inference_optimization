#!/usr/bin/env python3
"""speculative decoding 的小型示範，只用 Python 標準函式庫，不需要 GPU。

target 是一個固定的隨機 bigram 模型，greedy 輸出。兩種 drafter 都是 target 的雜訊版本:
  ar     一次猜一個 token，下一個猜測接在前一個猜測後面 (EAGLE 類的做法)
  block  一次猜出整個 block，各位置的猜測互不依賴 (block diffusion 類的做法)
驗證規則相同: 從左到右比對，收下猜對的前綴，再加上 target 自己算出的一個 token。

程式會檢查 speculative decoding 的輸出和一般 greedy decode 完全相同，
並印出不同 gamma 下每一步得到的 token 數與相對成本。
模型、錯誤率與成本都是示範用的假設值，不是競賽的量測。

用法: python3 spec_decode_toy.py [--tokens 4000] [--seed 0]
"""
import argparse
import random


class Target:
    """每個 token 的下一個 token 是固定的。加入位置讓序列不會很快進入循環。"""

    def __init__(self, vocab, rng):
        self.vocab = vocab
        self.table = [[rng.randrange(vocab) for _ in range(17)] for _ in range(vocab)]

    def next(self, token, pos):
        return self.table[token][pos % 17]


def greedy(target, start, n):
    out, tok = [], start
    for pos in range(n):
        tok = target.next(tok, pos)
        out.append(tok)
    return out


def draft_ar(target, tok, pos, gamma, rng, err):
    """逐個猜。前面猜錯時，後面的猜測接在錯的 token 上，所以錯誤會延續。"""
    out = []
    for i in range(gamma):
        guess = target.next(tok, pos + i)
        if rng.random() < err:
            guess = rng.randrange(target.vocab)
        out.append(guess)
        tok = guess
    return out


def draft_block(target, tok, pos, gamma, rng, err, growth):
    """同時猜 gamma 個位置。離目前位置越遠，錯誤率越高。"""
    out = []
    for i in range(gamma):
        tok = target.next(tok, pos + i)
        wrong = rng.random() < min(1.0, err + growth * i)
        out.append(rng.randrange(target.vocab) if wrong else tok)
    return out


def verify(target, tok, pos, draft):
    """target 檢查所有猜測。回傳這一步確定的 token，至少一個，最多 len(draft) + 1 個。"""
    out = []
    for i, guess in enumerate(draft):
        truth = target.next(tok, pos + i)
        out.append(truth)
        if guess != truth:
            return out
        tok = truth
    out.append(target.next(tok, pos + len(draft)))
    return out


def run(target, start, n, drafter):
    out, tok, steps = [], start, 0
    while len(out) < n:
        new = verify(target, tok, len(out), drafter(tok, len(out)))
        out.extend(new)
        tok = out[-1]
        steps += 1
    return out[:n], len(out) / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    target = Target(997, random.Random(a.seed))
    ref = greedy(target, 1, a.tokens)

    # 成本以一般 decode 的一步為 1。verify 隨 gamma 變寬而變慢，ar 每多猜一個就多跑一次 draft。
    verify_cost = lambda g: 1.0 + 0.10 * g
    cost = {"ar": lambda g: verify_cost(g) + 0.05 * g, "block": lambda g: verify_cost(g) + 0.05}

    print("%-6s %5s %16s %10s %14s %6s" % ("draft", "gamma", "tokens per step", "step cost", "cost per token", "same"))
    ok = True
    for kind in ("ar", "block"):
        for gamma in (1, 2, 4, 6, 8, 12):
            rng = random.Random(a.seed + 1)
            if kind == "ar":
                drafter = lambda t, p: draft_ar(target, t, p, gamma, rng, 0.30)
            else:
                drafter = lambda t, p: draft_block(target, t, p, gamma, rng, 0.25, 0.03)
            out, per_step = run(target, 1, a.tokens, drafter)
            same = out == ref
            ok &= same
            c = cost[kind](gamma)
            print("%-6s %5d %16.2f %10.2f %14.3f %6s" % (kind, gamma, per_step, c, c / per_step, same))
    print("PASS: 輸出都和 greedy 相同" if ok else "FAIL: 有輸出和 greedy 不同")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
