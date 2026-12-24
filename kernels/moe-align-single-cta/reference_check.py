#!/usr/bin/env python3
"""moe_align_block_size 的 CPU 參考實作與版面檢查，只用 Python 標準函式庫。

輸入是每個 (token, 第幾個 expert) 對應的 expert 編號。輸出:
  sorted_ids  依 expert 排列的位置編號，每個 expert 補齊到 block_size 的倍數，空位填 numel
  expert_ids  每個 block 屬於哪個 expert
  total       補齊後的總長度
同一個 expert 內的順序由 atomic 決定，每次執行可能不同，因此比對的是集合，不是逐項比較。

這支程式用兩種做法算同一件事，再加上一個故意改錯的輸入，確認檢查抓得到錯誤。
執行: python3 reference_check.py
"""
import random


def two_pass(ids, n_expert, block):
    """先數完每個 expert 的數量並補齊，再依序放入。"""
    numel, sorted_ids, expert_ids = len(ids), [], []
    for e in range(n_expert):
        rows = [i for i, x in enumerate(ids) if x == e]
        pad = -len(rows) % block
        sorted_ids += rows + [numel] * pad
        expert_ids += [e] * ((len(rows) + pad) // block)
    return sorted_ids, expert_ids


def counting_sort(ids, n_expert, block, order):
    """和 CUDA 版相同的步驟: 直方圖、補齊後的 prefix sum、scatter。order 模擬 atomic 的先後。"""
    numel = len(ids)
    count = [0] * n_expert
    for e in ids:
        count[e] += 1
    offs = [0]
    for c in count:
        offs.append(offs[-1] + (c + block - 1) // block * block)
    sorted_ids = [numel] * offs[-1]
    expert_ids = [e for e in range(n_expert) for _ in range((offs[e + 1] - offs[e]) // block)]
    cursor = offs[:-1]
    for i in order:
        sorted_ids[cursor[ids[i]]] = i
        cursor[ids[i]] += 1
    return sorted_ids, expert_ids


def same_layout(a, b, block):
    (sa, ea), (sb, eb) = a, b
    if ea != eb or len(sa) != len(sb):
        return False
    group = lambda s, e: {x: sorted(v for j, y in enumerate(e) if y == x for v in s[j * block:(j + 1) * block]) for x in set(e)}
    return group(sa, ea) == group(sb, eb)


def main():
    rng = random.Random(0)
    cases = bad = missed = 0
    for tokens in (1, 7, 32, 100):
        for block in (4, 16, 64):
            for hot in (32, 4):                       # hot 越小，token 越集中在少數 expert
                ids = [e for _ in range(tokens) for e in rng.sample(range(hot), 4)]
                order = list(range(len(ids)))
                rng.shuffle(order)
                ref = two_pass(ids, 32, block)
                bad += not same_layout(ref, counting_sort(ids, 32, block, order), block)
                wrong = list(ids)
                wrong[0] = (wrong[0] + 1) % 32
                missed += same_layout(ref, counting_sort(wrong, 32, block, order), block)
                cases += 1
    print("cases=%d mismatch=%d negative_control_missed=%d" % (cases, bad, missed))
    print("PASS" if bad == 0 and missed == 0 else "FAIL")
    return 0 if bad == 0 and missed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
