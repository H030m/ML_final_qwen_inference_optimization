#!/usr/bin/env python3
"""逐位元比較兩個原始張量檔，只用 Python 標準函式庫。

檔案是沒有檔頭的 little-endian 內容，例如 PyTorch 的
  t.cpu().contiguous().view(torch.uint8).numpy().tofile("a.bin")
報告不同的元素數、最大 ULP 差距，以及前幾個不同的位置。
ULP 差距是把浮點數的位元對應到有序整數後相減，相鄰的兩個浮點數差 1。

用法:
  python3 bitdiff.py a.bin b.bin --dtype bf16
  python3 bitdiff.py --self-test
"""
import argparse
import array
import sys

BITS = {"fp8": 8, "bf16": 16, "fp16": 16, "fp32": 32}
CODE = {8: "B", 16: "H", 32: "I"}


def ordered(x, bits):
    sign = 1 << (bits - 1)
    return sign - (x & (sign - 1)) if x & sign else sign + x


def compare(a, b, bits, show=5):
    if len(a) != len(b):
        return None, None, []
    diff, worst, first = 0, 0, []
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            diff += 1
            worst = max(worst, abs(ordered(x, bits) - ordered(y, bits)))
            if len(first) < show:
                first.append((i, x, y))
    return diff, worst, first


def load(path, bits):
    arr = array.array(CODE[bits])
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) % arr.itemsize:
        raise SystemExit("%s 的大小不是 %d bytes 的倍數，請確認 --dtype" % (path, arr.itemsize))
    arr.frombytes(raw)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr


def self_test():
    one = 0x3F800000
    base = array.array("I", [one, 0, 0xBF800000, 0x7F7FFFFF])
    assert compare(base, base, 32)[:2] == (0, 0)
    other = array.array("I", base)
    other[0] = one + 1                      # 相鄰的浮點數
    assert compare(base, other, 32)[:2] == (1, 1)
    other = array.array("I", base)
    other[1] = 0x80000000                   # +0 與 -0 的位元不同，數值相同
    assert compare(base, other, 32)[:2] == (1, 0)
    assert compare(base, base[:2], 32)[0] is None
    print("PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--dtype", choices=sorted(BITS), default="bf16")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    if len(a.files) != 2:
        ap.error("需要兩個檔案")
    bits = BITS[a.dtype]
    x, y = (load(p, bits) for p in a.files)
    diff, worst, first = compare(x, y, bits)
    if diff is None:
        print("元素數不同: %d 與 %d" % (len(x), len(y)))
        return 1
    print("元素 %d，不同 %d，最大差距 %d ULP" % (len(x), diff, worst))
    for i, p, q in first:
        print("  [%d] 0x%0*x 0x%0*x" % (i, bits // 4, p, bits // 4, q))
    print("bit-exact" if diff == 0 else "not bit-exact")
    return 0 if diff == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
