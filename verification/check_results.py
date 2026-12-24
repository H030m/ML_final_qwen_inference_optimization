#!/usr/bin/env python3
"""從 repo 裡的原始輸出重算主要成績，只用 Python 標準函式庫。

用法: python3 verification/check_results.py   (在任何目錄都可以執行)
"""
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
OSL = 200
ok = True


def check(name, got, want, tol):
    global ok
    good = abs(got - want) <= tol
    ok &= good
    print("%-34s %12.2f %12.2f   %s" % (name, got, want, "ok" if good else "MISMATCH"))


def aiperf(path):
    d = json.loads((ROOT / path).read_text())
    val = lambda k: d[k]["avg"]
    return val("goodput") * OSL, 100 * val("good_request_count") / val("request_count"), d["inter_token_latency"]


def correct(version, name):
    with open(ROOT / "verification/accuracy" / version / name, newline="") as f:
        return sum_correct(list(csv.DictReader(f)))


def sum_correct(rows):
    body = [r for r in rows if not any(str(v).strip().lower() in ("total", "all", "overall") for v in r.values())]
    return sum(int(r["correct"]) for r in body)


print("%-34s %12s %12s" % ("", "recomputed", "report"))
base, _, _ = aiperf("run-example/artifacts/qwen-openai-chat-concurrency48/profile_export_aiperf.json")
basic, _, _ = aiperf("runs/basic/aiperf/profile_export_aiperf.json")
final, frac, itl = aiperf("runs/final/aiperf/profile_export_aiperf.json")
check("baseline good tok/s", base, 1832, 1)
check("Basic good tok/s", basic, 7311.4, 1)
check("final good tok/s", final, 11678, 1)
check("final / baseline", final / base, 6.37, 0.01)
check("final / Basic", final / basic, 1.60, 0.01)
check("final requests in SLO (%)", frac, 97.45, 0.01)
check("final ITL avg (ms)", itl["avg"], 15.78, 0.01)
check("final ITL p99 (ms)", itl["p99"], 18.70, 0.01)
for name, want in (("math-500.csv", 100.42), ("mmlu-pro.csv", 100.11)):
    check("accuracy %s (%%)" % name, 100 * correct("final", name) / correct("reference", name), want, 0.01)
print("PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
