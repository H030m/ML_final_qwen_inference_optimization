#!/usr/bin/env python3
"""把 ap_store_kv_fp8.py 接到 SGLang 的 MHATokenToKVPool.set_kv_buffer。

在 set_kv_buffer 的 dtype 轉換之前插入一段判斷，符合條件就呼叫合併後的 kernel 並返回，
不符合就走原本的路徑。有 k_scale、v_scale、dcp_kv_mask 或使用 HND 佈局時不走這條路徑。
對應 SGLang 0.5.19，錨點文字和預期不同時不會修改檔案。

開關: 環境變數 SGLANG_AP_STORE_KV_FP8=1 (預設關閉)
用法: python3 apply_ap_store_kv.py <含 sglang/ 套件的目錄> [--check]
"""
import argparse
import os
import py_compile
import shutil
import sys

REL = "sglang/srt/mem_cache/memory_pool.py"
KERNEL_REL = "sglang/srt/layers/ap_store_kv_fp8.py"
MARK = "[ap-store-kv-fp8]"

ANCHOR = """        if cache_k.dtype != self.dtype:
            if k_scale is not None:
                cache_k.div_(k_scale)
            if v_scale is not None:
                cache_v.div_(v_scale)
            cache_k = cache_k.to(self.dtype)
            cache_v = cache_v.to(self.dtype)

        if self.store_dtype != self.dtype:
            cache_k = cache_k.view(self.store_dtype)
            cache_v = cache_v.view(self.store_dtype)

        if dcp_kv_mask is not None:"""

NEW = """        # [ap-store-kv-fp8] bf16 轉 fp8 與寫入 pool 合併在同一支 kernel。
        if (
            _AP_STORE_KV_FP8
            and k_scale is None
            and v_scale is None
            and dcp_kv_mask is None
            and not getattr(self, "use_hnd", False)
            and cache_k.dtype != self.dtype
        ):
            _k_buf = self.k_buffer[layer_id - self.start_layer]
            _v_buf = self.v_buffer[layer_id - self.start_layer]
            if _ap_store_kv_fp8_ok(
                cache_k, cache_v, _k_buf, _v_buf, loc, self.store_dtype, self.dtype
            ):
                _ap_store_kv_fp8_announce()
                _ap_store_kv_fp8(cache_k, cache_v, _k_buf, _v_buf, loc)
                return
            else:
                _ap_store_kv_fp8_reason(
                    _ap_store_kv_fp8_why(
                        cache_k, cache_v, _k_buf, _v_buf, loc, self.store_dtype, self.dtype
                    )
                )

""" + ANCHOR

IMPORT_ANCHOR = "class MHATokenToKVPool("
IMPORT_NEW = '''_AP_STORE_KV_FP8 = _ap_os.environ.get("SGLANG_AP_STORE_KV_FP8", "0") == "1"  # [ap-store-kv-fp8]
_AP_STORE_KV_ANNOUNCED = False


_AP_STORE_KV_REASON_LOGGED = False


def _ap_store_kv_fp8_reason(why):
    global _AP_STORE_KV_REASON_LOGGED
    if not _AP_STORE_KV_REASON_LOGGED:
        _AP_STORE_KV_REASON_LOGGED = True
        print("[ap-store-kv-fp8] 使用原路徑，不符合的條件: %s" % why, flush=True)


def _ap_store_kv_fp8_announce():
    global _AP_STORE_KV_ANNOUNCED
    if not _AP_STORE_KV_ANNOUNCED:
        _AP_STORE_KV_ANNOUNCED = True
        print("[ap-store-kv-fp8] enabled", flush=True)


if _AP_STORE_KV_FP8:
    from sglang.srt.layers.ap_store_kv_fp8 import (  # noqa: E402
        ap_store_kv_fp8 as _ap_store_kv_fp8,
        ap_store_kv_fp8_ok as _ap_store_kv_fp8_ok,
        ap_store_kv_fp8_why as _ap_store_kv_fp8_why,
    )


''' + IMPORT_ANCHOR

OS_ANCHOR = "import torch\n"
OS_NEW = "import os as _ap_os  # [ap-store-kv-fp8]\nimport torch\n"


def apply(overlay, check=False):
    path = os.path.join(overlay, REL)
    kernel_dst = os.path.join(overlay, KERNEL_REL)
    kernel_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ap_store_kv_fp8.py")
    if not os.path.isfile(path):
        print("FATAL 找不到 %s" % path)
        return 1
    s = open(path, encoding="utf-8").read()
    if MARK in s:
        print("SKIP 已套用：%s" % path)
        return 0
    if check:
        print("NOT_APPLIED %s" % path)
        return 1
    if not os.path.isfile(kernel_src):
        print("FATAL 找不到 kernel 來源 %s" % kernel_src)
        return 1
    for old, new, want in ((OS_ANCHOR, OS_NEW, None), (IMPORT_ANCHOR, IMPORT_NEW, 1), (ANCHOR, NEW, 1)):
        n = s.count(old)
        if want is not None and n != want:
            print("FATAL anchor 出現 %d 次（預期 %d）：%s" % (n, want, old.splitlines()[0][:60]))
            return 1
        if n == 0:
            print("FATAL anchor 找不到：%s" % old.splitlines()[0][:60])
            return 1
        s = s.replace(old, new, 1)  # 只改第一處
        print("OK  %s" % old.splitlines()[0].strip()[:60])
    shutil.copyfile(kernel_src, kernel_dst)
    print("OK  kernel: %s" % kernel_dst)
    open(path, "w", encoding="utf-8").write(s)
    py_compile.compile(path, doraise=True)
    py_compile.compile(kernel_dst, doraise=True)
    print("APPLIED %s" % path)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("overlay")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    return apply(a.overlay, a.check)


if __name__ == "__main__":
    sys.exit(main())
