"""把 bf16 轉 fp8 和寫入 KV cache 放在同一支 Triton kernel。

SGLang 的 MHATokenToKVPool.set_kv_buffer 在 KV cache 是 fp8 時分兩步:
  1. cache_k.to(fp8)、cache_v.to(fp8)，產生中間的 fp8 張量
  2. 依 loc 把 fp8 張量寫進 KV pool
這支 kernel 讀 bf16 的 k 和 v，在 kernel 內轉成 fp8，直接寫進 pool。

適用條件由 ap_store_kv_fp8_ok 判斷: 輸入是 [N, H, D] 的 bf16、最後一維連續，
pool 是 [size, H, D] 的 fp8 (或以 uint8 儲存)。不符合時由呼叫端走原本的路徑。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _ap_store_kv_fp8_kernel(
    k_ptr, v_ptr, k_buf_ptr, v_buf_ptr, loc_ptr,
    stride_kn, stride_kh, stride_vn, stride_vh,
    stride_bkn, stride_bkh, stride_bvn, stride_bvh,
    H: tl.constexpr, D: tl.constexpr,
):
    n = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    slot = tl.load(loc_ptr + n).to(tl.int64)
    k = tl.load(k_ptr + n.to(tl.int64) * stride_kn + h * stride_kh + d)
    v = tl.load(v_ptr + n.to(tl.int64) * stride_vn + h * stride_vh + d)
    tl.store(k_buf_ptr + slot * stride_bkn + h * stride_bkh + d, k.to(tl.float8e4nv))
    tl.store(v_buf_ptr + slot * stride_bvn + h * stride_bvh + d, v.to(tl.float8e4nv))


def ap_store_kv_fp8(cache_k, cache_v, k_buffer, v_buffer, loc):
    """cache_k/v: [N, H, D] bf16; k_buffer/v_buffer: [size, H, D] fp8_e4m3fn 或 uint8; loc: [N] int

    pool 可能以 uint8 儲存 fp8 的位元內容，這裡先用 view 轉回 fp8，不改變資料。
    """
    if k_buffer.dtype == torch.uint8:
        k_buffer = k_buffer.view(torch.float8_e4m3fn)
    if v_buffer.dtype == torch.uint8:
        v_buffer = v_buffer.view(torch.float8_e4m3fn)
    n, h, d = cache_k.shape
    if n == 0:
        return
    _ap_store_kv_fp8_kernel[(n, h)](
        cache_k, cache_v, k_buffer, v_buffer, loc,
        cache_k.stride(0), cache_k.stride(1), cache_v.stride(0), cache_v.stride(1),
        k_buffer.stride(0), k_buffer.stride(1), v_buffer.stride(0), v_buffer.stride(1),
        H=h, D=d,
    )


def ap_store_kv_fp8_ok(cache_k, cache_v, k_buffer, v_buffer, loc, store_dtype, dtype):
    """檢查輸入是否符合這支 kernel 的條件，只在 host 端判斷。"""
    return (
        cache_k.dtype == torch.bfloat16
        and cache_v.dtype == cache_k.dtype
        and dtype == torch.float8_e4m3fn
        and store_dtype in (dtype, torch.uint8)
        and k_buffer.dtype == store_dtype
        and v_buffer.dtype == store_dtype
        and cache_k.dim() == 3
        and cache_k.shape == cache_v.shape
        and cache_k.stride(2) == 1
        and cache_v.stride(2) == 1
        and k_buffer.dim() == 3
        and v_buffer.shape == k_buffer.shape
        and k_buffer.stride(2) == 1
        and v_buffer.stride(2) == 1
        and k_buffer.shape[1] == cache_k.shape[1]
        and k_buffer.shape[2] == cache_k.shape[2]
        and cache_k.shape[2] in (64, 128, 256)
        and loc.dim() == 1
        and loc.shape[0] == cache_k.shape[0]
    )


def ap_store_kv_fp8_why(cache_k, cache_v, k_buffer, v_buffer, loc, store_dtype, dtype):
    """回傳第一個不符合的條件，供 log 使用; 全部符合時回傳 None。"""
    checks = [
        ("cache_k.dtype=%s" % cache_k.dtype, cache_k.dtype == torch.bfloat16),
        ("cache_v.dtype=%s" % cache_v.dtype, cache_v.dtype == cache_k.dtype),
        ("pool.dtype=%s" % dtype, dtype == torch.float8_e4m3fn),
        ("store_dtype=%s" % store_dtype, store_dtype in (dtype, torch.uint8)),
        ("kbuf.dtype=%s" % k_buffer.dtype, k_buffer.dtype == store_dtype),
        ("vbuf.dtype=%s" % v_buffer.dtype, v_buffer.dtype == store_dtype),
        ("cache_k.dim=%d" % cache_k.dim(), cache_k.dim() == 3),
        ("shape k%s v%s" % (tuple(cache_k.shape), tuple(cache_v.shape)), cache_k.shape == cache_v.shape),
        ("cache_k.stride=%s" % (cache_k.stride(),), cache_k.stride(2) == 1),
        ("cache_v.stride=%s" % (cache_v.stride(),), cache_v.stride(2) == 1),
        ("kbuf.dim=%d shape=%s" % (k_buffer.dim(), tuple(k_buffer.shape)), k_buffer.dim() == 3),
        ("vbuf.shape=%s" % (tuple(v_buffer.shape),), v_buffer.shape == k_buffer.shape),
        ("kbuf.stride=%s" % (k_buffer.stride(),), k_buffer.stride(2) == 1),
        ("vbuf.stride=%s" % (v_buffer.stride(),), v_buffer.stride(2) == 1),
        ("H kbuf=%d cache=%d" % (k_buffer.shape[1], cache_k.shape[1]), k_buffer.shape[1] == cache_k.shape[1]),
        ("D kbuf=%d cache=%d" % (k_buffer.shape[2], cache_k.shape[2]), k_buffer.shape[2] == cache_k.shape[2]),
        ("D=%d" % cache_k.shape[2], cache_k.shape[2] in (64, 128, 256)),
        ("loc.dim=%d" % loc.dim(), loc.dim() == 1),
        ("loc.len=%d N=%d" % (loc.shape[0], cache_k.shape[0]), loc.shape[0] == cache_k.shape[0]),
    ]
    for why, ok in checks:
        if not ok:
            return why
    return None
