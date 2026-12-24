#!/usr/bin/env python3
"""在 FlashAttention-3 (Hopper) 的 softmax 裡，把一部分 exp2 改用 FMA 多項式計算。

算法 (ap_ex2_emu，x 需 <= 127):
  x = max(x, -127)                    -inf (遮罩) 變成 2^-127，轉 fp8 後是 0
  t = __fadd_rd(x, 1.5 * 2^23)        向下捨入，t 的尾數低位是 floor(x)
  n = t - 1.5 * 2^23, f = x - n       Cody-Waite，f 落在 [0, 1)
  p = ((c3*f + c2)*f + c1)*f + 1      三次多項式，Horner
  結果位元 = bits(p) + (bits(t) << 23)  把 n 加到 exponent
多項式係數與 FlashAttention-4 公開程式碼的 POLY_EX2[3] 相同。

編譯選項:
  AP_EXP2_EMU_MOD=0        關閉 (預設)，行為和原版相同
  AP_EXP2_EMU_MOD=M (>0)   欄編號 ni % M < AP_EXP2_EMU_CNT 時用多項式，其餘用 exp2f
  AP_EXP2_EMU_MOD=-2       每兩個元素打包成 half2，用 ex2.approx.f16x2 計算
只對 FP8 且 kBlockM == 128 的 kernel 生效。

用法: python3 apply_exp2emu.py <FlashAttention-3 的 hopper 原始碼目錄>
可重複執行，已套用過的檔案會略過。
"""
import pathlib
import sys

MARK = "[ap-exp2-emu]"
src = pathlib.Path(sys.argv[1])

sm = src / "softmax.h"
s = sm.read_text()
if MARK not in s:
    old_fn_head = """// Apply the exp to all the elements.
template <bool Scale_max=true, bool Check_inf=true, int Max_offset=0,
        typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {"""
    new_fn_head = """// [ap-exp2-emu] 用 FMA 計算 exp2: Cody-Waite 拆整數與小數，三次多項式 (Horner)，x 需 <= 127。
#ifndef AP_EXP2_EMU_MOD
#define AP_EXP2_EMU_MOD 0
#endif
#ifndef AP_EXP2_EMU_CNT
#define AP_EXP2_EMU_CNT 1
#endif
__forceinline__ __device__ float ap_ex2_emu(float x) {
    x = fmaxf(x, -127.0f);
    float const t = __fadd_rd(x, 12582912.0f);            // 1.5 * 2^23
    float const f = x - (t - 12582912.0f);                  // [0, 1)
    float p = fmaf(0.077119089663028717041015625f, f, 0.227564394474029541015625f);
    p = fmaf(p, f, 0.695146143436431884765625f);
    p = fmaf(p, f, 1.0f);
    return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}

// Apply the exp to all the elements.
template <bool Scale_max=true, bool Check_inf=true, int Max_offset=0, int EmuMod=0,
        typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {"""
    assert s.count(old_fn_head) == 1, "fn head"
    s = s.replace(old_fn_head, new_fn_head)
    old_ni = """        #pragma unroll
        for (int ni = 0; ni < size<1>(tensor); ++ni)  {"""
    new_ni = """        if constexpr (EmuMod == -2) {  // [ap-exp2-emu] ex2.approx.f16x2，兩個元素一組
            static_assert(decltype(size<1>(tensor))::value % 2 == 0, "f16x2 mode needs even columns");
            #pragma unroll
            for (int ni = 0; ni < size<1>(tensor); ni += 2) {
                __half2 const h = __floats2half2_rn(tensor(mi, ni) * scale - max_scaled, tensor(mi, ni + 1) * scale - max_scaled);
                uint32_t r;
                asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(reinterpret_cast<uint32_t const&>(h)));
                float2 const f = __half22float2(reinterpret_cast<__half2 const&>(r));
                tensor(mi, ni) = f.x;
                tensor(mi, ni + 1) = f.y;
            }
            continue;
        }
        #pragma unroll
        for (int ni = 0; ni < size<1>(tensor); ++ni)  {"""
    assert s.count(old_ni) == 1, "ni loop"
    s = s.replace(old_ni, new_ni)
    if "#include <cuda_fp16.h>" not in s:
        s = s.replace("#pragma once", "#pragma once\n#include <cuda_fp16.h>  // [ap-exp2-emu]", 1)
    old_exp = "            tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);\n"
    new_exp = ("            if constexpr (EmuMod > 0) {  // [ap-exp2-emu]\n"
               "                if ((ni % EmuMod) < AP_EXP2_EMU_CNT) { tensor(mi, ni) = ap_ex2_emu(tensor(mi, ni) * scale - max_scaled); }\n"
               "                else { tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled); }\n"
               "            } else {\n"
               "                tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);\n"
               "            }\n")
    assert s.count(old_exp) == 1, "exp line"
    s = s.replace(old_exp, new_exp)
    old_cls = "template <int kNRows, int Max_offset=0>\nstruct Softmax {"
    new_cls = "template <int kNRows, int Max_offset=0, int EmuMod=0>  // [ap-exp2-emu] EmuMod\nstruct Softmax {"
    assert s.count(old_cls) == 1, "class"
    s = s.replace(old_cls, new_cls)
    old_call = "flash::template scale_apply_exp2</*Scale_max=*/true, Check_inf, Max_offset>(scores, row_max, softmax_scale_log2);"
    new_call = "flash::template scale_apply_exp2</*Scale_max=*/true, Check_inf, Max_offset, EmuMod>(scores, row_max, softmax_scale_log2);  // [ap-exp2-emu]"
    assert s.count(old_call) == 1, "call"
    s = s.replace(old_call, new_call)
    sm.write_text(s)
    print("patched", sm)
else:
    print("skip", sm)

kf = src / "flash_fwd_kernel_sm90.h"
k = kf.read_text()
if MARK not in k:
    old = "flash::Softmax<!LargeHeadDimV ? 2 * (2 * kBlockM / NumMmaThreads) : 2, /*Max_offset=*/!Is_FP8 ? 0 : 8> softmax(softmax_scale_log2);"
    new = ("flash::Softmax<!LargeHeadDimV ? 2 * (2 * kBlockM / NumMmaThreads) : 2, /*Max_offset=*/!Is_FP8 ? 0 : 8,\n"
           "                               /*EmuMod=*/(Is_FP8 && kBlockM == 128) ? AP_EXP2_EMU_MOD : 0> softmax(softmax_scale_log2);  // [ap-exp2-emu]")
    n = k.count(old)
    assert n >= 1, "kernel softmax anchor %d" % n
    k = k.replace(old, new)
    kf.write_text(k)
    print("patched", kf, "sites", n)
else:
    print("skip", kf)
