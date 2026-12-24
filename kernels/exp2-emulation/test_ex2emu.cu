// [ap-exp2-emu] 單元測試: ap_ex2_emu 與 exp2f 各自對雙精度 exp2 的相對誤差，以及 -inf 和下界的行為。
// 編譯: nvcc -O3 --use_fast_math test_ex2emu.cu -o test_ex2emu
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
__forceinline__ __device__ float ap_ex2_emu(float x) {
    x = fmaxf(x, -127.0f);
    float const t = __fadd_rd(x, 12582912.0f);
    float const f = x - (t - 12582912.0f);
    float p = fmaf(0.077119089663028717041015625f, f, 0.227564394474029541015625f);
    p = fmaf(p, f, 0.695146143436431884765625f);
    p = fmaf(p, f, 1.0f);
    return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
__global__ void k(const float* x, float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { a[i] = ap_ex2_emu(x[i]); b[i] = exp2f(x[i]); }
}
int main() {
    const int n = 2000001;
    float *x, *a, *b;
    cudaMallocManaged(&x, n * 4); cudaMallocManaged(&a, n * 4); cudaMallocManaged(&b, n * 4);
    for (int i = 0; i < n - 1; ++i) x[i] = -130.0f + 138.0f * i / (n - 2);
    x[n - 1] = -INFINITY;
    k<<<(n + 255) / 256, 256>>>(x, a, b, n); cudaDeviceSynchronize();
    double me = 0, mm = 0; int bad = 0;
    for (int i = 0; i < n - 1; ++i) {
        if (x[i] < -126.0f) { if (!(a[i] >= 0 && a[i] < 1e-37f)) ++bad; continue; }  // 夾到 2^-127 附近
        double r = exp2((double)x[i]);
        double e1 = fabs(a[i] - r) / r, e2 = fabs(b[i] - r) / r;
        if (e1 > me) me = e1; if (e2 > mm) mm = e2;
        if (!(e1 < 1e-4)) ++bad;
    }
    bool neg = a[n - 1] >= 0 && a[n - 1] < 1e-37f;
    printf("emu max rel err %.3e | exp2f(MUFU) max rel err %.3e | -inf -> %g | bad=%d\n", me, mm, a[n - 1], bad);
    printf(bad == 0 && neg ? "VERDICT PASS\n" : "VERDICT FAIL\n");
    return 0;
}
