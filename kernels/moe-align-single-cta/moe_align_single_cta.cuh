// moe_align_block_size 的單一 CTA 版本，一支 kernel 做完:
//   (1) sorted_token_ids 整段填 numel（padding 值）
//   (2) 每個 expert 的 token 數（shared memory atomic 直方圖）
//   (3) 補齊到 block_size 後的 exclusive prefix sum（兩層 warp scan）
//   (4) expert_ids、num_tokens_post_pad
//   (5) scatter：sorted_token_ids[prefix[e] + rank] = i（rank 由 shared memory atomic 決定）
// 對應 SGLang 的 moe_align_block_size 與 count_and_sort_expert_tokens 兩支 kernel。
//
// 語意與原版相同（沿用 "+1 offset" 慣例：bucket 0 是 expert -1）：
//   num_tokens_post_pad、expert_ids[0, total/block)、padding 值、每個 expert 分到的列集合都相同；
//   同一個 expert 內部的列順序由 atomic 決定，原版（count_and_sort 的 global atomic）本來也不固定。
// 限制：num_experts（含 +1）<= blockDim（1024）；只用一個 CTA，適用於 numel 較小的情況。

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct MoeAlignParams {
  const int32_t* __restrict__ topk_ids;  // [numel]
  int32_t* __restrict__ sorted_ids;      // [max_padded]
  int32_t* __restrict__ expert_ids;      // [cdiv(max_padded, block_size)]
  int32_t* __restrict__ num_post;        // [1]
  int32_t num_buckets;                   // num_experts + 1
  int32_t block_size;
  int32_t numel;
  int32_t max_padded;
};

constexpr int kMoeAlignThreads = 1024;
constexpr int kMoeAlignItemsPerThread = 16;  // numel <= 16×1024

template <bool kUsePDL>
__global__ __launch_bounds__(kMoeAlignThreads) void moe_align_single_cta_kernel(
    const MoeAlignParams __grid_constant__ p) {
  using namespace device;
  extern __shared__ int32_t smem[];
  int32_t* counts = smem;                   // [num_buckets]，scan 之後改當 scatter 游標
  int32_t* offs = smem + p.num_buckets;     // [num_buckets + 1]
  __shared__ int32_t warp_sums[kMoeAlignThreads / 32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int E = p.num_buckets;
  const int bs = p.block_size;
  const int numel = p.numel;

  for (int e = tid; e < E; e += kMoeAlignThreads) counts[e] = 0;

  // 輸出緩衝可能和上一支 kernel 共用記憶體，所有 global 讀寫都放在 PDL wait 之後
  PDLWaitPrimary<kUsePDL>();

  // (0) id 先發 load（延遲和下面的 padding store 重疊）
  int ids[kMoeAlignItemsPerThread];
#pragma unroll
  for (int k = 0; k < kMoeAlignItemsPerThread; ++k) {
    const int i = tid + k * kMoeAlignThreads;
    ids[k] = (i < numel) ? p.topk_ids[i] + 1 : -1;
  }

  // (1) padding 值
  {
    const int nvec = p.max_padded >> 2;
    int4 fill;
    fill.x = fill.y = fill.z = fill.w = numel;
    int4* out4 = reinterpret_cast<int4*>(p.sorted_ids);
    for (int i = tid; i < nvec; i += kMoeAlignThreads) out4[i] = fill;
    for (int i = (nvec << 2) + tid; i < p.max_padded; i += kMoeAlignThreads) p.sorted_ids[i] = numel;
  }
  __syncthreads();

  // (2) 直方圖。id 已經全部讀進 register，後面的 scatter 直接沿用
#pragma unroll
  for (int k = 0; k < kMoeAlignItemsPerThread; ++k) {
    if (ids[k] >= 0) atomicAdd(&counts[ids[k]], 1);
  }
  __syncthreads();

  // (3) 補齊後的 exclusive prefix sum
  const int v = (tid < E) ? (counts[tid] + bs - 1) / bs * bs : 0;
  int incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += n;
  }
  if (lane == 31) warp_sums[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    const int w = warp_sums[lane];  // 1024 threads，所以正好 32 個 warp
    int wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += n;
    }
    warp_sums[lane] = wi - w;  // 每個 warp 的 exclusive 起點
    if (lane == 31) offs[E] = wi;  // 總數（E <= 1024，所以全部 bucket 都在這 1024 個 thread 裡）
  }
  __syncthreads();
  if (tid < E) {
    const int excl = warp_sums[warp] + incl - v;
    offs[tid] = excl;
    counts[tid] = excl;  // scatter 游標
  }
  __syncthreads();

  // (4) expert_ids、total
  const int total = offs[E];
  if (tid == 0) p.num_post[0] = total;
  if (tid < E) {
    for (int j = offs[tid]; j < offs[tid + 1]; j += bs) p.expert_ids[j / bs] = tid - 1;
  }

  // (5) scatter（(1) 的填值已在前面的 __syncthreads 之前完成，這裡覆寫有效列）
#pragma unroll
  for (int k = 0; k < kMoeAlignItemsPerThread; ++k) {
    if (ids[k] >= 0) {
      const int r = atomicAdd(&counts[ids[k]], 1);
      p.sorted_ids[r] = tid + k * kMoeAlignThreads;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct MoeAlignSingleCtaKernel {
  static constexpr auto kernel = moe_align_single_cta_kernel<kUsePDL>;

  static void
  run(const tvm::ffi::TensorView topk_ids,
      int64_t num_buckets,
      int64_t block_size,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post) {
    using namespace host;
    RuntimeCheck(num_buckets <= kMoeAlignThreads, "moe_align_single_cta: num_buckets must be <= 1024, got ", num_buckets);
    RuntimeCheck(topk_ids.numel() <= kMoeAlignThreads * kMoeAlignItemsPerThread, "moe_align_single_cta: numel must be <= 16384, got ", topk_ids.numel());
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(sorted_ids.data_ptr()) & 15) == 0, "moe_align_single_cta: sorted_ids must be 16B aligned");

    const auto params = MoeAlignParams{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .sorted_ids = static_cast<int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<int32_t*>(expert_ids.data_ptr()),
        .num_post = static_cast<int32_t*>(num_post.data_ptr()),
        .num_buckets = static_cast<int32_t>(num_buckets),
        .block_size = static_cast<int32_t>(block_size),
        .numel = static_cast<int32_t>(topk_ids.numel()),
        .max_padded = static_cast<int32_t>(sorted_ids.size(0)),
    };
    const std::size_t smem = (2 * num_buckets + 1) * sizeof(int32_t);
    LaunchKernel(dim3(1), dim3(kMoeAlignThreads), topk_ids.device(), smem).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
