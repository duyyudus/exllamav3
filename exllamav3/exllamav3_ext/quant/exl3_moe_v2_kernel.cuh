#pragma once

#include <cuda_fp16.h>
#include <cuda/atomic>
#include <stdint.h>
#include <cstddef>
#include <cstdio>

#include "exl3_moe_common.cuh"
#include "exl3_devctx.cuh"   // MOE_V2_SCHED_INTS
#include "../util.h"
#include "../util.cuh"
#include "hadamard_inner.cuh"
#include "codebook.cuh"
#include "../ptx.cuh"

// =============================================================================
// Fast Prefill MoE Kernel (v2): Persistent Slot-Machine + Spill-Free BK=64 GEMM
// =============================================================================
//
// Targets CUDA Ampere+ (sm_86, sm_89, sm_120), mul1 codebook (cb = 2), uniform
// bitrates {2, 2.5, 3, 4, 5}, H % 128 == 0, I % 128 == 0.
//
// Key architectural changes vs baseline exl3_moe_kernel:
//  1. 256 threads/block (8 warps: 1x8 M x N), 2+ blocks/SM, ZERO sub_k split or
//     threadblock_reduce, ZERO split-K global locks, ZERO group_barrier spins.
//  2. BK = 64, BN = 128, STAGES = 3 circular SMEM pipeline: ONE __syncthreads()
//     per K = 64 (4x fewer barriers than baseline's 2 syncs per K = 32), XOR-
//     swizzled bank-conflict-free sh_a, 100% coalesced cp.async on all 256 threads.
//  3. Per-arch MMA accumulation with ZERO register spills:
//       - sm_120+ (full-rate FP32-acc): native mma.f32.f16.f16.f32 directly into acc.
//       - sm_86 / sm_89 (2x-rate FP16-acc): mma.f16.f16.f16.f16 over K=32 pairs with
//         immediate flush into FP32 acc using only 8 temp regs (eliminates sm_86's
//         416-456 B spill and unlocks 2x TC throughput on sm_89).
//  4. Fast precomputed-lane dequantizers: 2-word v5_dq8_h2 for 2.5-bit, 2-word
//     precomputed offsets for 3-bit and 4-bit, precomputed offsets for 5-bit.
//  5. Fused down-projection epilogue: down GEMM writes [BM, 128] into reused SMEM
//     and runs had_hf_r_128_d_inner directly -> scatter-add / output_scratch,
//     eliminating temp_state_g down write/read and an entire phase barrier.
//  6. Linearizable 64-bit (gen, next_task) atomicCAS slot scheduler across up to
//     `concurrency` expert slots: uses 100% of SMs on multi-expert AND streamed
//     small-active launches, with zero co-residency / deadlock assumptions.

namespace exl3_moe_v2
{

constexpr int MAX_SLOTS = 64;
constexpr int MAX_EXPERTS = 4096;
constexpr int BN = 128;
constexpr int THREADS = 256;
constexpr int SH_OUT_STRIDE = 136; // 128 + 8 half padding -> bank-conflict-free epilogue store
constexpr int SH_DTMP_BYTES = 8 * 128 * sizeof(float); // 4096 B at offset 0 for had_hf_r_128_d_inner
constexpr int PHASE_DONE = 4;

// BK = 32 for BM > 64 (80..128: SMEM <= 43 KB for STAGES=4 -> 2 blocks/SM on all 4 bitrates);
// BK = 64 for BM <= 64 (16..64: 1 __syncthreads() per K=64 + KFLUSH=64 on Ampere/Ada).
template <int BM>
__host__ __device__ constexpr int tile_bk()
{
    return (BM > 64) ? 32 : 64;
}

// Stage count: 4 stages for BM > 64 (BK=32, <=43 KB -> 2 blocks/SM) and BM<=32 (<=37 KB);
// 3 stages for BM=48,64 (BK=64, 31-40 KB -> 2 blocks/SM + generous L1 cache).
template <int BITS, bool HALF_K, int BM>
__host__ __device__ constexpr int num_stages()
{
    return (BM == 48 || BM == 64) ? 3 : 4;
}

// Packed 64-bit slot state:
//   bits [ 0..15] = next_task   (0 .. total_tasks)
//   bits [16..31] = total_tasks (1 .. 65535)
//   bits [32..35] = phase       (0=HAD_IN, 1=GATE_UP, 2=HAD_GUAD, 3=DOWN_OUT, 4=DONE)
//   bits [36..63] = gen         (28-bit monotonic transition counter)
__device__ __forceinline__ uint64_t pack_state(uint32_t gen, int phase, int total_tasks, int next_task)
{
    return (static_cast<uint64_t>(gen) << 36)
         | (static_cast<uint64_t>(phase & 0xf) << 32)
         | (static_cast<uint64_t>(total_tasks & 0xffff) << 16)
         |  static_cast<uint64_t>(next_task & 0xffff);
}

// Scheduler memory layout, at locks + MOE_V2_SCHED_OFFSET (its own zero-initialized region of
// DevCtx::locks; the host passes that pointer as `locks`):
//   [0..15]     Global header (64 B)
//   [16..1039]  64 slots x 16 ints (4096 B)
//   [1040..]    Active expert table: 3 x MAX_EXPERTS ints (48 KB)
// Header and slots are reset to 0 by the last retiring block; the active tables are left as they are
// (each launch rewrites the entries it reads), which is why the region must not be shared

struct alignas(16) SlotState
{
    uint64_t state64;       // packed (gen, phase, total_tasks, next_task)
    int done_tasks;
    int expert_idx;
    int tok_start;
    int M;
    int pad[8];             // pad to 64 bytes (1 cache line per slot -> zero false sharing)
};
static_assert(sizeof(SlotState) == 64, "SlotState must be 64 bytes");

struct alignas(64) GlobalSched
{
    int init_claim;
    int init_done;
    int next_active;
    int total_active;
    int retired;
    int num_slots;
    int slot_stride;        // dynamic rows per slot (<= max_tokens_per_expert)
    int tasks_expected;     // invariant checks: tasks planned at init, tasks completed, experts completed
    int tasks_done;
    int experts_done;
    int dbg_delay_ns;       // test hooks, read only by EXL3_MOE_V2_STRESS builds (set by exl3_moe_v2_debug,
    int dbg_fault;          // never reset): max random delay at scheduler hand-offs, injected fault,
    int dbg_seed;           // delay seed, watchdog timeout override
    int dbg_watchdog_ms;
    int pad[2];
    SlotState slots[MAX_SLOTS];
    int active_e[MAX_EXPERTS];
    int active_start[MAX_EXPERTS];
    int active_m[MAX_EXPERTS];
};
static_assert(sizeof(GlobalSched) <= MOE_V2_SCHED_INTS * sizeof(int), "GlobalSched exceeds its lock-buffer region");
static_assert(offsetof(GlobalSched, dbg_delay_ns) == EXL3_MOE_V2_DBG_OFFSET * sizeof(int), "test hook offset");
static_assert(offsetof(GlobalSched, slots) == 64, "header must stay one cache line");

// Shared-memory footprint (bytes) for a given (BITS, HALF_K, BM) instantiation
template <int BITS, bool HALF_K, int BM>
__host__ __device__ constexpr int smem_bytes()
{
    constexpr int BK_T = tile_bk<BM>();
    constexpr int ST = num_stages<BITS, HALF_K, BM>();
    constexpr int TILE_U16 = 16 * BITS + (HALF_K ? 8 : 0);
    constexpr int A_STAGE_BYTES = BM * BK_T * (int) sizeof(half);
    constexpr int B_STAGE_BYTES = (BK_T / 16) * (BN / 16) * TILE_U16 * (int) sizeof(uint16_t);
    constexpr int GEMM_BYTES = ST * (A_STAGE_BYTES + B_STAGE_BYTES);
    constexpr int EPI_BYTES = SH_DTMP_BYTES + BM * SH_OUT_STRIDE * (int) sizeof(half);
    return GEMM_BYTES > EPI_BYTES ? GEMM_BYTES : EPI_BYTES;
}

// The dynamic-M kernel (DYN_M) is launched with the BM = 128 footprint and runs tiles of 32..112 rows in it
template <int BITS, bool HALF_K>
__host__ __device__ constexpr bool dyn_m_smem_fits()
{
    constexpr int full = smem_bytes<BITS, HALF_K, 128>();
    return smem_bytes<BITS, HALF_K, 32>() <= full && smem_bytes<BITS, HALF_K, 48>() <= full &&
           smem_bytes<BITS, HALF_K, 64>() <= full && smem_bytes<BITS, HALF_K, 80>() <= full &&
           smem_bytes<BITS, HALF_K, 96>() <= full && smem_bytes<BITS, HALF_K, 112>() <= full;
}

// -----------------------------------------------------------------------------
// Low-level PTX helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_pred(uint32_t smem_addr, const void* gmem, bool pred)
{
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(src_size));
}

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* gmem)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t smem_addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void mma_f32(float* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16(uint32_t* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void add_half_pair(float& a, float& b, uint32_t h)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; "
                 "add.rn.f32.f16 %0, lo, %0; add.rn.f32.f16 %1, hi, %1; }"
                 : "+f"(a), "+f"(b) : "r"(h));
#else
    float2 f = __half22float2(*reinterpret_cast<half2*>(&h));
    a += f.x;
    b += f.y;
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_u64(const uint64_t* p)
{
    uint64_t v;
    asm volatile("ld.global.acquire.gpu.b64 %0, [%1];\n" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_release_u64(uint64_t* p, uint64_t v)
{
    asm volatile("st.global.release.gpu.b64 [%0], %1;\n" :: "l"(p), "l"(v));
}

__device__ __forceinline__ int ld_acquire_i32(const int* p)
{
    int v;
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_release_i32(int* p, int v)
{
    asm volatile("st.global.release.gpu.b32 [%0], %1;\n" :: "l"(p), "r"(v));
}

__device__ __forceinline__ int ld_cg_i32(const int* p)
{
    int v;
    asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ half4 ld_cg_half4(const half* p)
{
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    half4 out;
    out.x = *reinterpret_cast<half2*>(&v.x);
    out.y = *reinterpret_cast<half2*>(&v.y);
    return out;
}

__device__ __forceinline__ uint64_t cas_u64(uint64_t* p, uint64_t cmp, uint64_t val)
{
    return (uint64_t) atomicCAS(reinterpret_cast<unsigned long long*>(p),
                                (unsigned long long) cmp,
                                (unsigned long long) val);
}

// -----------------------------------------------------------------------------
// Fail-stop checks. A broken scheduling invariant, or a block that waits with no progress for longer than
// the watchdog timeout, aborts the launch (__trap, a sticky CUDA error) rather than hanging the device or
// letting the launch write wrong results: the host's next CUDA call fails and the request errors out
// -----------------------------------------------------------------------------

constexpr uint64_t WATCHDOG_NS = 10ull * 1000 * 1000 * 1000;   // tasks take microseconds to milliseconds

__device__ __forceinline__ uint64_t globaltimer_ns()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
    return t;
}

static __device__ __noinline__ void v2_fail(const char* what)
{
    printf("exl3_moe_v2: %s (block %d), aborting\n", what, (int) blockIdx.x);
    __trap();
}

#define V2_CHECK(cond, what) do { if (!(cond)) v2_fail(what); } while (0)

// Test hooks: random delays at the scheduler's hand-off points widen any timing window from nanoseconds to
// microseconds, and injected faults show that the checks above fire. Compiled only with EXL3_MOE_V2_STRESS
#if defined(EXL3_MOE_V2_STRESS)
    struct V2Rng
    {
        uint32_t s;
        __device__ __forceinline__ uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    };
    __device__ __forceinline__ void v2_sleep(uint32_t ns)
    {
        while (ns > 0) { uint32_t d = ns > 500000u ? 500000u : ns; __nanosleep(d); ns -= d; }
    }
    #define V2_DELAY(rng, sched) do { int _d = (sched)->dbg_delay_ns; \
        if (_d > 0) v2_sleep((rng).next() % (uint32_t) (_d + 1)); } while (0)
    #define V2_FAULT(sched, f) ((sched)->dbg_fault == (f) && blockIdx.x == 0)
#else
    #define V2_DELAY(rng, sched) do {} while (0)
    #define V2_FAULT(sched, f) false
#endif

// -----------------------------------------------------------------------------
// Fast precomputed-lane dequantizers for mul1 codebook (cb = 2)
// Bit-identical to exl3_dq.cuh dq_dispatch<BITS, 2, HALF_K>
// -----------------------------------------------------------------------------

template <int BITS, bool HALF_K>
struct DqPlan
{
    int a0, b0;
    int a1, b1;
    int s0, s1;

    __device__ __forceinline__ void init(int lane)
    {
        if constexpr (HALF_K && BITS == 2)
        {
            // 2.5-bit (v5_dq8_h2): 20 uint32 words/block, 2 loads/lane
            int sbit = 20 * lane + 626;
            a0 = (sbit >> 5) % 20;
            b0 = ((sbit >> 5) + 1) % 20;
            s0 = 30 - (sbit & 31);
            s1 = s0 + 2;
            a1 = b1 = 0;
        }
        else if constexpr (!HALF_K && BITS == 2)
        {
            // 2-bit (dq8_aligned_2bits): 16 uint32 words/block, 2 loads/lane, s0 in {0, 16}
            b0 = lane >> 1;
            a0 = (b0 + 15) & 15;
            s0 = ((lane & 1) ^ 1) << 4;
            a1 = b1 = s1 = 0;
        }
        else if constexpr (!HALF_K && BITS == 3)
        {
            // 3-bit: 24 uint32 words/block, 2 loads/lane, s0 in {0, 8, 16, 24}
            int b_1 = ((lane << 3) + 257) * 3;
            int b_0 = b_1 - 16;
            int b_2 = b_1 + 21;
            int i0 = b_0 / 32;
            int i2 = (b_2 - 1) / 32;
            a0 = i0 % 24;
            b0 = i2 % 24;
            s0 = (i2 + 1) * 32 - b_2;
            s1 = s0 + 12;
            a1 = b1 = 0;
        }
        else if constexpr (!HALF_K && BITS == 4)
        {
            // 4-bit: 32 uint32 words/block, 2 loads/lane
            b0 = lane;
            a0 = (lane + 31) & 31;
            a1 = b1 = s0 = s1 = 0;
        }
        else if constexpr (!HALF_K && BITS == 5)
        {
            // 5-bit: 40 uint32 words/block, two dq4 halves (4 loads/lane)
            int off0 = lane << 3;
            int b0_0 = (off0 + 257) * 5 - 16;
            int b2_0 = b0_0 + 15 + 16;
            int i0_0 = b0_0 / 32;
            int i2_0 = (b2_0 - 1) / 32;
            a0 = i0_0 % 40;
            b0 = i2_0 % 40;
            s0 = (i2_0 + 1) * 32 - b2_0;

            int off1 = off0 + 4;
            int b0_1 = (off1 + 257) * 5 - 16;
            int b2_1 = b0_1 + 15 + 16;
            int i0_1 = b0_1 / 32;
            int i2_1 = (b2_1 - 1) / 32;
            a1 = i0_1 % 40;
            b1 = i2_1 % 40;
            s1 = (i2_1 + 1) * 32 - b2_1;
        }
    }

    __device__ __forceinline__ void decode(const uint32_t* shb, uint32_t b_out[2][2]) const
    {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        if constexpr (HALF_K && BITS == 2)
        {
            uint32_t lo = shb[a0];
            uint32_t hi = shb[b0];
            uint32_t r0 = __funnelshift_r(hi, lo, s0);
            uint32_t r2 = __funnelshift_r(hi, lo, s1);
            w7 = r0 & 0xffffu;
            w6 = (r0 >> 3) & 0xffffu;
            w5 = (r0 >> 5) & 0xffffu;
            w4 = __byte_perm(r0, 0u, 0x4421u);
            w3 = __byte_perm(r2, 0u, 0x4421u);
            w2 = (r2 >> 11) & 0xffffu;
            w1 = (r2 >> 13) & 0xffffu;
            w0 = r2 >> 16;
        }
        else if constexpr (!HALF_K && BITS == 2)
        {
            uint32_t a = shb[a0];
            uint32_t b = shb[b0];
            uint32_t r = __funnelshift_r(b, a, s0);
            w7 = r & 0xffffu;
            BFE16_IMM(w6, r, 2);
            BFE16_IMM(w5, r, 4);
            BFE16_IMM(w4, r, 6);
            BFE16_IMM(w3, r, 8);
            BFE16_IMM(w2, r, 10);
            BFE16_IMM(w1, r, 12);
            BFE16_IMM(w0, r, 14);
        }
        else if constexpr (!HALF_K && BITS == 3)
        {
            uint32_t a = shb[a0];
            uint32_t b = shb[b0];
            uint32_t r0 = __funnelshift_r(b, a, s0);
            uint64_t m = ((uint64_t) a << 32) | (uint64_t) b;
            uint32_t r1 = (uint32_t) (m >> s1);
            w7 = r0 & 0xffffu;
            w6 = (r0 >> 3) & 0xffffu;
            w5 = (r0 >> 6) & 0xffffu;
            w4 = (r0 >> 9) & 0xffffu;
            w3 = r1 & 0xffffu;
            w2 = (r1 >> 3) & 0xffffu;
            w1 = (r1 >> 6) & 0xffffu;
            w0 = (r1 >> 9) & 0xffffu;
        }
        else if constexpr (!HALF_K && BITS == 4)
        {
            uint32_t a = shb[a0];
            uint32_t b = shb[b0];
            uint32_t s;
            FSHF_IMM(s, b, a, 20);
            w7 = b & 0xffffu;
            BFE16_IMM(w6, b, 4);
            BFE16_IMM(w5, b, 8);
            BFE16_IMM(w4, b, 12);
            BFE16_IMM(w3, b, 16);
            w2 = s & 0xffffu;
            BFE16_IMM(w1, s, 4);
            BFE16_IMM(w0, s, 8);
        }
        else if constexpr (!HALF_K && BITS == 5)
        {
            uint64_t m0 = ((uint64_t) shb[a0] << 32) | (uint64_t) shb[b0];
            w3 = ((uint32_t) (m0 >> s0)) & 0xffffu;
            w2 = ((uint32_t) (m0 >> (s0 + 5))) & 0xffffu;
            w1 = ((uint32_t) (m0 >> (s0 + 10))) & 0xffffu;
            w0 = ((uint32_t) (m0 >> (s0 + 15))) & 0xffffu;
            uint64_t m1 = ((uint64_t) shb[a1] << 32) | (uint64_t) shb[b1];
            w7 = ((uint32_t) (m1 >> s1)) & 0xffffu;
            w6 = ((uint32_t) (m1 >> (s1 + 5))) & 0xffffu;
            w5 = ((uint32_t) (m1 >> (s1 + 10))) & 0xffffu;
            w4 = ((uint32_t) (m1 >> (s1 + 15))) & 0xffffu;
        }
        half2 d01 = decode_3inst_2<2>(w0, w1);
        half2 d23 = decode_3inst_2<2>(w2, w3);
        half2 d45 = decode_3inst_2<2>(w4, w5);
        half2 d67 = decode_3inst_2<2>(w6, w7);
        b_out[0][0] = *reinterpret_cast<uint32_t*>(&d01);
        b_out[0][1] = *reinterpret_cast<uint32_t*>(&d23);
        b_out[1][0] = *reinterpret_cast<uint32_t*>(&d45);
        b_out[1][1] = *reinterpret_cast<uint32_t*>(&d67);
    }
};

// -----------------------------------------------------------------------------
// L2-coherent variant of had_hf_r_128_guad_inner (reads temp_intermediate_g/u
// via ld.global.cg so reused slots never hit stale L1 lines on another SM)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void had_guad_cg_128
(
    const half* __restrict__ input_ptr_g,
    const half* __restrict__ input_ptr_u,
    half* __restrict__ output_ptr,
    const half* __restrict__ post_scale_g,
    const half* __restrict__ post_scale_u,
    const half* __restrict__ pre_scale_d,
    const float r_scale,
    const float act_limit,
    const int act_function
)
{
    int t = threadIdx.x & 31;

    auto had = [&](half4& v)
    {
        float v0 = __half2float(__low2half(v.x));
        float v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y));
        float v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1;
        float d0 = v0 - v1;
        float s1 = v2 + v3;
        float d1 = v2 - v3;
        float h0 = s0 + s1;
        float h1 = d0 + d1;
        float h2 = s0 - s1;
        float h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
        return v;
    };

    auto _silu = [&](const half2& x)
    {
        half2 one = __float2half2_rn(1.0f);
        half2 neg_x = __hneg2(x);
        half2 e = h2exp(neg_x);
        half2 sum = __hadd2(one, e);
        half2 r = h2rcp(sum);
        return __hmul2(x, r);
    };

    auto _gelu = [&](const half2& x)
    {
        float2 xf = __half22float2(x);
        const float c = 0.797884560803f;
        xf.x = 0.5f * xf.x * (1.0f + tanh_opt(c * (xf.x + 0.044715f * xf.x * xf.x * xf.x)));
        xf.y = 0.5f * xf.y * (1.0f + tanh_opt(c * (xf.y + 0.044715f * xf.y * xf.y * xf.y)));
        return __float22half2_rn(xf);
    };

    half4 vg = {};
    half4 vu = ld_cg_half4(input_ptr_u + t * 4);
    vu = had(vu);
    half4 scales_u = ((const half4*) post_scale_u)[t];
    vu.x = __hmul2(vu.x, scales_u.x);
    vu.y = __hmul2(vu.y, scales_u.y);

    if (act_function != ACT_RELU2_NOGATE)
    {
        vg = ld_cg_half4(input_ptr_g + t * 4);
        vg = had(vg);
        half4 scales_g = ((const half4*) post_scale_g)[t];
        vg.x = __hmul2(vg.x, scales_g.x);
        vg.y = __hmul2(vg.y, scales_g.y);
    }

    switch (act_function)
    {
        case ACT_SILU:
            vg.x = _silu(vg.x);
            vg.y = _silu(vg.y);
            break;
        case ACT_GELU:
            vg.x = _gelu(vg.x);
            vg.y = _gelu(vg.y);
            break;
        case ACT_RELU2_NOGATE:
            vg.x = __hmax2(vu.x, __float2half2_rn(0.0f));
            vg.y = __hmax2(vu.y, __float2half2_rn(0.0f));
            break;
        default:
            break;
    }

    if (act_limit != 0.0f)
    {
        half2 lim_hi = __float2half2_rn(act_limit);
        half2 lim_lo = __float2half2_rn(-act_limit);
        vu.x = __hmin2(__hmax2(vu.x, lim_lo), lim_hi);
        vu.y = __hmin2(__hmax2(vu.y, lim_lo), lim_hi);
        vg.x = __hmin2(vg.x, lim_hi);
        vg.y = __hmin2(vg.y, lim_hi);
    }

    vg.x = __hmul2(vg.x, vu.x);
    vg.y = __hmul2(vg.y, vu.y);

    half4 scales_d = ((const half4*) pre_scale_d)[t];
    vg.x = __hmul2(vg.x, scales_d.x);
    vg.y = __hmul2(vg.y, scales_d.y);

    vg = had(vg);
    ((half4*) output_ptr)[t] = vg;
}

// -----------------------------------------------------------------------------
// Mainline single-tile GEMM: C[rows_left, 128] = A[rows_left, size_k] @ B[size_k, 128]
// Runs on 256 threads (1x8 warps), BK = 64, BN = 128, STAGES = 3.
// If is_down == false: writes fp16 directly to C_gl.
// If is_down == true: writes fp16 to reused SMEM and runs fused had_hf_r_128_d_inner.
// -----------------------------------------------------------------------------

struct GemmDesc
{
    const half* A_tile;
    const uint16_t* B_full;
    half* C_gl;
    const half* down_svh;
    const int64_t* top_x_tile;
    const half* weights_tile;
    int64_t scratch_row_base;
    int rows_left;
    int size_k;
    int size_n;
    int n_tile;
    int is_down;
};

template <int BITS, bool HALF_K, int BM>
__device__ __forceinline__ void gemm_tile_v2
(
    uint8_t* __restrict__ shared_raw,
    const GemmDesc& gd,
    float* __restrict__ output_state,
    float* __restrict__ output_scratch,
    const DqPlan<BITS, HALF_K>& dq_plan
)
{
    const half* __restrict__ A_tile = gd.A_tile;
    const uint16_t* __restrict__ B_full = gd.B_full;
    const int rows_left = gd.rows_left;
    const int size_k = gd.size_k;
    const int size_n = gd.size_n;
    const int n_tile = gd.n_tile;
    constexpr int BK_T = tile_bk<BM>();
    constexpr int KK = BK_T / 16;                       // 2 for BK=32 (BM=128), 4 for BK=64 (BM<=64)
    constexpr int A_COLS = BK_T / 8;                    // int4 per A row: 4 for BK=32, 8 for BK=64
    constexpr int A_COLS_LOG2 = (A_COLS == 4) ? 2 : 3;
    constexpr int A_SWZ_SHIFT = (A_COLS == 4) ? 1 : 0;  // BK=32: (row>>1)&3; BK=64: row&7 -> 0 bank conflicts!
    constexpr int A_SWZ_MASK = A_COLS - 1;
    constexpr int ST = num_stages<BITS, HALF_K, BM>();
    constexpr int MT = BM / 16;
    constexpr int TILE_U16 = 16 * BITS + (HALF_K ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;
    constexpr int TILE_INT4 = TILE_U16 / 8;
    constexpr int B_SLICE_INT4 = 8 * TILE_INT4;         // 1 k16 slice x 8 n16 blocks
    constexpr int B_STAGE_INT4 = KK * B_SLICE_INT4;     // KK k16 slices
    constexpr int A_STAGE_HALVES = BM * BK_T;
    constexpr int B_STAGE_U32 = KK * 8 * TILE_U32;
    constexpr int A_TOTAL_INT4 = BM * A_COLS;
    constexpr int A_ITERS = (A_TOTAL_INT4 + THREADS - 1) / THREADS;
    constexpr int B_ITERS = (B_STAGE_INT4 + THREADS - 1) / THREADS;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    half* sh_a = reinterpret_cast<half*>(shared_raw);
    uint32_t* sh_b = reinterpret_cast<uint32_t*>(sh_a + ST * A_STAGE_HALVES);

    // Precompute per-thread A load addresses (offsets relative to A_tile + k0)
    const half* a_gl_base[A_ITERS];
    uint32_t a_sh_off[A_ITERS];
    bool a_pred[A_ITERS];
    #pragma unroll
    for (int i = 0; i < A_ITERS; ++i)
    {
        int c = tid + i * THREADS;
        int row = c >> A_COLS_LOG2;
        int chunk = c & A_SWZ_MASK;
        bool ok = ((A_TOTAL_INT4 % THREADS == 0) || c < A_TOTAL_INT4) && (row < rows_left);
        a_pred[i] = ok;
        a_gl_base[i] = A_tile + (size_t) (ok ? row : 0) * size_k + chunk * 8;
        a_sh_off[i] = (uint32_t) ((row * BK_T + (chunk ^ ((row >> A_SWZ_SHIFT) & A_SWZ_MASK)) * 8) * (int) sizeof(half));
    }

    // Precompute per-thread B load addresses (offsets relative to B_tile + kt * KK * stride_k16)
    const size_t blocks_n = (size_t) (size_n >> 4);
    const size_t stride_k16_int4 = blocks_n * TILE_INT4;
    const int4* B_tile_int4 = reinterpret_cast<const int4*>(B_full) + (size_t) n_tile * B_SLICE_INT4;
    const int4* b_gl_ptr[B_ITERS];
    uint32_t b_sh_off[B_ITERS];
    bool b_pred[B_ITERS];
    #pragma unroll
    for (int i = 0; i < B_ITERS; ++i)
    {
        int c = tid + i * THREADS;
        bool ok = (B_STAGE_INT4 == THREADS) ? true : (c < B_STAGE_INT4);
        int kk = ok ? (c / B_SLICE_INT4) : 0;
        int off = ok ? (c - kk * B_SLICE_INT4) : 0;
        b_pred[i] = ok;
        b_gl_ptr[i] = B_tile_int4 + (size_t) kk * stride_k16_int4 + off;
        b_sh_off[i] = (uint32_t) (c * 16);
    }

    const uint32_t sh_a_base_u32 = smem_u32(sh_a);
    const uint32_t sh_b_base_u32 = smem_u32(sh_b);
    constexpr uint32_t A_STAGE_BYTES = A_STAGE_HALVES * (int) sizeof(half);
    constexpr uint32_t B_STAGE_BYTES = B_STAGE_U32 * (int) sizeof(uint32_t);
    const size_t b_step_int4 = KK * stride_k16_int4;

    auto issue_stage = [&](int stage, int kt)
    {
        uint32_t sa = sh_a_base_u32 + (uint32_t) stage * A_STAGE_BYTES;
        uint32_t sb = sh_b_base_u32 + (uint32_t) stage * B_STAGE_BYTES;
        const size_t k_off = (size_t) kt * BK_T;
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i)
        {
            if ((A_TOTAL_INT4 % THREADS == 0) || tid + i * THREADS < A_TOTAL_INT4)
                cp_async16_pred(sa + a_sh_off[i], a_gl_base[i] + k_off, a_pred[i]);
        }
        #pragma unroll
        for (int i = 0; i < B_ITERS; ++i)
        {
            if constexpr (B_STAGE_INT4 == THREADS)
                cp_async16(sb + b_sh_off[i], b_gl_ptr[i]);
            else if (b_pred[i])
                cp_async16(sb + b_sh_off[i], b_gl_ptr[i]);
            b_gl_ptr[i] += b_step_int4;
        }
        cp_async_commit();
    };

    const int KT = size_k / BK_T;

    // Prologue: fill ST - 1 stages in flight (3 stages for ST=4, 2 for ST=3)
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s)
    {
        if (s < KT) issue_stage(s, s);
        else cp_async_commit();
    }
    cp_async_wait<ST - 2>();
    __syncthreads();

    // FP32 accumulators: MT x 2 x 4 floats (64 regs BM=128, 32 BM=64, 16 BM=32, 8 BM=16)
    float acc[MT][2][4];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    const int a_lrow = lane_id & 15;
    const int a_lcol = lane_id >> 4;
    // Both swizzles are periodic mod 16 rows: (m*16 + a_lrow) gives identical swizzle for all m!
    const int sh_a_row_swz = (a_lrow >> A_SWZ_SHIFT) & A_SWZ_MASK;

    // Precompute ldmatrix byte offsets within a stage for each kk in 0..KK-1
    uint32_t a_ld_off[KK];
    #pragma unroll
    for (int kk = 0; kk < KK; ++kk)
    {
        int chunk = kk * 2 + a_lcol;
        a_ld_off[kk] = (uint32_t) ((a_lrow * BK_T + (chunk ^ sh_a_row_swz) * 8) * (int) sizeof(half));
    }
    constexpr uint32_t A_M16_BYTES = 16 * BK_T * (int) sizeof(half);

    // Main K-loop: 100% branch-free inner kk loop, 1 __syncthreads() per BK_T
    int cur_stage = 0;
    int nxt_stage = ST - 1;
    for (int kt = 0; kt < KT; ++kt)
    {
        int nk = kt + ST - 1;
        if (nk < KT) issue_stage(nxt_stage, nk);
        else cp_async_commit();

        const uint32_t sa_cur = sh_a_base_u32 + (uint32_t) cur_stage * A_STAGE_BYTES;
        const uint32_t* sb_cur = sh_b + cur_stage * B_STAGE_U32 + warp_id * TILE_U32;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        // Blackwell (sm_120): full-rate FP32-acc HMMA!
        uint32_t bf[2][2][2];
        dq_plan.decode(sb_cur, bf[0]);
        if constexpr (MT >= 5)
        {
            // BM in {80, 96, 112, 128}, BK=32 (KK=2): pair-wise A ping-pong -> <=128 regs, 0 spills
            uint32_t ab[2][2][4];
            ldmatrix_x4(ab[0][0], sa_cur + 0 * A_M16_BYTES + a_ld_off[0]);
            ldmatrix_x4(ab[0][1], sa_cur + 1 * A_M16_BYTES + a_ld_off[0]);

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk)
            {
                const int cb = kk & 1;
                // m = 0,1 (preload m=2,3)
                ldmatrix_x4(ab[1][0], sa_cur + 2 * A_M16_BYTES + a_ld_off[kk]);
                ldmatrix_x4(ab[1][1], sa_cur + 3 * A_M16_BYTES + a_ld_off[kk]);
                mma_f32(acc[0][0], ab[0][0], bf[cb][0]);
                mma_f32(acc[0][1], ab[0][0], bf[cb][1]);
                mma_f32(acc[1][0], ab[0][1], bf[cb][0]);
                mma_f32(acc[1][1], ab[0][1], bf[cb][1]);

                // m = 2,3 (preload m=4[,5] + start B decode for kk=1)
                ldmatrix_x4(ab[0][0], sa_cur + 4 * A_M16_BYTES + a_ld_off[kk]);
                if constexpr (MT >= 6)
                    ldmatrix_x4(ab[0][1], sa_cur + 5 * A_M16_BYTES + a_ld_off[kk]);
                if (kk == 0)
                    dq_plan.decode(sb_cur + 8 * TILE_U32, bf[1]);
                mma_f32(acc[2][0], ab[1][0], bf[cb][0]);
                mma_f32(acc[2][1], ab[1][0], bf[cb][1]);
                mma_f32(acc[3][0], ab[1][1], bf[cb][0]);
                mma_f32(acc[3][1], ab[1][1], bf[cb][1]);

                // m = 4[,5]
                if constexpr (MT >= 7)
                {
                    ldmatrix_x4(ab[1][0], sa_cur + 6 * A_M16_BYTES + a_ld_off[kk]);
                    if constexpr (MT >= 8)
                        ldmatrix_x4(ab[1][1], sa_cur + 7 * A_M16_BYTES + a_ld_off[kk]);
                }
                mma_f32(acc[4][0], ab[0][0], bf[cb][0]);
                mma_f32(acc[4][1], ab[0][0], bf[cb][1]);
                if constexpr (MT >= 6)
                {
                    mma_f32(acc[5][0], ab[0][1], bf[cb][0]);
                    mma_f32(acc[5][1], ab[0][1], bf[cb][1]);
                }

                // m = 6[,7] (and preload kk=1 m=0,1)
                if constexpr (MT >= 7)
                {
                    if (kk == 0)
                    {
                        ldmatrix_x4(ab[0][0], sa_cur + 0 * A_M16_BYTES + a_ld_off[1]);
                        ldmatrix_x4(ab[0][1], sa_cur + 1 * A_M16_BYTES + a_ld_off[1]);
                    }
                    mma_f32(acc[6][0], ab[1][0], bf[cb][0]);
                    mma_f32(acc[6][1], ab[1][0], bf[cb][1]);
                    if constexpr (MT >= 8)
                    {
                        mma_f32(acc[7][0], ab[1][1], bf[cb][0]);
                        mma_f32(acc[7][1], ab[1][1], bf[cb][1]);
                    }
                }
                else
                {
                    if (kk == 0)
                    {
                        ldmatrix_x4(ab[0][0], sa_cur + 0 * A_M16_BYTES + a_ld_off[1]);
                        ldmatrix_x4(ab[0][1], sa_cur + 1 * A_M16_BYTES + a_ld_off[1]);
                    }
                }
            }
        }
        else if constexpr (MT == 4)
        {
            uint32_t a_lo[2][4], a_hi[2][4];
            ldmatrix_x4(a_lo[0], sa_cur + 0 * A_M16_BYTES + a_ld_off[0]);
            ldmatrix_x4(a_lo[1], sa_cur + 1 * A_M16_BYTES + a_ld_off[0]);

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                const int cb = kk & 1;
                ldmatrix_x4(a_hi[0], sa_cur + 2 * A_M16_BYTES + a_ld_off[kk]);
                ldmatrix_x4(a_hi[1], sa_cur + 3 * A_M16_BYTES + a_ld_off[kk]);

                mma_f32(acc[0][0], a_lo[0], bf[cb][0]);
                mma_f32(acc[0][1], a_lo[0], bf[cb][1]);
                mma_f32(acc[1][0], a_lo[1], bf[cb][0]);
                mma_f32(acc[1][1], a_lo[1], bf[cb][1]);

                if (kk + 1 < 4)
                {
                    dq_plan.decode(sb_cur + (kk + 1) * 8 * TILE_U32, bf[(kk + 1) & 1]);
                    ldmatrix_x4(a_lo[0], sa_cur + 0 * A_M16_BYTES + a_ld_off[kk + 1]);
                    ldmatrix_x4(a_lo[1], sa_cur + 1 * A_M16_BYTES + a_ld_off[kk + 1]);
                }

                mma_f32(acc[2][0], a_hi[0], bf[cb][0]);
                mma_f32(acc[2][1], a_hi[0], bf[cb][1]);
                mma_f32(acc[3][0], a_hi[1], bf[cb][0]);
                mma_f32(acc[3][1], a_hi[1], bf[cb][1]);
            }
        }
        else
        {
            uint32_t af[2][MT][4];
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                ldmatrix_x4(af[0][m], sa_cur + (uint32_t) m * A_M16_BYTES + a_ld_off[0]);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                const int cb = kk & 1;
                const int nb = cb ^ 1;
                if (kk + 1 < 4)
                {
                    dq_plan.decode(sb_cur + (kk + 1) * 8 * TILE_U32, bf[nb]);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m)
                        ldmatrix_x4(af[nb][m], sa_cur + (uint32_t) m * A_M16_BYTES + a_ld_off[kk + 1]);
                }
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                {
                    mma_f32(acc[m][0], af[cb][m], bf[cb][0]);
                    mma_f32(acc[m][1], af[cb][m], bf[cb][1]);
                }
            }
        }
#else
        // Ampere (sm_86) & Ada (sm_89): 2x-rate FP16-acc HMMA!
        if constexpr (MT >= 5)
        {
            // BM in {80, 96, 112, 128}, BK=32 (KK=2): decode b0, b1 once (8 regs), iterate M-pairs
            // with immediate KFLUSH=32 using only 8 regs for h -> <=128 regs, 0 spills!
            uint32_t b0[2][2], b1[2][2];
            dq_plan.decode(sb_cur, b0);
            dq_plan.decode(sb_cur + 8 * TILE_U32, b1);

            #pragma unroll
            for (int mb = 0; mb < MT; mb += 2)
            {
                if (mb + 1 < MT)
                {
                    uint32_t a0[2][4];
                    ldmatrix_x4(a0[0], sa_cur + (uint32_t) (mb + 0) * A_M16_BYTES + a_ld_off[0]);
                    ldmatrix_x4(a0[1], sa_cur + (uint32_t) (mb + 1) * A_M16_BYTES + a_ld_off[0]);

                    uint32_t h[2][2][2];
                    h[0][0][0] = h[0][0][1] = h[0][1][0] = h[0][1][1] = 0u;
                    h[1][0][0] = h[1][0][1] = h[1][1][0] = h[1][1][1] = 0u;

                    mma_f16(h[0][0], a0[0], b0[0]);
                    mma_f16(h[0][1], a0[0], b0[1]);
                    mma_f16(h[1][0], a0[1], b0[0]);
                    mma_f16(h[1][1], a0[1], b0[1]);

                    ldmatrix_x4(a0[0], sa_cur + (uint32_t) (mb + 0) * A_M16_BYTES + a_ld_off[1]);
                    ldmatrix_x4(a0[1], sa_cur + (uint32_t) (mb + 1) * A_M16_BYTES + a_ld_off[1]);

                    mma_f16(h[0][0], a0[0], b1[0]);
                    mma_f16(h[0][1], a0[0], b1[1]);
                    mma_f16(h[1][0], a0[1], b1[0]);
                    mma_f16(h[1][1], a0[1], b1[1]);

                    #pragma unroll
                    for (int dm = 0; dm < 2; ++dm)
                    {
                        add_half_pair(acc[mb + dm][0][0], acc[mb + dm][0][1], h[dm][0][0]);
                        add_half_pair(acc[mb + dm][0][2], acc[mb + dm][0][3], h[dm][0][1]);
                        add_half_pair(acc[mb + dm][1][0], acc[mb + dm][1][1], h[dm][1][0]);
                        add_half_pair(acc[mb + dm][1][2], acc[mb + dm][1][3], h[dm][1][1]);
                    }
                }
                else
                {
                    uint32_t a0[4];
                    ldmatrix_x4(a0, sa_cur + (uint32_t) mb * A_M16_BYTES + a_ld_off[0]);
                    uint32_t h0[2][2];
                    h0[0][0] = h0[0][1] = h0[1][0] = h0[1][1] = 0u;

                    mma_f16(h0[0], a0, b0[0]);
                    mma_f16(h0[1], a0, b0[1]);

                    ldmatrix_x4(a0, sa_cur + (uint32_t) mb * A_M16_BYTES + a_ld_off[1]);

                    mma_f16(h0[0], a0, b1[0]);
                    mma_f16(h0[1], a0, b1[1]);

                    add_half_pair(acc[mb][0][0], acc[mb][0][1], h0[0][0]);
                    add_half_pair(acc[mb][0][2], acc[mb][0][3], h0[0][1]);
                    add_half_pair(acc[mb][1][0], acc[mb][1][1], h0[1][0]);
                    add_half_pair(acc[mb][1][2], acc[mb][1][3], h0[1][1]);
                }
            }
        }
        else if constexpr (MT == 4)
        {
            uint32_t h[4][2][2];
            #pragma unroll
            for (int m = 0; m < 4; ++m)
            {
                h[m][0][0] = h[m][0][1] = 0u;
                h[m][1][0] = h[m][1][1] = 0u;
            }
            uint32_t bf[2][2][2];
            dq_plan.decode(sb_cur, bf[0]);
            uint32_t a_lo[2][4], a_hi[2][4];
            ldmatrix_x4(a_lo[0], sa_cur + 0 * A_M16_BYTES + a_ld_off[0]);
            ldmatrix_x4(a_lo[1], sa_cur + 1 * A_M16_BYTES + a_ld_off[0]);

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                const int cb = kk & 1;
                ldmatrix_x4(a_hi[0], sa_cur + 2 * A_M16_BYTES + a_ld_off[kk]);
                ldmatrix_x4(a_hi[1], sa_cur + 3 * A_M16_BYTES + a_ld_off[kk]);

                mma_f16(h[0][0], a_lo[0], bf[cb][0]);
                mma_f16(h[0][1], a_lo[0], bf[cb][1]);
                mma_f16(h[1][0], a_lo[1], bf[cb][0]);
                mma_f16(h[1][1], a_lo[1], bf[cb][1]);

                if (kk + 1 < 4)
                {
                    dq_plan.decode(sb_cur + (kk + 1) * 8 * TILE_U32, bf[(kk + 1) & 1]);
                    ldmatrix_x4(a_lo[0], sa_cur + 0 * A_M16_BYTES + a_ld_off[kk + 1]);
                    ldmatrix_x4(a_lo[1], sa_cur + 1 * A_M16_BYTES + a_ld_off[kk + 1]);
                }

                mma_f16(h[2][0], a_hi[0], bf[cb][0]);
                mma_f16(h[2][1], a_hi[0], bf[cb][1]);
                mma_f16(h[3][0], a_hi[1], bf[cb][0]);
                mma_f16(h[3][1], a_hi[1], bf[cb][1]);
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m)
            {
                add_half_pair(acc[m][0][0], acc[m][0][1], h[m][0][0]);
                add_half_pair(acc[m][0][2], acc[m][0][3], h[m][0][1]);
                add_half_pair(acc[m][1][0], acc[m][1][1], h[m][1][0]);
                add_half_pair(acc[m][1][2], acc[m][1][3], h[m][1][1]);
            }
        }
        else
        {
            uint32_t h[MT][2][2];
            #pragma unroll
            for (int m = 0; m < MT; ++m)
            {
                h[m][0][0] = h[m][0][1] = 0u;
                h[m][1][0] = h[m][1][1] = 0u;
            }
            uint32_t bf[2][2][2];
            dq_plan.decode(sb_cur, bf[0]);
            uint32_t af[2][MT][4];
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                ldmatrix_x4(af[0][m], sa_cur + (uint32_t) m * A_M16_BYTES + a_ld_off[0]);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                const int cb = kk & 1;
                const int nb = cb ^ 1;
                if (kk + 1 < 4)
                {
                    dq_plan.decode(sb_cur + (kk + 1) * 8 * TILE_U32, bf[nb]);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m)
                        ldmatrix_x4(af[nb][m], sa_cur + (uint32_t) m * A_M16_BYTES + a_ld_off[kk + 1]);
                }
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                {
                    mma_f16(h[m][0], af[cb][m], bf[cb][0]);
                    mma_f16(h[m][1], af[cb][m], bf[cb][1]);
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m)
            {
                add_half_pair(acc[m][0][0], acc[m][0][1], h[m][0][0]);
                add_half_pair(acc[m][0][2], acc[m][0][3], h[m][0][1]);
                add_half_pair(acc[m][1][0], acc[m][1][1], h[m][1][0]);
                add_half_pair(acc[m][1][2], acc[m][1][3], h[m][1][1]);
            }
        }
#endif

        if (kt + 1 < KT)
        {
            cp_async_wait<ST - 2>();
            __syncthreads();
            if constexpr (ST == 4)
            {
                cur_stage = (cur_stage + 1) & 3;
                nxt_stage = (nxt_stage + 1) & 3;
            }
            else
            {
                cur_stage = (cur_stage == ST - 1) ? 0 : (cur_stage + 1);
                nxt_stage = (nxt_stage == ST - 1) ? 0 : (nxt_stage + 1);
            }
        }
    }

    // Drain any remaining empty/tail async commit groups cleanly before reusing SMEM
    cp_async_wait<0>();

    // Epilogue (re-load descriptors from __shared__ gd so none are kept live across the K-loop!)
    const int g = lane_id >> 2;
    const int c_off = warp_id * 16 + (lane_id & 3) * 2;
    const int epi_rows = gd.rows_left;
    const int epi_size_n = gd.size_n;
    const int epi_n_tile = gd.n_tile;
    if (!gd.is_down)
    {
        half* C_tile = gd.C_gl + epi_n_tile * BN;
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            int r0 = m * 16 + g;
            int r1 = r0 + 8;
            if (r0 < epi_rows)
            {
                *reinterpret_cast<half2*>(C_tile + (size_t) r0 * epi_size_n + c_off)     = __floats2half2_rn(acc[m][0][0], acc[m][0][1]);
                *reinterpret_cast<half2*>(C_tile + (size_t) r0 * epi_size_n + c_off + 8) = __floats2half2_rn(acc[m][1][0], acc[m][1][1]);
            }
            if (r1 < epi_rows)
            {
                *reinterpret_cast<half2*>(C_tile + (size_t) r1 * epi_size_n + c_off)     = __floats2half2_rn(acc[m][0][2], acc[m][0][3]);
                *reinterpret_cast<half2*>(C_tile + (size_t) r1 * epi_size_n + c_off + 8) = __floats2half2_rn(acc[m][1][2], acc[m][1][3]);
            }
        }
    }
    else
    {
        // Fused down output Hadamard + scatter-add / deterministic scratch store!
        // Make sure all warps finished reading sh_a/sh_b before writing sh_out.
        __syncthreads();
        half* sh_out = reinterpret_cast<half*>(shared_raw + SH_DTMP_BYTES);
        #pragma unroll
        for (int m = 0; m < MT; ++m)
        {
            int r0 = m * 16 + g;
            int r1 = r0 + 8;
            if (r0 < epi_rows)
            {
                *reinterpret_cast<half2*>(sh_out + r0 * SH_OUT_STRIDE + c_off)     = __floats2half2_rn(acc[m][0][0], acc[m][0][1]);
                *reinterpret_cast<half2*>(sh_out + r0 * SH_OUT_STRIDE + c_off + 8) = __floats2half2_rn(acc[m][1][0], acc[m][1][1]);
            }
            if (r1 < epi_rows)
            {
                *reinterpret_cast<half2*>(sh_out + r1 * SH_OUT_STRIDE + c_off)     = __floats2half2_rn(acc[m][0][2], acc[m][0][3]);
                *reinterpret_cast<half2*>(sh_out + r1 * SH_OUT_STRIDE + c_off + 8) = __floats2half2_rn(acc[m][1][2], acc[m][1][3]);
            }
        }
        __syncthreads();

        const half* svh_ptr = gd.down_svh + epi_n_tile * 128;
        const half* weights_tile = gd.weights_tile;
        const int64_t* top_x_tile = gd.top_x_tile;
        const int64_t scratch_row_base = gd.scratch_row_base;
        for (int r = warp_id; r < epi_rows; r += 8)
        {
            float scale = 0.088388347648f * __half2float(weights_tile[r]);
            const half* in_row = sh_out + r * SH_OUT_STRIDE;
            if (output_scratch)
            {
                float* out_ptr = output_scratch + (scratch_row_base + r) * epi_size_n + epi_n_tile * 128;
                had_hf_r_128_d_inner<false>(in_row, out_ptr, svh_ptr, scale);
            }
            else
            {
                int64_t token_idx = top_x_tile[r];
                float* out_ptr = output_state + token_idx * epi_size_n + epi_n_tile * 128;
                had_hf_r_128_d_inner<true>(in_row, out_ptr, svh_ptr, scale);
            }
            // had_hf_r_128_d_inner exchanges values through this warp's 128-float scratch (write, __syncwarp,
            // read other lanes); the next row's writes must wait until every lane has read this row's
            __syncwarp();
        }
    }
}

// -----------------------------------------------------------------------------
// Persistent Slot-Machine MoE Kernel
// -----------------------------------------------------------------------------

struct TaskDesc
{
    int slot;
    int phase;
    int task;
    int total_tasks;
    int expert_idx;
    int tok_start;
    int M;
    uint32_t gen;
    int done_flag;  // 1 = exit kernel
};

template <int BITS, bool HALF_K, int BM, bool DYN_M = false>
__global__ __launch_bounds__(THREADS, 2)
void exl3_moe_v2_kernel(EXL3_MOE_KERNEL_ARGS)
{
    static_assert(!DYN_M || dyn_m_smem_fits<BITS, HALF_K>(), "a DYN_M tile needs more shared memory than BM = 128");
    extern __shared__ uint8_t shared_raw[];
    __shared__ TaskDesc sh_task;
    __shared__ GemmDesc sh_gd;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const bool gated = (act_function != MOE_ACT_RELU2_NOGATE);
    const int n_tiles_i = intermediate_dim >> 7;   // / 128
    const int n_tiles_h = hidden_dim >> 7;         // / 128

    GlobalSched* sched = reinterpret_cast<GlobalSched*>(locks);

    // Rows per HAD_IN / HAD_GUAD task: finer grain prevents startup & transition bubbles
    constexpr int HAD_ROWS = (BM <= 16) ? 2 : 4;

    // Watchdog timeout (test builds may shorten it)
    uint64_t watchdog_ns = WATCHDOG_NS;
#if defined(EXL3_MOE_V2_STRESS)
    if (sched->dbg_watchdog_ms > 0) watchdog_ns = (uint64_t) sched->dbg_watchdog_ms * 1000000ull;
    V2Rng rng { (uint32_t) (sched->dbg_seed * 2654435761u) ^ ((blockIdx.x + 1) * 0x9E3779B9u) ^ (uint32_t) clock64() };
    if (rng.s == 0) rng.s = 1;
    int dbg_claims = 0, dbg_done = 0;
#endif

    // -------------------------------------------------------------------------
    // 1. One-time lock-free initialization by whichever block wins init_claim
    // -------------------------------------------------------------------------
    if (tid == 0)
    {
        if (atomicCAS(&sched->init_claim, 0, 1) == 0)
        {
            int tot_act = 0;
            int max_m_act = 0;
            int end = 0;
            int tasks_expected = 0;
            for (int e = 0; e < num_experts; ++e)
            {
                int start = end;
                int c = (int) expert_count[e];
                end += c;
                if (c <= 0 || c > max_tokens_per_expert) continue;
                if (c < count_lo || c > count_hi) continue;
                sched->active_e[tot_act] = e;
                sched->active_start[tot_act] = start;
                sched->active_m[tot_act] = c;
                if (c > max_m_act) max_m_act = c;
                tot_act++;
                // Tasks this expert goes through: HAD_IN, gate/up tiles, HAD_GUAD, down tiles
                const int tiles_m = (c + BM - 1) / BM;
                tasks_expected += 2 * ((c + HAD_ROWS - 1) / HAD_ROWS)
                                + (gated ? 2 : 1) * tiles_m * n_tiles_i + tiles_m * n_tiles_h;
            }
            sched->tasks_expected = tasks_expected;
            sched->tasks_done = 0;
            sched->experts_done = 0;
            // When max_m_act <= BM (1 M-tile -> B isn't reused across M-tiles anyway), allow up to
            // 2x concurrency slots (capped at 32) to eliminate wave-tail starvation; otherwise keep
            // S <= concurrency so B stays L2-hot across M-tiles.
            int slot_stride = (max_m_act > 0) ? ((max_m_act + 15) & ~15) : max_tokens_per_expert;
            if (slot_stride > max_tokens_per_expert) slot_stride = max_tokens_per_expert;
            size_t total_row_cap = (size_t) concurrency * (size_t) max_tokens_per_expert;
            int S_cap = (tot_act > 0) ? (int) (total_row_cap / (size_t) slot_stride) : 0;
            if (S_cap > MAX_SLOTS) S_cap = MAX_SLOTS;
            if (S_cap > tot_act) S_cap = tot_act;
            int S_lim = (max_m_act <= BM) ? min(MAX_SLOTS, max(concurrency * 2, 32)) : concurrency;
            int S = min(S_cap, S_lim);
            sched->total_active = tot_act;
            sched->num_slots = S;
            sched->slot_stride = slot_stride;
            sched->next_active = S;

            for (int s = 0; s < S; ++s)
            {
                SlotState* st = &sched->slots[s];
                int m = sched->active_m[s];
                st->done_tasks = 0;
                st->expert_idx = sched->active_e[s];
                st->tok_start = sched->active_start[s];
                st->M = m;
                __threadfence();
                st_release_u64(&st->state64, pack_state(1u, 0, (m + HAD_ROWS - 1) / HAD_ROWS, 0));
            }
            __threadfence();
            V2_DELAY(rng, sched);
            // Fault 4 (test builds): the init signal is lost (whichever block initialized), the other blocks
            // must trip the watchdog
#if defined(EXL3_MOE_V2_STRESS)
            if (sched->dbg_fault != 4)
#endif
                st_release_i32(&sched->init_done, 1);
        }
        else
        {
            V2_DELAY(rng, sched);
            uint64_t t0 = globaltimer_ns();
            while (ld_acquire_i32(&sched->init_done) == 0)
            {
                __nanosleep(32);
                V2_CHECK(globaltimer_ns() - t0 < watchdog_ns, "watchdog: no init signal");
            }
        }
    }
    __syncthreads();

    const int S = ld_cg_i32(&sched->num_slots);
    const int slot_stride = ld_cg_i32(&sched->slot_stride);
    if (S <= 0)
    {
        // Zero active experts in [count_lo, count_hi]: retire and reset
        if (tid == 0)
        {
            cuda::atomic_ref<int, cuda::thread_scope_device> ret(sched->retired);
            if (ret.fetch_add(1, cuda::memory_order_acq_rel) == (int) gridDim.x - 1)
            {
                sched->init_claim = 0;
                sched->init_done = 0;
                sched->next_active = 0;
                sched->total_active = 0;
                sched->retired = 0;
                sched->num_slots = 0;
                sched->slot_stride = 0;
                sched->tasks_expected = 0;
                sched->tasks_done = 0;
                sched->experts_done = 0;
            }
        }
        return;
    }

    // Precompute lane dequant constants once for the entire persistent lifetime
    DqPlan<BITS, HALF_K> dq_plan;
    dq_plan.init(lane_id);

    int pref_slot = (int) blockIdx.x % S;

    // -------------------------------------------------------------------------
    // 2. Persistent work loop across all S slots
    // -------------------------------------------------------------------------
    while (true)
    {
        if (tid == 0)
        {
            bool got = false;
            uint64_t idle_since = 0;
            while (!got)
            {
                int done_cnt = 0;
                bool saw_work = false;
                for (int k = 0; k < S; ++k)
                {
                    int s = pref_slot + k;
                    if (s >= S) s -= S;
                    SlotState* st = &sched->slots[s];
                    uint64_t cur = ld_acquire_u64(&st->state64);
                    int ph = (int) ((cur >> 32) & 0xfu);
                    if (ph == PHASE_DONE)
                    {
                        done_cnt++;
                        continue;
                    }
                    V2_CHECK(ph < PHASE_DONE, "corrupt slot phase");
                    int nxt = (int) (cur & 0xffffu);
                    int tot = (int) ((cur >> 16) & 0xffffu);
                    if (nxt < tot)
                    {
                        saw_work = true;
                        V2_DELAY(rng, sched);
                        if (cas_u64(&st->state64, cur, cur + 1ULL) == cur)
                        {
                            V2_DELAY(rng, sched);
#if defined(EXL3_MOE_V2_STRESS)
                            // Fault 3 (test builds): a slot's row count is corrupted, the claim check must catch it
                            if (V2_FAULT(sched, 3) && ++dbg_claims == 3) st->M = slot_stride + 1;
#endif
                            sh_task.slot = s;
                            sh_task.phase = ph;
                            sh_task.task = nxt;
                            sh_task.total_tasks = tot;
                            sh_task.expert_idx = ld_cg_i32(&st->expert_idx);
                            sh_task.tok_start = ld_cg_i32(&st->tok_start);
                            sh_task.M = ld_cg_i32(&st->M);
                            // A claimed slot must describe a valid expert whose rows fit its temp-buffer slot
                            V2_CHECK((unsigned) sh_task.expert_idx < (unsigned) num_experts &&
                                     sh_task.M >= 1 && sh_task.M <= slot_stride && sh_task.tok_start >= 0,
                                     "corrupt slot contents");
                            sh_task.gen = (uint32_t) (cur >> 36);
                            sh_task.done_flag = 0;
                            pref_slot = s;
                            if (ph == 1 || ph == 3)
                            {
                                const int ex = sh_task.expert_idx;
                                const int ts = sh_task.tok_start;
                                const int M_loc = sh_task.M;
                                const int tiles_m = (M_loc + BM - 1) / BM;
                                const bool is_down = (ph == 3);
                                int m_tile, n_tile, size_k, size_n;
                                const half* A_base;
                                const uint16_t* B_base;
                                half* C_base = nullptr;
                                if (!is_down)
                                {
                                    const int per_proj = tiles_m * n_tiles_i;
                                    const bool is_up = !gated || (nxt >= per_proj);
                                    const int local_t = (gated && is_up) ? (nxt - per_proj) : nxt;
                                    n_tile = local_t / tiles_m;
                                    m_tile = local_t - n_tile * tiles_m;
                                    A_base = (is_up ? temp_state_u : temp_state_g) + (size_t) s * slot_stride * hidden_dim;
                                    B_base = is_up ? up_trellis[ex] : gate_trellis[ex];
                                    C_base = (is_up ? temp_intermediate_u : temp_intermediate_g) + (size_t) s * slot_stride * intermediate_dim;
                                    size_k = hidden_dim;
                                    size_n = intermediate_dim;
                                }
                                else
                                {
                                    n_tile = nxt / tiles_m;
                                    m_tile = nxt - n_tile * tiles_m;
                                    A_base = temp_intermediate_g + (size_t) s * slot_stride * intermediate_dim;
                                    B_base = down_trellis[ex];
                                    size_k = intermediate_dim;
                                    size_n = hidden_dim;
                                }
                                int row0, rows_left;
                                if constexpr (DYN_M)
                                {
                                    if (tiles_m == 2)
                                    {
                                        int split_r = ((M_loc + 31) >> 5) << 4;
                                        row0 = (m_tile == 0) ? 0 : split_r;
                                        rows_left = (m_tile == 0) ? split_r : (M_loc - split_r);
                                    }
                                    else
                                    {
                                        row0 = m_tile * BM;
                                        rows_left = min(BM, M_loc - row0);
                                    }
                                }
                                else
                                {
                                    row0 = m_tile * BM;
                                    rows_left = min(BM, M_loc - row0);
                                }
                                sh_gd.A_tile = A_base + (size_t) row0 * size_k;
                                sh_gd.B_full = B_base;
                                sh_gd.C_gl = C_base ? (C_base + (size_t) row0 * size_n) : nullptr;
                                sh_gd.down_svh = is_down ? down_svh[ex] : nullptr;
                                sh_gd.top_x_tile = token_sorted + ts + row0;
                                sh_gd.weights_tile = weight_sorted + ts + row0;
                                sh_gd.scratch_row_base = (is_down && output_scratch) ? (fused_base[ex] + row0) : 0;
                                sh_gd.rows_left = rows_left;
                                sh_gd.size_k = size_k;
                                sh_gd.size_n = size_n;
                                sh_gd.n_tile = n_tile;
                                sh_gd.is_down = is_down ? 1 : 0;
                            }
                            got = true;
                            break;
                        }
                    }
                }
                if (!got)
                {
                    if (done_cnt == S)
                    {
                        sh_task.done_flag = 1;
                        got = true;
                    }
                    else if (!saw_work)
                    {
                        // Nothing claimable: other blocks hold the remaining tasks. Waiting longer than the
                        // watchdog timeout means a task was lost or a phase can never complete
                        uint64_t now = globaltimer_ns();
                        if (!idle_since) idle_since = now;
                        V2_CHECK(now - idle_since < watchdog_ns, "watchdog: no progress");
                        __nanosleep(32);
                    }
                    else idle_since = 0;
                }
            }
        }
        __syncthreads();

        if (sh_task.done_flag) break;

#if defined(EXL3_MOE_V2_STRESS)
        // Test builds: shuffle warp timing inside the block (shared-memory reuse across tasks)
        if (lane_id == 0 && sched->dbg_delay_ns > 0)
            v2_sleep((uint32_t) ((clock64() * 2654435761ull + warp_id * 40503u) % (uint64_t) (sched->dbg_delay_ns / 4 + 1)));
        __syncwarp();
#endif

        if (sh_task.phase == 0)
        {
            // HAD_IN: HAD_ROWS rows per task
            const int s = sh_task.slot;
            const int task = sh_task.task;
            const int expert_idx = sh_task.expert_idx;
            const int tok_start = sh_task.tok_start;
            const int M = sh_task.M;
            half* slot_state_g = temp_state_g + (size_t) s * slot_stride * hidden_dim;
            half* slot_state_u = temp_state_u + (size_t) s * slot_stride * hidden_dim;
            const int row0 = task * HAD_ROWS;
            const int rows_here = min(HAD_ROWS, M - row0);
            const int total_warps = rows_here * n_tiles_h;
            const half* suh_g = gate_suh[expert_idx];
            const half* suh_u = up_suh[expert_idx];
            const int64_t* top_x = token_sorted + tok_start + row0;

            for (int w = warp_id; w < total_warps; w += 8)
            {
                int r_loc = w / n_tiles_h;
                int col_blk = w - r_loc * n_tiles_h;
                int64_t tok_idx = top_x[r_loc];
                const half* in_ptr = hidden_state + tok_idx * hidden_dim + col_blk * 128;
                size_t out_off = (size_t) (row0 + r_loc) * hidden_dim + col_blk * 128;
                if (gated)
                    had_hf_r_128_inner<true, false>(in_ptr, slot_state_g + out_off, suh_g + col_blk * 128, 0.088388347648f);
                had_hf_r_128_inner<true, false>(in_ptr, slot_state_u + out_off, suh_u + col_blk * 128, 0.088388347648f);
            }
        }
        else if (sh_task.phase == 2)
        {
            // HAD_GUAD: HAD_ROWS rows per task, reading temp_intermediate_g/u with L2-coherent ld.global.cg
            const int s = sh_task.slot;
            const int task = sh_task.task;
            const int expert_idx = sh_task.expert_idx;
            const int M = sh_task.M;
            half* slot_inter_g = temp_intermediate_g + (size_t) s * slot_stride * intermediate_dim;
            half* slot_inter_u = temp_intermediate_u + (size_t) s * slot_stride * intermediate_dim;
            const int row0 = task * HAD_ROWS;
            const int rows_here = min(HAD_ROWS, M - row0);
            const int total_warps = rows_here * n_tiles_i;
            const half* svh_g = gate_svh[expert_idx];
            const half* svh_u = up_svh[expert_idx];
            const half* suh_d = down_suh[expert_idx];

            for (int w = warp_id; w < total_warps; w += 8)
            {
                int r_loc = w / n_tiles_i;
                int col_blk = w - r_loc * n_tiles_i;
                size_t off = (size_t) (row0 + r_loc) * intermediate_dim + col_blk * 128;
                had_guad_cg_128(
                    slot_inter_g + off,
                    slot_inter_u + off,
                    slot_inter_g + off,
                    svh_g + col_blk * 128,
                    svh_u + col_blk * 128,
                    suh_d + col_blk * 128,
                    0.088388347648f,
                    act_limit,
                    act_function
                );
            }
        }
        else
        {
            if constexpr (DYN_M)
            {
                const int mt_eff = (sh_gd.rows_left + 15) >> 4;
                switch (mt_eff)
                {
                    case 1:
                    case 2:  gemm_tile_v2<BITS, HALF_K, 32> (shared_raw, sh_gd, output_state, output_scratch, dq_plan); break;
                    case 3:  gemm_tile_v2<BITS, HALF_K, 48> (shared_raw, sh_gd, output_state, output_scratch, dq_plan); break;
                    case 4:  gemm_tile_v2<BITS, HALF_K, 64> (shared_raw, sh_gd, output_state, output_scratch, dq_plan); break;
                    case 5:  gemm_tile_v2<BITS, HALF_K, 80> (shared_raw, sh_gd, output_state, output_scratch, dq_plan); break;
                    case 6:  gemm_tile_v2<BITS, HALF_K, 96> (shared_raw, sh_gd, output_state, output_scratch, dq_plan); break;
                    case 7:  gemm_tile_v2<BITS, HALF_K, 112>(shared_raw, sh_gd, output_state, output_scratch, dq_plan); break;
                    default: gemm_tile_v2<BITS, HALF_K, 128>(shared_raw, sh_gd, output_state, output_scratch, dq_plan); break;
                }
            }
            else
            {
                gemm_tile_v2<BITS, HALF_K, BM>(shared_raw, sh_gd, output_state, output_scratch, dq_plan);
            }
        }

        // Publish ALL warps' global writes to L2 BEFORE bumping done_tasks (Phase 3 writes output only)!
        if (sh_task.phase != 3) __threadfence();
        __syncthreads();
        if (tid == 0)
        {
            const int s = sh_task.slot;
            const int phase = sh_task.phase;
            const int tot_tasks = sh_task.total_tasks;
            const int M = sh_task.M;
            const uint32_t gen = sh_task.gen;
            SlotState* st = &sched->slots[s];
            bool report = true;
#if defined(EXL3_MOE_V2_STRESS)
            ++dbg_done;
            // Fault 1 (test builds): a completion is lost, the slot can never finish (watchdog)
            if (V2_FAULT(sched, 1) && dbg_done == 3) report = false;
            // Fault 2 (test builds): a task is counted twice (completion check or retire accounting)
            if (V2_FAULT(sched, 2) && dbg_done == 3) { atomicAdd(&st->done_tasks, 1); atomicAdd(&sched->tasks_done, 1); }
#endif
            V2_DELAY(rng, sched);
            int done = report ? atomicAdd(&st->done_tasks, 1) + 1 : -1;
            if (report) atomicAdd(&sched->tasks_done, 1);
            V2_CHECK(done <= tot_tasks, "task completed more often than planned");
            if (done == tot_tasks)
            {
                st_release_i32(&st->done_tasks, 0);
                V2_DELAY(rng, sched);
                uint32_t next_gen = gen + 1;
                if (phase == 0)
                {
                    int tiles_m = (M + BM - 1) / BM;
                    int next_tot = (gated ? 2 : 1) * tiles_m * n_tiles_i;
                    st_release_u64(&st->state64, pack_state(next_gen, 1, next_tot, 0));
                }
                else if (phase == 1)
                {
                    int next_tot = (M + HAD_ROWS - 1) / HAD_ROWS;
                    st_release_u64(&st->state64, pack_state(next_gen, 2, next_tot, 0));
                }
                else if (phase == 2)
                {
                    int tiles_m = (M + BM - 1) / BM;
                    int next_tot = tiles_m * n_tiles_h;
                    st_release_u64(&st->state64, pack_state(next_gen, 3, next_tot, 0));
                }
                else
                {
                    // Finished expert in slot s -> grab next active expert or mark DONE
                    atomicAdd(&sched->experts_done, 1);
                    int nxt_a = atomicAdd(&sched->next_active, 1);
                    int tot_a = ld_cg_i32(&sched->total_active);
                    if (nxt_a < tot_a)
                    {
                        int ne = ld_cg_i32(&sched->active_e[nxt_a]);
                        int ns = ld_cg_i32(&sched->active_start[nxt_a]);
                        int nm = ld_cg_i32(&sched->active_m[nxt_a]);
                        st->expert_idx = ne;
                        st->tok_start = ns;
                        st->M = nm;
                        __threadfence();
                        V2_DELAY(rng, sched);
                        st_release_u64(&st->state64, pack_state(next_gen, 0, (nm + HAD_ROWS - 1) / HAD_ROWS, 0));
                    }
                    else
                    {
                        st_release_u64(&st->state64, pack_state(next_gen, PHASE_DONE, 0, 0));
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Retire block; last block checks the launch's accounting, then resets scheduler + slots to 0
    // -------------------------------------------------------------------------
    if (tid == 0)
    {
        cuda::atomic_ref<int, cuda::thread_scope_device> ret(sched->retired);
        if (ret.fetch_add(1, cuda::memory_order_acq_rel) == (int) gridDim.x - 1)
        {
            // Every planned task ran exactly once, every active expert finished, every slot is done
            bool slots_done = true;
            for (int s = 0; s < S; ++s)
                slots_done &= ((ld_acquire_u64(&sched->slots[s].state64) >> 32) & 0xfu) == PHASE_DONE;
            V2_CHECK(slots_done &&
                     ld_cg_i32(&sched->tasks_done) == ld_cg_i32(&sched->tasks_expected) &&
                     ld_cg_i32(&sched->experts_done) == ld_cg_i32(&sched->total_active),
                     "task accounting mismatch at retire");
            sched->tasks_expected = 0;
            sched->tasks_done = 0;
            sched->experts_done = 0;
            for (int s = 0; s < S; ++s)
            {
                sched->slots[s].state64 = 0ULL;
                sched->slots[s].done_tasks = 0;
                sched->slots[s].expert_idx = 0;
                sched->slots[s].tok_start = 0;
                sched->slots[s].M = 0;
            }
            sched->init_claim = 0;
            sched->init_done = 0;
            sched->next_active = 0;
            sched->total_active = 0;
            sched->retired = 0;
            sched->num_slots = 0;
            sched->slot_stride = 0;
        }
    }
}

} // namespace exl3_moe_v2
