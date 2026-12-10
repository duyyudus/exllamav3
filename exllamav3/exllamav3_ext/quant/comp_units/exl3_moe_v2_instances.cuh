#pragma once

#include "../exl3_moe_common.cuh"

// Int offset of the test-hook fields (dbg_delay_ns, dbg_fault, dbg_seed, dbg_watchdog_ms) in the v2 scheduler
// header (exl3_moe_v2::GlobalSched), written by exl3_moe_v2_debug
#define EXL3_MOE_V2_DBG_OFFSET 10

typedef void (*fp_exl3_moe_v2_kernel)(EXL3_MOE_KERNEL_ARGS);

struct MoeV2Kernel
{
    fp_exl3_moe_v2_kernel fn;
    int smem_bytes;
};

#define EXL3_MOE_V2_DECL(TAG) \
    MoeV2Kernel exl3_moe_v2_kernel_##TAG(int bm);

EXL3_MOE_V2_DECL(k2)
EXL3_MOE_V2_DECL(h2)
EXL3_MOE_V2_DECL(k3)
EXL3_MOE_V2_DECL(k4)
EXL3_MOE_V2_DECL(k5)

#define EXL3_MOE_V2_DEF(TAG, BITS, HALF_K)                                              \
    MoeV2Kernel exl3_moe_v2_kernel_##TAG(int bm)                                        \
    {                                                                                   \
        if (bm == 129)                                                                  \
            return { exl3_moe_v2::exl3_moe_v2_kernel<BITS, HALF_K, 128, true>,          \
                     exl3_moe_v2::smem_bytes<BITS, HALF_K, 128>() };                    \
        if (bm >= 128)                                                                  \
            return { exl3_moe_v2::exl3_moe_v2_kernel<BITS, HALF_K, 128, false>,         \
                     exl3_moe_v2::smem_bytes<BITS, HALF_K, 128>() };                    \
        if (bm >= 64)                                                                   \
            return { exl3_moe_v2::exl3_moe_v2_kernel<BITS, HALF_K, 64, false>,          \
                     exl3_moe_v2::smem_bytes<BITS, HALF_K, 64>() };                     \
        if (bm >= 32)                                                                   \
            return { exl3_moe_v2::exl3_moe_v2_kernel<BITS, HALF_K, 32, false>,          \
                     exl3_moe_v2::smem_bytes<BITS, HALF_K, 32>() };                     \
        return { exl3_moe_v2::exl3_moe_v2_kernel<BITS, HALF_K, 16, false>,              \
                 exl3_moe_v2::smem_bytes<BITS, HALF_K, 16>() };                         \
    }
