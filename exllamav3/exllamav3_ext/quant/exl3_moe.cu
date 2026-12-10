#include <cuda_fp16.h>
#include "exl3_gemm.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "../util.h"
#include "../util.cuh"
#include "comp_units/exl3_moe_instances.cuh"
#include "bits_k.cuh"
#include "exl3_devctx.cuh"
#include <set>
#include <map>
#if defined(USE_ROCM)
    #include "../rocm/quant/exl3_moe_pipe_instances_rdna.cuh"
    #include "../rocm/quant/exl3_moe_inner_rdna.cuh"   // moe_pipe::smem_launch_bytes
#else
    #include "comp_units/exl3_moe_v2_instances.cuh"
#endif

static int g_moe_prefill_variant = -1;

void exl3_moe_set_variant(int v)
{
    g_moe_prefill_variant = v;
}

int exl3_moe_get_variant()
{
    if (g_moe_prefill_variant < 0)
    {
        const char* e = getenv("EXL3_MOE_PREFILL_VARIANT");
        g_moe_prefill_variant = e ? atoi(e) : 3;
    }
    return g_moe_prefill_variant;
}

// Test hooks of the v2 kernel on the current device: max random delay (ns) at scheduler hand-offs, injected
// fault (1 lost completion, 2 double count, 3 corrupt slot, 4 lost init signal), delay seed and watchdog
// timeout (ms, 0 = default). Only builds compiled with -DEXL3_MOE_V2_STRESS read them; returns whether this
// build does
bool exl3_moe_v2_debug(int delay_ns, int fault, int seed, int watchdog_ms)
{
#if defined(EXL3_MOE_V2_STRESS) && !defined(USE_ROCM)
    int device;
    cudaGetDevice(&device);
    int* locks = DevCtx::instance().get_locks(device);
    int vals[4] = { delay_ns, fault, seed, watchdog_ms };
    cuda_check(cudaMemcpy(locks + MOE_V2_SCHED_OFFSET + EXL3_MOE_V2_DBG_OFFSET, vals, sizeof(vals), cudaMemcpyHostToDevice));
    return true;
#else
    return false;
#endif
}

std::set<void*> moe_kernel_attr_set[MAX_DEVICES] = {};

// EXL3_MOE_TILE_N=128 keeps the N = 128 tile shape for dims that are multiples of 256 (which
// otherwise take the N = 256 instances); 0 / unset = automatic
static int moe_tile_n_override()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = getenv("EXL3_MOE_TILE_N");
        v = e ? atoi(e) : 0;
    }
    return v;
}

fp_exl3_moe_kernel exl3_moe_kernel_instances[] =
{
    // [K][cb - 1][N_off]: K = 0 switches Kg/Ku/Kd at runtime, K > 0 = compile-time Kg = Ku = Kd
    exl3_moe_kernel_k0_n128_cb1(), exl3_moe_kernel_k0_n256_cb1(), exl3_moe_kernel_k0_n128_cb2(), exl3_moe_kernel_k0_n256_cb2(),
    exl3_moe_kernel_k1_n128_cb1(), exl3_moe_kernel_k1_n256_cb1(), exl3_moe_kernel_k1_n128_cb2(), exl3_moe_kernel_k1_n256_cb2(),
    exl3_moe_kernel_k2_n128_cb1(), exl3_moe_kernel_k2_n256_cb1(), exl3_moe_kernel_k2_n128_cb2(), exl3_moe_kernel_k2_n256_cb2(),
    exl3_moe_kernel_k3_n128_cb1(), exl3_moe_kernel_k3_n256_cb1(), exl3_moe_kernel_k3_n128_cb2(), exl3_moe_kernel_k3_n256_cb2(),
    exl3_moe_kernel_k4_n128_cb1(), exl3_moe_kernel_k4_n256_cb1(), exl3_moe_kernel_k4_n128_cb2(), exl3_moe_kernel_k4_n256_cb2(),
    exl3_moe_kernel_k5_n128_cb1(), exl3_moe_kernel_k5_n256_cb1(), exl3_moe_kernel_k5_n128_cb2(), exl3_moe_kernel_k5_n256_cb2(),
    exl3_moe_kernel_k6_n128_cb1(), exl3_moe_kernel_k6_n256_cb1(), exl3_moe_kernel_k6_n128_cb2(), exl3_moe_kernel_k6_n256_cb2(),
    exl3_moe_kernel_k7_n128_cb1(), exl3_moe_kernel_k7_n256_cb1(), exl3_moe_kernel_k7_n128_cb2(), exl3_moe_kernel_k7_n256_cb2(),
    exl3_moe_kernel_k8_n128_cb1(), exl3_moe_kernel_k8_n256_cb1(), exl3_moe_kernel_k8_n128_cb2(), exl3_moe_kernel_k8_n256_cb2()
};

#if defined(USE_ROCM)

// Pipelined mainloop instances (rocm/quant/exl3_moe_inner_rdna.cuh), same [K][cb - 1][N_off] order
fp_exl3_moe_kernel exl3_moe_kernel_instances_pipe[] =
{
    exl3_moe_kernel_k0_n128_cb1_pipe(), exl3_moe_kernel_k0_n256_cb1_pipe(), exl3_moe_kernel_k0_n128_cb2_pipe(), exl3_moe_kernel_k0_n256_cb2_pipe(),
    exl3_moe_kernel_k1_n128_cb1_pipe(), exl3_moe_kernel_k1_n256_cb1_pipe(), exl3_moe_kernel_k1_n128_cb2_pipe(), exl3_moe_kernel_k1_n256_cb2_pipe(),
    exl3_moe_kernel_k2_n128_cb1_pipe(), exl3_moe_kernel_k2_n256_cb1_pipe(), exl3_moe_kernel_k2_n128_cb2_pipe(), exl3_moe_kernel_k2_n256_cb2_pipe(),
    exl3_moe_kernel_k3_n128_cb1_pipe(), exl3_moe_kernel_k3_n256_cb1_pipe(), exl3_moe_kernel_k3_n128_cb2_pipe(), exl3_moe_kernel_k3_n256_cb2_pipe(),
    exl3_moe_kernel_k4_n128_cb1_pipe(), exl3_moe_kernel_k4_n256_cb1_pipe(), exl3_moe_kernel_k4_n128_cb2_pipe(), exl3_moe_kernel_k4_n256_cb2_pipe(),
    exl3_moe_kernel_k5_n128_cb1_pipe(), exl3_moe_kernel_k5_n256_cb1_pipe(), exl3_moe_kernel_k5_n128_cb2_pipe(), exl3_moe_kernel_k5_n256_cb2_pipe(),
    exl3_moe_kernel_k6_n128_cb1_pipe(), exl3_moe_kernel_k6_n256_cb1_pipe(), exl3_moe_kernel_k6_n128_cb2_pipe(), exl3_moe_kernel_k6_n256_cb2_pipe(),
    exl3_moe_kernel_k7_n128_cb1_pipe(), exl3_moe_kernel_k7_n256_cb1_pipe(), exl3_moe_kernel_k7_n128_cb2_pipe(), exl3_moe_kernel_k7_n256_cb2_pipe(),
    exl3_moe_kernel_k8_n128_cb1_pipe(), exl3_moe_kernel_k8_n256_cb1_pipe(), exl3_moe_kernel_k8_n128_cb2_pipe(), exl3_moe_kernel_k8_n256_cb2_pipe()
};

// Half-integer rates on the pipelined mainloop: [K - 1][N_off], mul1 only, uniform gate / up / down
// (comp_units/exl3_moe_inst_h*_cb2.cu, ROCm arm)
fp_exl3_moe_kernel exl3_moe_kernel_instances_pipe_half[] =
{
    exl3_moe_kernel_h1_n128_cb2_pipe(), exl3_moe_kernel_h1_n256_cb2_pipe(),
    exl3_moe_kernel_h2_n128_cb2_pipe(), exl3_moe_kernel_h2_n256_cb2_pipe(),
    exl3_moe_kernel_h3_n128_cb2_pipe(), exl3_moe_kernel_h3_n256_cb2_pipe()
};

// EXL3_ROCM_MOE_PIPE: 1 (default) = pipelined mainloop, 0 = the shared exl3_gemm inner. Read on every
// call (getenv is cheap next to the kernel), so one process can switch mainloops between calls
static bool moe_pipe_enabled()
{
    const char* e = getenv("EXL3_ROCM_MOE_PIPE");
    return !(e && e[0] == '0');
}

// EXL3_ROCM_HALF_MOE_PIPE: 1 (default) = uniform half-integer rates (1.5 / 2.5 / 3.5 bpw, mul1) take the
// pipelined mainloop through the instances above; 0 = the non-pipelined K = 0 kernel
static bool moe_half_pipe_enabled()
{
    const char* e = getenv("EXL3_ROCM_HALF_MOE_PIPE");
    return !(e && e[0] == '0');
}

// Expert group width (blocks per expert): MOE_SMS_PER_EXPERT, or EXL3_ROCM_MOE_GROUP. Sets the buffer
// count through exl3_moe_max_concurrency, so it must be in the environment before the model loads
static int moe_group_width()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = getenv("EXL3_ROCM_MOE_GROUP");
        v = e ? atoi(e) : MOE_SMS_PER_EXPERT;
        if (v < 1) v = MOE_SMS_PER_EXPERT;
    }
    return v;
}

static int moe_pipe_smem(int n_tile)
{
    return n_tile == 256 ? moe_pipe::smem_launch_bytes<MOE_TILESIZE_K, 256>()
                         : moe_pipe::smem_launch_bytes<MOE_TILESIZE_K, 128>();
}

// Blocks of `kernel` the runtime can keep resident per WGP at the MoE launch shape, capped at 2. The
// pipelined kernel is register-budgeted for two (EXL3_MOE_PIPE_WPE); the grid is co-resident by design
// (group barriers spin), so the launch never counts on more than the runtime reports.
// EXL3_ROCM_MOE_BPS=1 forces one block per WGP
static int moe_blocks_per_sm(fp_exl3_moe_kernel kernel, int device, int smem)
{
    static int forced = -2;
    if (forced == -2)
    {
        const char* e = getenv("EXL3_ROCM_MOE_BPS");
        forced = e ? atoi(e) : -1;
    }
    if (forced == 1) return 1;
    int block_dim = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;
    cudaFuncSetAttribute((const void*) kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         DevCtx::instance().get_smem_request(device));
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*) kernel, block_dim, smem) != cudaSuccess)
    {
        (void) cudaGetLastError();
        nb = 1;
    }
    return MAX(1, MIN(nb, 2));
}

int exl3_moe_max_concurrency(int device)
{
    int num_sms = DevCtx::instance().get_num_sms(device);
    // Buffer count for the widest case: the pipelined kernel at its verified blocks per WGP (representative
    // instance K = 2, N = 256, mul1; every pipe instance has the same register budget and LDS request). The
    // launch re-checks the instance it runs
    int bps = moe_pipe_enabled() ? moe_blocks_per_sm(exl3_moe_kernel_instances_pipe[4 * 2 + 2 * 1 + 1], device, moe_pipe_smem(256)) : 1;
    return MIN(num_sms * bps / moe_group_width(), MOE_MAX_GROUPS);
}

#else

int exl3_moe_max_concurrency(int device)
{
    int num_sms = DevCtx::instance().get_num_sms(device);
    return num_sms / MOE_SMS_PER_EXPERT;
}

// 32-row tile instances, [K], N = 128 shape, mul1 codebook only
fp_exl3_moe_kernel exl3_moe_kernel_instances_m32[] =
{
    exl3_moe_kernel_k0_n128_cb2_m32(), exl3_moe_kernel_k1_n128_cb2_m32(), exl3_moe_kernel_k2_n128_cb2_m32(),
    exl3_moe_kernel_k3_n128_cb2_m32(), exl3_moe_kernel_k4_n128_cb2_m32(), exl3_moe_kernel_k5_n128_cb2_m32(),
    exl3_moe_kernel_k6_n128_cb2_m32(), exl3_moe_kernel_k7_n128_cb2_m32(), exl3_moe_kernel_k8_n128_cb2_m32()
};

// 64-row tile instances, [K], N = 128 shape, mul1 codebook only
fp_exl3_moe_kernel exl3_moe_kernel_instances_m64[] =
{
    exl3_moe_kernel_k0_n128_cb2_m64(), exl3_moe_kernel_k1_n128_cb2_m64(), exl3_moe_kernel_k2_n128_cb2_m64(),
    exl3_moe_kernel_k3_n128_cb2_m64(), exl3_moe_kernel_k4_n128_cb2_m64(), exl3_moe_kernel_k5_n128_cb2_m64(),
    exl3_moe_kernel_k6_n128_cb2_m64(), exl3_moe_kernel_k7_n128_cb2_m64(), exl3_moe_kernel_k8_n128_cb2_m64()
};

// Uniform half-integer rates K + 0.5 (mul1 codebook only): [K - 1][N_off] and the wide row tiles [K - 1]
fp_exl3_moe_kernel exl3_moe_kernel_instances_h[] =
{
    exl3_moe_kernel_h1_n128_cb2(), exl3_moe_kernel_h1_n256_cb2(),
    exl3_moe_kernel_h2_n128_cb2(), exl3_moe_kernel_h2_n256_cb2(),
    exl3_moe_kernel_h3_n128_cb2(), exl3_moe_kernel_h3_n256_cb2()
};

fp_exl3_moe_kernel exl3_moe_kernel_instances_h_m32[] =
{
    exl3_moe_kernel_h1_n128_cb2_m32(), exl3_moe_kernel_h2_n128_cb2_m32(), exl3_moe_kernel_h3_n128_cb2_m32()
};

fp_exl3_moe_kernel exl3_moe_kernel_instances_h_m64[] =
{
    exl3_moe_kernel_h1_n128_cb2_m64(), exl3_moe_kernel_h2_n128_cb2_m64(), exl3_moe_kernel_h3_n128_cb2_m64()
};

#endif

/*
Fused mixture-of-experts MLP operation for EXL3 weights

inputs:
    hidden_state:
        input hidden state - shape (bsz, hidden_dim) - fp16

    output_state:
        output hidden state - shape (bsz, hidden_dim) - fp32
        zero-initialized

    expert_count:
        bincount of expert indices across all tokens in batch - shape (num_experts + 1,) - int64
        last item is ignored, used for the case where some tokens may activate less than num_experts_per_token
        experts (specifically in expert split mode)

    token_sorted:
        token indices, sorted by expert - shape (bsz * num_experts_per_tok,)  - int64

    weight_sorted:
        routing weight per token, sorted by expert - shape (bsz * num_experts_per_tok,) - fp16

    temp_state_g:
    temp_state_u:
        temp state storage - shape (concurrency, max_tokens_per_expert, hidden_dim), fp16

    temp_intermediate_g
    temp_intermediate_u:
        temp intermediate storage - shape (concurrency, max_tokens_per_expert, intermediate_dim), fp16

    act_function:
        int, see exl3_moe.cuh

    K_gate
    K_up
    K_down:
        int, bitrates for gate, up, down tensors

    gate_ptrs_trellis
    gate_ptrs_suh
    gate_ptrs_svh
    up_ptrs_trellis
    up_ptrs_suh
    up_ptrs_svh
    down_ptrs_trellis
    down_ptrs_suh
    down_ptrs_svh:
        tensors of data_ptrs to quantized tensor data - each shape (num_experts,) - void*

    gate_mcg
    gate_mul1
    up_mcg
    up_mul1
    down_mcg
    down_mul1:
        bool, codebook flags

    count_lo, count_hi:
        experts with token counts outside [count_lo, count_hi] are skipped (they belong to another
        launch's row tile); num_active must count the experts inside the range

    m_tile:
        rows per GEMM tile: 16 (any codebook; N = 128 or 256 tile shape by dims), 32 or 64
        (mul1 codebook, N = 128 instances). Worth it for experts holding more than 16 / 32 rows

    num_active:
        number of experts with 0 < token count <= max_tokens_per_expert, i.e. the number of experts this kernel
        will process. Used to size the launch: fewer, wider expert groups when few experts are active. Pass -1 if
        unknown (defaults to MOE_SMS_PER_EXPERT-wide groups at max concurrency)
*/

void exl3_moe
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& expert_count,
    const at::Tensor& token_sorted,
    const at::Tensor& weight_sorted,

    const at::Tensor& temp_state_g,
    const at::Tensor& temp_state_u,
    const at::Tensor& temp_intermediate_g,
    const at::Tensor& temp_intermediate_u,

    const int act_function,

    const float K_gate,
    const float K_up,
    const float K_down,

    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,

    const float act_limit,
    const int num_active,
    const c10::optional<at::Tensor>& output_scratch,
    const c10::optional<at::Tensor>& fused_base,
    const int count_lo,
    const int count_hi,
    const int m_tile
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    void* _output_scratch = nullptr;
    void* _fused_base = nullptr;
    if (output_scratch.has_value())
    {
        TORCH_CHECK(fused_base.has_value(), "exl3_moe: output_scratch needs fused_base");
        TORCH_CHECK_DTYPE(output_scratch.value(), kFloat);
        TORCH_CHECK_DTYPE(fused_base.value(), kLong);
        TORCH_CHECK(output_scratch.value().is_contiguous() && output_scratch.value().dim() == 2 &&
                    output_scratch.value().size(1) == hidden_state.size(1), "exl3_moe: output_scratch must be [slots, hidden]");
        _output_scratch = output_scratch.value().data_ptr();
        _fused_base = fused_base.value().data_ptr();
    }

    // Validate args
    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    size_t bsz = hidden_state.size(0);
    size_t hidden_dim = hidden_state.size(1);

    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_SHAPES_FULL(output_state, hidden_state);

    TORCH_CHECK_DTYPE(expert_count, kLong);
    TORCH_CHECK_DIM(expert_count, 1);
    TORCH_CHECK(expert_count.size(0) >= 1, "exl3_moe: expert_count must hold num_experts + 1 bins");
    size_t num_experts = expert_count.size(0) - 1;

    TORCH_CHECK_DTYPE(token_sorted, kLong);
    TORCH_CHECK_DIM(token_sorted, 1);
    TORCH_CHECK_SHAPES_FULL(token_sorted, weight_sorted);
    size_t num_experts_per_tok = bsz ? token_sorted.size(0) / bsz : 0;

    TORCH_CHECK_DTYPE(temp_state_g, kHalf);
    TORCH_CHECK_DTYPE(temp_state_u, kHalf);
    TORCH_CHECK_DIM(temp_state_g, 3);
    TORCH_CHECK_SHAPES(temp_state_g, 2, hidden_state, 1, 1);
    TORCH_CHECK_SHAPES_FULL(temp_state_g, temp_state_u);
    size_t max_tokens_per_expert = temp_state_g.size(1);
    size_t concurrency = temp_state_g.size(0);

    TORCH_CHECK_DTYPE(temp_intermediate_g, kHalf);
    TORCH_CHECK_DTYPE(temp_intermediate_u, kHalf);
    TORCH_CHECK_DIM(temp_intermediate_g, 3);
    TORCH_CHECK_DIM(temp_intermediate_u, 3);
    TORCH_CHECK_SHAPES_FULL(temp_intermediate_g, temp_intermediate_u);
    TORCH_CHECK_SHAPES(temp_intermediate_g, 1, temp_state_g, 1, 1);
    size_t intermediate_dim = temp_intermediate_g.size(2);

    // TORCH_CHECK(!(gate_mcg && gate_mul1), "Specified both mcg and mul1 (gate)");
    // TORCH_CHECK(!(up_mcg && up_mul1), "Specified both mcg and mul1 (up)");
    // TORCH_CHECK(!(down_mcg && down_mul1), "Specified both mcg and mul1 (down)");
    TORCH_CHECK(gate_mcg == up_mcg && up_mcg == down_mcg && gate_mul1 == up_mul1 && up_mul1 == down_mul1,
                "MoE kernel: gate/up/down must share the same codebook");
    TORCH_CHECK(gate_mcg != gate_mul1, "MoE kernel: Only mcg and mul1 codebooks are supported");
    const int cb_idx = gate_mul1 ? 1 : 0;

    // TORCH_CHECK(act_function == MOE_ACT_SILU, "MoE kernel: Only SiLU is currently supported");

    // Bitrates: compile-time instances for a uniform K (integer, or half-integer K + 0.5), the runtime-switch
    // instance (K = 0) for mixed rates; the kernel receives the rates in half-bit units (see bits_k.cuh)
    const int K2_gate = k2_from_K(K_gate), K2_up = k2_from_K(K_up), K2_down = k2_from_K(K_down);
    TORCH_CHECK(gate_mul1 || (K2_gate % 2 == 0 && K2_up % 2 == 0 && K2_down % 2 == 0),
                "exl3_moe: half-integer bitrates require the mul1 codebook");
    int K = 0;
    bool half_k = false;
    if (K2_gate == K2_up && K2_up == K2_down)
    {
        K = K2_gate / 2;
        half_k = (K2_gate % 2) != 0;
    }
#if defined(USE_ROCM)
    // The pipelined mainloop (rocm/quant/exl3_moe_inner_rdna.cuh) has integer-K instances and instances for
    // uniform half-integer rates (mul1; EXL3_ROCM_HALF_MOE_PIPE). Any other half-integer mix takes the shared
    // exl3_gemm inner (the EXL3_ROCM_MOE_PIPE=0 kernel), whose K = 0 runtime switch has the half_k cases
    const bool any_half = (K2_gate | K2_up | K2_down) & 1;
    const bool pipe_half = half_k && gate_mul1 && K >= 1 && K <= 3 && moe_pipe_enabled() && moe_half_pipe_enabled();
    const bool pipe = (moe_pipe_enabled() && !any_half) || pipe_half;
#endif

    TORCH_CHECK_DIM(gate_ptrs_trellis, 1);
    TORCH_CHECK(gate_ptrs_trellis.size(0) == num_experts, "Number of gate tensors doesn't match num_experts");
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_svh);
    // An empty intermediate dim would make the down projection an empty (zero) sum, but the fused tier's
    // output_scratch slots are only written by the expert's down projection, so this is rejected
    TORCH_CHECK(intermediate_dim > 0, "exl3_moe: empty intermediate dimension");

    // Nothing for the fused kernel to do: no tokens, experts, active experts, rows per expert in this
    // tier or output columns
    if (!bsz || !num_experts || !num_active || !max_tokens_per_expert || !hidden_dim) return;
    TORCH_CHECK(concurrency > 0, "exl3_moe: temp buffers hold no expert group");

    // Device properties
    int device;
    cudaGetDevice(&device);
    int num_sms = DevCtx::instance().get_num_sms(device);
    int cc = DevCtx::instance().get_cc(device);
    int* locks = DevCtx::instance().get_locks(device);
    // Every MoE instantiation fits in 44 KB (TILESIZE_N caps at 256, unlike the GEMM's 512),
    // so clamping the request to the device limit never excludes a shape here; it only stops
    // Turing's 64 KB cap from rejecting the fixed 90 KB ask.
    int smem_max = DevCtx::instance().get_smem_request(device);

#if !defined(USE_ROCM)
    // Fast persistent slot-machine prefill MoE kernel (v2): Ampere+, mul1, uniform {2, 2.5, 3, 4, 5} bpw.
    // Variant 1 = BM <= 64 only; Variant 2 = split [count_lo..count_hi] into BM=128 ([81..hi]) + BM=64 ([lo..80])
    // when m_tile >= 64 and multi-expert (halves B dequant & B global traffic for heavy experts!).
    const int v2_var = exl3_moe_get_variant();
    if (v2_var >= 1 &&
        cc >= CC_AMPERE &&
        cb_idx == 1 &&
        K > 0 &&
        ((half_k && K == 2) || (!half_k && (K == 2 || K == 3 || K == 4 || K == 5))) &&
        (hidden_dim % 128 == 0) && (intermediate_dim % 128 == 0) &&
        hidden_dim >= 128 && intermediate_dim >= 128 &&
        temp_state_g.is_contiguous() && temp_state_u.is_contiguous() &&
        temp_intermediate_g.is_contiguous() && temp_intermediate_u.is_contiguous() &&
        num_experts <= 4096)
    {
        auto lookup_v2 = [&](int bm_req) -> MoeV2Kernel {
            if (half_k)      return exl3_moe_v2_kernel_h2(bm_req);
            else if (K == 2) return exl3_moe_v2_kernel_k2(bm_req);
            else if (K == 3) return exl3_moe_v2_kernel_k3(bm_req);
            else if (K == 4) return exl3_moe_v2_kernel_k4(bm_req);
            else if (K == 5) return exl3_moe_v2_kernel_k5(bm_req);
            return {nullptr, 0};
        };

        auto launch_v2_range = [&](int bm_req, int lo_r, int hi_r, int n_act_est) -> bool {
            if (lo_r > hi_r) return true;
            MoeV2Kernel mk = lookup_v2(bm_req);
            if (mk.fn == nullptr || mk.smem_bytes > smem_max) return false;
            static std::map<void*, int> v2_bps_cache[MAX_DEVICES];
            if (moe_kernel_attr_set[device].find((void*) mk.fn) == moe_kernel_attr_set[device].end())
            {
                cudaFuncSetAttribute((const void*) mk.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);
                cudaFuncSetAttribute((const void*) mk.fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                moe_kernel_attr_set[device].insert((void*) mk.fn);
                cuda_check(cudaPeekAtLastError());
            }
            int bps = 2;
            auto it = v2_bps_cache[device].find((void*) mk.fn);
            if (it == v2_bps_cache[device].end())
            {
                int nb = 0;
                if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*) mk.fn, 256, mk.smem_bytes) == cudaSuccess && nb >= 1)
                    bps = nb;
                v2_bps_cache[device][(void*) mk.fn] = bps;
            }
            else bps = it->second;

            int grid_blocks = num_sms * bps;
            if (n_act_est > 0)
            {
                int bm = (bm_req >= 128) ? 128 : ((bm_req >= 64) ? 64 : ((bm_req >= 32) ? 32 : 16));
                int max_rows_est = (int) MIN(max_tokens_per_expert, (size_t) MAX(1, hi_r));
                int max_tm = (max_rows_est + bm - 1) / bm;
                int max_gu = (act_function != MOE_ACT_RELU2_NOGATE ? 2 : 1) * max_tm * (int) (intermediate_dim / 128);
                int max_d  = max_tm * (int) (hidden_dim / 128);
                int max_par = n_act_est * MAX(max_gu, max_d);
                if (max_par > 0 && max_par < grid_blocks) grid_blocks = max_par;
            }
            int v2_conc = (int) MIN(concurrency, (size_t) MOE_MAX_GROUPS);
            if (n_act_est > 0 && n_act_est < v2_conc) v2_conc = n_act_est;

            // The kernel's scheduler state lives in its own region, not at the GEMM column locks
            int* v2_sched = locks + MOE_V2_SCHED_OFFSET;

            // Typed launch through the kernel pointer (EXL3_MOE_KERNEL_ARGS signature): a change to the argument
            // list fails to compile here instead of passing a misaligned void* argument array
            mk.fn<<<dim3(grid_blocks, 1, 1), dim3(256, 1, 1), mk.smem_bytes, stream>>>
            (
                (const half*) hidden_state.data_ptr(),
                (half*) temp_state_g.data_ptr(),
                (half*) temp_state_u.data_ptr(),
                (half*) temp_intermediate_g.data_ptr(),
                (half*) temp_intermediate_u.data_ptr(),
                (float*) output_state.data_ptr(),
                (const uint16_t**) gate_ptrs_trellis.data_ptr(),
                (const half**) gate_ptrs_suh.data_ptr(),
                (const half**) gate_ptrs_svh.data_ptr(),
                (const uint16_t**) up_ptrs_trellis.data_ptr(),
                (const half**) up_ptrs_suh.data_ptr(),
                (const half**) up_ptrs_svh.data_ptr(),
                (const uint16_t**) down_ptrs_trellis.data_ptr(),
                (const half**) down_ptrs_suh.data_ptr(),
                (const half**) down_ptrs_svh.data_ptr(),
                (const int64_t*) expert_count.data_ptr(),
                (const int64_t*) token_sorted.data_ptr(),
                (const half*) weight_sorted.data_ptr(),
                (int) hidden_dim,
                (int) intermediate_dim,
                (int) num_experts,
                (int) num_experts_per_tok,
                (int) max_tokens_per_expert,
                v2_conc,
                act_limit,
                act_function,
                K2_gate,
                K2_up,
                K2_down,
                v2_sched,
                (float*) _output_scratch,
                (const int64_t*) _fused_base,
                lo_r,
                hi_r
            );
            cuda_check(cudaPeekAtLastError());
            return true;
        };

        // The scheduler packs a phase's task count in 16 bits (pack_state): a range whose largest expert
        // would need more tasks than that runs on the baseline kernel. Checked before any launch, since a
        // two-launch split whose second launch fell back would run its first range twice
        auto v2_tasks_fit = [&](int bm_req, int hi_r) -> bool {
            int64_t bm = (bm_req >= 128) ? 128 : ((bm_req >= 64) ? 64 : ((bm_req >= 32) ? 32 : 16));
            int64_t rows = (int64_t) MIN(max_tokens_per_expert, (size_t) MAX(1, hi_r));
            int64_t had_rows = (bm <= 16) ? 2 : 4;
            int64_t tiles_m = (rows + bm - 1) / bm;
            int64_t had = (rows + had_rows - 1) / had_rows;
            int64_t gu = (act_function != MOE_ACT_RELU2_NOGATE ? 2 : 1) * tiles_m * (int64_t) (intermediate_dim / 128);
            int64_t d = tiles_m * (int64_t) (hidden_dim / 128);
            return MAX(had, MAX(gu, d)) <= 0xffff;
        };

        // Variant 3: single-launch dynamic step16 (BM_MAX=128, exact MT_EFF in 1..8, balanced 2-tile split)
        // Variant 2: two-launch split [81..hi] -> BM=128 and [lo..80] -> BM=64
        const int bm128_thresh = 80;
        if (v2_var >= 3 && m_tile >= 64 && max_tokens_per_expert >= 128 &&
            (num_active < 0 || num_active >= 4) && v2_tasks_fit(129, count_hi))
        {
            if (launch_v2_range(129, count_lo, count_hi, num_active))
                return;
        }
        else if (v2_var == 2 && m_tile >= 64 && max_tokens_per_expert >= 128 &&
                 count_hi > bm128_thresh && (num_active < 0 || num_active >= 4) &&
                 v2_tasks_fit(128, count_hi) && v2_tasks_fit(64, MIN(count_hi, bm128_thresh)))
        {
            int hi_lo = MAX(count_lo, bm128_thresh + 1);
            int lo_hi = MIN(count_hi, bm128_thresh);
            if (launch_v2_range(128, hi_lo, count_hi, num_active) &&
                (lo_hi < count_lo || launch_v2_range(64, count_lo, lo_hi, num_active)))
                return;
        }
        else if (v2_tasks_fit(m_tile, count_hi))
        {
            if (launch_v2_range(m_tile, count_lo, count_hi, num_active))
                return;
        }
    }
#endif

    int N_off = 0;
    if (hidden_dim % 256 == 0 && intermediate_dim % 256 == 0 && moe_tile_n_override() != 128) N_off = 1;
    fp_exl3_moe_kernel kernel;
#if defined(USE_ROCM)
    if (pipe)
    {
        // The pipelined kernel picks 16 / 32 / 64-row tiles per expert by itself (fixed-K instances), so the
        // caller's m_tile tier split runs through the same instance
        if (m_tile > 16)
            TORCH_CHECK(max_tokens_per_expert >= (size_t) m_tile, "exl3_moe: temp buffers hold fewer rows than the tile");
        kernel = pipe_half ? exl3_moe_kernel_instances_pipe_half[2 * (K - 1) + N_off]
                           : exl3_moe_kernel_instances_pipe[4 * K + 2 * cb_idx + N_off];
    }
    else
    {
        // No 32 / 64-row instances on RDNA (the WMMA inner is 16-row only): the 16-row kernel loops over every
        // row of each expert in [count_lo, count_hi], so the caller's tier split is honoured exactly; only the
        // wide tiles' B-dequant amortisation is lost. Half-integer rates go through the K = 0 runtime switch
        kernel = exl3_moe_kernel_instances[4 * (half_k ? 0 : K) + 2 * cb_idx + N_off];
    }
#else
    if (m_tile <= 16)
    {
        kernel = half_k ? exl3_moe_kernel_instances_h[2 * (K - 1) + N_off]
                        : exl3_moe_kernel_instances[4 * K + 2 * cb_idx + N_off];
    }
    else
    {
        // The wide row tiles exist as N = 128 instances only and take any dims that are
        // multiples of 128: for dims that are multiples of 256 they still beat the N = 256
        // 16-row tiling by ~20% at 24+ rows per expert (the N = 256 instance stays the faster
        // one for the <= 16-row launch, which the caller issues with m_tile 16)
        TORCH_CHECK(cb_idx == 1, "exl3_moe: row tiles above 16 are instantiated for the mul1 codebook only");
        TORCH_CHECK(max_tokens_per_expert >= (size_t) m_tile, "exl3_moe: temp buffers hold fewer rows than the tile");
        if (half_k)
            kernel = m_tile >= 64 ? exl3_moe_kernel_instances_h_m64[K - 1] : exl3_moe_kernel_instances_h_m32[K - 1];
        else
            kernel = m_tile >= 64 ? exl3_moe_kernel_instances_m64[K] : exl3_moe_kernel_instances_m32[K];
    }
#endif

    // Launch. All blocks of the grid must be co-resident for the group barriers, so groups * width <= the
    // co-resident slots. With a known number of active experts, launch only as many groups as there are
    // experts and widen them to use the freed SMs, up to MOE_MAX_SMS_PER_EXPERT
    int block_dim = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;
#if defined(USE_ROCM)
    // Slots: WGPs x blocks per WGP (pipelined kernel: 2 when the runtime confirms it, cached per instance).
    // The buffers were sized by exl3_moe_max_concurrency; a mainloop switch after allocation only lowers the
    // group count, never oversubscribes
    static std::map<void*, int> bps_cache[MAX_DEVICES];
    int bps = 1;
    if (pipe)
    {
        auto it = bps_cache[device].find((void*) kernel);
        if (it == bps_cache[device].end())
        {
            bps = moe_blocks_per_sm(kernel, device, moe_pipe_smem(N_off ? 256 : 128));
            bps_cache[device][(void*) kernel] = bps;
        }
        else bps = it->second;
    }
    const int slots = num_sms * bps;
    int num_groups = MIN((int) concurrency, MOE_MAX_GROUPS);
    num_groups = MIN(num_groups, slots / moe_group_width());
    TORCH_CHECK(num_groups >= 1, "exl3_moe: no co-resident expert group fits the device");
    int group_size = moe_group_width();
    if (num_active > 0)
    {
        num_groups = MIN(num_groups, num_active);
        group_size = MIN(slots / num_groups, MOE_MAX_SMS_PER_EXPERT);
    }
    const int launch_smem = pipe ? moe_pipe_smem(N_off ? 256 : 128) : smem_max;
#else
    TORCH_CHECK(concurrency * MOE_SMS_PER_EXPERT <= num_sms, "Concurrency too high for device num_sms");
    int num_groups = MIN((int) concurrency, MOE_MAX_GROUPS);
    int group_size = MOE_SMS_PER_EXPERT;
    if (num_active > 0)
    {
        num_groups = MIN(num_groups, num_active);
        group_size = MIN(num_sms / num_groups, MOE_MAX_SMS_PER_EXPERT);
    }
    const int launch_smem = smem_max;
#endif
    dim3 grid_dim(group_size, 1, num_groups);

    if (moe_kernel_attr_set[device].find((void*) kernel) == moe_kernel_attr_set[device].end())
    {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_max);
        moe_kernel_attr_set[device].insert((void*) kernel);
        cuda_check(cudaPeekAtLastError());
    }

    void* _hidden_state = hidden_state.data_ptr();
    void* _temp_state_g = temp_state_g.data_ptr();
    void* _temp_state_u = temp_state_u.data_ptr();
    void* _temp_intermediate_g = temp_intermediate_g.data_ptr();
    void* _temp_intermediate_u = temp_intermediate_u.data_ptr();
    void* _output_state = output_state.data_ptr();

    void* _gate_ptrs_trellis = gate_ptrs_trellis.data_ptr();
    void* _gate_ptrs_suh = gate_ptrs_suh.data_ptr();
    void* _gate_ptrs_svh = gate_ptrs_svh.data_ptr();
    void* _up_ptrs_trellis = up_ptrs_trellis.data_ptr();
    void* _up_ptrs_suh = up_ptrs_suh.data_ptr();
    void* _up_ptrs_svh = up_ptrs_svh.data_ptr();
    void* _down_ptrs_trellis = down_ptrs_trellis.data_ptr();
    void* _down_ptrs_suh = down_ptrs_suh.data_ptr();
    void* _down_ptrs_svh = down_ptrs_svh.data_ptr();

    void* _expert_count = expert_count.data_ptr();
    void* _token_sorted = token_sorted.data_ptr();
    void* _weight_sorted = weight_sorted.data_ptr();

    void* kernelArgs[] =
    {
        &_hidden_state,
        &_temp_state_g,
        &_temp_state_u,
        &_temp_intermediate_g,
        &_temp_intermediate_u,
        &_output_state,
        &_gate_ptrs_trellis,
        &_gate_ptrs_suh,
        &_gate_ptrs_svh,
        &_up_ptrs_trellis,
        &_up_ptrs_suh,
        &_up_ptrs_svh,
        &_down_ptrs_trellis,
        &_down_ptrs_suh,
        &_down_ptrs_svh,
        &_expert_count,
        &_token_sorted,
        &_weight_sorted,
        (void*) &hidden_dim,
        (void*) &intermediate_dim,
        (void*) &num_experts,
        (void*) &num_experts_per_tok,
        (void*) &max_tokens_per_expert,
        (void*) &num_groups,
        (void*) &act_limit,
        (void*) &act_function,
        (void*) &K2_gate,
        (void*) &K2_up,
        (void*) &K2_down,
        (void*) &locks,
        &_output_scratch,
        &_fused_base,
        (void*) &count_lo,
        (void*) &count_hi
    };

    cudaLaunchKernel
    (
        (void*) kernel,
        grid_dim,
        block_dim,
        kernelArgs,
        launch_smem,
        stream
    );

    cuda_check(cudaPeekAtLastError());
}


// Deterministic reduction of the fused kernel's per-assignment outputs: for every token and
// column, sum the token's top-k slots in k order and add to the output row. An assignment
// a = token * topk + k is in the fused tier when its expert has 0 < count <= cap (and is a real
// expert, not the sentinel bin); its slot is fused_base[e] + (inv_order[a] - expert_start[e])
#define MOE_GATHER_MAX_TOPK 32

// Deterministic reduction of per-assignment expert outputs: for every token and column, sum the
// token's top-k slots in k order and add to the output row. slot_kind[e]: 0 = expert e has no
// slots (handled elsewhere), 1 = slots hold weighted outputs (fused kernel), 2 = slots hold
// unweighted outputs (batched reconstruct tier), multiplied by the routing weight here. The slot
// of assignment a = token * topk + k is slot_base[e] + (inv_order[a] - expert_start[e]).
__global__ void exl3_moe_gather_kernel
(
    float* __restrict__ output_state,
    const float* __restrict__ output_scratch,
    const int64_t* __restrict__ flat_expert,
    const int64_t* __restrict__ inv_order,
    const int64_t* __restrict__ expert_start,
    const int64_t* __restrict__ slot_base,
    const int64_t* __restrict__ slot_kind,
    const half* __restrict__ weight_sorted,
    const int hidden_dim,
    const int topk,
    const int num_experts
)
{
    // One block per token: the slot list is resolved once into shared memory (threads
    // 0..topk-1), then every column thread streams its column of the listed slots in k order
    __shared__ int64_t slots[MOE_GATHER_MAX_TOPK];
    __shared__ float wts[MOE_GATHER_MAX_TOPK];
    __shared__ int nslots;
    const int token = blockIdx.x;
    if (threadIdx.x < topk)
    {
        int64_t a = (int64_t) token * topk + threadIdx.x;
        int64_t e = flat_expert[a];
        int64_t slot = -1;
        float wt = 1.0f;
        if (e >= 0 && e < num_experts)
        {
            int64_t kind = slot_kind[e];
            if (kind)
            {
                int64_t pos = inv_order[a];
                slot = slot_base[e] + (pos - expert_start[e]);
                if (kind == 2) wt = __half2float(weight_sorted[pos]);
            }
        }
        slots[threadIdx.x] = slot;
        wts[threadIdx.x] = wt;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        int n = 0;
        for (int k = 0; k < topk; ++k)
            if (slots[k] >= 0) { slots[n] = slots[k]; wts[n] = wts[k]; ++n; }
        nslots = n;
    }
    __syncthreads();
    const int n = nslots;
    if (n == 0) return;
    for (int col = threadIdx.x; col < hidden_dim; col += blockDim.x)
    {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k)
            sum += output_scratch[slots[k] * hidden_dim + col] * wts[k];
        output_state[(int64_t) token * hidden_dim + col] += sum;
    }
}

void exl3_moe_gather
(
    at::Tensor output_state,
    const at::Tensor& output_scratch,
    const at::Tensor& flat_expert,
    const at::Tensor& inv_order,
    const at::Tensor& expert_start,
    const at::Tensor& slot_base,
    const at::Tensor& slot_kind,
    const at::Tensor& weight_sorted
)
{
    const at::cuda::OptionalCUDAGuard device_guard(output_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_DTYPE(output_scratch, kFloat);
    TORCH_CHECK_DTYPE(flat_expert, kLong);
    TORCH_CHECK_DTYPE(inv_order, kLong);
    TORCH_CHECK_DTYPE(expert_start, kLong);
    TORCH_CHECK_DTYPE(slot_base, kLong);
    TORCH_CHECK_DTYPE(slot_kind, kLong);
    TORCH_CHECK_DTYPE(weight_sorted, kHalf);
    TORCH_CHECK(output_state.is_contiguous() && output_state.dim() == 2, "exl3_moe_gather: output_state");
    TORCH_CHECK(output_scratch.is_contiguous() && output_scratch.dim() == 2 && output_scratch.size(1) == output_state.size(1),
                "exl3_moe_gather: output_scratch must be [slots, hidden]");
    TORCH_CHECK(flat_expert.is_contiguous() && inv_order.is_contiguous() && expert_start.is_contiguous() &&
                slot_base.is_contiguous() && slot_kind.is_contiguous() && weight_sorted.is_contiguous(),
                "exl3_moe_gather: index tensors must be contiguous");
    int tokens = output_state.size(0);
    if (!tokens) return;
    int hidden_dim = output_state.size(1);
    int num_assign = flat_expert.size(0);
    TORCH_CHECK(num_assign % tokens == 0, "exl3_moe_gather: assignments / tokens");
    int topk = num_assign / tokens;
    int num_experts = slot_kind.size(0);
    TORCH_CHECK(slot_base.size(0) >= num_experts && expert_start.size(0) >= num_experts, "exl3_moe_gather: table sizes");
    TORCH_CHECK(topk <= MOE_GATHER_MAX_TOPK, "exl3_moe_gather: top-k too large");
    int threads = MAX(MIN(hidden_dim, 1024), 32);
    exl3_moe_gather_kernel<<<tokens, threads, 0, stream>>>
    (
        (float*) output_state.data_ptr(),
        (const float*) output_scratch.data_ptr(),
        (const int64_t*) flat_expert.data_ptr(),
        (const int64_t*) inv_order.data_ptr(),
        (const int64_t*) expert_start.data_ptr(),
        (const int64_t*) slot_base.data_ptr(),
        (const int64_t*) slot_kind.data_ptr(),
        (const half*) weight_sorted.data_ptr(),
        hidden_dim, topk, num_experts
    );
    cuda_check(cudaPeekAtLastError());
}
