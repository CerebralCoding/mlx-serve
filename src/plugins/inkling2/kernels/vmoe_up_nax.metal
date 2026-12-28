// Inkling 2 NAX grouped verify/batched MoE gate_up + soft-capped SwiGLU (BM=8/16, BN=32 = 16 pairs, BK=64, NSG=4).
// 6 KB threadgroup memory (5 TGs/core on M5) with execution_simdgroups<4> matmul2d(8/16, 32, 64) and a register fast path for cnt==1.
// Supports NVFP4 (FMT=0), MXFP4 (1), MXFP8 (2), Affine (3).
// grid (128 * (I / 16), MAX_TILES, 1), threadgroup (128, 1, 1).
using namespace metal;
using namespace mpp::tensor_ops;

const uint tile = threadgroup_position_in_grid.y;
const uint exp_id = TEXP[tile];
if (exp_id == 0xFFFFFFFFu) return;
const uint cnt = TCNT[tile];
if (cnt == 0u) return;

const uint tid = thread_position_in_threadgroup.x;
const uint n0_pair = threadgroup_position_in_grid.x * 16u;
const uint n0 = n0_pair * 2u;

constexpr uint WPR = FMT == 2 ? (uint(K) / 4u) : (uint(K) / 8u);
constexpr uint WBR = (uint(K) * uint(BITS)) / 8u;
constexpr uint SPR = uint(K) / uint(GS);

// Zero-barrier register fast path for single-pick expert tiles.
if (cnt == 1u) {
    const uint pk = TPICK[tile * 16u];
    const uint r0 = pk / uint(KSEL);
    const uint sub = tid & 15u;
    const uint hsg = tid >> 4;
    const device T* x0p = X + size_t(r0) * size_t(K);
    const size_t base_e = size_t(exp_id) * size_t(2 * I) + size_t(n0);
    const device uchar* ws_u8 = (const device uchar*)WS;
    const device S* ws_aff = (const device S*)WS;
    const device S* wb_aff = (const device S*)WB;

    float ag[2] = {0.0f, 0.0f};
    float au[2] = {0.0f, 0.0f};
    for (uint k = sub * 16u; k < uint(K); k += 256u) {
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(x0p + k);
        const float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
        float xr[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
        };
        const uint c = k >> 4;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 2u; ++u) {
            const uint pair_j = hsg + u * 8u;
            const size_t row_g = base_e + size_t(pair_j * 2u);
            const size_t row_u = row_g + 1u;
            if constexpr (FMT == 3) {
                ag[u] += msv_ink2_affine_chunk<S, BITS, GS>((const device uchar*)WQ + row_g * WBR, ws_aff + row_g * SPR, wb_aff + row_g * SPR, c, xr);
                au[u] += msv_ink2_affine_chunk<S, BITS, GS>((const device uchar*)WQ + row_u * WBR, ws_aff + row_u * SPR, wb_aff + row_u * SPR, c, xr);
            } else {
                ag[u] += msv_ink2_chunk(FMT, WQ + row_g * WPR, ws_u8 + row_g * SPR, c, xr);
                au[u] += msv_ink2_chunk(FMT, WQ + row_u * WPR, ws_u8 + row_u * SPR, c, xr);
            }
        }
    }
    const float sc = SCALED ? SC[exp_id] : 1.0f;
    const float pr0 = PR[0], pr1 = PR[1], pr2 = PR[2], pr3 = PR[3];
    #pragma clang loop unroll(full)
    for (uint u = 0; u < 2u; ++u) {
        float gsum = ag[u];
        float usum = au[u];
        gsum += simd_shuffle_xor(gsum, 8); gsum += simd_shuffle_xor(gsum, 4); gsum += simd_shuffle_xor(gsum, 2); gsum += simd_shuffle_xor(gsum, 1);
        usum += simd_shuffle_xor(usum, 8); usum += simd_shuffle_xor(usum, 4); usum += simd_shuffle_xor(usum, 2); usum += simd_shuffle_xor(usum, 1);
        if (sub == 0u) {
            const float g = float(T(gsum)) * sc;
            const float up = float(T(usum)) * sc;
            const float capped = (precise::tanh(g * pr0) * pr1) * (precise::tanh(up * pr2) * pr3);
            ACT[size_t(pk) * size_t(I) + n0_pair + hsg + u * 8u] = T(capped / (1.0f + precise::exp(-g)));
        }
    }
    return;
}

threadgroup float4 scratch_v[384];
threadgroup uint tg_picks[16];
threadgroup uint tg_rows[16];

threadgroup T* W_tile = (threadgroup T*)scratch_v;
threadgroup T* X_tile = W_tile + 32 * 64;
threadgroup float* C_buf = (threadgroup float*)scratch_v;

if (tid < 16u) {
    const uint pk = (tid < cnt) ? TPICK[tile * 16u + tid] : TPICK[tile * 16u];
    tg_picks[tid] = pk;
    tg_rows[tid] = pk / uint(KSEL);
}

const size_t w_base_row = size_t(exp_id) * size_t(2 * I) + size_t(n0);
const device uchar* WS_u8 = (const device uchar*)WS;
const device S* WS_aff = (const device S*)WS;
const device S* WB_aff = (const device S*)WB;

if (cnt <= 8u) {
    msv_ink2_vmoe_nax_gemm<T, S, 8, FMT, BITS, GS>(
        X, WQ, WS_u8, WS_aff, WB_aff, tg_rows, W_tile, X_tile, C_buf, w_base_row, cnt, uint(K), WPR, WBR, SPR, tid);
} else {
    msv_ink2_vmoe_nax_gemm<T, S, 16, FMT, BITS, GS>(
        X, WQ, WS_u8, WS_aff, WB_aff, tg_rows, W_tile, X_tile, C_buf, w_base_row, cnt, uint(K), WPR, WBR, SPR, tid);
}

const float sc = SCALED ? SC[exp_id] : 1.0f;
const float pr0 = PR[0], pr1 = PR[1], pr2 = PR[2], pr3 = PR[3];
for (uint idx = tid; idx < cnt * 16u; idx += 128u) {
    const uint r = idx >> 4;
    const uint j = idx & 15u;
    const uint c_off = r * 32u + j * 2u;
    const float g = float(T(C_buf[c_off])) * sc;
    const float u = float(T(C_buf[c_off + 1u])) * sc;
    const float capped = (precise::tanh(g * pr0) * pr1) * (precise::tanh(u * pr2) * pr3);
    ACT[size_t(tg_picks[r]) * size_t(I) + n0_pair + j] = T(capped / (1.0f + precise::exp(-g)));
}
