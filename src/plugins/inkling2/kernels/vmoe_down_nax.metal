// Inkling 2 NAX grouped verify/batched MoE down projection (BM=8/16, BN=32, BK=64, NSG=4).
// 6 KB threadgroup memory (5 TGs/core on M5) with execution_simdgroups<4> matmul2d(8/16, 32, 64) and a register fast path for cnt==1.
// Supports NVFP4 (FMT=0), MXFP4 (1), MXFP8 (2), Affine (3).
// grid (128 * (D / 32), MAX_TILES, 1), threadgroup (128, 1, 1).
using namespace metal;
using namespace mpp::tensor_ops;

const uint tile = threadgroup_position_in_grid.y;
const uint exp_id = TEXP[tile];
if (exp_id == 0xFFFFFFFFu) return;
const uint cnt = TCNT[tile];
if (cnt == 0u) return;

const uint tid = thread_position_in_threadgroup.x;
const uint n0 = threadgroup_position_in_grid.x * 32u;

constexpr uint WPR = FMT == 2 ? (uint(I) / 4u) : (uint(I) / 8u);
constexpr uint WBR = (uint(I) * uint(BITS)) / 8u;
constexpr uint SPR = uint(I) / uint(GS);

if (cnt == 1u) {
    const uint pk = TPICK[tile * 16u];
    const uint sub = tid & 15u;
    const uint hsg = tid >> 4;
    const device T* act0 = ACT + size_t(pk) * size_t(I);
    const size_t base_e = size_t(exp_id) * size_t(D) + size_t(n0);
    const device uchar* ws_u8 = (const device uchar*)WS;
    const device S* ws_aff = (const device S*)WS;
    const device S* wb_aff = (const device S*)WB;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = sub * 16u; k < uint(I); k += 256u) {
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
        const float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
        float xr[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
        };
        const uint c = k >> 4;
        #pragma clang loop unroll(full)
        for (uint u = 0; u < 4u; ++u) {
            const size_t row_w = base_e + size_t(hsg + u * 8u);
            if constexpr (FMT == 3) {
                acc[u] += msv_ink2_affine_chunk<S, BITS, GS>((const device uchar*)WQ + row_w * WBR, ws_aff + row_w * SPR, wb_aff + row_w * SPR, c, xr);
            } else {
                acc[u] += msv_ink2_chunk(FMT, WQ + row_w * WPR, ws_u8 + row_w * SPR, c, xr);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint u = 0; u < 4u; ++u) {
        float v = acc[u];
        v += simd_shuffle_xor(v, 8); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 1);
        if (sub == 0u) DN[size_t(pk) * size_t(D) + n0 + hsg + u * 8u] = T(v);
    }
    return;
}

threadgroup float4 scratch_v[384];
threadgroup uint tg_picks[16];

threadgroup T* W_tile = (threadgroup T*)scratch_v;
threadgroup T* X_tile = W_tile + 32 * 64;
threadgroup float* C_buf = (threadgroup float*)scratch_v;

if (tid < 16u) {
    tg_picks[tid] = (tid < cnt) ? TPICK[tile * 16u + tid] : TPICK[tile * 16u];
}

const size_t w_base_row = size_t(exp_id) * size_t(D) + size_t(n0);
const device uchar* WS_u8 = (const device uchar*)WS;
const device S* WS_aff = (const device S*)WS;
const device S* WB_aff = (const device S*)WB;

if (cnt <= 8u) {
    msv_ink2_vmoe_nax_gemm<T, S, 8, FMT, BITS, GS>(
        ACT, WQ, WS_u8, WS_aff, WB_aff, tg_picks, W_tile, X_tile, C_buf, w_base_row, cnt, uint(I), WPR, WBR, SPR, tid);
} else {
    msv_ink2_vmoe_nax_gemm<T, S, 16, FMT, BITS, GS>(
        ACT, WQ, WS_u8, WS_aff, WB_aff, tg_picks, W_tile, X_tile, C_buf, w_base_row, cnt, uint(I), WPR, WBR, SPR, tid);
}

for (uint idx = tid; idx < cnt * 32u; idx += 128u) {
    const uint r = idx >> 5;
    const uint j = idx & 31u;
    DN[size_t(tg_picks[r]) * size_t(D) + n0 + j] = T(C_buf[r * 32u + j]);
}
