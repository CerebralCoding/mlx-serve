// Shared 16-element weight dequantization into threadgroup memory (vectorized vec<T, 4> stores) for NAX verify MoE.
// FMT 0 = NVFP4 (e2m1 nibbles, e4m3 scale per 16), 1 = MXFP4 (e8m0 per 32), 2 = MXFP8 (e4m3 bytes, e8m0 per 32),
// 3 = Affine (BITS 2..8, GS 32|64|128, scales/biases of type S).
template <typename T, typename S, int FMT, int BITS, int GS>
inline void msv_ink2_vmoe_dequant16(
    const device uint* WQ,
    const device uchar* WS_u8,
    const device S* WS_aff,
    const device S* WB_aff,
    size_t abs_row,
    uint k_base,
    uint wpr,
    uint wbr,
    uint spr,
    threadgroup T* dst) {
    const uint c = k_base >> 4;
    threadgroup vec<T, 4>* dst4 = (threadgroup vec<T, 4>*)dst;
    if constexpr (FMT == 0 || FMT == 1) {
        const uint2 q = *(const device uint2*)(WQ + abs_row * wpr + c * 2u);
        const uint b = uint(WS_u8[abs_row * spr + (FMT == 0 ? c : (c >> 1))]);
        const float sc = (FMT == 0
            ? mlxserve_fp4_e4m3_x2m8(b)
            : (as_type<float>(b == 0u ? 0x400000u : (b << 23)) * 0.00390625f)) * 4194304.0f;
        const uint vx0 = q.x, vx1 = q.x >> 4, vx2 = q.x >> 8, vx3 = q.x >> 12;
        const half2 px0 = as_type<half2>(((vx0 & 0x70007u) << 9) | ((vx0 & 0x80008u) << 12));
        const half2 px1 = as_type<half2>(((vx1 & 0x70007u) << 9) | ((vx1 & 0x80008u) << 12));
        const half2 px2 = as_type<half2>(((vx2 & 0x70007u) << 9) | ((vx2 & 0x80008u) << 12));
        const half2 px3 = as_type<half2>(((vx3 & 0x70007u) << 9) | ((vx3 & 0x80008u) << 12));
        dst4[0] = vec<T, 4>(float4(px0.x, px1.x, px2.x, px3.x) * sc);
        dst4[1] = vec<T, 4>(float4(px0.y, px1.y, px2.y, px3.y) * sc);
        const uint vy0 = q.y, vy1 = q.y >> 4, vy2 = q.y >> 8, vy3 = q.y >> 12;
        const half2 py0 = as_type<half2>(((vy0 & 0x70007u) << 9) | ((vy0 & 0x80008u) << 12));
        const half2 py1 = as_type<half2>(((vy1 & 0x70007u) << 9) | ((vy1 & 0x80008u) << 12));
        const half2 py2 = as_type<half2>(((vy2 & 0x70007u) << 9) | ((vy2 & 0x80008u) << 12));
        const half2 py3 = as_type<half2>(((vy3 & 0x70007u) << 9) | ((vy3 & 0x80008u) << 12));
        dst4[2] = vec<T, 4>(float4(py0.x, py1.x, py2.x, py3.x) * sc);
        dst4[3] = vec<T, 4>(float4(py0.y, py1.y, py2.y, py3.y) * sc);
    } else if constexpr (FMT == 2) {
        const uint4 q = *(const device uint4*)(WQ + abs_row * wpr + c * 4u);
        const uint e = uint(WS_u8[abs_row * spr + (c >> 1)]);
        const float sc = as_type<float>(e == 0u ? 0x400000u : (e << 23));
        const uint words[4] = {q.x, q.y, q.z, q.w};
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float2 a = mlxserve_e4m3x2(words[i]);
            const float2 b = mlxserve_e4m3x2(words[i] >> 8);
            dst4[i] = vec<T, 4>((float4(a.x, b.x, a.y, b.y) * 256.0f) * sc);
        }
    } else {
        const device uchar* arow = (const device uchar*)WQ + abs_row * wbr;
        const uint g = k_base / uint(GS);
        const float sc = float(WS_aff[abs_row * spr + g]);
        const float bi = float(WB_aff[abs_row * spr + g]);
        if constexpr (BITS == 8) {
            const uint4 q4 = *(const device uint4*)(arow + c * 16u);
            const uint words[4] = {q4.x, q4.y, q4.z, q4.w};
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const uint w = words[i];
                dst4[i] = vec<T, 4>(fma(float4(float(w & 0xFFu), float((w >> 8) & 0xFFu), float((w >> 16) & 0xFFu), float(w >> 24)), sc, bi));
            }
        } else if constexpr (BITS == 4) {
            const uint2 q2 = *(const device uint2*)(arow + c * 8u);
            const uint words[2] = {q2.x, q2.y};
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const uint w = words[j];
                dst4[j * 2 + 0] = vec<T, 4>(fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), sc, bi));
                dst4[j * 2 + 1] = vec<T, 4>(fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float(w >> 28)), sc, bi));
            }
        } else {
            const device ushort* p = (const device ushort*)(arow + c * 2u * uint(BITS));
            ulong lo = 0, hi = 0;
            #pragma clang loop unroll(full)
            for (int i = 0; i < BITS; ++i) {
                const ulong v = ulong(p[i]);
                if (16 * i < 64) lo |= v << (16 * i);
                else hi |= v << (16 * i - 64);
            }
            const ulong mask = (1ul << BITS) - 1ul;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 16; ++i) {
                const int off = i * BITS;
                const ulong w = (off + BITS <= 64)
                    ? (lo >> off)
                    : (off >= 64 ? (hi >> (off - 64)) : ((lo >> off) | (hi << (64 - off))));
                dst[i] = T(fma(float(uint(w & mask)), sc, bi));
            }
        }
    }
}

// 6 KB (5 TGs/core on M5) cooperative NAX matmul2d(BM, 32, 64) over one expert tile (`BN=32, BK=64, NSG=4`).
// Caller provides `W_tile` [32 * 64], `X_tile` [16 * 64], and `C_buf` [BM * 32] (aliasing `W_tile`).
template <typename T, typename S, int BM, int FMT, int BITS, int GS>
inline void msv_ink2_vmoe_nax_gemm(
    const device T* X_buf,
    const device uint* WQ,
    const device uchar* WS_u8,
    const device S* WS_aff,
    const device S* WB_aff,
    const threadgroup uint* tg_idx,
    threadgroup T* W_tile,
    threadgroup T* X_tile,
    threadgroup float* C_buf,
    size_t w_base_row,
    uint cnt,
    uint k_dim,
    uint wpr,
    uint wbr,
    uint spr,
    uint tid) {
    using namespace metal;
    using namespace mpp::tensor_ops;

    for (uint idx = tid; idx < uint(BM) * 64u; idx += 128u) {
        if ((idx >> 6) >= cnt) X_tile[idx] = T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(
        BM, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroups<4>> op;

    tensor<threadgroup T, dextents<int, 2>, tensor_inline> A(
        X_tile, dextents<int, 2>{64, BM}, array<int, 2>{1, 64});
    tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(
        W_tile, dextents<int, 2>{64, 32}, array<int, 2>{1, 64});

    auto tA = A.template slice<64, BM>(0, 0);
    auto tB = B.template slice<64, 32>(0, 0);
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint wr = tid >> 2;
    const uint wc = (tid & 3u) << 4;
    const size_t w_abs_row = w_base_row + size_t(wr);
    threadgroup T* wdst = W_tile + wr * 64u + wc;

    for (uint k0 = 0; k0 < k_dim; k0 += 64u) {
        for (uint xr = tid >> 4; xr < cnt; xr += 8u) {
            const uint xc = (tid & 15u) << 2;
            *(threadgroup vec<T, 4>*)(X_tile + xr * 64u + xc) =
                *(const device vec<T, 4>*)(X_buf + size_t(tg_idx[xr]) * size_t(k_dim) + k0 + xc);
        }
        msv_ink2_vmoe_dequant16<T, S, FMT, BITS, GS>(
            WQ, WS_u8, WS_aff, WB_aff, w_abs_row, k0 + wc, wpr, wbr, spr, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(
        C_buf, dextents<int, 2>{32, BM}, array<int, 2>{1, 32});
    ct_c.store(C.template slice<32, BM>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
