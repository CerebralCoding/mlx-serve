// NAX cooperative-tensor fused LM-head projection + Stage-1 argmax over M <= BM (8 or 16) hidden rows.
// Uses 6 KB threadgroup memory (5 TGs/core on M5) with execution_simdgroups<4> matmul2d(BM, 32, 64).
// QUANT == 0: dense BF16/FP16 W [V_pad, H]; QUANT == 1: affine 4/8-bit W [V_pad, H*BITS/32], SC/BI [V_pad, H/GS].
// MASK == 1: skips suppressed vocab rows (SUPPRESS[v] != 0).
// grid (128 * GROUPS, 1, 1), threadgroup (128, 1, 1); outputs PART_VAL [M, GROUPS] f32, PART_IDX [M, GROUPS] i32.
using namespace metal;
using namespace mpp::tensor_ops;

const uint tid = thread_position_in_threadgroup.x;
const uint tgid = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const uint M = X_shape[0];
const uint H = X_shape[1];
const uint vocab = uint(PARAMS[0]);
const uint groups = uint(PARAMS[1]);

threadgroup float4 scratch_v[384];
threadgroup float best_v[16];
threadgroup int best_i[16];

threadgroup T* W_tile = (threadgroup T*)scratch_v;
threadgroup T* X_tile = W_tile + 32 * 64;
threadgroup float* C_buf = (threadgroup float*)scratch_v;

if (tid < 16u) {
    best_v[tid] = -INFINITY;
    best_i[tid] = 0;
}
for (uint idx = tid; idx < uint(BM) * 64u; idx += 128u) {
    if ((idx >> 6) >= M) X_tile[idx] = T(0);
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

const uint w_stride = (QUANT == 1) ? ((H * uint(BITS)) >> 5) : H;
const uint s_stride = (QUANT == 1) ? (H / uint(GS)) : 1u;

const uint wr = tid >> 2;
const uint wc = (tid & 3u) << 4;
threadgroup vec<T, 4>* wdst4 = (threadgroup vec<T, 4>*)(W_tile + wr * 64u + wc);

const uint v_per_tg = ((vocab + groups - 1u) / groups + 31u) & ~31u;
const uint v_start = tgid * v_per_tg;
const uint v_end = min(vocab, v_start + v_per_tg);

for (uint v0 = v_start; v0 < v_end; v0 += 32u) {
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) ct_c[i] = 0.0f;

    const uint v_row = v0 + wr;
    const bool v_ok = (v_row < vocab);

    for (uint k0 = 0; k0 < H; k0 += 64u) {
        for (uint xr = tid >> 4; xr < M; xr += 8u) {
            const uint xc = (tid & 15u) << 2;
            *(threadgroup vec<T, 4>*)(X_tile + xr * 64u + xc) =
                *(const device vec<T, 4>*)(X + size_t(xr) * size_t(H) + k0 + xc);
        }
        if (v_ok) {
            const uint k_col = k0 + wc;
            if constexpr (QUANT == 0) {
                const device vec<T, 4>* wp = (const device vec<T, 4>*)(W + size_t(v_row) * size_t(w_stride) + k_col);
                wdst4[0] = wp[0];
                wdst4[1] = wp[1];
                wdst4[2] = wp[2];
                wdst4[3] = wp[3];
            } else {
                const uint g = k_col / uint(GS);
                const size_t s_off = size_t(v_row) * size_t(s_stride) + size_t(g);
                const float sc = float(SC[s_off]);
                const float bi = float(BI[s_off]);
                if constexpr (BITS == 8) {
                    const uint4 q = *(const device uint4*)(W + size_t(v_row) * size_t(w_stride) + (k_col >> 2));
                    wdst4[0] = vec<T, 4>(fma(float4(float(q.x & 0xFFu), float((q.x >> 8) & 0xFFu), float((q.x >> 16) & 0xFFu), float(q.x >> 24)), sc, bi));
                    wdst4[1] = vec<T, 4>(fma(float4(float(q.y & 0xFFu), float((q.y >> 8) & 0xFFu), float((q.y >> 16) & 0xFFu), float(q.y >> 24)), sc, bi));
                    wdst4[2] = vec<T, 4>(fma(float4(float(q.z & 0xFFu), float((q.z >> 8) & 0xFFu), float((q.z >> 16) & 0xFFu), float(q.z >> 24)), sc, bi));
                    wdst4[3] = vec<T, 4>(fma(float4(float(q.w & 0xFFu), float((q.w >> 8) & 0xFFu), float((q.w >> 16) & 0xFFu), float(q.w >> 24)), sc, bi));
                } else {
                    const uint2 q = *(const device uint2*)(W + size_t(v_row) * size_t(w_stride) + (k_col >> 3));
                    wdst4[0] = vec<T, 4>(fma(float4(float(q.x & 0xFu), float((q.x >> 4) & 0xFu), float((q.x >> 8) & 0xFu), float((q.x >> 12) & 0xFu)), sc, bi));
                    wdst4[1] = vec<T, 4>(fma(float4(float((q.x >> 16) & 0xFu), float((q.x >> 20) & 0xFu), float((q.x >> 24) & 0xFu), float(q.x >> 28)), sc, bi));
                    wdst4[2] = vec<T, 4>(fma(float4(float(q.y & 0xFu), float((q.y >> 4) & 0xFu), float((q.y >> 8) & 0xFu), float((q.y >> 12) & 0xFu)), sc, bi));
                    wdst4[3] = vec<T, 4>(fma(float4(float((q.y >> 16) & 0xFu), float((q.y >> 20) & 0xFu), float((q.y >> 24) & 0xFu), float(q.y >> 28)), sc, bi));
                }
            }
        } else {
            wdst4[0] = vec<T, 4>(T(0));
            wdst4[1] = vec<T, 4>(T(0));
            wdst4[2] = vec<T, 4>(T(0));
            wdst4[3] = vec<T, 4>(T(0));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, ct_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(
        C_buf, dextents<int, 2>{32, BM}, array<int, 2>{1, 32});
    ct_c.store(C.template slice<32, BM>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint v_col = v0 + lane;
    const bool col_valid = (v_col < vocab) && (!MASK || !SUPPRESS[v_col]);
    for (uint r = sg; r < M; r += 4u) {
        float lv = col_valid ? C_buf[r * 32u + lane] : -INFINITY;
        int li = col_valid ? int(v_col) : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(lv, off);
            const int oi = simd_shuffle_xor(li, off);
            const bool o_nan = (ov != ov);
            const bool l_nan = (lv != lv);
            if (o_nan ? (!l_nan || oi < li) : (!l_nan && (ov > lv || (ov == lv && oi < li)))) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == 0u) {
            const float cur_v = best_v[r];
            const int cur_i = best_i[r];
            const bool l_nan = (lv != lv);
            const bool c_nan = (cur_v != cur_v);
            if (l_nan ? (!c_nan || li < cur_i) : (!c_nan && (lv > cur_v || (lv == cur_v && li < cur_i)))) {
                best_v[r] = lv;
                best_i[r] = li;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid < M) {
    PART_VAL[size_t(tid) * size_t(groups) + tgid] = best_v[tid];
    PART_IDX[size_t(tid) * size_t(groups) + tgid] = best_i[tid];
}
