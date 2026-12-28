// Fused LM-head projection + Stage-1 per-threadgroup argmax over M <= MB (1..16) hidden rows.
// Reads W [V_pad, H] once across all M rows without materializing [M, V] logits.
// QUANT == 0: dense BF16/FP16 W [V_pad, H]; QUANT == 1: affine 4/8-bit W [V_pad, H*BITS/32], SC/BI [V_pad, H/GS].
// MASK == 1: skips suppressed vocab rows (SUPPRESS[v] != 0).
// grid (256 * GROUPS, 1, 1), threadgroup (256, 1, 1); outputs PART_VAL [M, GROUPS] f32, PART_IDX [M, GROUPS] i32.
const uint tid = thread_position_in_threadgroup.x;
const uint tgid = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const uint M = X_shape[0];
const uint H = X_shape[1];
const uint vocab = uint(PARAMS[0]);
const uint groups = uint(PARAMS[1]);

threadgroup float sh_bv[8 * MB];
threadgroup int sh_bi[8 * MB];

if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint r = 0; r < uint(MB); ++r) {
        sh_bv[sg * uint(MB) + r] = -INFINITY;
        sh_bi[sg * uint(MB) + r] = 0;
    }
}

const uint w_stride = (QUANT == 1) ? ((H * uint(BITS)) >> 5) : H;
const uint s_stride = (QUANT == 1) ? (H / uint(GS)) : 1u;

const uint v_per_tg = ((vocab + groups - 1u) / groups + 7u) & ~7u;
const uint v_start = tgid * v_per_tg;
const uint v_end = min(vocab, v_start + v_per_tg);

for (uint v = v_start + sg; v < v_end; v += 8u) {
    if constexpr (MASK == 1) {
        if (SUPPRESS[v]) continue;
    }

    float acc[MB];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < uint(MB); ++r) acc[r] = 0.0f;

    for (uint k = lane * 16u; k < H; k += 512u) {
        float4 w0, w1, w2, w3;
        if constexpr (QUANT == 0) {
            const device vec<T, 4>* wp = (const device vec<T, 4>*)(W + size_t(v) * size_t(w_stride) + k);
            w0 = float4(wp[0]);
            w1 = float4(wp[1]);
            w2 = float4(wp[2]);
            w3 = float4(wp[3]);
        } else {
            const uint g = k / uint(GS);
            const size_t s_off = size_t(v) * size_t(s_stride) + size_t(g);
            const float sc = float(SC[s_off]);
            const float bi = float(BI[s_off]);
            if constexpr (BITS == 8) {
                const uint4 q = *(const device uint4*)(W + size_t(v) * size_t(w_stride) + (k >> 2));
                w0 = fma(float4(float(q.x & 0xFFu), float((q.x >> 8) & 0xFFu), float((q.x >> 16) & 0xFFu), float(q.x >> 24)), sc, bi);
                w1 = fma(float4(float(q.y & 0xFFu), float((q.y >> 8) & 0xFFu), float((q.y >> 16) & 0xFFu), float(q.y >> 24)), sc, bi);
                w2 = fma(float4(float(q.z & 0xFFu), float((q.z >> 8) & 0xFFu), float((q.z >> 16) & 0xFFu), float(q.z >> 24)), sc, bi);
                w3 = fma(float4(float(q.w & 0xFFu), float((q.w >> 8) & 0xFFu), float((q.w >> 16) & 0xFFu), float(q.w >> 24)), sc, bi);
            } else {
                const uint2 q = *(const device uint2*)(W + size_t(v) * size_t(w_stride) + (k >> 3));
                w0 = fma(float4(float(q.x & 0xFu), float((q.x >> 4) & 0xFu), float((q.x >> 8) & 0xFu), float((q.x >> 12) & 0xFu)), sc, bi);
                w1 = fma(float4(float((q.x >> 16) & 0xFu), float((q.x >> 20) & 0xFu), float((q.x >> 24) & 0xFu), float(q.x >> 28)), sc, bi);
                w2 = fma(float4(float(q.y & 0xFu), float((q.y >> 4) & 0xFu), float((q.y >> 8) & 0xFu), float((q.y >> 12) & 0xFu)), sc, bi);
                w3 = fma(float4(float((q.y >> 16) & 0xFu), float((q.y >> 20) & 0xFu), float((q.y >> 24) & 0xFu), float(q.y >> 28)), sc, bi);
            }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0; r < uint(MB); ++r) {
            if (r < M) {
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(X + size_t(r) * size_t(H) + k);
                acc[r] += dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1) + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < uint(MB); ++r) {
        if (r < M) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u) {
                const uint off = sg * uint(MB) + r;
                const float cur_v = sh_bv[off];
                const int cur_i = sh_bi[off];
                const bool val_nan = (val != val);
                const bool cur_nan = (cur_v != cur_v);
                if (val_nan ? (!cur_nan || int(v) < cur_i) : (!cur_nan && (val > cur_v || (val == cur_v && int(v) < cur_i)))) {
                    sh_bv[off] = val;
                    sh_bi[off] = int(v);
                }
            }
        }
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < M) {
    float bv = sh_bv[tid];
    int bi = sh_bi[tid];
    for (uint s = 1u; s < 8u; ++s) {
        const float v = sh_bv[s * uint(MB) + tid];
        const int idx = sh_bi[s * uint(MB) + tid];
        const bool v_nan = (v != v);
        const bool b_nan = (bv != bv);
        if (v_nan ? (!b_nan || idx < bi) : (!b_nan && (v > bv || (v == bv && idx < bi)))) {
            bv = v;
            bi = idx;
        }
    }
    PART_VAL[size_t(tid) * size_t(groups) + tgid] = bv;
    PART_IDX[size_t(tid) * size_t(groups) + tgid] = bi;
}
