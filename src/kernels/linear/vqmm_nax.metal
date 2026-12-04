using namespace metal;
using namespace mpp::tensor_ops;

constexpr int BM = BMT;
constexpr int BN = 32;
constexpr int BK = 32;
constexpr int NSG = NSGC;
static_assert(NSG == 4 || NSG == 8, "unsupported NSG");
constexpr int K = KCONST;
constexpr int K_bytes = K * BITS / 8;
constexpr int K_by_gs = K / GS;
constexpr int K_chunk = K / NSG;

uint tid = thread_position_in_threadgroup.x;
uint sg_id = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint tg_n = threadgroup_position_in_grid.y;
int N = int(N_size);
int n0 = int(tg_n) * BN;
int k_begin = int(sg_id) * K_chunk;
int k_end = k_begin + K_chunk;

union Smem {
    T B_tile[NSG][BK * BN];
    float partial[NSG][BM * BN];
};
threadgroup Smem smem;

constexpr auto desc = matmul2d_descriptor(
    BM,
    BN,
    BK,
    false,
    false,
    false,
    matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;

tensor<device T, dextents<int, 2>, tensor_inline> A(
    (device T*)x,
    dextents<int, 2>{K, MREAL},
    array<int, 2>{1, K});
tensor<threadgroup T, dextents<int, 2>, tensor_inline> B(
    smem.B_tile[sg_id],
    dextents<int, 2>{BN, BK},
    array<int, 2>{1, BN});
tensor<threadgroup float, dextents<int, 2>, tensor_inline> C(
    smem.partial[sg_id],
    dextents<int, 2>{BN, BM},
    array<int, 2>{1, BN});

auto ct_c = op.template get_destination_cooperative_tensor<
    tensor<device T, extents<int, BK, BM>, tensor_inline>,
    tensor<threadgroup T, extents<int, BN, BK>, tensor_inline>,
    float>();
_Pragma("unroll")
for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
    ct_c[i] = 0.0f;
}

int n_global = n0 + int(lane);
for (int k0 = k_begin; k0 < k_end; k0 += BK) {
    const device uchar* wp =
        ((const device uchar*)w_q) + n_global * K_bytes + (k0 * BITS) / 8;
    float scale = float(scales[n_global * K_by_gs + (k0 / GS)]);
    float bias = float(biases[n_global * K_by_gs + (k0 / GS)]);

    if constexpr (BITS == 4) {
        const uint4 w0 = ((const device uint4*)wp)[0];
        const uint ws[4] = { w0.x, w0.y, w0.z, w0.w };
        _Pragma("unroll")
        for (int pack = 0; pack < 4; ++pack) {
            const uint p = ws[pack];
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                const uint q = (p >> (ki * 4)) & 0xFu;
                smem.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
                    T(fma(float(q), scale, bias));
            }
        }
    } else if constexpr (BITS == 5) {
        _Pragma("unroll")
        for (int pack = 0; pack < 4; ++pack) {
            ulong p =
                ulong(wp[pack * 5 + 0]) |
                (ulong(wp[pack * 5 + 1]) << 8) |
                (ulong(wp[pack * 5 + 2]) << 16) |
                (ulong(wp[pack * 5 + 3]) << 24) |
                (ulong(wp[pack * 5 + 4]) << 32);
            _Pragma("unroll")
            for (int ki = 0; ki < 8; ++ki) {
                uint32_t q = uint32_t((p >> (ki * 5)) & 0x1Ful);
                smem.B_tile[sg_id][(pack * 8 + ki) * BN + int(lane)] =
                    T(fma(float(q), scale, bias));
            }
        }
    } else if constexpr (BITS == 6) {
        _Pragma("unroll")
        for (int pack = 0; pack < 8; ++pack) {
            uint32_t p =
                uint32_t(wp[pack * 3 + 0]) |
                (uint32_t(wp[pack * 3 + 1]) << 8) |
                (uint32_t(wp[pack * 3 + 2]) << 16);
            _Pragma("unroll")
            for (int ki = 0; ki < 4; ++ki) {
                uint32_t q = (p >> (ki * 6)) & 0x3Fu;
                smem.B_tile[sg_id][(pack * 4 + ki) * BN + int(lane)] =
                    T(fma(float(q), scale, bias));
            }
        }
    } else {
        static_assert(BITS == 8, "unsupported NAX affine width");
        const uint4 w0 = ((const device uint4*)wp)[0];
        const uint4 w1 = ((const device uint4*)wp)[1];
        const uint ws[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
        _Pragma("unroll")
        for (int g = 0; g < 8; ++g) {
            const uint p = ws[g];
            smem.B_tile[sg_id][(g * 4 + 0) * BN + int(lane)] = T(fma(float( p        & 0xFFu), scale, bias));
            smem.B_tile[sg_id][(g * 4 + 1) * BN + int(lane)] = T(fma(float((p >>  8) & 0xFFu), scale, bias));
            smem.B_tile[sg_id][(g * 4 + 2) * BN + int(lane)] = T(fma(float((p >> 16) & 0xFFu), scale, bias));
            smem.B_tile[sg_id][(g * 4 + 3) * BN + int(lane)] = T(fma(float((p >> 24) & 0xFFu), scale, bias));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    auto tB = B.template slice<BN, BK>(0, 0);
    if constexpr (MREAL == BM) {
        auto tA = A.template slice<BK, BM>(k0, 0);
        op.run(tA, tB, ct_c);
    } else {
        auto tA = A.slice(k0, 0);
        op.run(tA, tB, ct_c);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

threadgroup_barrier(mem_flags::mem_threadgroup);
auto tC = C.template slice<BN, BM>(0, 0);
ct_c.store(tC);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int off = int(tid); off < MREAL * BN; off += NSG * 32) {
    float acc = (smem.partial[0][off] + smem.partial[1][off]) +
                (smem.partial[2][off] + smem.partial[3][off]);
    if constexpr (NSG == 8) {
        acc += (smem.partial[4][off] + smem.partial[5][off]) +
               (smem.partial[6][off] + smem.partial[7][off]);
    }
    int row = off / BN;
    int col = off - row * BN;
    y[row * N + n0 + col] = T(acc);
}