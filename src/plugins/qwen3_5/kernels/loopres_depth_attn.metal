uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint row = threadgroup_position_in_grid.y;
uint h = threadgroup_position_in_grid.z;

uint K = uint(V_shape[0]);
uint N = uint(Q_shape[0]);
uint H = uint(Q_shape[1]);
uint DH = uint(Q_shape[2]);

size_t nh_stride = size_t(H) * size_t(DH);
size_t v_k_stride = size_t(N) * nh_stride;
size_t row_h_off = size_t(row) * nh_stride + size_t(h) * size_t(DH);
size_t h_off = size_t(h) * size_t(DH);
float scale = metal::precise::rsqrt(float(DH));

threadgroup float sg_sum[4];
threadgroup float probs[128];

float q_reg[8];
float nk_reg[8];
if (DH <= 1024u) {
    uint idx = 0u;
    for (uint d = tid; d < DH; d += 128u, ++idx) {
        q_reg[idx] = float(Q[row_h_off + d]);
        nk_reg[idx] = float(NK_SCALE[h_off + d]);
    }
}

for (uint j = 0u; j < K; ++j) {
    float inv = float(INV_RMS[size_t(j) * size_t(N) + size_t(row)]);
    size_t vj_off = size_t(j) * v_k_stride + row_h_off;
    size_t kl_off = size_t(j) * nh_stride + h_off;
    float dot = 0.0f;
    if (DH <= 1024u) {
        uint idx = 0u;
        for (uint d = tid; d < DH; d += 128u, ++idx) {
            float vn = float(V[vj_off + d]) * inv * nk_reg[idx];
            dot += q_reg[idx] * (vn + float(K_LOOP[kl_off + d]));
        }
    } else {
        for (uint d = tid; d < DH; d += 128u) {
            float vn = float(V[vj_off + d]) * inv * float(NK_SCALE[h_off + d]);
            dot += float(Q[row_h_off + d]) * (vn + float(K_LOOP[kl_off + d]));
        }
    }
    float s = simd_sum(dot);
    if (lane == 0u) sg_sum[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3];
        probs[j] = total * scale + float(REL_BIAS[size_t(h) * size_t(K) + size_t(j)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid == 0u) {
    float m = probs[0];
    for (uint j = 1u; j < K; ++j) {
        float x = probs[j];
        if (isnan(x) || (!isnan(m) && x > m)) m = x;
    }
    float sum_e = 0.0f;
    for (uint j = 0u; j < K; ++j) {
        float e = metal::precise::exp(probs[j] - m);
        probs[j] = e;
        sum_e += e;
    }
    for (uint j = 0u; j < K; ++j) {
        probs[j] = probs[j] / sum_e;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint d = tid; d < DH; d += 128u) {
    float acc = 0.0f;
    for (uint j = 0u; j < K; ++j) {
        acc += probs[j] * float(V[size_t(j) * v_k_stride + row_h_off + d]);
    }
    OUT[row_h_off + d] = T(acc);
}
