uint row = threadgroup_position_in_grid.y;
uint tid = thread_position_in_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint D = uint(X_shape[X_ndim - 1]);
size_t base = size_t(row) * size_t(D);

float acc = 0.0f;
for (uint d = tid; d < D; d += 256u) {
    float v = float(X[base + d]);
    acc += v * v;
}

threadgroup float sg_sum[8];
float s = simd_sum(acc);
if (lane == 0u) sg_sum[sg] = s;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    float total = 0.0f;
    for (uint i = 0u; i < 8u; ++i) total += sg_sum[i];
    OUT[row] = metal::precise::rsqrt(total / float(D) + float(EPS[0]));
}
