// Stage-2 reduction for fused LM-head argmax: reduces PART_VAL/PART_IDX [M, GROUPS] -> OUT [M] i32.
// grid (256, M, 1), threadgroup (256, 1, 1).
#define LHA_BETTER(v, i, bv, bi) (((v) != (v)) ? (((bv) == (bv)) || ((i) < (bi))) : (((bv) == (bv)) && ((v) > (bv) || ((v) == (bv) && (i) < (bi)))))

const uint tid = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint groups = uint(PARAMS[0]);

float bv = -INFINITY;
int bi = 0;

const size_t base = size_t(row) * size_t(groups);
for (uint g = tid; g < groups; g += 256u) {
    const float v = PART_VAL[base + g];
    const int idx = PART_IDX[base + g];
    if (LHA_BETTER(v, idx, bv, bi)) { bv = v; bi = idx; }
}

for (uint off = 16u; off > 0u; off >>= 1) {
    const float ov = simd_shuffle_xor(bv, off);
    const int oi = simd_shuffle_xor(bi, off);
    if (LHA_BETTER(ov, oi, bv, bi)) { bv = ov; bi = oi; }
}

threadgroup float sh_v[8];
threadgroup int sh_i[8];
if (lane == 0u) { sh_v[sg] = bv; sh_i[sg] = bi; }
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    bv = sh_v[0];
    bi = sh_i[0];
    for (uint s = 1u; s < 8u; ++s) {
        if (LHA_BETTER(sh_v[s], sh_i[s], bv, bi)) { bv = sh_v[s]; bi = sh_i[s]; }
    }
    OUT[row] = bi;
}
