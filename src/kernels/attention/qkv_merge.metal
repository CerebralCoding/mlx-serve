const uint e = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const auto mr = m_in + (long)row * NS;
const auto lr = l_in + (long)row * NS;
float s_self = -1e30f;
threadgroup float sg_buf[HAS_SELF ? 32 : 1];
if constexpr (HAS_SELF) {
  const uint kv_row = row / GQA;
  const float sg_sum = simd_sum(float(q[(long)row * DV + e]) * float(ks[(long)kv_row * DV + e]));
  if (thread_index_in_simdgroup == 0) sg_buf[simdgroup_index_in_threadgroup] = sg_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dot = 0.0f;
  const uint nsg = (DV + 31u) / 32u;
  for (uint s = 0; s < nsg; ++s) dot += sg_buf[s];
  s_self = dot * scl[0] + float(bs[row]);
}
float M = -1e30f;
for (int i = 0; i < NS; ++i) M = max(M, mr[i]);
// A sink is one more key of zero value: its logit joins the max and the denominator, not the sum.
const float sk = HAS_SINK ? float(sink[row]) : 0.0f;
if (HAS_SINK) M = max(M, sk);
if constexpr (HAS_SELF) M = max(M, s_self);
float L = HAS_SINK ? metal::exp(sk - M) : 0.0f, acc = 0.0f;
if constexpr (HAS_SELF) {
  const float ws = metal::exp(s_self - M);
  L += ws;
  acc += float(vs[(long)(row / GQA) * DV + e]) * ws;
}
const auto orow = o_in + (long)row * NS * DV + e;
for (int i = 0; i < NS; ++i) {
  const float w = metal::exp(mr[i] - M);
  L += lr[i] * w;
  acc += orow[(long)i * DV] * w;
}
out[(long)row * DV + e] = T(acc / L);
