//! Portable SIMT Metal kernels for LoopRes routing:
//! - `invRms` (`msv_loopres_inv_rms`): computes per-row FP32 `rsqrt(mean(x^2) + eps)` directly from `bf16`/`f16`/`f32`
//!   so bank key-norms never materialize `[K, N, D]` FP32 tensors.
//! - `depthAttn` (`msv_loopres_depth_attn`): fused single-dispatch FP32 multi-head depth-wise attention across all `K`
//!   bank sources with on-the-fly key normalization and exact FP32 softmax + value accumulation.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../mlx/kernel_cache.zig").KernelCfgCache;

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;

pub const INV_RMS_SOURCE = kernelSource("plugins/qwen3_5/kernels/loopres_inv_rms.metal");
pub const DEPTH_ATTN_SOURCE = kernelSource("plugins/qwen3_5/kernels/loopres_depth_attn.metal");

pub const INV_RMS_TG: c_int = 256;
pub const DEPTH_ATTN_TG: c_int = 128;
pub const MAX_K: c_int = 128;

const InvRmsKey = struct { rows: c_int, dt: mlx.mlx_dtype };
const DepthAttnKey = struct { rows: c_int, heads: c_int, head_dim: c_int, dt: mlx.mlx_dtype };

var inv_rms_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var inv_rms_cfg_cache: KernelCfgCache(InvRmsKey, 1, 8) = .{};

var depth_attn_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var depth_attn_cfg_cache: KernelCfgCache(DepthAttnKey, 1, 8) = .{};

fn supportedDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn ensureInvRmsKernel() !mlx.mlx_fast_metal_kernel {
    if (inv_rms_kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "X", "EPS" };
    const out_names = [_][*:0]const u8{"OUT"};
    const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("msv_loopres_inv_rms", in_vec, out_vec, INV_RMS_SOURCE, "", true, false);
    inv_rms_kernel = k;
    return k;
}

fn buildInvRmsCfg(key: InvRmsKey) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, INV_RMS_TG, key.rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, INV_RMS_TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", key.dt));
    const out_sh = [_]c_int{key.rows};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, out_sh.len, .float32));
    return cfg;
}

/// Computes `[N]` FP32 `rsqrt(mean(x^2, -1) + eps)` from `x` (`[N, D]` contiguous `bf16`/`f16`/`f32`).
/// Returns null on non-GPU streams or unsupported shapes/dtypes so callers fall back cleanly.
pub fn invRms(x: Array, eps: Array, s: Stream) !?Array {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!supportedDtype(dt) or mlx.mlx_array_dtype(eps) != .float32) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return null;

    const k = try ensureInvRmsKernel();
    const key: InvRmsKey = .{ .rows = sh[0], .dt = dt };
    const cfg = if (inv_rms_cfg_cache.get(key)) |hit| hit[0] else blk: {
        const built = try buildInvRmsCfg(key);
        inv_rms_cfg_cache.put(key, .{built});
        break :blk built;
    };

    const ins = [_]Array{ x, eps };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, k, in_vec, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

fn ensureDepthAttnKernel() !mlx.mlx_fast_metal_kernel {
    if (depth_attn_kernel) |k| return k;
    const in_names = [_][*:0]const u8{ "Q", "V", "INV_RMS", "NK_SCALE", "K_LOOP", "REL_BIAS" };
    const out_names = [_][*:0]const u8{"OUT"};
    const in_vec = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new("msv_loopres_depth_attn", in_vec, out_vec, DEPTH_ATTN_SOURCE, "", true, false);
    depth_attn_kernel = k;
    return k;
}

fn buildDepthAttnCfg(key: DepthAttnKey) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, DEPTH_ATTN_TG, key.rows, key.heads));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, DEPTH_ATTN_TG, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", key.dt));
    const out_sh = [_]c_int{ key.rows, key.heads, key.head_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, out_sh.len, key.dt));
    return cfg;
}

/// Fused FP32 multi-head depth-wise attention:
/// - `q`: `[N, H, D_H]` f32
/// - `v`: `[K, N, H, D_H]` `bf16`/`f16`/`f32` (`1 <= K <= 128`)
/// - `inv_rms_arr`: `[K, N]` f32
/// - `nk_scale`: `[H, D_H]` f32
/// - `k_loop`: `[K, H, D_H]` f32
/// - `rel_bias`: `[H, K]` f32
/// Returns `[N, H, D_H]` in `v`'s dtype, or null on non-GPU streams / unsupported shapes.
pub fn depthAttn(q: Array, v: Array, inv_rms_arr: Array, nk_scale: Array, k_loop: Array, rel_bias: Array, s: Stream) !?Array {
    if (!mlx.metalKernelsAvailable() or !mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(v);
    if (!supportedDtype(dt)) return null;
    if (mlx.mlx_array_dtype(q) != .float32 or mlx.mlx_array_dtype(inv_rms_arr) != .float32 or
        mlx.mlx_array_dtype(nk_scale) != .float32 or mlx.mlx_array_dtype(k_loop) != .float32 or
        mlx.mlx_array_dtype(rel_bias) != .float32) return null;

    const q_sh = mlx.getShape(q);
    const v_sh = mlx.getShape(v);
    if (q_sh.len != 3 or v_sh.len != 4) return null;
    const k_len = v_sh[0];
    const rows = q_sh[0];
    const heads = q_sh[1];
    const dh = q_sh[2];
    if (k_len <= 0 or k_len > MAX_K or rows <= 0 or heads <= 0 or dh <= 0) return null;
    if (v_sh[1] != rows or v_sh[2] != heads or v_sh[3] != dh) return null;

    const k = try ensureDepthAttnKernel();
    const key: DepthAttnKey = .{ .rows = rows, .heads = heads, .head_dim = dh, .dt = dt };
    const cfg = if (depth_attn_cfg_cache.get(key)) |hit| hit[0] else blk: {
        const built = try buildDepthAttnCfg(key);
        depth_attn_cfg_cache.put(key, .{built});
        break :blk built;
    };

    const ins = [_]Array{ q, v, inv_rms_arr, nk_scale, k_loop, rel_bias };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, k, in_vec, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, out_vec, 0));
    return out;
}

// ── tests ──

const testing = std.testing;

test "loopres kernels: config caches hit on repeat keys and increment builds once per distinct shape" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();

    const eps = try g.fromSlice(f32, &.{1e-6}, &.{1});
    const x1 = try g.ones(&.{ 97, 64 }, .bfloat16);
    const x2 = try g.ones(&.{ 101, 64 }, .bfloat16);

    _ = try g.adopt((try invRms(x1, eps, s)) orelse return error.KernelDeclined);
    const inv_b0 = inv_rms_cfg_cache.builds;
    _ = try g.adopt((try invRms(x1, eps, s)) orelse return error.KernelDeclined);
    try testing.expectEqual(inv_b0, inv_rms_cfg_cache.builds);
    _ = try g.adopt((try invRms(x2, eps, s)) orelse return error.KernelDeclined);
    try testing.expectEqual(inv_b0 + 1, inv_rms_cfg_cache.builds);
    _ = try g.adopt((try invRms(x1, eps, s)) orelse return error.KernelDeclined);
    _ = try g.adopt((try invRms(x2, eps, s)) orelse return error.KernelDeclined);
    try testing.expectEqual(inv_b0 + 1, inv_rms_cfg_cache.builds);

    // Distinct K values at the same (N, H, D_H) share one DepthAttnKey (K is read at runtime).
    const q1 = try g.ones(&.{ 97, 4, 32 }, .float32);
    const v_k3 = try g.ones(&.{ 3, 97, 4, 32 }, .bfloat16);
    const v_k5 = try g.ones(&.{ 5, 97, 4, 32 }, .bfloat16);
    const ir3 = try g.ones(&.{ 3, 97 }, .float32);
    const ir5 = try g.ones(&.{ 5, 97 }, .float32);
    const nk = try g.ones(&.{ 4, 32 }, .float32);
    const kl3 = try g.zeros(&.{ 3, 4, 32 }, .float32);
    const kl5 = try g.zeros(&.{ 5, 4, 32 }, .float32);
    const rb3 = try g.zeros(&.{ 4, 3 }, .float32);
    const rb5 = try g.zeros(&.{ 4, 5 }, .float32);

    _ = try g.adopt((try depthAttn(q1, v_k3, ir3, nk, kl3, rb3, s)) orelse return error.KernelDeclined);
    const da_b0 = depth_attn_cfg_cache.builds;
    _ = try g.adopt((try depthAttn(q1, v_k5, ir5, nk, kl5, rb5, s)) orelse return error.KernelDeclined);
    try testing.expectEqual(da_b0, depth_attn_cfg_cache.builds);

    const q2 = try g.ones(&.{ 101, 4, 32 }, .float32);
    const v2 = try g.ones(&.{ 3, 101, 4, 32 }, .bfloat16);
    const ir2 = try g.ones(&.{ 3, 101 }, .float32);
    _ = try g.adopt((try depthAttn(q2, v2, ir2, nk, kl3, rb3, s)) orelse return error.KernelDeclined);
    try testing.expectEqual(da_b0 + 1, depth_attn_cfg_cache.builds);
    _ = try g.adopt((try depthAttn(q1, v_k3, ir3, nk, kl3, rb3, s)) orelse return error.KernelDeclined);
    _ = try g.adopt((try depthAttn(q2, v2, ir2, nk, kl3, rb3, s)) orelse return error.KernelDeclined);
    try testing.expectEqual(da_b0 + 1, depth_attn_cfg_cache.builds);
}
