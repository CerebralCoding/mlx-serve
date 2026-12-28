//! Fused LM-head projection + greedy argmax over M = 1..16 hidden rows without materializing `[M, V]` logits.
//! Supports dense BF16/FP16 (`[V_pad, H]`, SIMT + NAX cooperative-tensor) and affine 4/8-bit (`group_size` 32/64/128),
//! with inline vocab trim and optional token suppression mask (`SUPPRESS[v]`). Strictly monotonic transforms (such as
//! tanh logit softcap) leave argmax invariant, so greedy decode/verify callers can fuse straight to token IDs.

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const device = @import("../../../mlx/device.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;

pub const STAGE1_SOURCE = kernelSource("kernels/linear/lm_head_argmax.metal");
pub const STAGE1_NAX_SOURCE = kernelSource("kernels/linear/lm_head_argmax_nax.metal");
pub const STAGE1_NAX_HEADER = kernelSource("kernels/common/mpp_tensor_ops.metal");
pub const STAGE2_SOURCE = kernelSource("kernels/linear/lm_head_argmax_stage2.metal");

pub const max_rows: c_int = 16;
pub const max_groups: c_int = 512;

pub fn groupsFor(vocab: c_int, align_v: c_int) c_int {
    return @max(@as(c_int, 1), @min(max_groups, @divTrunc(vocab + align_v - 1, align_v)));
}

pub fn rowBucket(m: c_int, nax: bool) c_int {
    if (nax) return if (m <= 8) 8 else 16;
    return if (m <= 1) 1 else if (m <= 4) 4 else if (m <= 8) 8 else 16;
}

const Stage1Key = struct { m: c_int, groups: c_int, dtype: mlx.mlx_dtype, quant: bool, bits: u32, gs: u32, mask: bool, mb: c_int, nax: bool };
const Stage2Key = struct { m: c_int };

pub var stage1_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var stage1_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var stage2_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var stage1_cfgs = KernelCfgCache(Stage1Key, 1, 24){};
pub var stage2_cfgs = KernelCfgCache(Stage2Key, 1, 16){};

fn compileKernel(
    slot: *?mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    src: [*:0]const u8,
    hdr: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, hdr, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn applyKernel(
    g: *ops.Graph,
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    ins: []const mlx.mlx_array,
    comptime n_out: usize,
) ![n_out]ops.Array {
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, g.s));
    var out: [n_out]ops.Array = undefined;
    inline for (0..n_out) |i| {
        var raw = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&raw, ov, i));
        out[i] = try g.adopt(raw);
    }
    return out;
}

fn buildStage1Config(key: Stage1Key) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const pshape = [_]c_int{ key.m, key.groups };
    const tg: c_int = if (key.nax) 128 else 256;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pshape, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &pshape, 2, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg * key.groups, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", key.dtype));
    if (!key.nax) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "QUANT", @intFromBool(key.quant)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(key.bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(key.gs)));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MASK", @intFromBool(key.mask)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, if (key.nax) "BM" else "MB", key.mb));
    return cfg;
}

fn buildStage2Config(key: Stage2Key) !mlx.mlx_fast_metal_kernel_config {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const oshape = [_]c_int{key.m};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &oshape, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, key.m, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    return cfg;
}

const Validated = struct { m: c_int, h: c_int, dt: mlx.mlx_dtype, quant: bool, bits: u32, gs: u32 };

fn validate(s: mlx.mlx_stream, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, bits: u32, gs: u32, vocab: c_int, suppress_mask: mlx.mlx_array) ?Validated {
    if (!mlx.streamIsGpu(s) or !mlx.metalKernelsAvailable() or vocab <= 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const xsh = mlx.getShape(x);
    if (xsh.len < 1 or xsh.len > 4) return null;
    const h = xsh[xsh.len - 1];
    if (h <= 0 or @rem(h, 32) != 0) return null;
    var m: c_int = 1;
    for (xsh[0 .. xsh.len - 1]) |d| m *= d;
    if (m < 1 or m > max_rows) return null;

    const wsh = mlx.getShape(w);
    if (wsh.len != 2 or wsh[0] < vocab) return null;
    if (suppress_mask.ctx != null) {
        if (mlx.mlx_array_dtype(suppress_mask) != .bool_ or mlx.mlx_array_size(suppress_mask) < @as(usize, @intCast(vocab))) return null;
    }

    const quant = sc.ctx != null;
    if (!quant) {
        if (mlx.mlx_array_dtype(w) != dt or wsh[1] != h) return null;
        return .{ .m = m, .h = h, .dt = dt, .quant = false, .bits = 16, .gs = 32 };
    }
    if (bi.ctx == null or (bits != 4 and bits != 8) or (gs != 32 and gs != 64 and gs != 128)) return null;
    if (@rem(h, @as(c_int, @intCast(gs))) != 0 or mlx.mlx_array_dtype(w) != .uint32) return null;
    if (mlx.mlx_array_dtype(sc) != dt or mlx.mlx_array_dtype(bi) != dt) return null;
    if (@as(i64, wsh[1]) * 32 != @as(i64, h) * @as(i64, bits)) return null;
    const ssh = mlx.getShape(sc);
    const bsh = mlx.getShape(bi);
    const expected_groups = @divExact(h, @as(c_int, @intCast(gs)));
    if (ssh.len != 2 or bsh.len != 2 or ssh[0] != wsh[0] or bsh[0] != wsh[0] or ssh[1] != expected_groups or bsh[1] != expected_groups) return null;
    return .{ .m = m, .h = h, .dt = dt, .quant = true, .bits = bits, .gs = gs };
}

fn launchArgmax(g: *ops.Graph, x: ops.Array, w: ops.Array, sc: ops.Array, bi: ops.Array, bits: u32, gs: u32, vocab: c_int, suppress_mask: ops.Array) !?ops.Array {
    const v = validate(g.s, x, w, sc, bi, bits, gs, vocab, suppress_mask) orelse return null;
    // On NAX Macs, MLX's steel_qmm_nax + vsample beats fused affine argmax from M >= 3; dense BF16/FP16 wins across M = 1..16.
    const nax_hw = device.naxAvailable();
    if (v.quant and ((nax_hw and v.m > 2) or (!nax_hw and v.m > 4))) return null;
    const x2 = try g.reshape(x, &.{ v.m, v.h });
    const use_nax = nax_hw and !v.quant and v.m >= 4 and @rem(v.h, 64) == 0;
    const groups = groupsFor(vocab, if (use_nax) 32 else 8);
    const has_mask = suppress_mask.ctx != null;
    const mask_arr = if (has_mask) suppress_mask else try g.zeros(&.{1}, .bool_);
    const p1 = try g.fromSlice(i32, &.{ vocab, groups }, &.{2});

    const k1 = Stage1Key{ .m = v.m, .groups = groups, .dtype = v.dt, .quant = v.quant, .bits = v.bits, .gs = v.gs, .mask = has_mask, .mb = rowBucket(v.m, use_nax), .nax = use_nax };
    const cfg1 = if (stage1_cfgs.get(k1)) |hit| hit[0] else blk: {
        const c = try buildStage1Config(k1);
        stage1_cfgs.put(k1, .{c});
        break :blk c;
    };

    const s1_outs = if (use_nax) blk: {
        const k = try compileKernel(&stage1_nax_kernel, "msv_lm_head_argmax_nax", &.{ "X", "W", "SUPPRESS", "PARAMS" }, &.{ "PART_VAL", "PART_IDX" }, STAGE1_NAX_SOURCE, STAGE1_NAX_HEADER);
        break :blk try applyKernel(g, k, cfg1, &.{ x2, w, mask_arr, p1 }, 2);
    } else blk: {
        const k = try compileKernel(&stage1_kernel, "msv_lm_head_argmax", &.{ "X", "W", "SC", "BI", "SUPPRESS", "PARAMS" }, &.{ "PART_VAL", "PART_IDX" }, STAGE1_SOURCE, "");
        break :blk try applyKernel(g, k, cfg1, &.{ x2, w, if (v.quant) sc else w, if (v.quant) bi else w, mask_arr, p1 }, 2);
    };

    const k2 = Stage2Key{ .m = v.m };
    const cfg2 = if (stage2_cfgs.get(k2)) |hit| hit[0] else blk: {
        const c = try buildStage2Config(k2);
        stage2_cfgs.put(k2, .{c});
        break :blk c;
    };
    const k2_fn = try compileKernel(&stage2_kernel, "msv_lm_head_argmax_stage2", &.{ "PART_VAL", "PART_IDX", "PARAMS" }, &.{"OUT"}, STAGE2_SOURCE, "");
    const p2 = try g.fromSlice(i32, &.{groups}, &.{1});
    return (try applyKernel(g, k2_fn, cfg2, &.{ s1_outs[0], s1_outs[1], p2 }, 1))[0];
}

/// Fused dense BF16/FP16 LM-head (`w [V_pad, H]`) + greedy argmax -> `[m]` int32. Returns null when unsupported.
pub fn argmaxDense(g: *ops.Graph, x: ops.Array, w: ops.Array, vocab: c_int, suppress_mask: ops.Array) !?ops.Array {
    return launchArgmax(g, x, w, .{}, .{}, 16, 32, vocab, suppress_mask);
}

/// Fused affine 4/8-bit LM-head + greedy argmax -> `[m]` int32. Returns null when unsupported.
pub fn argmaxAffine(g: *ops.Graph, x: ops.Array, w: ops.Array, sc: ops.Array, bi: ops.Array, bits: u32, gs: u32, vocab: c_int, suppress_mask: ops.Array) !?ops.Array {
    return launchArgmax(g, x, w, sc, bi, bits, gs, vocab, suppress_mask);
}

// ── tests ──

const testing = std.testing;

fn randMat(g: *ops.Graph, shape: []const c_int, dt: ops.Dtype, seed: u64, scale: f32) !ops.Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    var prng = std.Random.DefaultPrng.init(seed);
    for (buf) |*v| v.* = (prng.random().float(f32) * 2.0 - 1.0) * scale;
    return g.astype(try g.fromSlice(f32, buf, shape), dt);
}

fn refArgmax(g: *ops.Graph, logits: ops.Array, vocab: c_int, suppress_mask: ops.Array) !ops.Array {
    var l = try g.astype(try g.sliceAxis(logits, 1, 0, vocab), .float32);
    if (suppress_mask.ctx != null) l = try g.where(try g.sliceAxis(suppress_mask, 0, 0, vocab), try g.scalar(-std.math.inf(f32), .float32), l);
    return g.astype(try g.argmax(l, 1, false), .int32);
}

fn expectSameIds(ref_ids: ops.Array, got_ids: ops.Array, m: c_int, vocab: c_int) !void {
    try ops.evalMany(&.{ ref_ids, got_ids });
    const rd = mlx.mlx_array_data_int32(ref_ids).?;
    const gd = mlx.mlx_array_data_int32(got_ids).?;
    for (0..@intCast(m)) |r| {
        try testing.expect(gd[r] >= 0 and gd[r] < vocab);
        try testing.expectEqual(rd[r], gd[r]);
    }
}

// Bar: fused lm_head_argmax matches exact projection + vocab trim + suppress_mask + argmax across dense BF16/FP16
// and affine 4/8-bit (g32/64/128) for M = 1, 4, 8, 16, including padded vocab tails, suppressed peaks, and ties.
test "lm_head_argmax: dense BF16/FP16 and affine 4/8-bit parity, vocab trim, suppress mask, and ties" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();

    const v_pad: c_int = 4128;
    const vocab: c_int = 4093;
    const h: c_int = 256;

    for ([_]ops.Dtype{ .bfloat16, .float16 }) |dt| {
        const w_buf = try testing.allocator.alloc(f32, @intCast(v_pad * h));
        defer testing.allocator.free(w_buf);
        var prng = std.Random.DefaultPrng.init(if (dt == .bfloat16) 0xA11CE else 0xB0B0);
        for (w_buf) |*v| v.* = (prng.random().float(f32) * 2.0 - 1.0) * 0.25;
        for (0..@intCast(h)) |k| w_buf[@as(usize, @intCast(vocab + 3)) * @as(usize, @intCast(h)) + k] = 10.0;
        const w = try g.astype(try g.fromSlice(f32, w_buf, &.{ v_pad, h }), dt);

        for ([_]c_int{ 1, 4, 8, 16 }) |m| {
            const x = try randMat(&g, &.{ 1, m, h }, dt, 0x100 + @as(u64, @intCast(m)), 0.8);
            const ref_logits = try g.matmul(try g.reshape(x, &.{ m, h }), try g.transpose(w, &.{ 1, 0 }));
            const ref_ids = try refArgmax(&g, ref_logits, vocab, .{});
            const got_ids = (try argmaxDense(&g, x, w, vocab, .{})) orelse return error.UnexpectedNull;
            try expectSameIds(ref_ids, got_ids, m, vocab);

            const mask_buf = try testing.allocator.alloc(bool, @intCast(v_pad));
            defer testing.allocator.free(mask_buf);
            @memset(mask_buf, false);
            const win0 = mlx.mlx_array_data_int32(ref_ids).?[0];
            mask_buf[@intCast(win0)] = true;
            const mask = try g.fromSlice(bool, mask_buf, &.{v_pad});
            const got_m = (try argmaxDense(&g, x, w, vocab, mask)) orelse return error.UnexpectedNull;
            try expectSameIds(try refArgmax(&g, ref_logits, vocab, mask), got_m, m, vocab);
            try testing.expect(mlx.mlx_array_data_int32(got_m).?[0] != win0);
        }
    }

    for ([_]struct { bits: u32, gs: u32, m: c_int, dt: ops.Dtype }{
        .{ .bits = 8, .gs = 64, .m = 1, .dt = .bfloat16 }, .{ .bits = 8, .gs = 32, .m = 2, .dt = .bfloat16 },
        .{ .bits = 8, .gs = 128, .m = 2, .dt = .float16 }, .{ .bits = 4, .gs = 64, .m = 1, .dt = .bfloat16 },
        .{ .bits = 4, .gs = 32, .m = 2, .dt = .bfloat16 }, .{ .bits = 4, .gs = 128, .m = 2, .dt = .float16 },
    }, 0..) |tc, ci| {
        const raw_w = try randMat(&g, &.{ v_pad, h }, tc.dt, 0x3000 + ci * 17, 0.4);
        var parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        try mlx.check(mlx.mlx_quantize(&parts, raw_w, mlx.mlx_optional_int.some(@intCast(tc.gs)), mlx.mlx_optional_int.some(@intCast(tc.bits)), "affine", .{}, g.s));
        var qa: [3]ops.Array = undefined;
        for (0..3) |i| {
            var raw = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&raw, parts, i));
            qa[i] = try g.adopt(raw);
        }
        const x = try randMat(&g, &.{ tc.m, h }, tc.dt, 0x4000 + ci * 19, 1.0);
        const ref_logits = try g.call(mlx.mlx_quantized_matmul, .{ x, qa[0], qa[1], qa[2], true, mlx.mlx_optional_int.some(@intCast(tc.gs)), mlx.mlx_optional_int.some(@intCast(tc.bits)), @as([*:0]const u8, "affine") });
        const got_ids = (try argmaxAffine(&g, x, qa[0], qa[1], qa[2], tc.bits, tc.gs, vocab, .{})) orelse return error.UnexpectedNull;
        try expectSameIds(try refArgmax(&g, ref_logits, vocab, .{}), got_ids, tc.m, vocab);
    }

    const w_zero = try g.zeros(&.{ 64, 64 }, .bfloat16);
    const x_one = try g.ones(&.{ 2, 64 }, .bfloat16);
    const tie0 = (try argmaxDense(&g, x_one, w_zero, 64, .{})) orelse return error.UnexpectedNull;
    var mb: [64]bool = @splat(false);
    mb[0] = true;
    const tie1 = (try argmaxDense(&g, x_one, w_zero, 64, try g.fromSlice(bool, &mb, &.{64}))) orelse return error.UnexpectedNull;
    try ops.evalMany(&.{ tie0, tie1 });
    try testing.expectEqualSlices(i32, &.{ 0, 0 }, mlx.mlx_array_data_int32(tie0).?[0..2]);
    try testing.expectEqualSlices(i32, &.{ 1, 1 }, mlx.mlx_array_data_int32(tie1).?[0..2]);
}

// Bar: KernelCfgCache reuses built configs on repeat keys (`builds` unchanged), increments by 1 on new keys, and stays flat on repeats.
test "lm_head_argmax: config cache reuses entries across repeated launches" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const w = try g.zeros(&.{ 128, 64 }, .bfloat16);
    const x1 = try g.ones(&.{ 1, 64 }, .bfloat16);
    const x3 = try g.ones(&.{ 3, 64 }, .bfloat16);

    try ops.eval((try argmaxDense(&g, x1, w, 128, .{})) orelse return error.UnexpectedNull);
    const b1_s1 = stage1_cfgs.builds;
    const b1_s2 = stage2_cfgs.builds;
    try ops.eval((try argmaxDense(&g, x1, w, 128, .{})) orelse return error.UnexpectedNull);
    try testing.expectEqual(b1_s1, stage1_cfgs.builds);
    try testing.expectEqual(b1_s2, stage2_cfgs.builds);
    try ops.eval((try argmaxDense(&g, x3, w, 128, .{})) orelse return error.UnexpectedNull);
    try testing.expectEqual(b1_s1 + 1, stage1_cfgs.builds);
    try testing.expectEqual(b1_s2 + 1, stage2_cfgs.builds);
    try ops.evalMany(&.{ (try argmaxDense(&g, x1, w, 128, .{})) orelse return error.UnexpectedNull, (try argmaxDense(&g, x3, w, 128, .{})) orelse return error.UnexpectedNull });
    try testing.expectEqual(b1_s1 + 1, stage1_cfgs.builds);
    try testing.expectEqual(b1_s2 + 1, stage2_cfgs.builds);
}
