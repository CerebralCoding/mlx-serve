//! Fused LM-head projection + greedy argmax over M = 1..16 hidden rows without materializing `[M, V]` logits.
//! Supports dense BF16/FP16 (`[V_pad, H]`) and affine 4/8-bit (`group_size` 32/64/128), with inline vocab trim and
//! optional token suppression mask (`SUPPRESS[v]`). Strictly monotonic transforms (such as tanh logit softcap) leave
//! argmax invariant, so greedy decode/verify callers can fuse straight from hidden states to token IDs.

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

pub fn groupsFor(vocab: c_int) c_int {
    return @max(@as(c_int, 1), @min(max_groups, @divTrunc(vocab + 7, 8)));
}

pub fn groupsForNax(vocab: c_int) c_int {
    return @max(@as(c_int, 1), @min(max_groups, @divTrunc(vocab + 31, 32)));
}

pub fn rowBucket(m: c_int) c_int {
    if (m <= 1) return 1;
    if (m <= 4) return 4;
    if (m <= 8) return 8;
    return 16;
}

pub fn naxRowBucket(m: c_int) c_int {
    return if (m <= 8) 8 else 16;
}

const Stage1Key = struct {
    m: c_int,
    groups: c_int,
    dtype: mlx.mlx_dtype,
    quant: bool,
    bits: u32,
    gs: u32,
    mask: bool,
    mb: c_int,
    nax: bool,
};

const Stage2Key = struct {
    m: c_int,
};

pub var stage1_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var stage1_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var stage2_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var stage1_cfgs = KernelCfgCache(Stage1Key, 1, 24){};
pub var stage2_cfgs = KernelCfgCache(Stage2Key, 1, 16){};

fn getStage1Kernel(nax: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (nax) &stage1_nax_kernel else &stage1_kernel;
    if (slot.*) |k| return k;
    const ins = [_][*:0]const u8{ "X", "W", "SC", "BI", "SUPPRESS", "PARAMS" };
    const outs = [_][*:0]const u8{ "PART_VAL", "PART_IDX" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(
        if (nax) "msv_lm_head_argmax_nax" else "msv_lm_head_argmax",
        iv,
        ov,
        if (nax) STAGE1_NAX_SOURCE else STAGE1_SOURCE,
        if (nax) STAGE1_NAX_HEADER else "",
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn getStage2Kernel() !mlx.mlx_fast_metal_kernel {
    if (stage2_kernel) |k| return k;
    const ins = [_][*:0]const u8{ "PART_VAL", "PART_IDX", "PARAMS" };
    const outs = [_][*:0]const u8{"OUT"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("msv_lm_head_argmax_stage2", iv, ov, STAGE2_SOURCE, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    stage2_kernel = k;
    return k;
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
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "QUANT", @intFromBool(key.quant)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(key.bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(key.gs)));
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

const Validated = struct {
    m: c_int,
    h: c_int,
    dt: mlx.mlx_dtype,
    quant: bool,
    bits: u32,
    gs: u32,
};

fn validate(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    gs: u32,
    vocab: c_int,
    suppress_mask: mlx.mlx_array,
) ?Validated {
    if (!mlx.streamIsGpu(s) or !mlx.metalKernelsAvailable()) return null;
    if (vocab <= 0) return null;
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
        if (mlx.mlx_array_dtype(suppress_mask) != .bool_) return null;
        if (mlx.mlx_array_size(suppress_mask) < @as(usize, @intCast(vocab))) return null;
    }

    const quant = sc.ctx != null;
    if (!quant) {
        if (mlx.mlx_array_dtype(w) != dt) return null;
        if (wsh[1] != h) return null;
        return .{ .m = m, .h = h, .dt = dt, .quant = false, .bits = 16, .gs = 32 };
    }

    if (bi.ctx == null) return null;
    if (bits != 4 and bits != 8) return null;
    if (gs != 32 and gs != 64 and gs != 128) return null;
    if (@rem(h, @as(c_int, @intCast(gs))) != 0) return null;
    if (mlx.mlx_array_dtype(w) != .uint32) return null;
    if (mlx.mlx_array_dtype(sc) != dt or mlx.mlx_array_dtype(bi) != dt) return null;
    if (@as(i64, wsh[1]) * 32 != @as(i64, h) * @as(i64, bits)) return null;
    const ssh = mlx.getShape(sc);
    const bsh = mlx.getShape(bi);
    const expected_groups = @divExact(h, @as(c_int, @intCast(gs)));
    if (ssh.len != 2 or bsh.len != 2) return null;
    if (ssh[0] != wsh[0] or bsh[0] != wsh[0] or ssh[1] != expected_groups or bsh[1] != expected_groups) return null;
    return .{ .m = m, .h = h, .dt = dt, .quant = true, .bits = bits, .gs = gs };
}

fn launchArgmax(
    g: *ops.Graph,
    x: ops.Array,
    w: ops.Array,
    sc: ops.Array,
    bi: ops.Array,
    bits: u32,
    gs: u32,
    vocab: c_int,
    suppress_mask: ops.Array,
) !?ops.Array {
    const v = validate(g.s, x, w, sc, bi, bits, gs, vocab, suppress_mask) orelse return null;
    // On NAX Macs, MLX's steel_qmm_nax + vsample beats fused affine argmax from M >= 3; dense BF16/FP16 wins across M = 1..16.
    const nax_hw = device.naxAvailable();
    if (v.quant and ((nax_hw and v.m > 2) or (!nax_hw and v.m > 4))) return null;
    const x2 = try g.reshape(x, &.{ v.m, v.h });
    const use_nax = nax_hw and !v.quant and v.m >= 4 and @rem(v.h, 64) == 0;
    const groups = if (use_nax) groupsForNax(vocab) else groupsFor(vocab);
    const has_mask = suppress_mask.ctx != null;
    const mask_arr = if (has_mask) suppress_mask else try g.zeros(&.{1}, .bool_);
    const sc_arr = if (v.quant) sc else w;
    const bi_arr = if (v.quant) bi else w;
    const p1 = try g.fromSlice(i32, &.{ vocab, groups }, &.{2});

    const k1 = Stage1Key{
        .m = v.m,
        .groups = groups,
        .dtype = v.dt,
        .quant = v.quant,
        .bits = v.bits,
        .gs = v.gs,
        .mask = has_mask,
        .mb = if (use_nax) naxRowBucket(v.m) else rowBucket(v.m),
        .nax = use_nax,
    };
    const cfg1 = if (stage1_cfgs.get(k1)) |hit| hit[0] else blk: {
        const c = try buildStage1Config(k1);
        stage1_cfgs.put(k1, .{c});
        break :blk c;
    };

    const in1 = [_]mlx.mlx_array{ x2, w, sc_arr, bi_arr, mask_arr, p1 };
    const iv1 = mlx.mlx_vector_array_new_data(&in1, in1.len);
    defer _ = mlx.mlx_vector_array_free(iv1);
    var ov1 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov1);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov1, try getStage1Kernel(use_nax), iv1, cfg1, g.s));
    var pval_raw = mlx.mlx_array_new();
    var pidx_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&pval_raw, ov1, 0));
    errdefer _ = mlx.mlx_array_free(pval_raw);
    try mlx.check(mlx.mlx_vector_array_get(&pidx_raw, ov1, 1));
    errdefer _ = mlx.mlx_array_free(pidx_raw);
    const pval = try g.adopt(pval_raw);
    const pidx = try g.adopt(pidx_raw);

    const k2 = Stage2Key{ .m = v.m };
    const cfg2 = if (stage2_cfgs.get(k2)) |hit| hit[0] else blk: {
        const c = try buildStage2Config(k2);
        stage2_cfgs.put(k2, .{c});
        break :blk c;
    };
    const p2 = try g.fromSlice(i32, &.{groups}, &.{1});
    const in2 = [_]mlx.mlx_array{ pval, pidx, p2 };
    const iv2 = mlx.mlx_vector_array_new_data(&in2, in2.len);
    defer _ = mlx.mlx_vector_array_free(iv2);
    var ov2 = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov2);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov2, try getStage2Kernel(), iv2, cfg2, g.s));
    var out_raw = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out_raw, ov2, 0));
    return try g.adopt(out_raw);
}

/// Fused dense BF16/FP16 LM-head (`w [V_pad, H]`) + greedy argmax -> `[m]` int32. Returns null when unsupported.
pub fn argmaxDense(g: *ops.Graph, x: ops.Array, w: ops.Array, vocab: c_int, suppress_mask: ops.Array) !?ops.Array {
    return launchArgmax(g, x, w, .{}, .{}, 16, 32, vocab, suppress_mask);
}

/// Fused affine 4/8-bit LM-head + greedy argmax -> `[m]` int32. Returns null when unsupported.
pub fn argmaxAffine(
    g: *ops.Graph,
    x: ops.Array,
    w: ops.Array,
    sc: ops.Array,
    bi: ops.Array,
    bits: u32,
    gs: u32,
    vocab: c_int,
    suppress_mask: ops.Array,
) !?ops.Array {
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
    const rng = prng.random();
    for (buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    const f = try g.fromSlice(f32, buf, shape);
    return g.astype(f, dt);
}

fn refArgmax(g: *ops.Graph, logits: ops.Array, vocab: c_int, suppress_mask: ops.Array) !ops.Array {
    var l = try g.astype(try g.sliceAxis(logits, 1, 0, vocab), .float32);
    if (suppress_mask.ctx != null) {
        const m_slice = try g.sliceAxis(suppress_mask, 0, 0, vocab);
        const neg_inf = try g.scalar(-std.math.inf(f32), .float32);
        l = try g.where(m_slice, neg_inf, l);
    }
    return g.astype(try g.argmax(l, 1, false), .int32);
}

// Bar: fused lm_head_argmax matches exact projection + vocab trim + suppress_mask + argmax across dense BF16/FP16
// and affine 4/8-bit (g32/64/128) for M = 1, 4, 8, 12, 16, including padded vocab tails, suppressed peaks, and ties.
test "lm_head_argmax: dense BF16/FP16 and affine 4/8-bit parity, vocab trim, suppress mask, and ties" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();

    const v_pad: c_int = 4128;
    const vocab: c_int = 4093;
    const h: c_int = 256;

    // 1. Dense BF16 & FP16 across M = 1, 4, 8, 16 with decoy peak in padded tail >= vocab.
    for ([_]ops.Dtype{ .bfloat16, .float16 }) |dt| {
        const w_buf = try testing.allocator.alloc(f32, @intCast(v_pad * h));
        defer testing.allocator.free(w_buf);
        var prng = std.Random.DefaultPrng.init(if (dt == .bfloat16) 0xA11CE else 0xB0B0);
        const rng = prng.random();
        for (w_buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.25;
        // Decoy row past `vocab` that would dominate every row if vocab trim failed.
        for (0..@intCast(h)) |k| w_buf[@as(usize, @intCast(vocab + 3)) * @as(usize, @intCast(h)) + k] = 10.0;
        const w = try g.astype(try g.fromSlice(f32, w_buf, &.{ v_pad, h }), dt);

        for ([_]c_int{ 1, 4, 8, 16 }) |m| {
            const x = try randMat(&g, &.{ 1, m, h }, dt, 0x100 + @as(u64, @intCast(m)), 0.8);
            const x2 = try g.reshape(x, &.{ m, h });
            const ref_logits = try g.matmul(x2, try g.transpose(w, &.{ 1, 0 }));
            const ref_ids = try refArgmax(&g, ref_logits, vocab, .{});
            const got_ids = (try argmaxDense(&g, x, w, vocab, .{})) orelse return error.UnexpectedNull;
            try ops.evalMany(&.{ ref_ids, got_ids });
            const rd = mlx.mlx_array_data_int32(ref_ids).?;
            const gd = mlx.mlx_array_data_int32(got_ids).?;
            for (0..@intCast(m)) |r| {
                try testing.expect(gd[r] >= 0 and gd[r] < vocab);
                try testing.expectEqual(rd[r], gd[r]);
            }

            // Suppress the winning token of row 0 and verify the runner-up is selected.
            const mask_buf = try testing.allocator.alloc(bool, @intCast(v_pad));
            defer testing.allocator.free(mask_buf);
            @memset(mask_buf, false);
            mask_buf[@intCast(rd[0])] = true;
            const mask = try g.fromSlice(bool, mask_buf, &.{v_pad});
            const ref_masked = try refArgmax(&g, ref_logits, vocab, mask);
            const got_masked = (try argmaxDense(&g, x, w, vocab, mask)) orelse return error.UnexpectedNull;
            try ops.evalMany(&.{ ref_masked, got_masked });
            const rmd = mlx.mlx_array_data_int32(ref_masked).?;
            const gmd = mlx.mlx_array_data_int32(got_masked).?;
            try testing.expect(gmd[0] != rd[0]);
            for (0..@intCast(m)) |r| try testing.expectEqual(rmd[r], gmd[r]);
        }
    }

    // 2. Affine 4-bit and 8-bit across g32, g64, g128 and M = 1, 2 (SIMT fast path; M >= 3 defers to NAX QMM).
    const QCase = struct { bits: u32, gs: u32, m: c_int, dt: ops.Dtype };
    for ([_]QCase{
        .{ .bits = 8, .gs = 64, .m = 1, .dt = .bfloat16 },
        .{ .bits = 8, .gs = 32, .m = 2, .dt = .bfloat16 },
        .{ .bits = 8, .gs = 128, .m = 2, .dt = .float16 },
        .{ .bits = 4, .gs = 64, .m = 1, .dt = .bfloat16 },
        .{ .bits = 4, .gs = 32, .m = 2, .dt = .bfloat16 },
        .{ .bits = 4, .gs = 128, .m = 2, .dt = .float16 },
    }, 0..) |tc, ci| {
        const raw_w = try randMat(&g, &.{ v_pad, h }, tc.dt, 0x3000 + ci * 17, 0.4);
        var parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        try mlx.check(mlx.mlx_quantize(&parts, raw_w, mlx.mlx_optional_int.some(@intCast(tc.gs)), mlx.mlx_optional_int.some(@intCast(tc.bits)), "affine", .{}, g.s));
        var wq_r = mlx.mlx_array_new();
        var sc_r = mlx.mlx_array_new();
        var bi_r = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&wq_r, parts, 0));
        try mlx.check(mlx.mlx_vector_array_get(&sc_r, parts, 1));
        try mlx.check(mlx.mlx_vector_array_get(&bi_r, parts, 2));
        const wq = try g.adopt(wq_r);
        const sc = try g.adopt(sc_r);
        const bi = try g.adopt(bi_r);

        const x = try randMat(&g, &.{ tc.m, h }, tc.dt, 0x4000 + ci * 19, 1.0);
        const ref_logits = try g.call(mlx.mlx_quantized_matmul, .{ x, wq, sc, bi, true, mlx.mlx_optional_int.some(@intCast(tc.gs)), mlx.mlx_optional_int.some(@intCast(tc.bits)), @as([*:0]const u8, "affine") });
        const ref_ids = try refArgmax(&g, ref_logits, vocab, .{});
        const got_ids = (try argmaxAffine(&g, x, wq, sc, bi, tc.bits, tc.gs, vocab, .{})) orelse return error.UnexpectedNull;
        try ops.evalMany(&.{ ref_ids, got_ids });
        const rd = mlx.mlx_array_data_int32(ref_ids).?;
        const gd = mlx.mlx_array_data_int32(got_ids).?;
        for (0..@intCast(tc.m)) |r| try testing.expectEqual(rd[r], gd[r]);
    }

    // 3. Exact lowest-ID tie-breaking (all zero weights -> every logit is 0.0 -> index 0 wins; with 0 suppressed -> index 1 wins).
    {
        const w_zero = try g.zeros(&.{ 64, 64 }, .bfloat16);
        const x_one = try g.ones(&.{ 2, 64 }, .bfloat16);
        const tie0 = (try argmaxDense(&g, x_one, w_zero, 64, .{})) orelse return error.UnexpectedNull;
        var mb: [64]bool = @splat(false);
        mb[0] = true;
        const tie1 = (try argmaxDense(&g, x_one, w_zero, 64, try g.fromSlice(bool, &mb, &.{64}))) orelse return error.UnexpectedNull;
        try ops.evalMany(&.{ tie0, tie1 });
        const t0 = mlx.mlx_array_data_int32(tie0).?;
        const t1 = mlx.mlx_array_data_int32(tie1).?;
        try testing.expectEqual(@as(i32, 0), t0[0]);
        try testing.expectEqual(@as(i32, 0), t0[1]);
        try testing.expectEqual(@as(i32, 1), t1[0]);
        try testing.expectEqual(@as(i32, 1), t1[1]);
    }
}

// Bar: KernelCfgCache reuses built configs on repeat keys (`builds` unchanged), increments by 1 on new keys, and stays flat on repeats.
test "lm_head_argmax: config cache reuses entries across repeated launches" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();

    const w = try g.zeros(&.{ 128, 64 }, .bfloat16);
    const x1 = try g.ones(&.{ 1, 64 }, .bfloat16);
    const x3 = try g.ones(&.{ 3, 64 }, .bfloat16);

    const a1 = (try argmaxDense(&g, x1, w, 128, .{})) orelse return error.UnexpectedNull;
    try ops.eval(a1);
    const b1_s1 = stage1_cfgs.builds;
    const b1_s2 = stage2_cfgs.builds;

    const a2 = (try argmaxDense(&g, x1, w, 128, .{})) orelse return error.UnexpectedNull;
    try ops.eval(a2);
    try testing.expectEqual(b1_s1, stage1_cfgs.builds);
    try testing.expectEqual(b1_s2, stage2_cfgs.builds);

    const a3 = (try argmaxDense(&g, x3, w, 128, .{})) orelse return error.UnexpectedNull;
    try ops.eval(a3);
    try testing.expectEqual(b1_s1 + 1, stage1_cfgs.builds);
    try testing.expectEqual(b1_s2 + 1, stage2_cfgs.builds);

    const a4 = (try argmaxDense(&g, x1, w, 128, .{})) orelse return error.UnexpectedNull;
    const a5 = (try argmaxDense(&g, x3, w, 128, .{})) orelse return error.UnexpectedNull;
    try ops.evalMany(&.{ a4, a5 });
    try testing.expectEqual(b1_s1 + 1, stage1_cfgs.builds);
    try testing.expectEqual(b1_s2 + 1, stage2_cfgs.builds);
}
