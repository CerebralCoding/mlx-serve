//! NAX-only BM=8/16 grouped verify/batched MoE for Inkling 2 (separate from prefill's omlx_gqmm, which requires
//! BM % 32 == 0 and uses a multi-pass argsort/tile_scan pipeline suited to large chunks):
//! 1. `vmoe_group.metal`: fused top-k routing + BM=16 (`SPLIT=0`) or Split Lo/Hi (`SPLIT=1`: LO BM=4 cnt 1..4, HI BM=16 cnt >= 5).
//! 2. `vmoe_up_nax.metal`: 6 KB (5 TGs/core) NAX execution_simdgroups<4> matmul2d(8/16, 32, 64) gate_up + SwiGLU.
//! 3. `vmoe_down_nax.metal`: 6 KB (5 TGs/core) NAX execution_simdgroups<4> matmul2d(8/16, 32, 64) down projection.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const device = @import("../../mlx/device.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;
const Bank = @import("../../sdk/bases/blocks/moe.zig").Bank;
const QuantMode = @import("../../sdk/quant/params.zig").QuantMode;
const config = @import("config.zig");
const layers = @import("layers.zig");
const kernels = @import("kernels.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;
const Config = config.Config;
const Layer = layers.Layer;
const Kernel = kernels.Kernel;

/// Maximum verify/batched rows served by NAX grouped MoE (`16 slots * 8 rows = 128`).
pub const max_verify_rows: c_int = 128;

/// Maximum picks (`S * top_k`) grouped in one `vmoe_group` threadgroup (`128 * 8 = 1024`).
pub const max_picks: c_int = 1024;

/// Tile row height for NAX verify MoE HI tiles (`SPLIT=1`) and unified tiles (`SPLIT=0`).
pub const tile_bm: c_int = 16;

/// Tile row height for SIMT LO tiles (`cnt == 1..4`) in `SPLIT=1`.
pub const lo_tile_bm: c_int = 4;

pub const vmoe_header = kernelSource("kernels/common/mpp_tensor_ops.metal") ++ kernels.bank_header ++ kernelSource("plugins/inkling2/kernels/vmoe_header.metal");

pub var vmoe_group_kernel: Kernel = .{
    .name = "msv_inkling2_vmoe_group",
    .ins = &.{ "SC", "RB", "PR" },
    .outs = &.{ "IDX", "WTS", "TEXP", "TCNT", "TPICK", "LO_EXP", "LO_CNT", "LO_PICK", "IS_HI" },
    .source = kernelSource("plugins/inkling2/kernels/vmoe_group.metal"),
};

pub var vmoe_up_nax_kernel: Kernel = .{
    .name = "msv_inkling2_vmoe_up_nax",
    .ins = &.{ "X", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK", "SC", "PR" },
    .outs = &.{"ACT"},
    .source = kernelSource("plugins/inkling2/kernels/vmoe_up_nax.metal"),
    .header = vmoe_header,
};

pub var vmoe_down_nax_kernel: Kernel = .{
    .name = "msv_inkling2_vmoe_down_nax",
    .ins = &.{ "ACT", "WQ", "WS", "WB", "TEXP", "TCNT", "TPICK" },
    .outs = &.{"DN"},
    .source = kernelSource("plugins/inkling2/kernels/vmoe_down_nax.metal"),
    .header = vmoe_header,
};

pub fn maxTilesFor(n: c_int, num_experts: u32) c_int {
    const e: c_int = @intCast(num_experts);
    return @min(n, e + @divTrunc(n - 1, tile_bm));
}

pub fn maxHiTilesFor(n: c_int) c_int {
    return @max(@as(c_int, 1), @divTrunc(n, 5));
}

pub fn maxLoTilesFor(n: c_int, num_experts: u32) c_int {
    return @min(n, @as(c_int, @intCast(num_experts)));
}

fn topKGroupImpl(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32, comptime split: bool) ![9]Array {
    const sh = ops.shape(scores);
    const s = sh[sh.len - 2];
    const e: c_int = @intCast(num_experts);
    const sc2 = if (sh.len == 2) scores else try g.reshape(scores, &.{ s, e });
    const n = s * k;
    const max_hi = if (split) maxHiTilesFor(n) else maxTilesFor(n, num_experts);
    const max_lo = maxLoTilesFor(n, num_experts);
    const rpar: c_int = @min(s, @divTrunc(512, e));
    const tg: c_int = rpar * e;
    const maxn: c_int = if (n <= 64) 64 else if (n <= 256) 256 else if (n <= 512) 512 else max_picks;
    return kernels.launch(g, &vmoe_group_kernel, &.{ sc2, bias, scale }, 9, .{
        .{ .shape = &.{ 1, s, k }, .dtype = .uint32 },
        .{ .shape = &.{ 1, s, k }, .dtype = .float32 },
        .{ .shape = &.{max_hi}, .dtype = .uint32 },
        .{ .shape = &.{max_hi}, .dtype = .uint32 },
        .{ .shape = &.{max_hi * tile_bm}, .dtype = .uint32 },
        if (split) .{ .shape = &.{max_lo}, .dtype = .uint32 } else kernels.unused,
        if (split) .{ .shape = &.{max_lo}, .dtype = .uint32 } else kernels.unused,
        if (split) .{ .shape = &.{max_lo * lo_tile_bm}, .dtype = .uint32 } else kernels.unused,
        if (split) .{ .shape = &.{e}, .dtype = .uint8 } else kernels.unused,
    }, tg, tg, &.{
        .{ "E", .{ .int = e } },
        .{ "KSEL", .{ .int = k } },
        .{ "MAXN", .{ .int = maxn } },
        .{ "TG", .{ .int = tg } },
        .{ "SPLIT", .{ .int = @intFromBool(split) } },
    });
}

/// Fused top-k routing + BM=16 expert tile grouping (`vmoe_group.metal`, `SPLIT = 0`).
pub fn topKGroup16(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32) ![5]Array {
    const out = try topKGroupImpl(g, scores, bias, scale, k, num_experts, false);
    return out[0..5].*;
}

/// Fused top-k routing + Split Lo/Hi grouping (`vmoe_group.metal`, `SPLIT = 1`):
/// LO (`cnt = 1..4`, BM=4) for zero-TG-mem SIMT + HI (`cnt >= 5`, BM=16) for 6 KB NAX + `IS_HI[E]`.
pub fn topKGroupSplit(g: *Graph, scores: Array, bias: Array, scale: Array, k: c_int, num_experts: u32) ![9]Array {
    return topKGroupImpl(g, scores, bias, scale, k, num_experts, true);
}

/// NAX BM=8/16 grouped gate_up + soft-capped SwiGLU (`vmoe_up_nax.metal`, `BN=32 = 16 pairs`, 6 KB / 5 TGs/core).
pub fn upNax(
    g: *Graph,
    x: Array,
    w: *const Bank,
    gu_scale: Array,
    caps: Array,
    grp: [3]Array,
    n: c_int,
    inter: c_int,
    hidden: c_int,
    top_k: c_int,
    fmt: c_int,
    scaled: bool,
) !Array {
    const dt = ops.dtype(x);
    const max_tiles = ops.shape(grp[0])[0];
    const s_dt: Dtype = if (fmt == 3) ops.dtype(w.s) else dt;
    const wb = if (w.b.ctx != null) w.b else w.s;
    const bits: c_int = if (fmt == 3) @intCast(w.qp.bits) else 4;
    const gs: c_int = @intCast(w.qp.group_size);
    const out = try kernels.launchGrid(g, &vmoe_up_nax_kernel, &.{ x, w.w, w.s, wb, grp[0], grp[1], grp[2], gu_scale, caps }, 1, .{
        .{ .shape = &.{ n, 1, inter }, .dtype = dt },
    }, .{ 128 * @divExact(inter, 16), max_tiles, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "S", .{ .dtype = s_dt } },
        .{ "K", .{ .int = hidden } },
        .{ "I", .{ .int = inter } },
        .{ "GS", .{ .int = gs } },
        .{ "FMT", .{ .int = fmt } },
        .{ "BITS", .{ .int = bits } },
        .{ "SCALED", .{ .int = @intFromBool(scaled) } },
        .{ "KSEL", .{ .int = top_k } },
    });
    return out[0];
}

/// NAX BM=8/16 grouped down projection (`vmoe_down_nax.metal`, `BN=32`, 6 KB / 5 TGs/core).
pub fn downNax(
    g: *Graph,
    act: Array,
    w: *const Bank,
    grp: [3]Array,
    n: c_int,
    inter: c_int,
    hidden: c_int,
    fmt: c_int,
) !Array {
    const dt = ops.dtype(act);
    const max_tiles = ops.shape(grp[0])[0];
    const s_dt: Dtype = if (fmt == 3) ops.dtype(w.s) else dt;
    const wb = if (w.b.ctx != null) w.b else w.s;
    const bits: c_int = if (fmt == 3) @intCast(w.qp.bits) else 4;
    const gs: c_int = @intCast(w.qp.group_size);
    const out = try kernels.launchGrid(g, &vmoe_down_nax_kernel, &.{ act, w.w, w.s, wb, grp[0], grp[1], grp[2] }, 1, .{
        .{ .shape = &.{ n, 1, hidden }, .dtype = dt },
    }, .{ 128 * @divExact(hidden, 32), max_tiles, 1 }, .{ 128, 1, 1 }, &.{
        .{ "T", .{ .dtype = dt } },
        .{ "S", .{ .dtype = s_dt } },
        .{ "I", .{ .int = inter } },
        .{ "D", .{ .int = hidden } },
        .{ "GS", .{ .int = gs } },
        .{ "FMT", .{ .int = fmt } },
        .{ "BITS", .{ .int = bits } },
    });
    return out[0];
}

/// Minimum and maximum verify/batched row counts for Split Lo/Hi NAX grouped MoE.
/// Measured on M5 Max: Split Lo/Hi beats ups_grp/downs_grp from S=12 (NVFP4/MXFP4) and S=16 (MXFP8/Affine).
pub fn rowBoundsFor(gu_fmt: c_int, dn_fmt: c_int, is_open: bool) struct { min: c_int, max: c_int } {
    const is_8bit = (gu_fmt == 2 or dn_fmt == 2 or gu_fmt == 3 or dn_fmt == 3);
    if (is_8bit) return .{ .min = 16, .max = if (is_open) max_verify_rows else kernels.packed_rows };
    return .{ .min = 12, .max = kernels.packed_rows };
}

/// Returns whether this MoE visit is eligible for Split Lo/Hi NAX grouped verify/batched MoE.
pub fn eligible(g: *Graph, L: *const Layer, cfg: *const Config, dt: Dtype, s: c_int, is_open: bool) ?struct { gu_fmt: c_int, dn_fmt: c_int } {
    if (!mlx.streamIsGpu(g.s) or !kernels.enabled() or !device.naxAvailable()) return null;
    if (dt != .bfloat16 and dt != .float16) return null;
    if (s < 2 or s > max_verify_rows) return null;
    const top_k: c_int = @intCast(cfg.top_k);
    const n = s * top_k;
    if (n > max_picks) return null;
    if (cfg.num_experts == 0 or cfg.num_experts > 128 or @rem(cfg.num_experts, 32) != 0) return null;
    const hidden: c_int = @intCast(cfg.hidden_size);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    if (@rem(hidden, 64) != 0 or @rem(inter, 64) != 0) return null;
    const gu_fmt = kernels.packedFormat(&L.gate_up, hidden) orelse return null;
    const dn_fmt = kernels.packedFormat(&L.down, inter) orelse return null;
    if (gu_fmt == 3) {
        const sdt = ops.dtype(L.gate_up.s);
        if (sdt != .bfloat16 and sdt != .float16) return null;
    }
    if (dn_fmt == 3) {
        const sdt = ops.dtype(L.down.s);
        if (sdt != .bfloat16 and sdt != .float16) return null;
    }
    const bounds = rowBoundsFor(gu_fmt, dn_fmt, is_open);
    if (s < bounds.min or s > bounds.max) return null;
    return .{ .gu_fmt = gu_fmt, .dn_fmt = dn_fmt };
}

/// Full Split Lo/Hi NAX grouped MoE visit:
/// LO (`cnt = 1..4`) runs zero-TG-mem `upsGrp`/`downsGrp` (`BM=4`) concurrently with
/// HI (`cnt >= 5`) running 6 KB 5-TG/core `upNax`/`downNax` (`BM=8/16`), merged in `fewTailSplit`.
pub fn forward(
    g: *Graph,
    L: *const Layer,
    cfg: *const Config,
    consts: ?*const layers.Consts,
    m: *const kernels.Middle,
    kp: Array,
    vp: Array,
    st: Array,
    open: ?*kernels.Open,
) !?kernels.Tail {
    const dt = ops.dtype(m.x);
    const s = ops.shape(m.x)[1];
    const fmts = eligible(g, L, cfg, dt, s, open != null) orelse return null;

    const top_k: c_int = @intCast(cfg.top_k);
    const inter: c_int = @intCast(cfg.moe_intermediate_size);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const n = s * top_k;

    const route_scale = if (consts != null and consts.?.route_scale.ctx != null) consts.?.route_scale else try g.fromSlice(f32, &.{cfg.route_scale}, &.{1});
    const tkg = try topKGroupSplit(g, m.scores, L.router_bias, route_scale, top_k, cfg.num_experts);
    const sel = try g.reshape(tkg[0], &.{n});
    const weights = tkg[1];
    const hi_grp: [3]Array = .{ tkg[2], tkg[3], tkg[4] };
    const lo_grp: [3]Array = .{ tkg[5], tkg[6], tkg[7] };
    const is_hi = tkg[8];

    const caps = if (consts != null and consts.?.caps.ctx != null) consts.?.caps else try g.fromSlice(f32, &.{ 1.0 / cfg.gate_softcap, cfg.gate_softcap, 1.0 / cfg.up_softcap, cfg.up_softcap }, &.{4});
    const gu_scale = if (L.gate_up_scale.ctx != null) L.gate_up_scale else caps;
    const gu_scaled = L.gate_up_scale.ctx != null;

    // Disjoint LO (SIMT BM=4) and HI (NAX BM=8/16) branches have zero data dependency between them.
    const act_lo = try kernels.upsGrp(g, m.x, &L.gate_up, gu_scale, caps, lo_grp, n, inter, hidden, top_k, fmts.gu_fmt, gu_scaled, lo_tile_bm);
    const dn_lo = try kernels.downsGrp(g, act_lo, &L.down, lo_grp, n, inter, hidden, fmts.dn_fmt, lo_tile_bm);

    const act_hi = try upNax(g, m.x, &L.gate_up, gu_scale, caps, hi_grp, n, inter, hidden, top_k, fmts.gu_fmt, gu_scaled);
    const dn_hi = try downNax(g, act_hi, &L.down, hi_grp, n, inter, hidden, fmts.dn_fmt);

    return try kernels.fewTailSplit(g, L, cfg, consts, m, dn_lo, .{ .dn_hi = dn_hi, .is_hi = is_hi }, sel, weights, kp, vp, st, open);
}

// ── tests ──

const testing = std.testing;

fn randArray(g: *Graph, shape: []const c_int, dt: Dtype, seed: u64, scale: f32) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(buf);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * scale;
    const f = try g.fromSlice(f32, buf, shape);
    return if (dt == .float32) f else g.astype(f, dt);
}

fn quantizeLinear(g: *Graph, raw: Array, mode: QuantMode, bits: u32, gs: u32) !Bank {
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    const qmode: [*:0]const u8 = switch (mode) {
        .nvfp4 => "nvfp4",
        .mxfp4 => "mxfp4",
        .mxfp8 => "mxfp8",
        else => "affine",
    };
    try mlx.check(mlx.mlx_quantize(&parts, raw, mlx.mlx_optional_int.some(@intCast(gs)), mlx.mlx_optional_int.some(@intCast(bits)), qmode, .{}, g.s));
    var w = mlx.mlx_array_new();
    var sc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&w, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, parts, 1));
    var bi: Array = .{};
    if (mode == .affine) {
        var b = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&b, parts, 2));
        bi = try g.adopt(b);
    }
    return .{
        .w = try g.adopt(w),
        .s = try g.adopt(sc),
        .b = bi,
        .qp = .{ .bits = bits, .group_size = gs, .mode = mode },
    };
}

// Bar: both unified BM=8/16 NAX (`topKGroup16` + `upNax` + `downNax`) and Split Lo/Hi (`topKGroupSplit` + LO `upsGrp`/`downsGrp`
// + HI `upNax`/`downNax` + `IS_HI` select) match `topK` + `layers.gather` + `activation` across NVFP4, MXFP4, MXFP8, and affine 4/8-bit.
test "inkling2 moe_verify_nax: unified and split Lo/Hi parity across NVFP4, MXFP4, MXFP8, and affine 4/8-bit from S=2 to S=96" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();

    const hidden: c_int = 256;
    const inter: c_int = 128;
    const num_experts: u32 = 32;
    const top_k: c_int = 8;
    const gate_cap: f32 = 4.0;
    const up_cap: f32 = 25.0;
    const caps = try g.fromSlice(f32, &.{ 1.0 / gate_cap, gate_cap, 1.0 / up_cap, up_cap }, &.{4});
    const rscale = try g.fromSlice(f32, &.{8.0}, &.{1});
    const rbias = try randArray(&g, &.{@intCast(num_experts)}, .float32, 0x1234, 0.2);

    const ModeCase = struct { fmt: c_int, mode: QuantMode, bits: u32, gs: u32, scaled: bool, rows: c_int };
    const cases = [_]ModeCase{
        .{ .fmt = 0, .mode = .nvfp4, .bits = 4, .gs = 16, .scaled = true, .rows = 8 },
        .{ .fmt = 0, .mode = .nvfp4, .bits = 4, .gs = 16, .scaled = true, .rows = 96 },
        .{ .fmt = 1, .mode = .mxfp4, .bits = 4, .gs = 32, .scaled = false, .rows = 24 },
        .{ .fmt = 2, .mode = .mxfp8, .bits = 8, .gs = 32, .scaled = false, .rows = 16 },
        .{ .fmt = 3, .mode = .affine, .bits = 8, .gs = 64, .scaled = false, .rows = 64 },
        .{ .fmt = 3, .mode = .affine, .bits = 4, .gs = 32, .scaled = false, .rows = 2 },
        .{ .fmt = 3, .mode = .affine, .bits = 4, .gs = 128, .scaled = false, .rows = 48 },
    };

    for (cases, 0..) |tc, ci| {
        const seed_base: u64 = 0x5500 + ci * 100;
        const x = try randArray(&g, &.{ 1, tc.rows, hidden }, .bfloat16, seed_base + 1, 0.5);
        const scores = try randArray(&g, &.{ 1, tc.rows, @intCast(num_experts) }, .float32, seed_base + 2, 1.5);
        const w_gu_f = try randArray(&g, &.{ @intCast(num_experts), 2 * inter, hidden }, .bfloat16, seed_base + 3, 0.4);
        const w_dn_f = try randArray(&g, &.{ @intCast(num_experts), hidden, inter }, .bfloat16, seed_base + 4, 0.4);

        const gu_lin = try quantizeLinear(&g, w_gu_f, tc.mode, tc.bits, tc.gs);
        const dn_lin = try quantizeLinear(&g, w_dn_f, tc.mode, tc.bits, tc.gs);
        const gu_sc = if (tc.scaled) try randArray(&g, &.{@intCast(num_experts)}, .float32, seed_base + 5, 0.25) else caps;

        // Reference: topK + layers.gather + activation + layers.gather.
        const tk_ref = try kernels.topK(&g, scores, rbias, rscale, top_k);
        const n = tc.rows * top_k;
        const sel_ref = try g.reshape(tk_ref[0], &.{n});
        const row_ids = try testing.allocator.alloc(i32, @intCast(n));
        defer testing.allocator.free(row_ids);
        for (0..@intCast(n)) |i| row_ids[i] = @intCast(i / @as(usize, @intCast(top_k)));
        const x_rep = try g.reshape(try g.take(try g.reshape(x, &.{ tc.rows, hidden }), try g.fromSlice(i32, row_ids, &.{n}), 0), &.{ n, 1, hidden });
        const gu_ref = try layers.gather(&g, x_rep, &gu_lin, sel_ref, false);
        const act_ref = try kernels.activation(&g, gu_ref, sel_ref, gu_sc, caps, tc.scaled);
        const dn_ref = try layers.gather(&g, act_ref, &dn_lin, sel_ref, false);

        // Candidate 1: unified topKGroup16 + upNax + downNax.
        const tkg = try topKGroup16(&g, scores, rbias, rscale, top_k, num_experts);
        const grp: [3]Array = .{ tkg[2], tkg[3], tkg[4] };
        const act_got = try upNax(&g, x, &gu_lin, gu_sc, caps, grp, n, inter, hidden, top_k, tc.fmt, tc.scaled);
        const dn_got = try downNax(&g, act_got, &dn_lin, grp, n, inter, hidden, tc.fmt);

        // Candidate 2: Split Lo/Hi (topKGroupSplit + LO upsGrp/downsGrp + HI upNax/downNax).
        const sp = try topKGroupSplit(&g, scores, rbias, rscale, top_k, num_experts);
        const act_lo = try kernels.upsGrp(&g, x, &gu_lin, gu_sc, caps, .{ sp[5], sp[6], sp[7] }, n, inter, hidden, top_k, tc.fmt, tc.scaled, lo_tile_bm);
        const dn_lo = try kernels.downsGrp(&g, act_lo, &dn_lin, .{ sp[5], sp[6], sp[7] }, n, inter, hidden, tc.fmt, lo_tile_bm);
        const act_hi = try upNax(&g, x, &gu_lin, gu_sc, caps, .{ sp[2], sp[3], sp[4] }, n, inter, hidden, top_k, tc.fmt, tc.scaled);
        const dn_hi = try downNax(&g, act_hi, &dn_lin, .{ sp[2], sp[3], sp[4] }, n, inter, hidden, tc.fmt);

        const got_f = try g.astype(dn_got, .float32);
        const lo_f = try g.astype(dn_lo, .float32);
        const hi_f = try g.astype(dn_hi, .float32);
        const ref_f = try g.astype(dn_ref, .float32);
        try ops.evalMany(&.{ got_f, lo_f, hi_f, ref_f, tkg[0], sp[0], tk_ref[0], tkg[1], sp[1], tk_ref[1], sp[8] });

        // Exact routing match for both unified and split.
        const ig = mlx.mlx_array_data_uint32(tkg[0]).?;
        const is = mlx.mlx_array_data_uint32(sp[0]).?;
        const ir = mlx.mlx_array_data_uint32(tk_ref[0]).?;
        const wg = mlx.mlx_array_data_float32(tkg[1]).?;
        const ws = mlx.mlx_array_data_float32(sp[1]).?;
        const wr = mlx.mlx_array_data_float32(tk_ref[1]).?;
        for (0..@intCast(n)) |i| {
            try testing.expectEqual(ir[i], ig[i]);
            try testing.expectEqual(ir[i], is[i]);
            try testing.expectEqual(wr[i], wg[i]);
            try testing.expectEqual(wr[i], ws[i]);
        }

        const gd = mlx.mlx_array_data_float32(got_f).?;
        const lod = mlx.mlx_array_data_float32(lo_f).?;
        const hid = mlx.mlx_array_data_float32(hi_f).?;
        const rd = mlx.mlx_array_data_float32(ref_f).?;
        const is_hi_d = mlx.mlx_array_data_uint8(sp[8]).?;
        const total = mlx.mlx_array_size(ref_f);
        try testing.expectEqual(total, mlx.mlx_array_size(got_f));

        for ([_]bool{ false, true }) |check_split| {
            var max_diff: f32 = 0.0;
            var max_ref: f32 = 0.0;
            var sum_sq_err: f64 = 0.0;
            var sum_sq_ref: f64 = 0.0;
            for (0..total) |i| {
                const pick = i / @as(usize, @intCast(hidden));
                const got_v = if (check_split) (if (is_hi_d[ir[pick]] != 0) hid[i] else lod[i]) else gd[i];
                try testing.expect(!std.math.isNan(got_v));
                const d = got_v - rd[i];
                max_diff = @max(max_diff, @abs(d));
                max_ref = @max(max_ref, @abs(rd[i]));
                sum_sq_err += @as(f64, d) * @as(f64, d);
                sum_sq_ref += @as(f64, rd[i]) * @as(f64, rd[i]);
            }
            const rel_l2 = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
            try testing.expect(rel_l2 < 1e-2);
            try testing.expect(max_diff <= 0.025 * max_ref + 2e-2);
        }
    }
}

// Bar: rowBoundsFor routes narrow verify rows through ups_grp and Split Lo/Hi NAX through measured bounds.
test "inkling2 moe_verify_nax: per-format row bounds match measured crossovers" {
    const nv_open = rowBoundsFor(0, 0, true);
    try testing.expectEqual(@as(c_int, 12), nv_open.min);
    try testing.expectEqual(kernels.packed_rows, nv_open.max);
    const mx_open = rowBoundsFor(2, 2, true);
    try testing.expectEqual(@as(c_int, 16), mx_open.min);
    try testing.expectEqual(max_verify_rows, mx_open.max);
    const mx_closed = rowBoundsFor(2, 2, false);
    try testing.expectEqual(@as(c_int, 16), mx_closed.min);
    try testing.expectEqual(kernels.packed_rows, mx_closed.max);
}
