//! SoloSpec support for Nemotron-H: bidirectional draft attention, draft-tree verification for NoPE
//! attention and Mamba2, block-shared MoE routing (SoloSpec Sec. 3.5 / App. A.3 Eq. 9), and PEFT
//! adapter module mapping for attention and Mamba projections.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const abi = @import("../../abi/plugin.zig");
const bases = @import("../../sdk/bases/bases.zig");
const block = @import("../../sdk/bases/block.zig");
const kv = @import("../../sdk/bases/kv.zig");
const da = @import("../../sdk/bases/blocks/decoder_attention.zig");
const row_exact = @import("../../sdk/bases/blocks/row_exact.zig");
const sdpa = @import("../../sdk/blocks/attention/sdpa.zig");
const mamba2_decode = @import("../../sdk/blocks/ssm/mamba2_decode.zig");
const gatherExpertMm = @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm;
const FUSED_ROWS_MAX_M = @import("../../sdk/blocks/linear/fused_rows.zig").FUSED_ROWS_MAX_M;

const b = bases.blocks;
const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Linear = b.linear.Linear;
const perm = [_]c_int{ 0, 2, 1, 3 };

/// SoloSpec App. A.3 Eq. 9 gate exponent for block-shared expert mixing.
pub const BLOCK_SHARED_ETA: f32 = 0.8;

/// Which projection in a Nemotron-H layer a PEFT LoRA key targets.
pub const TargetSlot = enum { q, k, v, o, mamba_in, mamba_out, mlp_up, mlp_down };

pub const ParsedModule = struct {
    layer: usize,
    slot: TargetSlot,
};

/// Map a PEFT/mlx-lm module name onto `(layer, slot)` for Nemotron-H, or null for unknown/unadapted modules.
pub fn parseModuleName(raw: []const u8) ?ParsedModule {
    var s = raw;
    if (std.mem.endsWith(u8, s, ".linear")) s = s[0 .. s.len - ".linear".len];
    const prefixes = [_][]const u8{
        "language_model.backbone.layers.",
        "llm.backbone.layers.",
        "backbone.layers.",
        "model.layers.",
        "layers.",
    };
    const rest = for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, s, pfx)) break s[pfx.len..];
    } else return null;
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    if (dot == 0) return null;
    const layer = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    const leaf = rest[dot + 1 ..];
    const slot: TargetSlot = if (std.mem.eql(u8, leaf, "mixer.q_proj") or std.mem.eql(u8, leaf, "self_attn.q_proj"))
        .q
    else if (std.mem.eql(u8, leaf, "mixer.k_proj") or std.mem.eql(u8, leaf, "self_attn.k_proj"))
        .k
    else if (std.mem.eql(u8, leaf, "mixer.v_proj") or std.mem.eql(u8, leaf, "self_attn.v_proj"))
        .v
    else if (std.mem.eql(u8, leaf, "mixer.o_proj") or std.mem.eql(u8, leaf, "self_attn.o_proj"))
        .o
    else if (std.mem.eql(u8, leaf, "mixer.in_proj") or std.mem.eql(u8, leaf, "mamba.in_proj"))
        .mamba_in
    else if (std.mem.eql(u8, leaf, "mixer.out_proj") or std.mem.eql(u8, leaf, "mamba.out_proj"))
        .mamba_out
    else if (std.mem.eql(u8, leaf, "mixer.up_proj") or std.mem.eql(u8, leaf, "mlp.up_proj"))
        .mlp_up
    else if (std.mem.eql(u8, leaf, "mixer.down_proj") or std.mem.eql(u8, leaf, "mlp.down_proj"))
        .mlp_down
    else
        return null;
    return .{ .layer = layer, .slot = slot };
}

fn mxa(a: abi.Array) Array {
    return .{ .ctx = a.ctx };
}

/// Nemotron-H NoPE attention: delegates directly to `HybridAttention` on causal/serial paths,
/// handles unmasked bidirectional blocks over cached prefix (`c.bidirectional`) and exact
/// per-row ancestor-path tree verification (`c.tree`).
pub const Attention = struct {
    pub const kind: block.Kind = .mixer;
    pub const supports_batched_rows = false;
    pub const serves_bidirectional = true;
    pub const Weights = b.attention.HybridAttention.Weights;

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (!c.bidirectional and c.tree == null) return b.attention.HybridAttention.forward(w, c, x);
        if (c.mode == .batched_rows) return error.BatchedRowsUnsupported;
        const g = c.g;
        const geo = &w.geo;
        const bsz: c_int = 1;
        const s = c.rows;
        const offset: c_int = @intCast(c.offset());
        const fused_rows = w.qkv.built() and bsz * s <= FUSED_ROWS_MAX_M;
        const lane = c.row_exact;
        const all: Array = if (fused_rows) try row_exact.linear(lane, g, &w.qkv.lin, x) else .{};
        const q_raw = if (fused_rows) try w.qkv.part(g, all, 0) else try row_exact.linear(lane, g, &w.q, x);
        const k_raw = if (fused_rows) try w.qkv.part(g, all, 1) else try row_exact.linear(lane, g, &w.k, x);
        const v_raw = if (fused_rows) try w.qkv.part(g, all, 2) else try row_exact.linear(lane, g, &w.v, x);
        var q = try g.reshape(q_raw, &.{ bsz, s, geo.heads, geo.head_dim });
        var k = try g.reshape(k_raw, &.{ bsz, s, geo.kv_heads, geo.head_dim });
        const v = try g.reshape(v_raw, &.{ bsz, s, geo.kv_heads, geo.head_dim });
        if (w.q_norm.ctx != null) {
            q = try g.rmsNorm(q, w.q_norm, c.shared.eps);
            k = try g.rmsNorm(k, w.k_norm, c.shared.eps);
        }
        const q_t = try da.ropeAt(g, try g.transpose(q, &perm), geo, offset);
        const k_t = try da.ropeAt(g, try g.transpose(k, &perm), geo, offset);
        const v_t = try g.transpose(v, &perm);

        var view = try kv.append(c, k_t, v_t, w.keep);
        defer kv.release(c, &view);
        const vk = mxa(view.k);
        const vv = mxa(view.v);
        const none = Array{};

        const out = if (c.tree) |t|
            try treeAttend(g, q_t, vk, vv, geo.scale, s, t.attn)
        else
            // Full NoPE attention: prefix (0..P-1) + bidirectional block (P..P+s-1) = unmasked over view.
            try da.sdpaRaw(g, q_t, vk, vv, geo.scale, "", none, c.wide() and sdpa.sdpaForceFused(q_t, vk));

        const y = try row_exact.linear(lane, g, &w.o, try g.mergeHeads(out));
        return if (w.tp_sharded and c.tp.active()) c.tp.allSum(g, y) else y;
    }

    /// Exact per-node tree SDPA: each node attends to the committed prefix plus its own ancestor chain
    /// through the same 1-query `sdpaRaw` kernel serial decode runs, guaranteeing bit-for-bit parity.
    fn treeAttend(g: *Graph, q: Array, k_all: Array, v_all: Array, scale: f32, w_rows: c_int, tree: @import("../../sdk/blocks/attention/row_attn.zig").Tree) !Array {
        const wu: usize = @intCast(w_rows);
        const max_d: usize = @intCast(tree.max_depth + 1);
        try ops.eval(tree.depth);
        try ops.eval(tree.path);
        const depths = mlx.mlx_array_data_int32(tree.depth) orelse return error.SpecTreeUnsupported;
        const paths = mlx.mlx_array_data_int32(tree.path) orelse return error.SpecTreeUnsupported;

        const kv_len = ops.shape(k_all)[2];
        const prefix_len = kv_len - w_rows;
        const k_pfx: ?Array = if (prefix_len > 0) try g.sliceAxis(k_all, 2, 0, prefix_len) else null;
        const v_pfx: ?Array = if (prefix_len > 0) try g.sliceAxis(v_all, 2, 0, prefix_len) else null;
        const k_new = try g.sliceAxis(k_all, 2, prefix_len, kv_len);
        const v_new = try g.sliceAxis(v_all, 2, prefix_len, kv_len);

        const outs = try g.a.alloc(Array, wu);
        defer g.a.free(outs);
        const none = Array{};
        for (0..wu) |r| {
            var sc = g.scope();
            defer sc.deinit();
            const d: usize = @intCast(depths[r]);
            const anc = paths[r * max_d .. r * max_d + d + 1];
            const idx = try sc.fromSlice(i32, anc, &.{@intCast(d + 1)});
            const k_anc = try sc.take(k_new, idx, 2);
            const v_anc = try sc.take(v_new, idx, 2);
            const kr = if (k_pfx) |kp| try sc.concat(&.{ kp, k_anc }, 2) else k_anc;
            const vr = if (v_pfx) |vp| try sc.concat(&.{ vp, v_anc }, 2) else v_anc;
            const qr = try sc.sliceAxis(q, 2, @intCast(r), @intCast(r + 1));
            outs[r] = try g.keep(try da.sdpaRaw(&sc, qr, kr, vr, scale, "", none, false));
        }
        return g.concat(outs, 2);
    }
};

/// Nemotron-H Mamba2 mixer: delegates directly to `b.mamba2.Mamba2` on non-tree paths, and runs
/// per-node ancestor-path recurrence on tree verify (`c.tree != null`), publishing `.conv_input`
/// and `.state_seq` so `ssmCommitTreePath` commits the accepted path bit-for-bit.
pub const Mamba2 = struct {
    pub const kind: block.Kind = .mixer;
    pub const supports_batched_rows = false;
    pub const serves_bidirectional = true;
    pub const Weights = b.mamba2.Mamba2.Weights;

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (c.tree == null) return b.mamba2.Mamba2.forward(w, c, x);
        if (c.mode == .batched_rows) return error.BatchedRowsUnsupported;
        const g = c.g;
        const geo = w.geo;
        if (geo.kernel != 4) return error.SpecTreeUnsupported;

        const proj = try row_exact.linear(c.row_exact, g, &w.in_proj, x);
        const wu: usize = @intCast(c.rows);
        const inner = geo.inner();
        const cd = geo.convDim();

        const conv_in = (try kv.state(c, .conv)) orelse try g.zeros(&.{ 1, geo.kernel - 1, cd }, ops.dtype(proj));
        const ssm_in = (try kv.state(c, .ssm)) orelse try g.zeros(&.{ 1, geo.heads, geo.head_dim, geo.state }, .float32);
        const x_conv = try g.sliceAxis(proj, 2, inner, inner + cd);
        const conv_full = try g.concat(&.{ conv_in, x_conv }, 1);
        try kv.setState(c, .conv_input, conv_full);

        const table_arr = c.tree.?.table;
        try ops.eval(table_arr);
        const table = mlx.mlx_array_data_int32(table_arr) orelse return error.SpecTreeUnsupported;
        const parents = table[0..wu];

        const ys = try g.a.alloc(Array, wu);
        defer g.a.free(ys);
        const seq = try g.a.alloc(Array, wu);
        defer g.a.free(seq);

        for (0..wu) |r| {
            var sc = g.scope();
            defer sc.deinit();
            const par = parents[r];
            const parent_ssm = if (par < 0) ssm_in else seq[@intCast(par)];
            const src = table[wu + r * 4 .. wu + r * 4 + 3];
            const cidx = try sc.fromSlice(i32, src, &.{3});
            const parent_conv = try sc.take(conv_full, cidx, 1);
            const proj_r = try sc.sliceAxis(proj, 1, @intCast(r), @intCast(r + 1));

            const step_res = try stepOneNode(w, &sc, proj_r, parent_conv, parent_ssm);
            ys[r] = try g.keep(step_res.y);
            seq[r] = try g.keep(step_res.ssm);
        }

        const vec = mlx.mlx_vector_array_new_data(seq.ptr, seq.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        const state_seq = try g.call(mlx.mlx_stack_axis, .{ vec, @as(c_int, 0) });
        try kv.setState(c, .state_seq, state_seq);
        try kv.setState(c, .ssm, seq[wu - 1]);

        const y = try g.concat(ys, 1);
        return row_exact.linear(c.row_exact, g, &w.out_proj, try groupNorm(w, c, y));
    }

    const StepOut = struct { y: Array, ssm: Array };

    /// One-row Mamba2 step matching `b.mamba2.Mamba2` serial decode bit-for-bit (fused kernel when
    /// eligible, op chain otherwise).
    fn stepOneNode(w: *const Weights, g: *Graph, proj_r: Array, conv_state: Array, ssm_state: Array) !StepOut {
        const geo = w.geo;
        if (1 <= b.mamba2.fused_max_rows and w.conv_b.ctx != null) {
            if (try mamba2_decode.step(
                .{ .batch = 1, .rows = 1, .heads = geo.heads, .groups = geo.groups, .head_dim = geo.head_dim, .state = geo.state, .conv_kernel = geo.kernel, .proj = ops.shape(proj_r)[2] },
                .{
                    .proj = proj_r,
                    .conv_state = conv_state,
                    .ssm_state = ssm_state,
                    .conv_w = w.conv_w,
                    .conv_b = w.conv_b,
                    .A_log = w.A_log,
                    .dt_bias = w.dt_bias,
                    .D = w.D,
                    .dt_lo = try g.scalar(geo.dt_min, .float32),
                    .dt_hi = try g.scalar(geo.dt_max, .float32),
                    .rows = try g.adopt(mlx.mlx_array_new_int(1)),
                    .all_rows = false,
                },
                g.s,
            )) |out| {
                const y = g.adopt(out.y) catch |e| {
                    _ = mlx.mlx_array_free(out.ssm_state);
                    _ = mlx.mlx_array_free(out.conv_state);
                    return e;
                };
                const states = g.adopt(out.ssm_state) catch |e| {
                    _ = mlx.mlx_array_free(out.conv_state);
                    return e;
                };
                _ = mlx.mlx_array_free(out.conv_state);
                const last = try g.reshape(states, &.{ 1, geo.heads, geo.head_dim, geo.state });
                return .{ .y = y, .ssm = last };
            }
        }
        // Fallback op chain (identical arithmetic to `b.mamba2.Mamba2.chain` at S=1).
        const inner = geo.inner();
        const cd = geo.convDim();
        const gate = try g.sliceAxis(proj_r, 2, 0, inner);
        const x_c = try g.sliceAxis(proj_r, 2, inner, inner + cd);
        const dt_raw = try g.sliceAxis(proj_r, 2, inner + cd, inner + cd + geo.heads);

        const win = try g.concat(&.{ conv_state, x_c }, 1);
        var conv_out = try g.conv1d(win, w.conv_w, 1, 0, 1, cd);
        if (w.conv_b.ctx != null) conv_out = try g.add(conv_out, w.conv_b);
        conv_out = try g.mul(conv_out, try g.sigmoid(conv_out));

        const b_end = inner + geo.groups * geo.state;
        const x_t = try g.reshape(try g.sliceAxis(conv_out, 2, 0, inner), &.{ 1, geo.heads, geo.head_dim });
        const B_raw = try g.reshape(try g.sliceAxis(conv_out, 2, inner, b_end), &.{ 1, geo.groups, geo.state });
        const C_raw = try g.reshape(try g.sliceAxis(conv_out, 2, b_end, cd), &.{ 1, geo.groups, geo.state });
        const repeats = @divExact(geo.heads, geo.groups);
        const B_t = if (repeats > 1) try g.repeat(B_raw, repeats, 1) else B_raw;
        const C_t = if (repeats > 1) try g.repeat(C_raw, repeats, 1) else C_raw;

        const dt_sp = try g.call(mlx.mlx_log1p, .{try g.exp(try g.add(try g.astype(dt_raw, .float32), w.dt_bias))});
        const dt = try g.minimum(try g.maximum(dt_sp, try g.scalar(geo.dt_min, .float32)), try g.scalar(geo.dt_max, .float32));
        const dt_t = try g.reshape(dt, &.{ 1, geo.heads });
        const A = try g.astype(try g.neg(try g.exp(w.A_log)), .float32);
        const D = try g.expandDims(w.D, 1);

        const dA = try g.expandDims(try g.expandDims(try g.exp(try g.mul(A, dt_t)), 2), 3);
        const dtx = try g.expandDims(try g.mul(x_t, try g.expandDims(dt_t, 2)), 3);
        const next = try g.add(try g.mul(ssm_state, dA), try g.mul(dtx, try g.expandDims(B_t, 2)));
        const y_state = try g.sum(try g.mul(next, try g.expandDims(C_t, 2)), -1, false);
        const y_f32 = try g.reshape(try g.add(y_state, try g.mul(x_t, D)), &.{ 1, 1, inner });
        const y_cast = try g.astype(y_f32, ops.dtype(x_t));
        const y_gated = try g.mul(try g.mul(gate, try g.sigmoid(gate)), y_cast);
        return .{ .y = y_gated, .ssm = next };
    }

    fn groupNorm(w: *const Weights, c: *Ctx, y: Array) !Array {
        const g = c.g;
        const geo = w.geo;
        if (try mamba2_decode.groupNorm(y, w.norm, c.shared.eps_arr, geo.groups, g.s)) |out| return g.adopt(out);
        const gs = @divExact(geo.inner(), geo.groups);
        const grouped = try g.reshape(y, &.{ 1, c.rows, geo.groups, gs });
        const normed = try g.rmsNorm(grouped, try g.ones(&.{gs}, ops.dtype(y)), c.shared.eps);
        return g.mul(try g.reshape(normed, &.{ 1, c.rows, geo.inner() }), w.norm);
    }
};

/// Result of SoloSpec block-shared MoE routing (App. A.3 Eq. 9): one shared sorted expert set `S`
/// (`[K_e]` uint32) for the whole block, and per-row renormalized power-scaled gates (`[T, K_e]` f32).
pub const BlockSharedRoute = struct {
    experts: Array,
    scores: Array,
};

/// Depth weights `nu_i` from SoloSpec App. A.3: 0 for pending token (row 0), then falling with
/// draft depth (`10, 8, 7, 6, 5, 4, 3` for a block of 8; clamped at 1 past depth 9).
pub fn depthWeights(buf: []f32) void {
    if (buf.len == 0) return;
    buf[0] = 0.0;
    if (buf.len == 1) return;
    buf[1] = 10.0;
    for (2..buf.len) |i| {
        const w: i64 = 10 - @as(i64, @intCast(i));
        buf[i] = @floatFromInt(@max(@as(i64, 1), w));
    }
}

/// Add a reserve bonus tier (`delta = max(delta, tier)`) for the top-`take_n` experts of `row_scores`
/// (`[E]` f32), preserving strict descending priority within a pair (`bonus + 10` then `bonus`).
fn applyReserveTier(g: *Graph, delta: Array, row_scores: Array, e_count: c_int, take_n: c_int, bonus: f32) !Array {
    if (take_n <= 0) return delta;
    const n_eff = @min(take_n, e_count);
    const top1_idx = try g.reshape(try g.argmax(row_scores, -1, false), &.{1});
    const tier1_vals = try g.fromSlice(f32, &.{bonus + 10.0}, &.{1});
    const zeros = try g.zeros(&.{e_count}, .float32);
    var tier = try g.call(mlx.mlx_put_along_axis, .{ zeros, top1_idx, tier1_vals, @as(c_int, 0) });
    if (n_eff >= 2 and e_count >= 2) {
        // Mask top-1 out with a large finite penalty so argmax picks the exact second-best expert.
        const pen = try g.fromSlice(f32, &.{-1.0e9}, &.{1});
        const masked = try g.call(mlx.mlx_put_along_axis, .{ row_scores, top1_idx, pen, @as(c_int, 0) });
        const top2_idx = try g.reshape(try g.argmax(masked, -1, false), &.{1});
        const tier2_vals = try g.fromSlice(f32, &.{bonus}, &.{1});
        tier = try g.call(mlx.mlx_put_along_axis, .{ tier, top2_idx, tier2_vals, @as(c_int, 0) });
    }
    return g.maximum(delta, tier);
}

/// SoloSpec block-shared MoE routing (Sec. 3.5 / App. A.3 Eq. 9):
///   s_e = (sum_i nu_i rho_{i,e}) / (sum_i nu_i) + b_e + delta_e
///   S = top-K_e(s_e)
///   rho_tilde_{i,e} = scale * rho_{i,e}^eta / sum_{e' in S} rho_{i,e'}^eta   (eta = 0.8)
/// Selection uses bias `b_e` and reserve `delta_e` (row 1 top-2, row 0 top-2, row 2 top-1, row 3 top-1);
/// mixing weights use only the unbiased sigmoid probabilities `rho_{i,e}`.
pub fn blockSharedRoute(g: *Graph, router_logits: Array, expert_bias: Array, k_e: c_int, scale: f32) !BlockSharedRoute {
    const sh = ops.shape(router_logits);
    const t = sh[0];
    const e_count = sh[1];
    const k = @min(k_e, e_count);
    const tu: usize = @intCast(t);

    const logits32 = try g.astype(router_logits, .float32);
    const rho = try g.sigmoid(logits32); // [T, E]
    const bias32 = try g.astype(expert_bias, .float32);
    const biased = try g.add(rho, bias32); // [T, E]

    // Normalized depth weights nu_i / sum(nu_i): [1, T]
    const nu = try g.a.alloc(f32, tu);
    defer g.a.free(nu);
    depthWeights(nu);
    var nu_sum: f32 = 0.0;
    for (nu) |v| nu_sum += v;
    if (nu_sum <= 0.0) {
        for (nu) |*v| v.* = 1.0 / @as(f32, @floatFromInt(tu));
    } else {
        for (nu) |*v| v.* /= nu_sum;
    }
    const nu_arr = try g.fromSlice(f32, nu, &.{ 1, t });
    const pooled = try g.reshape(try g.matmul(nu_arr, rho), &.{e_count}); // [E]
    const base_s = try g.add(pooled, bias32);

    // Reserve delta_e: row 1 top-2, row 0 top-2, row 2 top-1, row 3 top-1.
    var delta = try g.zeros(&.{e_count}, .float32);
    if (t > 1) {
        const r1 = try g.reshape(try g.sliceAxis(biased, 0, 1, 2), &.{e_count});
        delta = try applyReserveTier(g, delta, r1, e_count, @min(2, k), 400.0);
    }
    {
        const r0 = try g.reshape(try g.sliceAxis(biased, 0, 0, 1), &.{e_count});
        delta = try applyReserveTier(g, delta, r0, e_count, @min(2, k), 300.0);
    }
    if (t > 2) {
        const r2 = try g.reshape(try g.sliceAxis(biased, 0, 2, 3), &.{e_count});
        delta = try applyReserveTier(g, delta, r2, e_count, 1, 200.0);
    }
    if (t > 3) {
        const r3 = try g.reshape(try g.sliceAxis(biased, 0, 3, 4), &.{e_count});
        delta = try applyReserveTier(g, delta, r3, e_count, 1, 100.0);
    }

    const s_e = try g.add(base_s, delta);
    const shared_raw = if (k >= e_count)
        try g.arange(0, @floatFromInt(e_count), 1, .uint32)
    else blk: {
        const part = try g.argpartition(try g.neg(s_e), k - 1, 0);
        break :blk try g.astype(try g.sliceAxis(part, 0, 0, k), .uint32);
    };
    // Sort ascending so `repeat(S, T)` satisfies `gather_qmm(sorted_indices=true)` directly.
    const experts = try g.call(mlx.mlx_sort_axis, .{ shared_raw, @as(c_int, 0) });

    // Per-row renormalized power gates: rho_{i,e}^eta / sum_{e' in S} rho_{i,e'}^eta * scale.
    const rho_s = try g.take(rho, experts, 1); // [T, K_e]
    const rho_clamped = try g.maximum(rho_s, try g.scalar(1e-20, .float32));
    const rho_pow = try g.call(mlx.mlx_power, .{ rho_clamped, try g.scalar(BLOCK_SHARED_ETA, .float32) });
    const denom = try g.addScalar(try g.sum(rho_pow, -1, true), 1e-20);
    var scores = try g.div(rho_pow, denom);
    if (scale != 1.0) scores = try g.mulScalar(scores, scale);
    return .{ .experts = experts, .scores = scores };
}

/// Nemotron-H MoE block: runs exact native `NemotronMoe` on all non-bidirectional passes (including
/// Pass 2 verify and serial decode), and switches to block-shared routing (Eq. 9) on bidirectional
/// multi-row draft blocks so Pass 1 reads only `K_e` experts per layer.
pub const Moe = struct {
    pub const kind: block.Kind = .mlp;
    pub const supports_batched_rows = false;
    pub const serves_bidirectional = true;
    pub const Weights = b.nemotron_moe.NemotronMoe.Weights;

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (!c.bidirectional or c.rows <= 1) return b.nemotron_moe.NemotronMoe.forward(w, c, x);
        if (c.mode == .batched_rows) return error.BatchedRowsUnsupported;
        const g = c.g;
        const lane = c.row_exact;
        const sh = ops.shape(x);
        const t = sh[0] * sh[1];
        const x_flat = try g.reshape(x, &.{ t, sh[2] });

        var expert_in = x_flat;
        var d = sh[2];
        if (w.latent_in.w.ctx != null) {
            expert_in = try row_exact.linear(lane, g, &w.latent_in, x_flat);
            d = ops.shape(expert_in)[1];
        }

        const logits = (try row_exact.router(lane, g, w.router_rows, x_flat)) orelse try row_exact.linear(lane, g, &w.router, x_flat);
        const rt = try blockSharedRoute(g, logits, w.expert_bias, w.routing.k, w.routing.scale);
        const k = ops.shape(rt.experts)[0];

        // Pack inputs grouped by shared expert: [k, T, D] -> [k * T, 1, D] with sorted indices [k * T].
        const x_k = try g.broadcast(try g.reshape(expert_in, &.{ 1, t, d }), &.{ k, t, d });
        const x_rep = try g.reshape(try g.contiguous(x_k), &.{ k * t, 1, d });
        const sel = try g.repeat(rt.experts, t, 0);

        const h = try gatherMm(g, x_rep, &w.fc1, .{}, sel, true);
        const act = try g.square(try g.maximum(h, try g.scalar(0, ops.dtype(h))));
        const y_raw = try gatherMm(g, act, &w.fc2, .{}, sel, true);
        const y_tkd = try g.transpose(try g.reshape(y_raw, &.{ k, t, d }), &.{ 1, 0, 2 });

        const summed = try g.sum(try g.mul(y_tkd, try g.expandDims(rt.scores, -1)), 1, false);
        var routed = try g.astype(summed, ops.dtype(y_tkd));
        if (w.latent_out.w.ctx != null) routed = try row_exact.linear(lane, g, &w.latent_out, routed);
        const combined = if (try sharedExpert(w, lane, g, x_flat)) |sx| try g.add(routed, sx) else routed;
        return g.reshape(combined, &.{ sh[0], sh[1], ops.shape(routed)[1] });
    }

    pub fn fold(w: *const Weights, c: *Ctx, normed: Array, h: Array, next_norm: Array) !?block.End {
        if (c.bidirectional and c.rows > 1) return null;
        return b.nemotron_moe.NemotronMoe.fold(w, c, normed, h, next_norm);
    }

    fn sharedExpert(w: *const Weights, lane: row_exact.Lane, g: *Graph, x_flat: Array) !?Array {
        if (w.shared_up.w.ctx == null) return null;
        const act = (try row_exact.reluSqUp(lane, g, &w.shared_up, x_flat)) orelse blk: {
            const u = try row_exact.linear(lane, g, &w.shared_up, x_flat);
            break :blk try g.square(try g.maximum(u, try g.scalar(0, ops.dtype(u))));
        };
        return try row_exact.linear(lane, g, &w.shared_down, act);
    }

    fn gatherMm(g: *Graph, x: Array, bank: *const Linear, lhs: Array, rhs: Array, is_sorted: bool) !Array {
        var r = mlx.mlx_array_new();
        gatherExpertMm(&r, x, bank.w, bank.s, bank.b, lhs, rhs, bank.bits, bank.group_size, bank.mode, is_sorted, g.s) catch |e| {
            _ = mlx.mlx_array_free(r);
            return e;
        };
        return g.adopt(r);
    }
};

// ── tests ──

const testing = std.testing;

test "nemotron_h solospec: parseModuleName maps attention and Mamba prefixes and rejects experts" {
    const cases = [_]struct { raw: []const u8, layer: usize, slot: TargetSlot }{
        .{ .raw = "backbone.layers.3.mixer.q_proj", .layer = 3, .slot = .q },
        .{ .raw = "language_model.backbone.layers.12.mixer.o_proj.linear", .layer = 12, .slot = .o },
        .{ .raw = "llm.backbone.layers.0.mixer.in_proj", .layer = 0, .slot = .mamba_in },
        .{ .raw = "layers.7.mixer.out_proj", .layer = 7, .slot = .mamba_out },
        .{ .raw = "model.layers.2.self_attn.k_proj", .layer = 2, .slot = .k },
        .{ .raw = "layers.5.mixer.up_proj", .layer = 5, .slot = .mlp_up },
    };
    for (cases) |tc| {
        const got = parseModuleName(tc.raw) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(tc.layer, got.layer);
        try testing.expectEqual(tc.slot, got.slot);
    }
    try testing.expect(parseModuleName("backbone.layers.2.mixer.switch_mlp.fc1") == null);
    try testing.expect(parseModuleName("backbone.layers.2.mixer.gate") == null);
    try testing.expect(parseModuleName("backbone.embeddings") == null);
}

test "nemotron_h solospec: depthWeights matches paper App. A.3 schedule for block of 8" {
    var w8: [8]f32 = undefined;
    depthWeights(&w8);
    try testing.expectEqualSlices(f32, &.{ 0, 10, 8, 7, 6, 5, 4, 3 }, &w8);
    var w12: [12]f32 = undefined;
    depthWeights(&w12);
    try testing.expectEqualSlices(f32, &.{ 0, 10, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1 }, &w12);
}

// Bar: block-shared routing (Eq. 9) selects one shared top-K_e expert set honoring the reserve
// priority (row 1 top-2, row 0 top-2, row 2 top-1, row 3 top-1, then pooled scores) and computes
// unbiased power-scaled gates (eta=0.8) scaled by routed_scaling_factor.
test "nemotron_h solospec: blockSharedRoute obeys Eq. 9 reserve, pool fill, and eta=0.8 gates" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(a, s);
    defer g.deinit();

    // 8 rows, 10 experts, K_e = 6:
    //   row 1 (first draft): top-2 = {2, 5}
    //   row 0 (pending):     top-2 = {0, 5} (5 overlaps with row 1 -> adds 0)
    //   row 2 (second draft): top-1 = {7}
    //   row 3 (third draft):  top-1 = {2}   (overlaps -> adds nothing)
    //   Reserved unique = {0, 2, 5, 7} (4 experts). Remaining 2 slots filled by pooled score + bias:
    //   rows 4..7 favor experts 8 and 9, and bias lifts expert 9 -> pool adds {8, 9}.
    var logits_data: [8 * 10]f32 = @splat(-4.0);
    // Row 0: pending prefers 0, 5
    logits_data[0 * 10 + 0] = 3.0;
    logits_data[0 * 10 + 5] = 2.0;
    // Row 1: first draft prefers 2, 5
    logits_data[1 * 10 + 2] = 4.0;
    logits_data[1 * 10 + 5] = 2.5;
    // Row 2: second draft prefers 7
    logits_data[2 * 10 + 7] = 3.5;
    // Row 3: third draft prefers 2
    logits_data[3 * 10 + 2] = 3.0;
    // Rows 1..7 give moderate probability to 8 and 9 so pooled score selects them over 1, 3, 4, 6.
    for (1..8) |r| {
        logits_data[r * 10 + 8] = 0.8;
        logits_data[r * 10 + 9] = 0.6;
    }
    var bias_data: [10]f32 = @splat(0.0);
    bias_data[9] = 0.5; // bias enters selection only, NOT the mixing gates

    const logits = try g.fromSlice(f32, &logits_data, &.{ 8, 10 });
    const bias = try g.fromSlice(f32, &bias_data, &.{10});
    const scale: f32 = 2.5;
    const rt = try blockSharedRoute(&g, logits, bias, 6, scale);
    try ops.evalMany(&.{ rt.experts, rt.scores });

    const exp_ptr = mlx.mlx_array_data_uint32(rt.experts) orelse return error.TestUnexpectedResult;
    try testing.expectEqualSlices(u32, &.{ 0, 2, 5, 7, 8, 9 }, exp_ptr[0..6]);

    // Check per-row unbiased power-scaled gates (eta = 0.8) against f64 reference.
    const sc_ptr = mlx.mlx_array_data_float32(rt.scores) orelse return error.TestUnexpectedResult;
    const picked = [_]usize{ 0, 2, 5, 7, 8, 9 };
    for (0..8) |r| {
        var pows: [6]f64 = undefined;
        var sum: f64 = 0.0;
        for (picked, 0..) |e, j| {
            const z: f64 = logits_data[r * 10 + e];
            const rho: f64 = 1.0 / (1.0 + @exp(-z));
            pows[j] = std.math.pow(f64, rho, BLOCK_SHARED_ETA);
            sum += pows[j];
        }
        var row_sum: f32 = 0.0;
        for (0..6) |j| {
            const want: f32 = @floatCast(pows[j] / sum * @as(f64, scale));
            const got = sc_ptr[r * 6 + j];
            try testing.expectApproxEqAbs(want, got, 1e-5);
            row_sum += got;
        }
        try testing.expectApproxEqAbs(scale, row_sum, 1e-4);
    }
}
