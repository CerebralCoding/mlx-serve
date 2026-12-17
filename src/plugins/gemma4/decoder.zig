//! The Gemma 4 dense decoder: the Gemma attention and GeGLU blocks between sandwich norms, per-layer embeddings (PLE)
//! added after each layer's MLP, a learned scalar on every layer's output, the logit softcap. Its own skeleton because
//! the PLE seam and the layer scalar fold into the residual kernels at decode, which `sdk/bases/decoder.zig`'s seams
//! do not carry. Serves prefill, decode, verify and batched rows.
//! copied_from: sdk/bases/decoder.zig (the layer loop), engines/mlx/forward/dense.zig (`forwardStandardWith`'s
//! seams and PLE order), engines/mlx/batched/dense.zig (the batched tick's), plugins/gemma4/ple.zig
//! (`computePLEInput`, `pleProject`), sdk/blocks/mlp/dense.zig (`residualTail`).

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const bases = @import("../../sdk/bases/bases.zig");
const run_mod = @import("../../sdk/bases/run.zig");
const kv = @import("../../sdk/bases/kv.zig");
const decoder_attn = @import("../../sdk/bases/blocks/decoder_attention.zig");
const sliding = @import("../../sdk/bases/blocks/sliding.zig");
const FUSED_ROWS_MAX_M = @import("../../sdk/blocks/linear/fused_rows.zig").FUSED_ROWS_MAX_M;
const fused_act = @import("../../sdk/blocks/mlp/fused_activations.zig");
const residual_norm = @import("../../sdk/blocks/norms/residual_norm.zig");
const Attention = @import("../gemma3/load.zig").Attention;
const Compiled = @import("../gemma3/compiled.zig").Compiled;
const gelu_ple = @import("gelu_ple.zig");
const moe = @import("moe.zig");

const b = bases.blocks;
const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = bases.Ctx;
const Linear = b.linear.Linear;
const Embed = b.embed.TableEmbed;
const Mlp = b.extras.GeGlu;
const Head = b.extras.SoftcapHead;

pub const Run = run_mod.Run;
pub const Out = run_mod.Out;

/// Every block serves batched rows.
pub const batches_decode = Attention.supports_batched_rows and Mlp.supports_batched_rows and moe.supports_batched_rows;
pub const serves_bidirectional = true;

/// A layer's per-layer-embedding gate, projection and norm.
pub const Ple = struct { gate: Linear, proj: Linear, norm: Array };

/// A 26B-A4B layer's routed half: the second feed-forward input norm, the two branch norms and the experts.
pub const MoeTail = struct {
    pre_ff_norm_2: Array,
    post_ff_norm_1: Array,
    post_ff_norm_2: Array,
    experts: moe.Weights,
};

pub const Layer = struct {
    input_norm: Array,
    attn: Attention.Weights,
    post_attn_norm: Array,
    pre_ff_norm: Array,
    mlp: Mlp.Weights,
    post_ff_norm: Array,
    /// `layer_scalar` (one element); null = none.
    layer_scalar: Array = .{},
    ple: ?Ple = null,
    /// Routed experts beside `mlp` (then the shared expert, its output normed by `post_ff_norm` after the sum).
    moe: ?MoeTail = null,
};

pub const Weights = struct {
    embed: Embed.Weights,
    /// `embed_tokens_per_layer`, `per_layer_model_projection` and its norm; `ple_dim` 0 = no PLE.
    ple_table: Linear = .{},
    ple_proj: Linear = .{},
    ple_proj_norm: Array = .{},
    ple_dim: c_int = 0,
    layers: []const Layer,
    final_norm: Array,
    head: Head.Weights,
    compiled: *const Compiled,
    /// Active SoloSpec MoE draft top-k override (0 = native `experts.top_k`).
    draft_moe_top_k: c_int = 0,
};

/// `h + [rms(delta, w_pre)]`, times `scale`, then `rms(sum, w_post)` when asked: one dispatch at a solo decode step
/// where the kernel takes the shape, else the composed ops. `pre_post_eps`: `w_pre` norms at the post-norm epsilon.
pub fn seam(c: *Ctx, h: Array, delta: Array, w_pre: Array, pre_post_eps: bool, scale: Array, w_post: Array) !bases.block.End {
    const g = c.g;
    const sh = c.shared;
    if (c.mode == .decode) {
        if (try residual_norm.fusedResidualNorm(g.s, h, delta, .{ .w1 = w_pre, .eps1 = if (pre_post_eps) sh.post_eps_arr else sh.eps_arr, .scale = scale, .w_post = w_post, .eps = sh.eps_arr })) |r| {
            const sum = g.adopt(r.sum) catch |e| {
                if (r.normed.ctx != null) _ = mlx.mlx_array_free(r.normed);
                return e;
            };
            return .{ .h = sum, .normed = if (r.normed.ctx != null) try g.adopt(r.normed) else null };
        }
    }
    const nb = if (w_pre.ctx != null) try g.rmsNorm(delta, w_pre, if (pre_post_eps) sh.post_eps else sh.eps) else delta;
    var sum = try g.add(h, nb);
    if (scale.ctx != null) sum = try g.mul(sum, scale);
    return .{ .h = sum, .normed = if (w_post.ctx != null) try g.rmsNorm(sum, w_post, sh.eps) else null };
}

/// Every layer's per-layer input `[B, S, layers, ple_dim]`: the per-layer table rows of `ids` scaled by
/// `sqrt(ple_dim)`, plus the normed projection of the embeddings `h`, over `sqrt(2)`.
fn pleInput(w: *const Weights, c: *Ctx, ids: Array, h: Array) !Array {
    const g = c.g;
    const ish = ops.shape(ids);
    const bsz = ish[0];
    const seq = ish[1];
    const n_layers: c_int = @intCast(w.layers.len);
    const shape4 = [_]c_int{ bsz, seq, n_layers, w.ple_dim };
    const rows = try b.embed.gatherRows(g, &w.ple_table, try g.reshape(ids, &.{bsz * seq}), .bfloat16);
    const emb = try g.mul(try g.reshape(rows, &shape4), try g.scalar(@sqrt(@as(f32, @floatFromInt(w.ple_dim))), .bfloat16));
    const hidden: c_int = ops.shape(h)[2];
    const proj = try g.mul(try b.head.project(g, &w.ple_proj, h), try g.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hidden))), .bfloat16));
    const normed = try g.rmsNorm(try g.reshape(proj, &shape4), w.ple_proj_norm, c.shared.eps);
    return g.mul(try g.add(normed, emb), try g.scalar(1.0 / @sqrt(2.0), .bfloat16));
}

/// `per_layer_projection(gelu(gate(h)) * ple[layer])`, not yet normed or added. A one-row step is one fused dispatch
/// where it serves.
pub fn pleProject(compiled: *const Compiled, c: *Ctx, p: *const Ple, h: Array, ple_input: Array) !Array {
    const g = c.g;
    const sh = ops.shape(ple_input);
    const li: c_int = @intCast(c.layer);
    const slice = try g.slice(ple_input, &.{ 0, 0, li, 0 }, &.{ sh[0], sh[1], li + 1, sh[3] });
    const ple = try g.reshape(slice, &.{ sh[0], sh[1], sh[3] });
    const gate = try p.gate.forward(g, h);
    const dt = ops.dtype(gate);
    if (sh[0] * sh[1] == 1 and p.proj.lora_count == 0) blk: {
        const table = try compiled.geluTable(dt);
        if (table.ctx == null) break :blk;
        if (try gelu_ple.fusedGeluPleProj(g.s, gate, ple, table, p.proj.w, p.proj.s, p.proj.b, .{ .bits = p.proj.bits, .group_size = p.proj.group_size, .mode = p.proj.mode })) |y| return g.adopt(y);
    }
    const table: Array = if (fused_act.swigluFusedEnabled() and (dt == .bfloat16 or dt == .float16)) try compiled.geluTable(dt) else .{};
    const gated = if (table.ctx != null) (if (try fused_act.tableGateMul(g.s, .gelu_tanh, gate, ple, table, null)) |y| try g.adopt(y) else null) else null;
    return p.proj.forward(g, gated orelse try g.mul(try g.adopt(try compiled.geluOf(gate)), ple));
}

/// A 26B-A4B layer after attention (the engine's `gemma4MoeLayerTail`): the attention seam yields both feed-forward
/// inputs, the shared MLP reads one and the experts the other (routed off the raw residual), and the two outputs,
/// each normed, sum into one more norm before the residual add and the layer scalar. At a decode step each seam is
/// one dispatch.
fn moeTail(c: *Ctx, h: Array, attn: Array, L: *const Layer, mt: *const MoeTail, scalar: Array, next: Array, draft_moe_top_k: c_int) !bases.block.End {
    const g = c.g;
    const sh = c.shared;
    const decode = c.mode == .decode;
    var hm: Array = undefined;
    var shared_in: Array = undefined;
    var expert_in: Array = undefined;
    const seam1 = if (decode) try residual_norm.fusedResidualNorm(g.s, h, attn, .{ .w1 = L.post_attn_norm, .eps1 = sh.eps_arr, .w_post = L.pre_ff_norm, .w_post2 = mt.pre_ff_norm_2, .eps = sh.eps_arr }) else null;
    if (seam1) |r| {
        hm = try g.adopt(r.sum);
        shared_in = try g.adopt(r.normed);
        expert_in = try g.adopt(r.normed2);
    } else {
        hm = try g.add(h, try g.rmsNorm(attn, L.post_attn_norm, sh.eps));
        shared_in = try g.rmsNorm(hm, L.pre_ff_norm, sh.eps);
        expert_in = try g.rmsNorm(hm, mt.pre_ff_norm_2, sh.eps);
    }
    const shared_out = try Mlp.forward(&L.mlp, c, shared_in);
    const expert_out = try moe.forward(&mt.experts, g, sh.eps, hm, expert_in, draft_moe_top_k);
    if (decode) {
        if (try residual_norm.fusedResidualNorm(g.s, hm, shared_out, .{
            .b2 = expert_out,
            .w1 = mt.post_ff_norm_1,
            .eps1 = sh.eps_arr,
            .w2 = mt.post_ff_norm_2,
            .eps2 = sh.eps_arr,
            .wc = L.post_ff_norm,
            .epsc = sh.eps_arr,
            .scale = scalar,
            .w_post = next,
            .eps = sh.eps_arr,
        })) |r| {
            const sum = g.adopt(r.sum) catch |e| {
                if (r.normed.ctx != null) _ = mlx.mlx_array_free(r.normed);
                return e;
            };
            return .{ .h = sum, .normed = if (r.normed.ctx != null) try g.adopt(r.normed) else null };
        }
    }
    const combined = try g.add(try g.rmsNorm(shared_out, mt.post_ff_norm_1, sh.eps), try g.rmsNorm(expert_out, mt.post_ff_norm_2, sh.eps));
    var out = try g.add(hm, try g.rmsNorm(combined, L.post_ff_norm, sh.eps));
    if (scalar.ctx != null) out = try g.mul(out, scalar);
    return .{ .h = out, .normed = null };
}

/// A dense layer after attention: the sandwich-normed GeGLU, then the per-layer input's seam where the layer has one.
fn denseTail(w: *const Weights, c: *Ctx, h: Array, attn: Array, L: *const Layer, next: Array, ple_input: Array) !bases.block.End {
    const mid = try seam(c, h, attn, L.post_attn_norm, true, .{}, L.pre_ff_norm);
    const ff = mid.normed orelse try c.g.rmsNorm(mid.h, L.pre_ff_norm, c.shared.eps);
    const down = try Mlp.forward(&L.mlp, c, ff);
    const p = if (ple_input.ctx != null) L.ple else null;
    if (p == null) return seam(c, mid.h, down, L.post_ff_norm, true, L.layer_scalar, next);
    const end = try seam(c, mid.h, down, L.post_ff_norm, true, .{}, .{});
    return seam(c, end.h, try pleProject(w.compiled, c, &p.?, end.h, ple_input), p.?.norm, false, L.layer_scalar, next);
}

const perm = [_]c_int{ 0, 2, 1, 3 };
const swap_bs = [_]c_int{ 2, 1, 0, 3 };

/// Per-forward cache of bidirectional sliding masks, tree ancestry masks, and per-node RoPE offsets.
const SoloSpecMasks = struct {
    parent: *Graph,
    tree_offs: Array = .{},
    entries: [4]Entry = undefined,
    len: usize = 0,

    const Kind = enum { bidir_sliding, tree };
    const Entry = struct { kind: Kind, s: c_int, kv_len: c_int, window: u32, mask: Array };

    fn treeOffsets(m: *SoloSpecMasks, offset: c_int, depth: Array) !Array {
        if (m.tree_offs.ctx != null) return m.tree_offs;
        var sc = m.parent.scope();
        defer sc.deinit();
        const offs = try sc.add(depth, try sc.adopt(mlx.mlx_array_new_int(offset)));
        m.tree_offs = try m.parent.keep(offs);
        return m.tree_offs;
    }

    fn find(m: *const SoloSpecMasks, kind: Kind, s: c_int, kv_len: c_int, window: u32) ?Array {
        for (m.entries[0..m.len]) |e| {
            if (e.kind == kind and e.s == s and e.kv_len == kv_len and e.window == window) return e.mask;
        }
        return null;
    }

    fn store(m: *SoloSpecMasks, kind: Kind, s: c_int, kv_len: c_int, window: u32, mask: Array) !Array {
        const kept = try m.parent.keep(mask);
        if (m.len < m.entries.len) {
            m.entries[m.len] = .{ .kind = kind, .s = s, .kv_len = kv_len, .window = window, .mask = kept };
            m.len += 1;
        }
        return kept;
    }

    /// `[1, 1, s, kv_len]` bf16: bidirectional inside the `s`-token block `[p .. kv_len)`, sliding window over
    /// prefix `[0 .. p)` where `p = kv_len - s` (prefix key `j` visible to block row `i` iff `(p + i) - j < window`).
    fn bidirSlidingMask(m: *SoloSpecMasks, s: c_int, kv_len: c_int, window: u32) !Array {
        if (m.find(.bidir_sliding, s, kv_len, window)) |hit| return hit;
        var sc = m.parent.scope();
        defer sc.deinit();
        const g = &sc;
        const p = kv_len - s;
        const rows = try g.reshape(try g.arange(@floatFromInt(p), @floatFromInt(kv_len), 1, .int32), &.{ s, 1 });
        const cols = try g.reshape(try g.arange(0, @floatFromInt(kv_len), 1, .int32), &.{ 1, kv_len });
        const in_prefix = try g.less(cols, try g.adopt(mlx.mlx_array_new_int(p)));
        const too_far = try g.call(mlx.mlx_greater_equal, .{ try g.sub(rows, cols), try g.adopt(mlx.mlx_array_new_int(@intCast(window))) });
        const masked = try g.call(mlx.mlx_logical_and, .{ in_prefix, too_far });
        const raw = try g.where(masked, try g.scalar(-std.math.inf(f32), .bfloat16), try g.scalar(0, .bfloat16));
        return m.store(.bidir_sliding, s, kv_len, window, try g.reshape(raw, &.{ 1, 1, s, kv_len }));
    }

    /// `[1, 1, s, kv_len]` bf16: each tree node `r` attends to its ancestors in `path[r][0 .. depth[r]]` and
    /// committed prefix keys `[0 .. p)`, both gated by `window` when `window > 0`.
    fn treeMask(m: *SoloSpecMasks, t: @FieldType(bases.block.Tree, "attn"), s: c_int, kv_len: c_int, window: u32) !Array {
        if (m.find(.tree, s, kv_len, window)) |hit| return hit;
        var sc = m.parent.scope();
        defer sc.deinit();
        const g = &sc;
        const p = kv_len - s;
        const maxd = t.max_depth + 1;
        const d_idx = try g.reshape(try g.arange(0, @floatFromInt(maxd), 1, .int32), &.{ 1, maxd, 1 });
        const d_row = try g.reshape(t.depth, &.{ s, 1, 1 });
        var valid_d = try g.call(mlx.mlx_less_equal, .{ d_idx, d_row });
        if (window > 0) {
            const within = try g.less(try g.sub(d_row, d_idx), try g.adopt(mlx.mlx_array_new_int(@intCast(window))));
            valid_d = try g.call(mlx.mlx_logical_and, .{ valid_d, within });
        }
        const cols = try g.reshape(try g.arange(0, @floatFromInt(s), 1, .int32), &.{ 1, 1, s });
        const p_exp = try g.reshape(t.path, &.{ s, maxd, 1 });
        const match = try g.call(mlx.mlx_logical_and, .{ try g.equal(p_exp, cols), valid_d });
        const axis1 = [_]c_int{1};
        const tree_vis = try g.call(mlx.mlx_any_axes, .{ match, &axis1, @as(usize, 1), false });
        const vis = if (p > 0) blk: {
            const pfx_vis = if (window > 0) wblk: {
                const j = try g.reshape(try g.arange(0, @floatFromInt(p), 1, .int32), &.{ 1, p });
                const dr2 = try g.reshape(t.depth, &.{ s, 1 });
                const dist = try g.add(try g.sub(try g.adopt(mlx.mlx_array_new_int(p)), j), dr2);
                break :wblk try g.less(dist, try g.adopt(mlx.mlx_array_new_int(@intCast(window))));
            } else try g.full(&.{ s, p }, try g.adopt(mlx.mlx_array_new_bool(true)), .bool_);
            break :blk try g.concat(&.{ pfx_vis, tree_vis }, 1);
        } else tree_vis;
        const raw = try g.where(vis, try g.scalar(0, .bfloat16), try g.scalar(-std.math.inf(f32), .bfloat16));
        return m.store(.tree, s, kv_len, window, try g.reshape(raw, &.{ 1, 1, s, kv_len }));
    }
};

/// Rope `[1, H, S, D]` with each row `r` at its own position `offsets[r]` (tree verify).
fn ropeTree(g: *Graph, x: Array, geo: *const decoder_attn.Geo, offsets: Array) !Array {
    if (geo.nope) return x;
    const moved = try g.transpose(x, &swap_bs); // [S, H, 1, D]
    const roped = try decoder_attn.ropeDyn(g, moved, geo, offsets);
    return g.transpose(roped, &swap_bs); // [1, H, S, D]
}

/// Gemma 4 attention for SoloSpec bidirectional draft blocks (`c.bidirectional`) and draft-tree verifies (`c.tree`).
fn solospecAttention(w: *const Attention.Weights, c: *Ctx, masks: *SoloSpecMasks, x: Array) !Array {
    if (c.caches.len == 0) return error.BidirectionalUnsupported;
    const g = c.g;
    const geo = &w.geo;
    const s = c.rows;
    const offset: c_int = @intCast(c.offset());
    const src = w.kv_source;
    const kev = w.k_eq_v;

    const fused_rows = w.qkv.built() and s <= FUSED_ROWS_MAX_M;
    const all: Array = if (fused_rows) try w.qkv.lin.forward(g, x) else .{};
    const q = if (fused_rows) try w.qkv.part(g, all, 0) else try w.q.forward(g, x);
    const q_r = try g.reshape(q, &.{ 1, s, geo.heads, geo.head_dim });
    var own_k: Array = .{};
    var own_v: Array = .{};
    if (src == null) {
        own_k = if (fused_rows) try w.qkv.part(g, all, 1) else try w.k.forward(g, x);
        own_v = if (kev) own_k else if (fused_rows) try w.qkv.part(g, all, 2) else try w.v.forward(g, x);
    }

    const tree_offs: ?Array = if (c.tree) |t| try masks.treeOffsets(offset, t.attn.depth) else null;
    const q_n = if (w.q_norm.ctx != null) try g.rmsNorm(q_r, w.q_norm, c.shared.eps) else q_r;
    const q_t = try g.transpose(q_n, &perm);
    const q_rope = if (tree_offs) |offs| try ropeTree(g, q_t, geo, offs) else try decoder_attn.ropeAt(g, q_t, geo, offset);

    const window = w.window;
    const span = sliding.slidingTailSpan(window, @intCast(s), sliding.SLIDING_TRIM_UNBOUNDED);
    var view: abi.KvView = if (src) |l|
        try kv.view(c, c.cache(), l)
    else blk: {
        const kv_shape = [_]c_int{ 1, s, geo.kv_heads, geo.head_dim };
        const k_r = try g.reshape(own_k, &kv_shape);
        const v_r = try g.reshape(own_v, &kv_shape);
        const k_n = if (w.k_norm.ctx != null) try g.rmsNorm(k_r, w.k_norm, c.shared.eps) else k_r;
        const v_n = if (w.v_norm.ctx != null) try g.rmsNorm(v_r, w.v_norm, c.shared.eps) else v_r;
        const k_t = try g.transpose(k_n, &perm);
        const k_rope = if (tree_offs) |offs| try ropeTree(g, k_t, geo, offs) else try decoder_attn.ropeAt(g, k_t, geo, offset);
        break :blk try kv.appendSliding(c, c.cache(), k_rope, try g.transpose(v_n, &perm), if (window > 0) span else 0, window, w.ring);
    };
    defer kv.release(c, &view);
    const dv = kv.dense(view);
    const kv_len: c_int = mlx.getShape(dv.k)[2];

    const out = if (c.tree) |t| blk: {
        const mask = try masks.treeMask(t.attn, s, kv_len, window);
        break :blk try decoder_attn.sdpaRaw(g, q_rope, dv.k, dv.v, geo.scale, "array", mask, false);
    } else if (window > 0 and kv_len > s and kv_len > @as(c_int, @intCast(window))) blk: {
        const mask = try masks.bidirSlidingMask(s, kv_len, window);
        break :blk try decoder_attn.sdpaRaw(g, q_rope, dv.k, dv.v, geo.scale, "array", mask, false);
    } else try decoder_attn.sdpaRaw(g, q_rope, dv.k, dv.v, geo.scale, "", .{}, false);

    return w.o.forward(g, try g.mergeHeads(out));
}

/// One forward of `ids` (`[slots, rows]` int32). Results are owned by `g`.
pub fn forward(w: *const Weights, shared: *const bases.Shared, g: *Graph, ids: Array, run: Run) !Out {
    var c = run.ctx(g, shared);
    // Masks built once for every layer (a sliding layer's band was rebuilt per layer).
    var memo: bases.block.Memo = .{ .g = g };
    c.memo = &memo;
    var masks: SoloSpecMasks = .{ .parent = g };
    var h = try run.input(g, if (run.embeds.ctx == null) try Embed.forward(&w.embed, &c, ids) else .{}, ids);
    // Per-layer inputs read the text tokens only: an image position's id is 0 (the reference's `text_mask`).
    const img = run.placeholders.image;
    const ple_ids = if (run.media.ctx != null and img > 0) try g.where(try g.equal(ids, try g.scalar(@floatFromInt(img), .int32)), try g.scalar(0, .int32), ids) else ids;
    const ple_input: Array = if (w.ple_dim > 0) try pleInput(w, &c, ple_ids, h) else .{};

    var carried: ?Array = null;
    for (w.layers, 0..) |*L, i| {
        var lg = g.scope();
        defer lg.deinit();
        c.g = &lg;
        c.layer = @intCast(i);
        const fuse = c.mode == .decode;
        const next: Array = if (!fuse) .{} else if (i + 1 < w.layers.len) w.layers[i + 1].input_norm else w.final_norm;
        const normed = carried orelse try lg.rmsNorm(h, L.input_norm, shared.eps);
        const attn = if (c.bidirectional or c.tree != null)
            try solospecAttention(&L.attn, &c, &masks, normed)
        else
            try Attention.forward(&L.attn, &c, normed);
        const end = if (L.moe) |*mt|
            try moeTail(&c, h, attn, L, mt, L.layer_scalar, next, w.draft_moe_top_k)
        else
            try denseTail(w, &c, h, attn, L, next, ple_input);

        c.g = g;
        const old_h = h;
        h = try g.keep(end.h);
        g.drop(old_h);
        if (carried) |old| g.drop(old);
        carried = if (end.normed) |n| try g.keep(n) else null;
        try run.capture(g, @intCast(i), h);
        try run.cadence(i, w.layers.len, h);
    }
    c.g = g;
    const final = carried orelse try g.rmsNorm(h, w.final_norm, shared.eps);
    return run.finish(g, &c, final, Head, &w.head);
}
