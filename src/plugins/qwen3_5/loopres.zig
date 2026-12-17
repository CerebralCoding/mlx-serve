//! LoopRes (`R >= 2`) multi-head depth-wise router and looped forward over a dense `qwen3_5` trunk.
//!
//! Executes Prelude `[0, loop_start)`, Recurrent Core `[loop_start, loop_end)` for `R` passes (with independent
//! per-visit KV caches and GDN recurrent states via `CacheOps`), and Coda `[loop_end, num_hidden_layers)`.
//! All 23 adapter tensors load from `<model_dir>/loopres_adapter/adapter.safetensors` and execute in FP32.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const bases = @import("../../sdk/bases/bases.zig");
const block = @import("../../sdk/bases/block.zig");
const run_mod = @import("../../sdk/bases/run.zig");
const log = @import("../../sdk/util/log.zig");
const config = @import("config.zig");
const kernels = @import("loopres_kernels.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const LoopRes = config.LoopRes;
const gpa = std.heap.c_allocator;

/// One static source entry `(bank_idx, key_id, rel_id)` for a `(pass, site)` route.
pub const SourceEntry = struct {
    bank_idx: u32,
    key_id: u32,
    rel_id: u32,
};

/// Computes the exact source table for `(pass_idx, site_idx)` where `pass_idx >= 2` and `site_idx in 0..num_sites`.
pub fn staticSources(lr: LoopRes, num_sb: u32, pass_idx: u32, site_idx: u32, out: []SourceEntry) usize {
    const max_kid = 1 + lr.max_loops * num_sb - 1;
    const max_rid = max_kid;
    var n: usize = 0;

    if (lr.include_prelude) {
        out[n] = .{ .bank_idx = 0, .key_id = 0, .rel_id = 0 };
        n += 1;
    }

    const r_start: u32 = if (lr.window == 0) 1 else if (pass_idx > lr.window) pass_idx - lr.window else 1;
    var r_prev = r_start;
    while (r_prev < pass_idx) : (r_prev += 1) {
        const lag = pass_idx - r_prev;
        if (lr.granularity == .superblock) {
            for (0..num_sb) |s_prev_u| {
                const s_prev: u32 = @intCast(s_prev_u);
                out[n] = .{
                    .bank_idx = 1 + (r_prev - 1) * num_sb + s_prev,
                    .key_id = @min(1 + (r_prev - 1) * num_sb + s_prev, max_kid),
                    .rel_id = @min(1 + lag * num_sb + s_prev, max_rid),
                };
                n += 1;
            }
        } else {
            const s_prev = num_sb - 1;
            out[n] = .{
                .bank_idx = 1 + (r_prev - 1) * num_sb + s_prev,
                .key_id = @min(1 + (r_prev - 1) * num_sb + s_prev, max_kid),
                .rel_id = @min(1 + lag * num_sb + s_prev, max_rid),
            };
            n += 1;
        }
    }

    if (site_idx > 0) {
        if (lr.granularity == .superblock) {
            const s_upper = @min(site_idx, num_sb);
            for (0..s_upper) |s_cur_u| {
                const s_cur: u32 = @intCast(s_cur_u);
                out[n] = .{
                    .bank_idx = 1 + (pass_idx - 1) * num_sb + s_cur,
                    .key_id = @min(1 + (pass_idx - 1) * num_sb + s_cur, max_kid),
                    .rel_id = @min(1 + s_cur, max_rid),
                };
                n += 1;
            }
        } else {
            const s_cur = num_sb - 1;
            out[n] = .{
                .bank_idx = 1 + (pass_idx - 1) * num_sb + s_cur,
                .key_id = @min(1 + (pass_idx - 1) * num_sb + s_cur, max_kid),
                .rel_id = @min(1 + s_cur, max_rid),
            };
            n += 1;
        }
    }

    return n;
}

/// Pre-gathered FP32 weights for one `(pass_idx, site_idx)` routing site.
const SiteSpec = struct {
    bank_ids: []u32,
    /// `[K, H, d_h]` contiguous f32 key offsets gathered for this site's sources.
    k_loop_g: Array,
    /// `[H, K]` contiguous f32 relative bias.
    rel_bias_g: Array,
    /// `[1, D]` f32 pseudo-query vector.
    w_pseudo_s: Array,

    fn deinit(sp: *SiteSpec) void {
        gpa.free(sp.bank_ids);
        if (sp.k_loop_g.ctx != null) _ = mlx.mlx_array_free(sp.k_loop_g);
        if (sp.rel_bias_g.ctx != null) _ = mlx.mlx_array_free(sp.rel_bias_g);
        if (sp.w_pseudo_s.ctx != null) _ = mlx.mlx_array_free(sp.w_pseudo_s);
    }
};

/// Loaded FP32 LoopRes router weights and pre-gathered per-site buffers.
pub const Router = struct {
    cfg: LoopRes,
    hidden: u32,
    interval: u32,
    num_sb: u32,
    num_sites: u32,
    head_dim: u32,
    eps: f32,
    scale: f32,
    /// Gemma RMSNorm scale `1.0 + norm_key.weight` reshaped `[H, d_h]` f32.
    norm_key_scale_h: Array = .{},
    /// `[1]` f32 epsilon buffer passed to `msv_loopres_inv_rms`.
    eps_arr: Array = .{},
    /// Gemma RMSNorm scale `1.0 + norm_query.weight` (`[D]` f32), empty when `query_rank == 0`.
    norm_query_scale: Array = .{},
    /// Transposed low-rank query projections per site (`[D, rank]` and `[rank, D]` f32).
    a_q_t: []Array = &.{},
    b_q_t: []Array = &.{},
    /// Flat `[num_loops - 1][num_sites]` table indexed as `(pass_idx - 2) * num_sites + site_idx`.
    sites: []SiteSpec = &.{},

    pub fn deinit(r: *Router) void {
        if (r.norm_key_scale_h.ctx != null) _ = mlx.mlx_array_free(r.norm_key_scale_h);
        if (r.eps_arr.ctx != null) _ = mlx.mlx_array_free(r.eps_arr);
        if (r.norm_query_scale.ctx != null) _ = mlx.mlx_array_free(r.norm_query_scale);
        for (r.a_q_t) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(r.a_q_t);
        for (r.b_q_t) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        gpa.free(r.b_q_t);
        for (r.sites) |*sp| sp.deinit();
        gpa.free(r.sites);
        r.* = undefined;
    }

    fn siteOf(r: *const Router, pass_idx: u32, site_idx: u32) *const SiteSpec {
        return &r.sites[(pass_idx - 2) * r.num_sites + site_idx];
    }

    /// Loads `<model_dir>/loopres_adapter/adapter.safetensors` into exact FP32 router buffers.
    pub fn load(model_dir: []const u8, c: *const config.Config, lr: LoopRes, s: mlx.mlx_stream) !Router {
        const path = try std.fmt.allocPrintSentinel(gpa, "{s}/loopres_adapter/adapter.safetensors", .{model_dir}, 0);
        defer gpa.free(path);
        // Check file existence first so a missing adapter never hits MLX's fatal safetensors error.
        const io = std.Io.Threaded.global_single_threaded.io();
        if (std.Io.Dir.openFileAbsolute(io, path, .{})) |f| {
            f.close(io);
        } else |_| return error.MissingWeight;

        var tensors = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(tensors);
        var meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        try mlx.check(mlx.mlx_load_safetensors(&tensors, &meta, path.ptr, mlx.weightLoadStream()));

        const r = try loadFromMap(tensors, c.hidden_size, c.full_attention_interval, c.rms_norm_eps, lr, s);
        log.info("[loopres] loaded adapter from {s}/loopres_adapter (R={d}, L{d}..{d}, visits={d}, heads={d}, rank={d})\n", .{
            model_dir, lr.num_loops, lr.loop_start, lr.loop_end, c.totalVisits(), lr.num_heads, lr.query_rank,
        });
        return r;
    }

    /// Builds a `Router` from a loaded safetensors map; evaluates and detaches all derived tensors before returning.
    pub fn loadFromMap(
        tensors: mlx.mlx_map_string_to_array,
        hidden: u32,
        interval: u32,
        eps: f32,
        lr: LoopRes,
        s: mlx.mlx_stream,
    ) !Router {
        const num_sb = lr.numSuperblocks(interval);
        const num_sites = lr.numSites(interval);
        const num_pass_slots = lr.numPassSlots();
        const num_key_ids = lr.numKeyIds(interval);
        const num_heads = lr.num_heads;
        const head_dim = hidden / num_heads;

        var r: Router = .{
            .cfg = lr,
            .hidden = hidden,
            .interval = interval,
            .num_sb = num_sb,
            .num_sites = num_sites,
            .head_dim = head_dim,
            .eps = eps,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
        };
        errdefer r.deinit();

        // Build and evaluate all FP32 weights in a child Graph so none pin the raw safetensors source.
        var g = Graph.init(gpa, s);
        defer g.deinit();

        const raw_nk = try getTensor(tensors, "loopres.norm_key.weight");
        defer _ = mlx.mlx_array_free(raw_nk);
        try expectShape(raw_nk, &.{@intCast(hidden)});
        const nk_f32 = try g.addScalar(try g.astype(raw_nk, .float32), 1.0);
        // Contiguous [H, d_h] layout expected by msv_loopres_depth_attn.
        r.norm_key_scale_h = g.escape(try g.contiguous(try g.reshape(nk_f32, &.{ @intCast(num_heads), @intCast(head_dim) })));
        r.eps_arr = g.escape(try g.fromSlice(f32, &.{eps}, &.{1}));

        const raw_kl = try getTensor(tensors, "loopres.k_loop");
        defer _ = mlx.mlx_array_free(raw_kl);
        try expectShape(raw_kl, &.{ @intCast(num_key_ids), @intCast(hidden) });
        const k_loop_f32 = try g.astype(raw_kl, .float32);

        const raw_wp = try getTensor(tensors, "loopres.w_pseudo");
        defer _ = mlx.mlx_array_free(raw_wp);
        try expectShape(raw_wp, &.{ @intCast(num_pass_slots), @intCast(num_sites), @intCast(hidden) });
        const w_pseudo_f32 = try g.astype(raw_wp, .float32);

        const raw_rb = try getTensor(tensors, "loopres.rel_bias");
        defer _ = mlx.mlx_array_free(raw_rb);
        const rel_bias_f32 = blk: {
            if (num_heads == 1 and ops.shape(raw_rb).len == 2) {
                try expectShape(raw_rb, &.{ @intCast(num_sites), @intCast(num_key_ids) });
                break :blk try g.reshape(try g.astype(raw_rb, .float32), &.{ @intCast(num_sites), 1, @intCast(num_key_ids) });
            }
            try expectShape(raw_rb, &.{ @intCast(num_sites), @intCast(num_heads), @intCast(num_key_ids) });
            break :blk try g.astype(raw_rb, .float32);
        };

        if (lr.query_rank > 0) {
            const raw_nq = try getTensor(tensors, "loopres.norm_query.weight");
            defer _ = mlx.mlx_array_free(raw_nq);
            try expectShape(raw_nq, &.{@intCast(hidden)});
            r.norm_query_scale = g.escape(try g.addScalar(try g.astype(raw_nq, .float32), 1.0));

            r.a_q_t = try gpa.alloc(Array, num_sites);
            @memset(r.a_q_t, .{});
            r.b_q_t = try gpa.alloc(Array, num_sites);
            @memset(r.b_q_t, .{});
            var kb: [64]u8 = undefined;
            for (0..num_sites) |site| {
                const a_raw = try getTensor(tensors, try std.fmt.bufPrintSentinel(&kb, "loopres.A_q.{d}", .{site}, 0));
                defer _ = mlx.mlx_array_free(a_raw);
                try expectShape(a_raw, &.{ @intCast(lr.query_rank), @intCast(hidden) });
                r.a_q_t[site] = g.escape(try g.contiguous(try g.transpose(try g.astype(a_raw, .float32), &.{ 1, 0 })));

                const b_raw = try getTensor(tensors, try std.fmt.bufPrintSentinel(&kb, "loopres.B_q.{d}", .{site}, 0));
                defer _ = mlx.mlx_array_free(b_raw);
                try expectShape(b_raw, &.{ @intCast(hidden), @intCast(lr.query_rank) });
                r.b_q_t[site] = g.escape(try g.contiguous(try g.transpose(try g.astype(b_raw, .float32), &.{ 1, 0 })));
            }
        }

        const active_passes = lr.num_loops - 1;
        r.sites = try gpa.alloc(SiteSpec, active_passes * num_sites);
        for (r.sites) |*sp| sp.* = .{ .bank_ids = &.{}, .k_loop_g = .{}, .rel_bias_g = .{}, .w_pseudo_s = .{} };

        var src_buf: [LoopRes.max_key_ids]SourceEntry = undefined;
        var kids_i32: [LoopRes.max_key_ids]i32 = undefined;
        var rids_i32: [LoopRes.max_key_ids]i32 = undefined;
        for (0..active_passes) |p_u| {
            const pass_idx: u32 = @intCast(p_u + 2);
            const p_slot: c_int = @intCast(@min(pass_idx - 2, num_pass_slots - 1));
            for (0..num_sites) |s_u| {
                const site_idx: u32 = @intCast(s_u);
                const k_len = staticSources(lr, num_sb, pass_idx, site_idx, &src_buf);
                if (k_len == 0) return error.InvalidLoopResShape;

                const sp = &r.sites[p_u * num_sites + s_u];
                sp.bank_ids = try gpa.alloc(u32, k_len);

                for (src_buf[0..k_len], 0..) |e, j| {
                    sp.bank_ids[j] = e.bank_idx;
                    kids_i32[j] = @intCast(e.key_id);
                    rids_i32[j] = @intCast(e.rel_id);
                }

                // Materialize contiguous [K, H, d_h] and [H, K] slices so depthAttn reads zero-copy.
                const k_idx = try g.fromSlice(i32, kids_i32[0..k_len], &.{@intCast(k_len)});
                const kl_g = try g.contiguous(try g.reshape(
                    try g.take(k_loop_f32, k_idx, 0),
                    &.{ @intCast(k_len), @intCast(num_heads), @intCast(head_dim) },
                ));
                sp.k_loop_g = g.escape(kl_g);

                const rb_site = try g.reshape(
                    try g.sliceAxis(rel_bias_f32, 0, @intCast(site_idx), @intCast(site_idx + 1)),
                    &.{ @intCast(num_heads), @intCast(num_key_ids) },
                );
                const r_idx = try g.fromSlice(i32, rids_i32[0..k_len], &.{@intCast(k_len)});
                sp.rel_bias_g = g.escape(try g.contiguous(try g.take(rb_site, r_idx, 1)));

                const wp_p = try g.sliceAxis(w_pseudo_f32, 0, p_slot, p_slot + 1);
                const wp_s = try g.sliceAxis(wp_p, 1, @intCast(site_idx), @intCast(site_idx + 1));
                sp.w_pseudo_s = g.escape(try g.contiguous(try g.reshape(wp_s, &.{ 1, @intCast(hidden) })));
            }
        }

        // Materialize every detached FP32 buffer before freeing the raw safetensors map.
        var to_eval: std.ArrayList(Array) = .empty;
        defer to_eval.deinit(gpa);
        try to_eval.append(gpa, r.norm_key_scale_h);
        try to_eval.append(gpa, r.eps_arr);
        if (r.norm_query_scale.ctx != null) try to_eval.append(gpa, r.norm_query_scale);
        try to_eval.appendSlice(gpa, r.a_q_t);
        try to_eval.appendSlice(gpa, r.b_q_t);
        for (r.sites) |sp| {
            try to_eval.append(gpa, sp.k_loop_g);
            try to_eval.append(gpa, sp.rel_bias_g);
            try to_eval.append(gpa, sp.w_pseudo_s);
        }
        try ops.evalMany(to_eval.items);
        return r;
    }

    /// Computes `[1, B*T]` FP32 `rsqrt(mean(v^2, -1) + eps)` once per bank state so keys normalize on the fly.
    pub fn computeInvRms(r: *const Router, g: *Graph, v: Array) !Array {
        var lg = g.scope();
        defer lg.deinit();
        const sh = ops.shape(v);
        const n_rows: c_int = sh[0] * sh[1];
        const v_2d = try lg.reshape(v, &.{ n_rows, sh[2] });
        if (try kernels.invRms(v_2d, r.eps_arr, g.s)) |inv| {
            const owned = try lg.adopt(inv);
            return g.keep(try lg.reshape(owned, &.{ 1, n_rows }));
        }
        const vf = try lg.astype(v_2d, .float32);
        const ms = try lg.mean(try lg.square(vf), -1, false);
        const inv = try lg.rsqrt(try lg.addScalar(ms, r.eps));
        return g.keep(try lg.reshape(inv, &.{ 1, n_rows }));
    }

    /// FP32 multi-head depth-wise attention over the bank at `(pass_idx, site_idx)`, returned in `h_curr`'s dtype.
    pub fn route(r: *const Router, g: *Graph, bank: []const Array, inv_rms_bank: []const Array, pass_idx: u32, site_idx: u32) !Array {
        var lg = g.scope();
        defer lg.deinit();

        const sp = r.siteOf(pass_idx, site_idx);
        const k_len = sp.bank_ids.len;
        const k_c: c_int = @intCast(k_len);
        const h_curr = bank[sp.bank_ids[k_len - 1]];
        const sh = ops.shape(h_curr);
        const act_dt = ops.dtype(h_curr);
        const batch: c_int = sh[0];
        const rows: c_int = sh[1];
        const n_rows: c_int = batch * rows;
        const hidden: c_int = @intCast(r.hidden);
        const heads: c_int = @intCast(r.cfg.num_heads);
        const dh: c_int = @intCast(r.head_dim);

        const q_full = blk: {
            if (r.cfg.query_rank > 0) {
                const hc_2d = try lg.reshape(h_curr, &.{ n_rows, hidden });
                const hc_f = try lg.astype(hc_2d, .float32);
                const hc_norm = try lg.rmsNorm(hc_f, r.norm_query_scale, r.eps);
                const q_mid = try lg.silu(try lg.matmul(hc_norm, r.a_q_t[site_idx]));
                const q_tok = try lg.matmul(q_mid, r.b_q_t[site_idx]);
                break :blk try lg.add(sp.w_pseudo_s, q_tok);
            }
            break :blk try lg.broadcast(sp.w_pseudo_s, &.{ n_rows, hidden });
        };
        const q_h = try lg.reshape(q_full, &.{ n_rows, heads, dh });

        var v_parts: [LoopRes.max_key_ids]Array = undefined;
        var inv_parts: [LoopRes.max_key_ids]Array = undefined;
        for (sp.bank_ids, 0..) |bidx, j| {
            v_parts[j] = try lg.reshape(bank[bidx], &.{ 1, n_rows, heads, dh });
            inv_parts[j] = inv_rms_bank[bidx];
        }
        const v_stack = try lg.concat(v_parts[0..k_len], 0);
        const inv_stack = try lg.concat(inv_parts[0..k_len], 0);

        if (try kernels.depthAttn(q_h, v_stack, inv_stack, r.norm_key_scale_h, sp.k_loop_g, sp.rel_bias_g, g.s)) |out_h| {
            const owned = try lg.adopt(out_h);
            return g.keep(try lg.reshape(owned, &.{ batch, rows, hidden }));
        }

        // Exact FP32 op-chain fallback on CPU streams or K > MAX_K.
        const v_f = try lg.astype(v_stack, .float32);
        const inv_4d = try lg.reshape(inv_stack, &.{ k_c, n_rows, 1, 1 });
        const nk_4d = try lg.reshape(r.norm_key_scale_h, &.{ 1, 1, heads, dh });
        const vn = try lg.mul(try lg.mul(v_f, inv_4d), nk_4d);
        const kl_4d = try lg.reshape(sp.k_loop_g, &.{ k_c, 1, heads, dh });
        const k_h = try lg.add(vn, kl_4d);
        const q_4d = try lg.reshape(q_h, &.{ 1, n_rows, heads, dh });
        const dots = try lg.sum(try lg.mul(q_4d, k_h), 3, false);
        const dots_nhk = try lg.transpose(try lg.mulScalar(dots, r.scale), &.{ 1, 2, 0 });
        const rb_3d = try lg.reshape(sp.rel_bias_g, &.{ 1, heads, k_c });
        const alpha = try lg.softmax(try lg.add(dots_nhk, rb_3d), 2, true);
        const alpha_4d = try lg.reshape(try lg.transpose(alpha, &.{ 2, 0, 1 }), &.{ k_c, n_rows, heads, 1 });
        const out_f32 = try lg.sum(try lg.mul(alpha_4d, v_f), 0, false);
        const out_dt = try lg.astype(out_f32, act_dt);
        return g.keep(try lg.reshape(out_dt, &.{ batch, rows, hidden }));
    }
};

fn getTensor(tensors: mlx.mlx_map_string_to_array, key: [:0]const u8) !Array {
    var arr = mlx.mlx_array_new();
    if (mlx.mlx_map_string_to_array_get(&arr, tensors, key.ptr) != 0 or arr.ctx == null) {
        _ = mlx.mlx_array_free(arr);
        return error.MissingWeight;
    }
    return arr;
}

fn expectShape(arr: Array, want: []const c_int) !void {
    const got = ops.shape(arr);
    if (got.len != want.len) return error.InvalidLoopResShape;
    for (got, want) |g, w| if (g != w) return error.InvalidLoopResShape;
}

/// A looped decoder base wrapping `Dense` (with `RmsNorm`, `Either(Gdn, GatedAttention)`, `GatedMlp`, `AddNorm`,
/// `LmHead`), ready for `run_mod.tableForward`.
pub fn Looped(comptime Base: type) type {
    const Embed = bases.blocks.embed.TableEmbed;
    const Norm = bases.blocks.norm.RmsNorm;
    const Mixer = @FieldType(Base.Layer, "mixer");
    const Mlp = bases.blocks.mlp.GatedMlp;
    const Seam = bases.blocks.seam.AddNorm;
    const Head = bases.blocks.head.LmHead;
    const MixerBlock = bases.Either(bases.blocks.gdn.Gdn, bases.blocks.gated_attention.GatedAttention);
    comptime {
        if (Mixer != MixerBlock.Weights) @compileError("loopres.Looped expects qwen3_5 Dense base");
    }

    return struct {
        pub const batches_decode = Base.batches_decode;
        pub const serves_bidirectional = Base.serves_bidirectional;

        pub const Weights = struct {
            trunk: Base.Weights,
            router: Router,
        };

        fn stepLayer(
            L: *const Base.Layer,
            c: *Ctx,
            g: *Graph,
            h: *Array,
            carried: *?Array,
            next_norm: ?*const Norm.Weights,
            visit: u32,
            total_visits: u32,
            capture_id: ?u32,
            run: run_mod.Run,
        ) !void {
            var lg = g.scope();
            defer lg.deinit();
            c.g = &lg;
            c.layer = visit;
            const normed = carried.* orelse try Norm.forward(&L.input_norm, c, h.*);
            const mixed = try MixerBlock.forward(&L.mixer, c, normed);
            const mid = try Seam.mid(c, h.*, mixed, .{}, Norm, &L.post_norm);
            const m = try Mlp.forward(&L.mlp, c, mid.normed);
            const end = try Seam.end(c, mid.h, m, .{}, Norm, next_norm);

            c.g = g;
            const old_h = h.*;
            h.* = try g.keep(end.h);
            g.drop(old_h);
            if (carried.*) |old| g.drop(old);
            carried.* = if (end.normed) |n| try g.keep(n) else null;
            if (capture_id) |cid| try run.capture(g, cid, h.*);
            try run.cadence(visit, total_visits, h.*);
        }

        pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: Array, run: run_mod.Run) !run_mod.Out {
            if (run.mode == .batched_rows and !batches_decode) return error.BatchedRowsUnsupported;
            const router = &w.router;
            const lr = router.cfg;
            const layers = w.trunk.layers;
            const num_layers: u32 = @intCast(layers.len);
            const total_visits = lr.totalVisits(num_layers);
            const interval = router.interval;
            const num_sb = router.num_sb;

            var c = run.ctx(g, shared);
            var memo: block.Memo = .{ .g = g };
            c.memo = &memo;

            var h = try run.input(g, if (run.embeds.ctx == null) try Embed.forward(&w.trunk.embed, &c, ids) else .{}, ids);
            if (run.stage == .head) {
                const final = try Norm.forward(&w.trunk.final_norm, &c, h);
                return run.finish(g, &c, final, Head, &w.trunk.head);
            }

            var carried: ?Array = null;
            var visit: u32 = 0;

            var bank: [LoopRes.max_key_ids]Array = @splat(.{});
            var inv_rms_bank: [LoopRes.max_key_ids]Array = @splat(.{});

            // 1. Prelude: physical layers [0, loop_start)
            for (0..lr.loop_start) |i_u| {
                const i: u32 = @intCast(i_u);
                const next: ?*const Norm.Weights = &layers[i + 1].input_norm;
                try stepLayer(&layers[i], &c, g, &h, &carried, next, visit, total_visits, i, run);
                visit += 1;
            }
            if (lr.include_prelude) {
                bank[0] = try g.keep(h);
                inv_rms_bank[0] = try router.computeInvRms(g, h);
            }

            // 2. Recurrent core Pass 1 (r == 1): physical layers [loop_start, loop_end)
            for (0..num_sb) |s_u| {
                const sb_base = lr.loop_start + @as(u32, @intCast(s_u)) * interval;
                for (0..interval) |k_u| {
                    const layer_idx = sb_base + @as(u32, @intCast(k_u));
                    const next: ?*const Norm.Weights = if (layer_idx + 1 < lr.loop_end) &layers[layer_idx + 1].input_norm else null;
                    try stepLayer(&layers[layer_idx], &c, g, &h, &carried, next, visit, total_visits, null, run);
                    visit += 1;
                }
                const bidx: usize = 1 + s_u;
                bank[bidx] = try g.keep(h);
                inv_rms_bank[bidx] = try router.computeInvRms(g, h);
            }

            // 3. Recurrent core Passes r = 2..R
            var r_pass: u32 = 2;
            while (r_pass <= lr.num_loops) : (r_pass += 1) {
                const is_last_pass = r_pass == lr.num_loops;
                for (0..num_sb) |s_u| {
                    const s_idx: u32 = @intCast(s_u);
                    if (lr.granularity == .superblock or s_idx == 0) {
                        const routed = try router.route(g, &bank, &inv_rms_bank, r_pass, s_idx);
                        g.drop(h);
                        h = routed;
                        if (carried) |old| {
                            g.drop(old);
                            carried = null;
                        }
                    }
                    const sb_base = lr.loop_start + s_idx * interval;
                    for (0..interval) |k_u| {
                        const layer_idx = sb_base + @as(u32, @intCast(k_u));
                        const at_sb_end = k_u + 1 == interval;
                        const next: ?*const Norm.Weights = if (!at_sb_end)
                            &layers[layer_idx + 1].input_norm
                        else if (lr.granularity == .core and s_idx + 1 < num_sb)
                            &layers[layer_idx + 1].input_norm
                        else
                            null;
                        // On the final pass, capture physical core layers 16..46 directly; layer 47 (loop_end - 1)
                        // captures after exit_attn below so zero-shot DFlash2 matches the reference.
                        const cap: ?u32 = if (is_last_pass and layer_idx + 1 < lr.loop_end) layer_idx else null;
                        try stepLayer(&layers[layer_idx], &c, g, &h, &carried, next, visit, total_visits, cap, run);
                        visit += 1;
                    }
                    const bidx: usize = 1 + (r_pass - 1) * num_sb + s_u;
                    bank[bidx] = try g.keep(h);
                    inv_rms_bank[bidx] = try router.computeInvRms(g, h);
                }
                if (lr.exit_attn) {
                    const exited = try router.route(g, &bank, &inv_rms_bank, r_pass, num_sb);
                    g.drop(h);
                    h = exited;
                    if (carried) |old| {
                        g.drop(old);
                        carried = null;
                    }
                }
                if (is_last_pass) {
                    try run.capture(g, lr.loop_end - 1, h);
                }
            }

            // Release bank tensors before running Coda so prefill chunks do not pin them.
            for (&bank) |*b| if (b.ctx != null) {
                g.drop(b.*);
                b.* = .{};
            };
            for (&inv_rms_bank) |*ib| if (ib.ctx != null) {
                g.drop(ib.*);
                ib.* = .{};
            };

            // 4. Coda: physical layers [loop_end, num_hidden_layers)
            for (lr.loop_end..num_layers) |i_u| {
                const i: u32 = @intCast(i_u);
                const next: ?*const Norm.Weights = if (i + 1 < num_layers)
                    &layers[i + 1].input_norm
                else if (run.stage == .layers)
                    null
                else
                    &w.trunk.final_norm;
                try stepLayer(&layers[i], &c, g, &h, &carried, next, visit, total_visits, i, run);
                visit += 1;
            }
            std.debug.assert(visit == total_visits);

            c.g = g;
            if (run.stage == .layers) return .{ .hidden = h };
            const final = carried orelse try Norm.forward(&w.trunk.final_norm, &c, h);
            return run.finish(g, &c, final, Head, &w.trunk.head);
        }
    };
}

// ── tests ──

const testing = std.testing;

test "loopres: static source table matches Sabi-Noema-1.5 R=2 superblock schedule" {
    const lr: LoopRes = .{
        .loop_start = 16,
        .loop_end = 48,
        .num_loops = 2,
        .max_loops = 3,
        .granularity = .superblock,
        .window = 2,
        .include_prelude = true,
        .query_rank = 128,
        .exit_attn = true,
        .num_heads = 8,
    };
    var buf: [LoopRes.max_key_ids]SourceEntry = undefined;

    // Pass 2, site 0: pre + pass 1 (8 superblocks) = 9 sources.
    const k0 = staticSources(lr, 8, 2, 0, &buf);
    try testing.expectEqual(@as(usize, 9), k0);
    try testing.expectEqual(SourceEntry{ .bank_idx = 0, .key_id = 0, .rel_id = 0 }, buf[0]);
    try testing.expectEqual(SourceEntry{ .bank_idx = 1, .key_id = 1, .rel_id = 9 }, buf[1]);
    try testing.expectEqual(SourceEntry{ .bank_idx = 8, .key_id = 8, .rel_id = 16 }, buf[8]);

    // Pass 2, site 1: adds (2, 0) at rel_id = 1.
    const k1 = staticSources(lr, 8, 2, 1, &buf);
    try testing.expectEqual(@as(usize, 10), k1);
    try testing.expectEqual(SourceEntry{ .bank_idx = 9, .key_id = 9, .rel_id = 1 }, buf[9]);

    // Pass 2, exit site 8: pre + 8 from pass 1 + 8 from pass 2 = 17 sources.
    const k8 = staticSources(lr, 8, 2, 8, &buf);
    try testing.expectEqual(@as(usize, 17), k8);
    try testing.expectEqual(SourceEntry{ .bank_idx = 16, .key_id = 16, .rel_id = 8 }, buf[16]);
}

fn refRmsNormF64(out: []f64, x: []const f64, scale: []const f64, eps: f64) void {
    var sq: f64 = 0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, scale, out) |v, sc, *o| o.* = v * inv * sc;
}

fn fillDet(out: []f32, seed: u64, scale: f32) void {
    var st = seed;
    for (out) |*v| {
        st = st *% 6364136223846793005 +% 1442695040888963407;
        const bits: u32 = @truncate(st >> 40);
        const u: f32 = @as(f32, @floatFromInt(bits)) / 16777216.0 - 0.5;
        v.* = u * scale;
    }
}

fn putF32(map: mlx.mlx_map_string_to_array, key: [:0]const u8, data: []const f32, sh: []const c_int) !void {
    const arr = mlx.mlx_array_new_data(data.ptr, sh.ptr, @intCast(sh.len), .float32);
    defer _ = mlx.mlx_array_free(arr);
    try mlx.check(mlx.mlx_map_string_to_array_insert(map, key.ptr, arr));
}

fn evalToF32(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]f32 {
    var f32_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32_arr);
    try mlx.check(mlx.mlx_astype(&f32_arr, arr, .float32, s));
    var c_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_arr);
    try mlx.check(mlx.mlx_contiguous(&c_arr, f32_arr, false, s));
    try mlx.check(mlx.mlx_array_eval(c_arr));
    const n = mlx.mlx_array_size(c_arr);
    const out = try a.alloc(f32, n);
    const ptr = mlx.mlx_array_data_float32(c_arr).?;
    @memcpy(out, ptr[0..n]);
    return out;
}

test "loopres: FP32 router matches independent f64 reference across sites and preserves batch independence" {
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const D: usize = 16;
    const H: usize = 4;
    const dh: usize = D / H;
    const rank: usize = 4;
    const num_sb: usize = 2;
    const num_sites: usize = 3; // 2 superblocks + exit_attn
    const max_loops: usize = 3;
    const num_key_ids: usize = 1 + max_loops * num_sb; // 7
    const num_pass_slots: usize = max_loops - 1; // 2
    const eps: f32 = 1e-6;

    const lr: LoopRes = .{
        .loop_start = 4,
        .loop_end = 12,
        .num_loops = 2,
        .max_loops = max_loops,
        .granularity = .superblock,
        .window = 2,
        .include_prelude = true,
        .query_rank = rank,
        .exit_attn = true,
        .num_heads = H,
    };

    var nk_w: [D]f32 = undefined;
    var nq_w: [D]f32 = undefined;
    var k_loop: [num_key_ids * D]f32 = undefined;
    var w_pseudo: [num_pass_slots * num_sites * D]f32 = undefined;
    var rel_bias: [num_sites * H * num_key_ids]f32 = undefined;
    var a_q: [num_sites][rank * D]f32 = undefined;
    var b_q: [num_sites][D * rank]f32 = undefined;
    fillDet(&nk_w, 101, 0.4);
    fillDet(&nq_w, 102, 0.4);
    fillDet(&k_loop, 103, 0.5);
    fillDet(&w_pseudo, 104, 0.5);
    fillDet(&rel_bias, 105, 1.5);
    for (0..num_sites) |site| {
        fillDet(&a_q[site], 200 + site, 0.4);
        fillDet(&b_q[site], 300 + site, 0.4);
    }

    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    try putF32(map, "loopres.norm_key.weight", &nk_w, &.{D});
    try putF32(map, "loopres.norm_query.weight", &nq_w, &.{D});
    try putF32(map, "loopres.k_loop", &k_loop, &.{ num_key_ids, D });
    try putF32(map, "loopres.w_pseudo", &w_pseudo, &.{ num_pass_slots, num_sites, D });
    try putF32(map, "loopres.rel_bias", &rel_bias, &.{ num_sites, H, num_key_ids });
    var kb: [64]u8 = undefined;
    for (0..num_sites) |site| {
        try putF32(map, try std.fmt.bufPrintSentinel(&kb, "loopres.A_q.{d}", .{site}, 0), &a_q[site], &.{ rank, D });
        try putF32(map, try std.fmt.bufPrintSentinel(&kb, "loopres.B_q.{d}", .{site}, 0), &b_q[site], &.{ D, rank });
    }

    var router = try Router.loadFromMap(map, D, 4, eps, lr, s);
    defer router.deinit();

    // Populate 5 bank states: pre (0), (1,0)=1, (1,1)=2, (2,0)=3, (2,1)=4 for B=2, T=3.
    const B: usize = 2;
    const T: usize = 3;
    var raw_bank: [5][B * T * D]f32 = undefined;
    for (0..5) |bi| fillDet(&raw_bank[bi], 500 + bi, 2.0);

    var g = Graph.init(a, s);
    defer g.deinit();
    var bank: [5]Array = undefined;
    var inv_rms_bank: [5]Array = undefined;
    for (0..5) |bi| {
        // Store bank tensors as bf16 (quantized to exact bf16 values) to mirror runtime precision.
        const f_arr = try g.fromSlice(f32, &raw_bank[bi], &.{ B, T, D });
        bank[bi] = try g.astype(f_arr, .bfloat16);
        inv_rms_bank[bi] = try router.computeInvRms(&g, bank[bi]);
        // Read back the bf16-rounded values into raw_bank so the f64 reference sees the exact same inputs.
        const rounded = try evalToF32(a, bank[bi], s);
        defer a.free(rounded);
        @memcpy(&raw_bank[bi], rounded);
    }

    var nk_scale: [D]f64 = undefined;
    var nq_scale: [D]f64 = undefined;
    for (0..D) |d| {
        nk_scale[d] = 1.0 + @as(f64, nk_w[d]);
        nq_scale[d] = 1.0 + @as(f64, nq_w[d]);
    }
    var ref_norm_bank: [5][B * T * D]f64 = undefined;
    for (0..5) |bi| {
        for (0..B * T) |row| {
            var x64: [D]f64 = undefined;
            for (0..D) |d| x64[d] = raw_bank[bi][row * D + d];
            refRmsNormF64(ref_norm_bank[bi][row * D ..][0..D], &x64, &nk_scale, eps);
        }
    }

    // Check every site s = 0, 1, 2 (exit_attn) on pass r = 2 against exact f64 reference.
    var src_buf: [LoopRes.max_key_ids]SourceEntry = undefined;
    for (0..num_sites) |site| {
        const got_arr = try router.route(&g, &bank, &inv_rms_bank, 2, @intCast(site));
        try testing.expectEqual(ops.Dtype.bfloat16, ops.dtype(got_arr));
        const got = try evalToF32(a, got_arr, s);
        defer a.free(got);

        const k_len = staticSources(lr, num_sb, 2, @intCast(site), &src_buf);
        const h_curr_idx = src_buf[k_len - 1].bank_idx;
        const scale64: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(dh)));

        for (0..B * T) |row| {
            var hc64: [D]f64 = undefined;
            for (0..D) |d| hc64[d] = raw_bank[h_curr_idx][row * D + d];
            var hc_norm: [D]f64 = undefined;
            refRmsNormF64(&hc_norm, &hc64, &nq_scale, eps);
            var mid: [rank]f64 = undefined;
            for (0..rank) |rk| {
                var acc: f64 = 0;
                for (0..D) |d| acc += hc_norm[d] * @as(f64, a_q[site][rk * D + d]);
                mid[rk] = acc / (1.0 + @exp(-acc));
            }
            var q64: [D]f64 = undefined;
            for (0..D) |d| {
                var acc: f64 = w_pseudo[site * D + d];
                for (0..rank) |rk| acc += mid[rk] * @as(f64, b_q[site][d * rank + rk]);
                q64[d] = acc;
            }
            for (0..H) |h_i| {
                var logits: [LoopRes.max_key_ids]f64 = undefined;
                var max_l: f64 = -std.math.inf(f64);
                for (src_buf[0..k_len], 0..) |se, j| {
                    var dot: f64 = 0;
                    for (0..dh) |d| {
                        const dim = h_i * dh + d;
                        const kh = ref_norm_bank[se.bank_idx][row * D + dim] + @as(f64, k_loop[se.key_id * D + dim]);
                        dot += q64[dim] * kh;
                    }
                    logits[j] = dot * scale64 + @as(f64, rel_bias[(site * H + h_i) * num_key_ids + se.rel_id]);
                    if (logits[j] > max_l) max_l = logits[j];
                }
                var sum_e: f64 = 0;
                var probs: [LoopRes.max_key_ids]f64 = undefined;
                for (0..k_len) |j| {
                    probs[j] = @exp(logits[j] - max_l);
                    sum_e += probs[j];
                }
                for (0..dh) |d| {
                    const dim = h_i * dh + d;
                    var out_val: f64 = 0;
                    for (src_buf[0..k_len], 0..) |se, j| {
                        out_val += (probs[j] / sum_e) * @as(f64, raw_bank[se.bank_idx][row * D + dim]);
                    }
                    try testing.expectApproxEqAbs(@as(f32, @floatCast(out_val)), got[row * D + dim], 1.5e-2);
                }
            }
        }
    }

    // Batch independence: slot 1 alone matches row 1 of the 2-slot batch bit-for-bit.
    var solo_bank: [5]Array = undefined;
    var solo_inv: [5]Array = undefined;
    for (0..5) |bi| {
        solo_bank[bi] = try g.sliceAxis(bank[bi], 0, 1, 2);
        solo_inv[bi] = try router.computeInvRms(&g, solo_bank[bi]);
    }
    const batch_out = try router.route(&g, &bank, &inv_rms_bank, 2, 2);
    const batch_slot1 = try g.sliceAxis(batch_out, 0, 1, 2);
    const solo_out = try router.route(&g, &solo_bank, &solo_inv, 2, 2);
    try ops.expectBitEqual(solo_out, batch_slot1);
}

test "loopres: GPU Metal router matches CPU op-chain across sites and preserves batch independence" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);
    const gpu_s = mlx.gpuStream();

    const D: usize = 512;
    const H: usize = 8;
    const rank: usize = 16;
    const num_sb: usize = 2;
    const num_sites: usize = 3;
    const max_loops: usize = 3;
    const num_key_ids: usize = 1 + max_loops * num_sb;
    const num_pass_slots: usize = max_loops - 1;
    const eps: f32 = 1e-6;
    const lr: LoopRes = .{
        .loop_start = 4,
        .loop_end = 12,
        .num_loops = 2,
        .max_loops = max_loops,
        .granularity = .superblock,
        .window = 2,
        .include_prelude = true,
        .query_rank = rank,
        .exit_attn = true,
        .num_heads = H,
    };

    const nk_w = try a.alloc(f32, D);
    defer a.free(nk_w);
    const nq_w = try a.alloc(f32, D);
    defer a.free(nq_w);
    const k_loop = try a.alloc(f32, num_key_ids * D);
    defer a.free(k_loop);
    const w_pseudo = try a.alloc(f32, num_pass_slots * num_sites * D);
    defer a.free(w_pseudo);
    const rel_bias = try a.alloc(f32, num_sites * H * num_key_ids);
    defer a.free(rel_bias);
    fillDet(nk_w, 601, 0.4);
    fillDet(nq_w, 602, 0.4);
    fillDet(k_loop, 603, 0.5);
    fillDet(w_pseudo, 604, 0.5);
    fillDet(rel_bias, 605, 1.5);

    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    try putF32(map, "loopres.norm_key.weight", nk_w, &.{D});
    try putF32(map, "loopres.norm_query.weight", nq_w, &.{D});
    try putF32(map, "loopres.k_loop", k_loop, &.{ num_key_ids, D });
    try putF32(map, "loopres.w_pseudo", w_pseudo, &.{ num_pass_slots, num_sites, D });
    try putF32(map, "loopres.rel_bias", rel_bias, &.{ num_sites, H, num_key_ids });
    const a_buf = try a.alloc(f32, rank * D);
    defer a.free(a_buf);
    const b_buf = try a.alloc(f32, D * rank);
    defer a.free(b_buf);
    var kb: [64]u8 = undefined;
    for (0..num_sites) |site| {
        fillDet(a_buf, 700 + site, 0.2);
        fillDet(b_buf, 800 + site, 0.2);
        try putF32(map, try std.fmt.bufPrintSentinel(&kb, "loopres.A_q.{d}", .{site}, 0), a_buf, &.{ rank, D });
        try putF32(map, try std.fmt.bufPrintSentinel(&kb, "loopres.B_q.{d}", .{site}, 0), b_buf, &.{ D, rank });
    }

    var cpu_r = try Router.loadFromMap(map, D, 4, eps, lr, cpu_s);
    defer cpu_r.deinit();
    var gpu_r = try Router.loadFromMap(map, D, 4, eps, lr, gpu_s);
    defer gpu_r.deinit();

    const B: usize = 2;
    const T: usize = 3;
    const raw = try a.alloc(f32, B * T * D);
    defer a.free(raw);
    var cg = Graph.init(a, cpu_s);
    defer cg.deinit();
    var gg = Graph.init(a, gpu_s);
    defer gg.deinit();
    var c_bank: [5]Array = undefined;
    var c_inv: [5]Array = undefined;
    var g_bank: [5]Array = undefined;
    var g_inv: [5]Array = undefined;
    for (0..5) |bi| {
        fillDet(raw, 900 + bi, 2.0);
        c_bank[bi] = try cg.astype(try cg.fromSlice(f32, raw, &.{ B, T, D }), .bfloat16);
        c_inv[bi] = try cpu_r.computeInvRms(&cg, c_bank[bi]);
        g_bank[bi] = try gg.astype(try gg.fromSlice(f32, raw, &.{ B, T, D }), .bfloat16);
        g_inv[bi] = try gpu_r.computeInvRms(&gg, g_bank[bi]);
    }

    for (0..num_sites) |site| {
        const want = try evalToF32(a, try cpu_r.route(&cg, &c_bank, &c_inv, 2, @intCast(site)), cpu_s);
        defer a.free(want);
        const got = try evalToF32(a, try gpu_r.route(&gg, &g_bank, &g_inv, 2, @intCast(site)), gpu_s);
        defer a.free(got);
        for (want, got) |w, y| try testing.expectApproxEqAbs(w, y, 2e-2);
    }

    // GPU batch independence: slot 1 alone matches row 1 of the 2-slot batch bit-for-bit.
    var solo_bank: [5]Array = undefined;
    var solo_inv: [5]Array = undefined;
    for (0..5) |bi| {
        solo_bank[bi] = try gg.sliceAxis(g_bank[bi], 0, 1, 2);
        solo_inv[bi] = try gpu_r.computeInvRms(&gg, solo_bank[bi]);
    }
    const batch_out = try gpu_r.route(&gg, &g_bank, &g_inv, 2, 2);
    const batch_slot1 = try gg.sliceAxis(batch_out, 0, 1, 2);
    const solo_out = try gpu_r.route(&gg, &solo_bank, &solo_inv, 2, 2);
    try ops.expectBitEqual(solo_out, batch_slot1);
}

test {
    _ = kernels;
}
