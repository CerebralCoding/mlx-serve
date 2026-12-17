//! LiteTree conditional branch scorer, Gumbel hedge, and best-first draft tree builder.
//!
//! Scores all `(depth j, parent slot s, candidate c)` transitions from a SoloSpec draft pass
//! using the 17-tensor LiteTree head (`litetree/head.safetensors`) and on-the-fly unique-token
//! projections over the target's embedding table (zero permanent vocab-table VRAM).

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const ops = @import("../../../../mlx/ops.zig");
const keyed_sample = @import("../../sampling/keyed_sample.zig");
const Transformer = @import("../../transformer.zig").Transformer;
const DFLASH_TREE_W = @import("../dflash_tree.zig").DFLASH_TREE_W;
const config_mod = @import("config.zig");
const LiteTreeConfig = config_mod.LiteTreeConfig;
const testing = std.testing;

const Array = mlx.mlx_array;
const Graph = ops.Graph;
const EPS: f32 = 1e-5;

pub const LiteTree = struct {
    cfg: LiteTreeConfig,
    /// Pre-transposed / ready f32 tensors owned by this struct.
    w_t: Array, // [d_embed, 1]
    wu_t: Array, // [d_embed, r]
    wv_t: Array, // [d_embed, r]
    wh_t: Array, // [d_h, r]
    m_t: Array, // [r, r]
    wm_t: Array, // [r, m_h]
    g: Array, // [depth, r]
    gh: Array, // [depth, r]
    t_bias: Array, // [depth, NS, K]
    bn: Array, // [depth]
    eq: Array, // [depth]
    log_a: Array, // [depth]
    q_nxt: Array, // [NS]
    q_prv: Array, // [NS]
    w_ctx_t: Array, // [ctx_dim, hid]
    w_slot_t: Array, // [NS, hid]
    w_plp_t: Array, // [1, hid]
    w_pin_t: Array, // [NS, hid]
    w_hm_t: Array, // [m_h, hid]
    mlp0_bias: Array, // [hid]
    mlp2_w_t: Array, // [hid, K+2]
    mlp2_bias: Array, // [K+2]

    pub fn deinit(self: *LiteTree) void {
        const all = [_]Array{
            self.w_t,      self.wu_t,   self.wv_t,    self.wh_t,      self.m_t,
            self.wm_t,     self.g,      self.gh,      self.t_bias,    self.bn,
            self.eq,       self.log_a,  self.q_nxt,   self.q_prv,     self.w_ctx_t,
            self.w_slot_t, self.w_plp_t, self.w_pin_t, self.w_hm_t,   self.mlp0_bias,
            self.mlp2_w_t, self.mlp2_bias,
        };
        for (all) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }

    /// Load the 17 LiteTree tensors from `weights_path` (`litetree/head.safetensors`),
    /// validating exact shapes against `cfg` and pre-transposing projection weights to f32.
    pub fn load(allocator: std.mem.Allocator, cfg: LiteTreeConfig, weights_path: []const u8, s: mlx.mlx_stream) !LiteTree {
        var map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        var meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        const path_z = try std.fmt.allocPrintSentinel(allocator, "{s}", .{weights_path}, 0);
        defer allocator.free(path_z);
        try mlx.check(mlx.mlx_load_safetensors(&map, &meta, path_z.ptr, mlx.weightLoadStream()));
        return fromMap(allocator, cfg, map, s);
    }

    pub fn fromMap(allocator: std.mem.Allocator, cfg: LiteTreeConfig, map: mlx.mlx_map_string_to_array, s: mlx.mlx_stream) !LiteTree {
        var g = Graph.init(allocator, s);
        defer g.deinit();

        const k: c_int = @intCast(cfg.k);
        const ns: c_int = @intCast(cfg.numSlots());
        const d_e: c_int = @intCast(cfg.d_embed);
        const d_h: c_int = @intCast(cfg.d_h);
        const depth: c_int = @intCast(cfg.depth);
        const hid: c_int = @intCast(cfg.hid);
        const m_h: c_int = @intCast(cfg.m_h);
        const r: c_int = @intCast(cfg.r);
        const mlp_in: c_int = @intCast(cfg.mlpInDim());

        const getF32 = struct {
            fn f(gr: *Graph, mp: mlx.mlx_map_string_to_array, name: [:0]const u8, want: []const c_int) !Array {
                var arr = mlx.mlx_array_new();
                if (mlx.mlx_map_string_to_array_get(&arr, mp, name.ptr) != 0 or arr.ctx == null) {
                    _ = mlx.mlx_array_free(arr);
                    return error.MissingLiteTreeTensor;
                }
                const owned = try gr.adopt(arr);
                const sh = mlx.getShape(owned);
                if (sh.len != want.len) return error.BadLiteTreeShape;
                for (sh, want) |a_dim, w_dim| if (a_dim != w_dim) return error.BadLiteTreeShape;
                return if (mlx.mlx_array_dtype(owned) == .float32) owned else try gr.astype(owned, .float32);
            }
        }.f;

        const w = try getF32(&g, map, "w.weight", &.{ 1, d_e });
        const wu = try getF32(&g, map, "Wu.weight", &.{ r, d_e });
        const wv = try getF32(&g, map, "Wv.weight", &.{ r, d_e });
        const wh = try getF32(&g, map, "Wh.weight", &.{ r, d_h });
        const m = try getF32(&g, map, "M.weight", &.{ r, r });
        const wm = try getF32(&g, map, "Wm.weight", &.{ m_h, r });
        const g_arr = try getF32(&g, map, "g", &.{ depth, r });
        const gh_arr = try getF32(&g, map, "gh", &.{ depth, r });
        const t_bias = try getF32(&g, map, "T", &.{ depth, ns, k });
        const bn = try getF32(&g, map, "bn", &.{depth});
        const eq = try getF32(&g, map, "eq", &.{depth});
        const log_a = try getF32(&g, map, "log_a", &.{depth});
        const q = try getF32(&g, map, "q.weight", &.{ 1, 2 * ns });
        const mlp0_w = try getF32(&g, map, "mlp.0.weight", &.{ hid, mlp_in });
        const mlp0_b = try getF32(&g, map, "mlp.0.bias", &.{hid});
        const mlp2_w = try getF32(&g, map, "mlp.2.weight", &.{ k + 2, hid });
        const mlp2_b = try getF32(&g, map, "mlp.2.bias", &.{k + 2});

        const t2 = [_]c_int{ 1, 0 };
        const w0_t = try g.contiguous(try g.transpose(mlp0_w, &t2)); // [mlp_in, hid]
        const ctx_dim: c_int = @intCast(cfg.ctxDim());
        const o1 = ctx_dim;
        const o2 = o1 + ns;
        const o3 = o2 + 1;
        const o4 = o3 + ns;
        const q_flat = try g.reshape(q, &.{2 * ns});

        const w_t = try g.contiguous(try g.transpose(w, &t2));
        const wu_t = try g.contiguous(try g.transpose(wu, &t2));
        const wv_t = try g.contiguous(try g.transpose(wv, &t2));
        const wh_t = try g.contiguous(try g.transpose(wh, &t2));
        const m_t = try g.contiguous(try g.transpose(m, &t2));
        const wm_t = try g.contiguous(try g.transpose(wm, &t2));
        const g_c = try g.contiguous(g_arr);
        const gh_c = try g.contiguous(gh_arr);
        const t_bias_c = try g.contiguous(t_bias);
        const bn_c = try g.contiguous(bn);
        const eq_c = try g.contiguous(eq);
        const log_a_c = try g.contiguous(log_a);
        const q_nxt = try g.contiguous(try g.sliceAxis(q_flat, 0, 0, ns));
        const q_prv = try g.contiguous(try g.sliceAxis(q_flat, 0, ns, 2 * ns));
        const w_ctx_t = try g.contiguous(try g.sliceAxis(w0_t, 0, 0, o1));
        const w_slot_t = try g.contiguous(try g.sliceAxis(w0_t, 0, o1, o2));
        const w_plp_t = try g.contiguous(try g.sliceAxis(w0_t, 0, o2, o3));
        const w_pin_t = try g.contiguous(try g.sliceAxis(w0_t, 0, o3, o4));
        const w_hm_t = try g.contiguous(try g.sliceAxis(w0_t, 0, o4, mlp_in));
        const mlp0_bias_c = try g.contiguous(mlp0_b);
        const mlp2_w_t = try g.contiguous(try g.transpose(mlp2_w, &t2));
        const mlp2_bias_c = try g.contiguous(mlp2_b);

        var lt: LiteTree = .{
            .cfg = cfg,
            .w_t = g.escape(w_t),
            .wu_t = g.escape(wu_t),
            .wv_t = g.escape(wv_t),
            .wh_t = g.escape(wh_t),
            .m_t = g.escape(m_t),
            .wm_t = g.escape(wm_t),
            .g = g.escape(g_c),
            .gh = g.escape(gh_c),
            .t_bias = g.escape(t_bias_c),
            .bn = g.escape(bn_c),
            .eq = g.escape(eq_c),
            .log_a = g.escape(log_a_c),
            .q_nxt = g.escape(q_nxt),
            .q_prv = g.escape(q_prv),
            .w_ctx_t = g.escape(w_ctx_t),
            .w_slot_t = g.escape(w_slot_t),
            .w_plp_t = g.escape(w_plp_t),
            .w_pin_t = g.escape(w_pin_t),
            .w_hm_t = g.escape(w_hm_t),
            .mlp0_bias = g.escape(mlp0_bias_c),
            .mlp2_w_t = g.escape(mlp2_w_t),
            .mlp2_bias = g.escape(mlp2_bias_c),
        };
        errdefer lt.deinit();

        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        const evals = [_]Array{
            lt.w_t,      lt.wu_t,    lt.wv_t,    lt.wh_t,    lt.m_t,
            lt.wm_t,     lt.g,       lt.gh,      lt.t_bias,  lt.bn,
            lt.eq,       lt.log_a,   lt.q_nxt,   lt.q_prv,   lt.w_ctx_t,
            lt.w_slot_t, lt.w_plp_t, lt.w_pin_t, lt.w_hm_t,  lt.mlp0_bias,
            lt.mlp2_w_t, lt.mlp2_bias,
        };
        for (evals) |a| try mlx.check(mlx.mlx_vector_array_append_value(vec, a));
        try mlx.check(mlx.mlx_eval(vec));
        return lt;
    }

    /// Score all transitions `(j in 0..d, s in 0..K+1, c in 0..K)` using the target's
    /// embedding table via `target.rawEmbedding`. Caller owns the returned `[d * (K+1) * K]` f32 slice.
    pub fn score(
        self: *const LiteTree,
        allocator: std.mem.Allocator,
        target: *const Transformer,
        draft_hidden: Array, // [D, d_h]
        draft_ids: []const i32, // [D * K]
        draft_lp: []const f32, // [D * K]
        d: usize,
        root_id: i32,
        s: mlx.mlx_stream,
    ) ![]f32 {
        const EmbedFn = struct {
            t: *const Transformer,
            pub fn call(ctx: @This(), uniq_2d: Array) !Array {
                return ctx.t.rawEmbedding(uniq_2d);
            }
        };
        return self.scoreWithEmbed(allocator, EmbedFn{ .t = target }, draft_hidden, draft_ids, draft_lp, d, root_id, s);
    }

    /// Core LiteTree scoring parameterized over an embedding lookup callable so unit tests can
    /// verify bit-accurate parity against a float64 reference without needing a full Transformer.
    pub fn scoreWithEmbed(
        self: *const LiteTree,
        allocator: std.mem.Allocator,
        embed_fn: anytype,
        draft_hidden: Array, // [D, d_h]
        draft_ids: []const i32, // [D * K]
        draft_lp: []const f32, // [D * K]
        d: usize,
        root_id: i32,
        s: mlx.mlx_stream,
    ) ![]f32 {
        const k: usize = self.cfg.k;
        const ns: usize = self.cfg.numSlots();
        const depth_cfg: usize = self.cfg.depth;
        const ctx_dim: usize = self.cfg.ctxDim();
        if (d == 0 or d > depth_cfg) return error.InvalidLiteTreeDepth;
        if (draft_ids.len != d * k or draft_lp.len != d * k) return error.InvalidLiteTreeShape;

        // 1. Collect unique token IDs across root + draft_ids[0..d*k] (at most 1 + d*K <= 621).
        var uniq_map = std.AutoHashMapUnmanaged(i32, i32){};
        defer uniq_map.deinit(allocator);
        try uniq_map.ensureTotalCapacity(allocator, @intCast(1 + d * k));
        var uniq_ids: std.ArrayList(i32) = .empty;
        defer uniq_ids.deinit(allocator);
        try uniq_ids.ensureTotalCapacity(allocator, 1 + d * k);

        const intern = struct {
            fn f(map: *std.AutoHashMapUnmanaged(i32, i32), list: *std.ArrayList(i32), tok: i32) i32 {
                if (map.get(tok)) |idx| return idx;
                const idx: i32 = @intCast(list.items.len);
                list.appendAssumeCapacity(tok);
                map.putAssumeCapacity(tok, idx);
                return idx;
            }
        }.f;

        const root_uid = intern(&uniq_map, &uniq_ids, root_id);
        const cand_uid = try allocator.alloc(i32, d * k);
        defer allocator.free(cand_uid);
        for (draft_ids, cand_uid) |tok, *dst| dst.* = intern(&uniq_map, &uniq_ids, tok);

        // 2. Build small host feature tables for [d, ctx_dim], [d, ns], [d, ns, k], [d, k].
        const parent_uid = try allocator.alloc(i32, d * ns);
        defer allocator.free(parent_uid);
        const plp_host = try allocator.alloc(f32, d * ns);
        defer allocator.free(plp_host);
        const pin_host = try allocator.alloc(i32, d * ns);
        defer allocator.free(pin_host);
        const eqm_host = try allocator.alloc(f32, d * ns * k);
        defer allocator.free(eqm_host);
        const rn_host = try allocator.alloc(i32, d * k);
        defer allocator.free(rn_host);
        const rp_host = try allocator.alloc(i32, d * k);
        defer allocator.free(rp_host);
        const ctx_host = try allocator.alloc(f32, d * ctx_dim);
        defer allocator.free(ctx_host);
        const none0_host = try allocator.alloc(f32, d);
        defer allocator.free(none0_host);
        @memset(ctx_host, 0);
        @memset(eqm_host, 0);

        for (0..d) |j| {
            // mass[j] = min(logsumexp(lp[j, 0..K]), 0.0)
            var max_lp: f64 = -std.math.inf(f64);
            for (0..k) |c| max_lp = @max(max_lp, @as(f64, draft_lp[j * k + c]));
            var sum_exp: f64 = 0;
            for (0..k) |c| sum_exp += @exp(@as(f64, draft_lp[j * k + c]) - max_lp);
            const mass = @min(max_lp + @log(sum_exp), 0.0);
            const rem = @max(-std.math.expm1(mass), 1e-6);
            const none0: f32 = @floatCast(@log(rem));
            none0_host[j] = none0;

            // ctx[j] = [lp[j, 0..K], (lp[j-1, 0..K] if j>=1 else 0), none0[j], onehot_depth(j)]
            const crow = ctx_host[j * ctx_dim .. (j + 1) * ctx_dim];
            @memcpy(crow[0..k], draft_lp[j * k .. (j + 1) * k]);
            if (j >= 1) @memcpy(crow[k .. 2 * k], draft_lp[(j - 1) * k .. j * k]);
            crow[2 * k] = none0;
            crow[2 * k + 1 + j] = 1.0;

            for (0..ns) |sl| {
                const ptok: i32 = if (j >= 1 and sl < k) draft_ids[(j - 1) * k + sl] else root_id;
                parent_uid[j * ns + sl] = if (j >= 1 and sl < k) cand_uid[(j - 1) * k + sl] else root_uid;
                plp_host[j * ns + sl] = if (j >= 1 and sl < k) draft_lp[(j - 1) * k + sl] else 0.0;
                var pin: i32 = @intCast(k);
                for (0..k) |c| {
                    if (ptok == draft_ids[j * k + c]) {
                        eqm_host[(j * ns + sl) * k + c] = 1.0;
                        if (pin == @as(i32, @intCast(k))) pin = @intCast(c);
                    }
                }
                pin_host[j * ns + sl] = pin;
            }

            for (0..k) |c| {
                const tok = draft_ids[j * k + c];
                var rn: i32 = @intCast(k);
                if (j + 1 < d) {
                    for (0..k) |c2| {
                        if (draft_ids[(j + 1) * k + c2] == tok) {
                            rn = @intCast(c2);
                            break;
                        }
                    }
                }
                var rp: i32 = @intCast(k);
                if (j >= 1) {
                    for (0..k) |c2| {
                        if (draft_ids[(j - 1) * k + c2] == tok) {
                            rp = @intCast(c2);
                            break;
                        }
                    }
                }
                rn_host[j * k + c] = rn;
                rp_host[j * k + c] = rp;
            }
        }

        // 3. Build single MLX graph for unique-token projection + MLP + bilinear + log_softmax.
        var g = Graph.init(allocator, s);
        defer g.deinit();

        const dc: c_int = @intCast(d);
        const kc: c_int = @intCast(k);
        const nsc: c_int = @intCast(ns);
        const uc: c_int = @intCast(uniq_ids.items.len);
        const rc: c_int = @intCast(self.cfg.r);
        const hidc: c_int = @intCast(self.cfg.hid);

        const uniq_2d = try g.fromSlice(i32, uniq_ids.items, &.{ 1, uc });
        const emb_raw = try g.adopt(try embed_fn.call(uniq_2d)); // [1, U, d_embed]
        const emb_2d = try g.astype(try g.reshape(emb_raw, &.{ uc, @intCast(self.cfg.d_embed) }), .float32);
        const e_rms = try rmsNormNoWeight(&g, emb_2d, EPS);

        const tw_u = try g.reshape(try g.matmul(e_rms, self.w_t), &.{uc}); // [U]
        const tv_u = try g.matmul(e_rms, self.wv_t); // [U, r]
        const tu_u = try layerNormNoAffine(&g, try g.matmul(e_rms, self.wu_t), EPS); // [U, r]

        const h_2d = try g.astype(try g.reshape(draft_hidden, &.{ dc, @intCast(self.cfg.d_h) }), .float32);
        const h_rms = try rmsNormNoWeight(&g, h_2d, EPS);
        const hp = try layerNormNoAffine(&g, try g.matmul(h_rms, self.wh_t), EPS); // [D, r]
        const mh = try g.matmul(hp, self.m_t); // [D, r]
        const hm = try g.matmul(hp, self.wm_t); // [D, m_h]

        // Gather unique-token projections onto [D, NS, r] and [D, K, r].
        const p_uid_arr = try g.fromSlice(i32, parent_uid, &.{dc * nsc});
        const c_uid_arr = try g.fromSlice(i32, cand_uid, &.{dc * kc});
        const tu_p = try g.reshape(try g.take(tu_u, p_uid_arr, 0), &.{ dc, nsc, rc });
        const tv_c = try g.reshape(try g.take(tv_u, c_uid_arr, 0), &.{ dc, kc, rc });
        const tw_c = try g.reshape(try g.take(tw_u, c_uid_arr, 0), &.{ dc, 1, kc });

        // Q[j, s] = Tu[ptok] * (g[j] + Mh[j]) + gh[j] * hp[j]; qv = (Q @ Tv^T) / sqrt(r)
        const g_d = try g.sliceAxis(self.g, 0, 0, dc);
        const gh_d = try g.sliceAxis(self.gh, 0, 0, dc);
        const g_plus_mh = try g.reshape(try g.add(g_d, mh), &.{ dc, 1, rc });
        const gh_hp = try g.reshape(try g.mul(gh_d, hp), &.{ dc, 1, rc });
        const q_mat = try g.add(try g.mul(tu_p, g_plus_mh), gh_hp); // [D, NS, r]
        const tv_c_t = try g.transpose(tv_c, &.{ 0, 2, 1 }); // [D, r, K]
        const inv_sqrt_r = try g.adopt(mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.r)))));
        const qv = try g.mul(try g.matmul(q_mat, tv_c_t), inv_sqrt_r); // [D, NS, K]

        // MLP: pre[j, s] = b0 + W_ctx @ ctx[j] + W_hm @ hm[j] + W_slot[s] + plp * w_plp + W_pin[pin]
        const ctx_arr = try g.fromSlice(f32, ctx_host, &.{ dc, @intCast(ctx_dim) });
        const plp_arr = try g.fromSlice(f32, plp_host, &.{ dc, nsc, 1 });
        const pin_arr = try g.fromSlice(i32, pin_host, &.{dc * nsc});
        const pre_ctx = try g.add(try g.add(try g.matmul(ctx_arr, self.w_ctx_t), try g.matmul(hm, self.w_hm_t)), self.mlp0_bias); // [D, hid]
        const pre_ctx3 = try g.reshape(pre_ctx, &.{ dc, 1, hidc });
        const w_slot3 = try g.reshape(self.w_slot_t, &.{ 1, nsc, hidc });
        const w_plp3 = try g.reshape(self.w_plp_t, &.{ 1, 1, hidc });
        const w_pin3 = try g.reshape(try g.take(self.w_pin_t, pin_arr, 0), &.{ dc, nsc, hidc });
        const pre = try g.add(
            try g.add(try g.add(pre_ctx3, w_slot3), try g.mul(plp_arr, w_plp3)),
            w_pin3,
        );
        const act = try g.silu(pre);
        const o_all = try g.add(try g.matmul(act, self.mlp2_w_t), self.mlp2_bias); // [D, NS, K+2]
        const o_cand = try g.sliceAxis(o_all, 2, 0, kc); // [D, NS, K]
        const o_none = try g.reshape(try g.sliceAxis(o_all, 2, kc, kc + 1), &.{ dc, nsc });
        const t_js = try g.reshape(try g.sliceAxis(o_all, 2, kc + 1, kc + 2), &.{ dc, nsc });

        // qcf[j, c] = q_nxt[rn] + q_prv[rp]
        const rn_arr = try g.fromSlice(i32, rn_host, &.{dc * kc});
        const rp_arr = try g.fromSlice(i32, rp_host, &.{dc * kc});
        const qcf = try g.reshape(
            try g.add(try g.take(self.q_nxt, rn_arr, 0), try g.take(self.q_prv, rp_arr, 0)),
            &.{ dc, 1, kc },
        );

        const lp_arr = try g.fromSlice(f32, draft_lp, &.{ dc, 1, kc });
        const eqm_arr = try g.fromSlice(f32, eqm_host, &.{ dc, nsc, kc });
        const log_a_d = try g.reshape(try g.sliceAxis(self.log_a, 0, 0, dc), &.{ dc, 1 });
        const temp = try g.reshape(try g.exp(try g.add(log_a_d, t_js)), &.{ dc, nsc, 1 });
        const eq_d = try g.reshape(try g.sliceAxis(self.eq, 0, 0, dc), &.{ dc, 1, 1 });
        const t_d = try g.sliceAxis(self.t_bias, 0, 0, dc);

        const z1 = try g.add(try g.mul(temp, lp_arr), o_cand);
        const z2 = try g.add(try g.add(z1, t_d), tw_c);
        const z3 = try g.add(try g.add(z2, qcf), try g.mul(eq_d, eqm_arr));
        const z = try g.add(z3, qv); // [D, NS, K]

        const none0_arr = try g.fromSlice(f32, none0_host, &.{ dc, 1 });
        const bn_d = try g.reshape(try g.sliceAxis(self.bn, 0, 0, dc), &.{ dc, 1 });
        const zn = try g.reshape(try g.add(try g.add(none0_arr, bn_d), o_none), &.{ dc, nsc, 1 });

        const all_z = try g.concat(&.{ z, zn }, 2); // [D, NS, K+1]
        const lse = try g.call(mlx.mlx_logsumexp_axis, .{ all_z, @as(c_int, 2), true }); // [D, NS, 1]
        const scores_arr = try g.contiguous(try g.sub(z, lse)); // [D, NS, K]
        try mlx.check(mlx.mlx_array_eval(scores_arr));

        const ptr = mlx.mlx_array_data_float32(scores_arr) orelse return error.MlxError;
        return allocator.dupe(f32, ptr[0 .. d * ns * k]);
    }
};

fn rmsNormNoWeight(g: *Graph, x: Array, eps: f32) !Array {
    // x * rsqrt(mean(x^2, axis=-1, keepdims=true) + eps)
    const m = try g.mean(try g.mul(x, x), -1, true);
    const eps_a = try g.adopt(mlx.mlx_array_new_float(eps));
    return g.mul(x, try g.rsqrt(try g.add(m, eps_a)));
}

fn layerNormNoAffine(g: *Graph, x: Array, eps: f32) !Array {
    return g.layerNorm(x, .{ .ctx = null }, .{ .ctx = null }, eps);
}

/// Apply SoloSpec's stochastic Gumbel hedge in place on `scores [d * (k+1) * k]` when sampling
/// (`temperature > 0`): blends `(1 - w) * exp(S) + w * softmax(S + G)` over each `(j, s)` row,
/// where `G` is the keyed Gumbel draw matching `verifySerialSamplesAt`.
pub fn applyGumbelHedge(
    scores: []f32,
    draft_ids: []const i32,
    d: usize,
    k: usize,
    seed: u64,
    base_pos: usize,
    w: f32,
) void {
    const ns = k + 1;
    const one_minus_w: f64 = 1.0 - @as(f64, w);
    const wf: f64 = @as(f64, w);
    var gumbels: [64]f64 = undefined;
    var noisy: [64]f64 = undefined;
    std.debug.assert(k <= gumbels.len);

    for (0..d) |j| {
        for (0..k) |c| {
            gumbels[c] = @as(f64, keyed_sample.gumbel(seed, base_pos + j, @intCast(draft_ids[j * k + c])));
        }
        for (0..ns) |sl| {
            const row = scores[(j * ns + sl) * k .. (j * ns + sl + 1) * k];
            var max_n: f64 = -std.math.inf(f64);
            for (0..k) |c| {
                noisy[c] = @as(f64, row[c]) + gumbels[c];
                max_n = @max(max_n, noisy[c]);
            }
            var sum_n: f64 = 0;
            for (0..k) |c| sum_n += @exp(noisy[c] - max_n);
            const lse_n = max_n + @log(sum_n);
            for (0..k) |c| {
                const p_base = @exp(@as(f64, row[c]));
                const p_gumb = @exp(noisy[c] - lse_n);
                const blended = one_minus_w * p_base + wf * p_gumb;
                row[c] = @floatCast(@log(@max(blended, 1e-30)));
            }
        }
    }
}

pub const DraftTree = struct {
    /// Total rows including root 0 (`1 <= w <= DFLASH_TREE_W`).
    w: usize,
    parents: [DFLASH_TREE_W]i32,
    depth: [DFLASH_TREE_W]i32,
    toks: [DFLASH_TREE_W]i32,
    max_depth: i32,
};

/// Best-first expansion of a conditional score table `scores [d, k+1, k]` (log-probabilities)
/// into a verify tree of at most `1 + max_nodes` rows (root 0 = `root_id`), emitted in
/// depth-first preorder so the highest-scoring primary spine sits at contiguous rows `0, 1, 2, ...`
/// (avoiding `compactRows` on primary-branch accepts) while keeping each node's highest-scoring
/// child at the lowest index among its children (`collectCarryRows` invariant).
pub fn bestFirstTree(
    draft_ids: []const i32,
    scores: []const f32,
    d: usize,
    k: usize,
    root_id: u32,
    max_nodes: usize,
) DraftTree {
    const ns = k + 1;
    const cap_nodes: usize = @min(max_nodes, DFLASH_TREE_W - 1);
    var raw_w: usize = 1;
    var raw_parents: [DFLASH_TREE_W]i32 = undefined;
    var raw_depth: [DFLASH_TREE_W]i32 = undefined;
    var raw_toks: [DFLASH_TREE_W]i32 = undefined;
    var max_depth: i32 = 0;
    raw_parents[0] = -1;
    raw_depth[0] = 0;
    raw_toks[0] = @intCast(root_id);
    if (d == 0 or k == 0 or cap_nodes == 0) {
        var out: DraftTree = .{
            .w = 1,
            .parents = undefined,
            .depth = undefined,
            .toks = undefined,
            .max_depth = 0,
        };
        out.parents[0] = -1;
        out.depth[0] = 0;
        out.toks[0] = @intCast(root_id);
        return out;
    }

    const Frontier = struct {
        parent_node: i32,
        row: usize, // depth index j in 0..d-1
        slot: usize, // parent slot s in 0..k
        cum: f64, // log-prob sum of parent_node
        order: [64]u8, // candidate indices sorted descending by scores[row, slot, c]
        next_idx: usize,
    };

    var frontier: [DFLASH_TREE_W]Frontier = undefined;
    var f_len: usize = 0;

    const initFrontier = struct {
        fn push(
            list: *[DFLASH_TREE_W]Frontier,
            len: *usize,
            parent_node: i32,
            row: usize,
            slot: usize,
            cum: f64,
            sc: []const f32,
            kk: usize,
            nns: usize,
        ) void {
            if (len.* >= DFLASH_TREE_W) return;
            var ord: [64]u8 = undefined;
            for (0..kk) |i| ord[i] = @intCast(i);
            const srow = sc[(row * nns + slot) * kk .. (row * nns + slot + 1) * kk];
            // Insertion sort descending on srow (k <= 20).
            var i: usize = 1;
            while (i < kk) : (i += 1) {
                const key = ord[i];
                const kval = srow[key];
                var j = i;
                while (j > 0 and srow[ord[j - 1]] < kval) : (j -= 1) {
                    ord[j] = ord[j - 1];
                }
                ord[j] = key;
            }
            list[len.*] = .{
                .parent_node = parent_node,
                .row = row,
                .slot = slot,
                .cum = cum,
                .order = ord,
                .next_idx = 0,
            };
            len.* += 1;
        }
    }.push;

    initFrontier(&frontier, &f_len, 0, 0, k, 0.0, scores, k, ns);

    while (raw_w < 1 + cap_nodes) {
        var best_fi: ?usize = null;
        var best_score: f64 = -std.math.inf(f64);
        for (frontier[0..f_len], 0..) |*fr, fi| {
            if (fr.next_idx >= k) continue;
            const c = fr.order[fr.next_idx];
            const s_val = scores[(fr.row * ns + fr.slot) * k + c];
            const cand_score = fr.cum + @as(f64, s_val);
            if (cand_score > best_score) {
                best_score = cand_score;
                best_fi = fi;
            }
        }
        const fi = best_fi orelse break;
        const fr = &frontier[fi];
        const c = fr.order[fr.next_idx];
        fr.next_idx += 1;

        const node_idx: i32 = @intCast(raw_w);
        const node_depth: i32 = @intCast(fr.row + 1);
        raw_parents[raw_w] = fr.parent_node;
        raw_depth[raw_w] = node_depth;
        raw_toks[raw_w] = draft_ids[fr.row * k + c];
        max_depth = @max(max_depth, node_depth);
        raw_w += 1;

        if (fr.row + 1 < d) {
            initFrontier(&frontier, &f_len, node_idx, fr.row + 1, c, best_score, scores, k, ns);
        }
    }

    // Reorder the expanded tree into depth-first preorder, preserving each parent's child order
    // (best-first expanded children in strictly descending score order).
    var first_child: [DFLASH_TREE_W]i8 = @splat(-1);
    var last_child: [DFLASH_TREE_W]i8 = @splat(-1);
    var next_sibling: [DFLASH_TREE_W]i8 = @splat(-1);
    for (1..raw_w) |i| {
        const p: usize = @intCast(raw_parents[i]);
        const child: i8 = @intCast(i);
        if (first_child[p] < 0) {
            first_child[p] = child;
            last_child[p] = child;
        } else {
            next_sibling[@intCast(last_child[p])] = child;
            last_child[p] = child;
        }
    }

    var out: DraftTree = .{
        .w = 0,
        .parents = undefined,
        .depth = undefined,
        .toks = undefined,
        .max_depth = max_depth,
    };
    const StackItem = struct { raw: u8, new_parent: i32 };
    var stack: [DFLASH_TREE_W]StackItem = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .raw = 0, .new_parent = -1 };
    sp += 1;

    var kids: [DFLASH_TREE_W]u8 = undefined;
    while (sp > 0) {
        sp -= 1;
        const item = stack[sp];
        const new_idx: usize = out.w;
        out.parents[new_idx] = item.new_parent;
        out.depth[new_idx] = raw_depth[item.raw];
        out.toks[new_idx] = raw_toks[item.raw];
        out.w += 1;

        var nk: usize = 0;
        var ch = first_child[item.raw];
        while (ch >= 0) : (ch = next_sibling[@intCast(ch)]) {
            kids[nk] = @intCast(ch);
            nk += 1;
        }
        // Push children in reverse so the highest-scoring (first) child pops first.
        var ci = nk;
        while (ci > 0) {
            ci -= 1;
            stack[sp] = .{ .raw = kids[ci], .new_parent = @intCast(new_idx) };
            sp += 1;
        }
    }
    std.debug.assert(out.w == raw_w);
    return out;
}

/// Fallback when a SoloSpec checkpoint has no `litetree/`: expand a best-first tree directly
/// from the drafter's marginal log-probabilities `draft_lp [d, k]` (slot-independent).
pub fn bestFirstMarginalTree(
    allocator: std.mem.Allocator,
    draft_ids: []const i32,
    draft_lp: []const f32,
    d: usize,
    k: usize,
    root_id: u32,
    max_nodes: usize,
) !DraftTree {
    const ns = k + 1;
    const scores = try allocator.alloc(f32, d * ns * k);
    defer allocator.free(scores);
    for (0..d) |j| {
        const src = draft_lp[j * k .. (j + 1) * k];
        for (0..ns) |sl| @memcpy(scores[(j * ns + sl) * k .. (j * ns + sl + 1) * k], src);
    }
    return bestFirstTree(draft_ids, scores, d, k, root_id, max_nodes);
}

// ── tests ──

/// Float64 reference implementation of LiteTree's 17-tensor equations for parity testing.
fn refLiteTreeScoreF64(
    allocator: std.mem.Allocator,
    cfg: LiteTreeConfig,
    emb_table: []const f64, // [V * d_embed]
    hidden: []const f64, // [D * d_h]
    draft_ids: []const i32, // [D * K]
    draft_lp: []const f32, // [D * K]
    d: usize,
    root_id: i32,
    w: []const f64, // [1 * d_embed]
    wu: []const f64, // [r * d_embed]
    wv: []const f64, // [r * d_embed]
    wh: []const f64, // [r * d_h]
    m: []const f64, // [r * r]
    wm: []const f64, // [m_h * r]
    g_w: []const f64, // [depth * r]
    gh_w: []const f64, // [depth * r]
    t_w: []const f64, // [depth * NS * K]
    bn_w: []const f64, // [depth]
    eq_w: []const f64, // [depth]
    log_a_w: []const f64, // [depth]
    q_w: []const f64, // [2 * NS]
    mlp0_w: []const f64, // [hid * mlp_in]
    mlp0_b: []const f64, // [hid]
    mlp2_w: []const f64, // [(K+2) * hid]
    mlp2_b: []const f64, // [K+2]
) ![]f64 {
    const k = cfg.k;
    const ns = cfg.numSlots();
    const r = cfg.r;
    const d_e = cfg.d_embed;
    const d_h = cfg.d_h;
    const hid = cfg.hid;
    const m_h = cfg.m_h;
    const ctx_dim = cfg.ctxDim();
    const mlp_in = cfg.mlpInDim();

    const rms = struct {
        fn f(src: []const f64, dst: []f64) void {
            var s2: f64 = 0;
            for (src) |v| s2 += v * v;
            const sc = 1.0 / @sqrt(s2 / @as(f64, @floatFromInt(src.len)) + 1e-5);
            for (src, dst) |v, *o| o.* = v * sc;
        }
    }.f;
    const ln = struct {
        fn f(src: []const f64, dst: []f64) void {
            var mean: f64 = 0;
            for (src) |v| mean += v;
            mean /= @as(f64, @floatFromInt(src.len));
            var v2: f64 = 0;
            for (src) |v| {
                const df = v - mean;
                v2 += df * df;
            }
            const sc = 1.0 / @sqrt(v2 / @as(f64, @floatFromInt(src.len)) + 1e-5);
            for (src, dst) |v, *o| o.* = (v - mean) * sc;
        }
    }.f;

    const e_buf = try allocator.alloc(f64, d_e);
    defer allocator.free(e_buf);
    const tu_raw = try allocator.alloc(f64, r);
    defer allocator.free(tu_raw);
    const tu_p = try allocator.alloc(f64, r);
    defer allocator.free(tu_p);
    const tv_c = try allocator.alloc(f64, r);
    defer allocator.free(tv_c);
    const h_rms_buf = try allocator.alloc(f64, d_h);
    defer allocator.free(h_rms_buf);
    const hp_raw = try allocator.alloc(f64, r);
    defer allocator.free(hp_raw);
    const hp = try allocator.alloc(f64, r);
    defer allocator.free(hp);
    const mh = try allocator.alloc(f64, r);
    defer allocator.free(mh);
    const hm = try allocator.alloc(f64, m_h);
    defer allocator.free(hm);
    const x_mlp = try allocator.alloc(f64, mlp_in);
    defer allocator.free(x_mlp);
    const h_mlp = try allocator.alloc(f64, hid);
    defer allocator.free(h_mlp);
    const o_mlp = try allocator.alloc(f64, k + 2);
    defer allocator.free(o_mlp);
    const q_vec = try allocator.alloc(f64, r);
    defer allocator.free(q_vec);
    const z_row = try allocator.alloc(f64, k);
    defer allocator.free(z_row);

    const out = try allocator.alloc(f64, d * ns * k);

    for (0..d) |j| {
        rms(hidden[j * d_h .. (j + 1) * d_h], h_rms_buf);
        for (0..r) |ri| {
            var acc: f64 = 0;
            for (0..d_h) |ci| acc += wh[ri * d_h + ci] * h_rms_buf[ci];
            hp_raw[ri] = acc;
        }
        ln(hp_raw, hp);
        for (0..r) |ri| {
            var acc: f64 = 0;
            for (0..r) |ci| acc += m[ri * r + ci] * hp[ci];
            mh[ri] = acc;
        }
        for (0..m_h) |mi| {
            var acc: f64 = 0;
            for (0..r) |ci| acc += wm[mi * r + ci] * hp[ci];
            hm[mi] = acc;
        }

        var max_lp: f64 = -std.math.inf(f64);
        for (0..k) |c| max_lp = @max(max_lp, @as(f64, draft_lp[j * k + c]));
        var se: f64 = 0;
        for (0..k) |c| se += @exp(@as(f64, draft_lp[j * k + c]) - max_lp);
        const mass = @min(max_lp + @log(se), 0.0);
        const none0 = @log(@max(-std.math.expm1(mass), 1e-6));

        for (0..ns) |sl| {
            const ptok: usize = @intCast(if (j >= 1 and sl < k) draft_ids[(j - 1) * k + sl] else root_id);
            const plp: f64 = if (j >= 1 and sl < k) @as(f64, draft_lp[(j - 1) * k + sl]) else 0.0;
            var pin: usize = k;
            for (0..k) |c| {
                if (@as(usize, @intCast(draft_ids[j * k + c])) == ptok) {
                    pin = c;
                    break;
                }
            }
            @memset(x_mlp, 0);
            for (0..k) |c| x_mlp[c] = @as(f64, draft_lp[j * k + c]);
            if (j >= 1) for (0..k) |c| {
                x_mlp[k + c] = @as(f64, draft_lp[(j - 1) * k + c]);
            };
            x_mlp[2 * k] = none0;
            x_mlp[2 * k + 1 + j] = 1.0;
            x_mlp[ctx_dim + sl] = 1.0;
            x_mlp[ctx_dim + ns] = plp;
            x_mlp[ctx_dim + ns + 1 + pin] = 1.0;
            for (0..m_h) |mi| x_mlp[ctx_dim + ns + 1 + ns + mi] = hm[mi];

            for (0..hid) |hi| {
                var acc: f64 = mlp0_b[hi];
                for (0..mlp_in) |ci| acc += mlp0_w[hi * mlp_in + ci] * x_mlp[ci];
                h_mlp[hi] = acc / (1.0 + @exp(-acc));
            }
            for (0..k + 2) |oi| {
                var acc: f64 = mlp2_b[oi];
                for (0..hid) |hi| acc += mlp2_w[oi * hid + hi] * h_mlp[hi];
                o_mlp[oi] = acc;
            }

            rms(emb_table[ptok * d_e .. (ptok + 1) * d_e], e_buf);
            for (0..r) |ri| {
                var acc: f64 = 0;
                for (0..d_e) |ci| acc += wu[ri * d_e + ci] * e_buf[ci];
                tu_raw[ri] = acc;
            }
            ln(tu_raw, tu_p);
            for (0..r) |ri| q_vec[ri] = tu_p[ri] * (g_w[j * r + ri] + mh[ri]) + gh_w[j * r + ri] * hp[ri];

            const temp = @exp(log_a_w[j] + o_mlp[k + 1]);
            const inv_sr = 1.0 / @sqrt(@as(f64, @floatFromInt(r)));
            var max_z: f64 = none0 + bn_w[j] + o_mlp[k];
            const zn = max_z;

            for (0..k) |c| {
                const ctok: usize = @intCast(draft_ids[j * k + c]);
                rms(emb_table[ctok * d_e .. (ctok + 1) * d_e], e_buf);
                var tw: f64 = 0;
                for (0..d_e) |ci| tw += w[ci] * e_buf[ci];
                for (0..r) |ri| {
                    var acc: f64 = 0;
                    for (0..d_e) |ci| acc += wv[ri * d_e + ci] * e_buf[ci];
                    tv_c[ri] = acc;
                }
                var qv: f64 = 0;
                for (0..r) |ri| qv += q_vec[ri] * tv_c[ri];
                qv *= inv_sr;

                var rn: usize = k;
                if (j + 1 < d) for (0..k) |c2| if (@as(usize, @intCast(draft_ids[(j + 1) * k + c2])) == ctok) {
                    rn = c2;
                    break;
                };
                var rp: usize = k;
                if (j >= 1) for (0..k) |c2| if (@as(usize, @intCast(draft_ids[(j - 1) * k + c2])) == ctok) {
                    rp = c2;
                    break;
                };
                const qcf = q_w[rn] + q_w[ns + rp];
                const eqm: f64 = if (ptok == ctok) 1.0 else 0.0;

                z_row[c] = temp * @as(f64, draft_lp[j * k + c]) +
                    o_mlp[c] +
                    t_w[(j * ns + sl) * k + c] +
                    tw +
                    qcf +
                    eq_w[j] * eqm +
                    qv;
                max_z = @max(max_z, z_row[c]);
            }
            var lse_sum: f64 = @exp(zn - max_z);
            for (0..k) |c| lse_sum += @exp(z_row[c] - max_z);
            const lse = max_z + @log(lse_sum);
            for (0..k) |c| out[(j * ns + sl) * k + c] = z_row[c] - lse;
        }
    }
    return out;
}

test "solospec litetree: MLX 17-tensor forward matches float64 reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const cfg: LiteTreeConfig = .{ .k = 4, .d_embed = 16, .d_h = 16, .depth = 5, .hid = 12, .m_h = 6, .r = 8 };
    const ns = cfg.numSlots();
    const d: usize = 3;
    const vocab: usize = 12;

    var prng = std.Random.DefaultPrng.init(0x5010_72ee);
    const fill = struct {
        fn f(al: std.mem.Allocator, p: *std.Random.DefaultPrng, n: usize, scale: f64) !struct { f64s: []f64, f32s: []f32 } {
            const f64s = try al.alloc(f64, n);
            const f32s = try al.alloc(f32, n);
            for (f64s, f32s) |*v64, *v32| {
                const v = @as(f32, @floatCast(p.random().floatNorm(f64) * scale));
                v32.* = v;
                v64.* = @as(f64, v);
            }
            return .{ .f64s = f64s, .f32s = f32s };
        }
    }.f;

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    const emb = try fill(aa, &prng, vocab * cfg.d_embed, 0.4);
    const hid_in = try fill(aa, &prng, d * cfg.d_h, 0.4);
    const w = try fill(aa, &prng, cfg.d_embed, 0.2);
    const wu = try fill(aa, &prng, cfg.r * cfg.d_embed, 0.2);
    const wv = try fill(aa, &prng, cfg.r * cfg.d_embed, 0.2);
    const wh = try fill(aa, &prng, cfg.r * cfg.d_h, 0.2);
    const m = try fill(aa, &prng, cfg.r * cfg.r, 0.2);
    const wm = try fill(aa, &prng, cfg.m_h * cfg.r, 0.2);
    const g_w = try fill(aa, &prng, cfg.depth * cfg.r, 0.3);
    const gh_w = try fill(aa, &prng, cfg.depth * cfg.r, 0.3);
    const t_w = try fill(aa, &prng, cfg.depth * ns * cfg.k, 0.2);
    const bn_w = try fill(aa, &prng, cfg.depth, 0.3);
    const eq_w = try fill(aa, &prng, cfg.depth, 0.3);
    const log_a_w = try fill(aa, &prng, cfg.depth, 0.2);
    const q_w = try fill(aa, &prng, 2 * ns, 0.2);
    const mlp0_w = try fill(aa, &prng, cfg.hid * cfg.mlpInDim(), 0.2);
    const mlp0_b = try fill(aa, &prng, cfg.hid, 0.1);
    const mlp2_w = try fill(aa, &prng, (cfg.k + 2) * cfg.hid, 0.2);
    const mlp2_b = try fill(aa, &prng, cfg.k + 2, 0.1);

    // Pack into an MLX map matching litetree/head.safetensors names.
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    const put = struct {
        fn f(mp: mlx.mlx_map_string_to_array, name: [:0]const u8, data: []const f32, sh: []const c_int) !void {
            const arr = mlx.mlx_array_new_data(data.ptr, sh.ptr, @intCast(sh.len), .float32);
            defer _ = mlx.mlx_array_free(arr);
            try mlx.check(mlx.mlx_map_string_to_array_insert(mp, name.ptr, arr));
        }
    }.f;
    try put(map, "w.weight", w.f32s, &.{ 1, @intCast(cfg.d_embed) });
    try put(map, "Wu.weight", wu.f32s, &.{ @intCast(cfg.r), @intCast(cfg.d_embed) });
    try put(map, "Wv.weight", wv.f32s, &.{ @intCast(cfg.r), @intCast(cfg.d_embed) });
    try put(map, "Wh.weight", wh.f32s, &.{ @intCast(cfg.r), @intCast(cfg.d_h) });
    try put(map, "M.weight", m.f32s, &.{ @intCast(cfg.r), @intCast(cfg.r) });
    try put(map, "Wm.weight", wm.f32s, &.{ @intCast(cfg.m_h), @intCast(cfg.r) });
    try put(map, "g", g_w.f32s, &.{ @intCast(cfg.depth), @intCast(cfg.r) });
    try put(map, "gh", gh_w.f32s, &.{ @intCast(cfg.depth), @intCast(cfg.r) });
    try put(map, "T", t_w.f32s, &.{ @intCast(cfg.depth), @intCast(ns), @intCast(cfg.k) });
    try put(map, "bn", bn_w.f32s, &.{@intCast(cfg.depth)});
    try put(map, "eq", eq_w.f32s, &.{@intCast(cfg.depth)});
    try put(map, "log_a", log_a_w.f32s, &.{@intCast(cfg.depth)});
    try put(map, "q.weight", q_w.f32s, &.{ 1, @intCast(2 * ns) });
    try put(map, "mlp.0.weight", mlp0_w.f32s, &.{ @intCast(cfg.hid), @intCast(cfg.mlpInDim()) });
    try put(map, "mlp.0.bias", mlp0_b.f32s, &.{@intCast(cfg.hid)});
    try put(map, "mlp.2.weight", mlp2_w.f32s, &.{ @intCast(cfg.k + 2), @intCast(cfg.hid) });
    try put(map, "mlp.2.bias", mlp2_b.f32s, &.{@intCast(cfg.k + 2)});

    // Round-trip through a safetensors file on disk with GPU stream `s` (verifies CPU weight-load stream).
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.Io.Threaded.global_single_threaded.io();
    var pbuf: [512]u8 = undefined;
    const dir_path = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
    const st_path = try std.fmt.allocPrintSentinel(a, "{s}/head.safetensors", .{dir_path}, 0);
    defer a.free(st_path);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));

    var lt = try LiteTree.load(a, cfg, st_path, s);
    defer lt.deinit();

    // Include repeated tokens across positions and root to exercise eqm, pin, rn, rp, and dedup.
    const draft_ids = [_]i32{
        2, 5, 1, 7,
        5, 2, 9, 3,
        9, 2, 4, 6,
    };
    const draft_lp = [_]f32{
        -0.5, -1.2, -2.5, -3.4,
        -0.3, -1.7, -2.2, -3.1,
        -0.8, -1.1, -2.0, -2.9,
    };
    const root_id: i32 = 2;

    const emb_arr = mlx.mlx_array_new_data(emb.f32s.ptr, &[_]c_int{ @intCast(vocab), @intCast(cfg.d_embed) }, 2, .float32);
    defer _ = mlx.mlx_array_free(emb_arr);
    const hid_arr = mlx.mlx_array_new_data(hid_in.f32s.ptr, &[_]c_int{ @intCast(d), @intCast(cfg.d_h) }, 2, .float32);
    defer _ = mlx.mlx_array_free(hid_arr);

    const MockEmbed = struct {
        table: Array,
        stream: mlx.mlx_stream,
        pub fn call(ctx: @This(), uniq_2d: Array) !Array {
            const u = mlx.getShape(uniq_2d)[1];
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, uniq_2d, &[_]c_int{u}, 1, ctx.stream));
            var taken = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken);
            try mlx.check(mlx.mlx_take_axis(&taken, ctx.table, flat, 0, ctx.stream));
            var out3 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&out3, taken, &[_]c_int{ 1, u, mlx.getShape(ctx.table)[1] }, 3, ctx.stream));
            return out3;
        }
    };

    // Verify exact formula parity on CPU stream (exact f32, no GPU TF32 rounding) AND on Metal GPU.
    const cpu_s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu_s);
    const got_cpu = try lt.scoreWithEmbed(a, MockEmbed{ .table = emb_arr, .stream = cpu_s }, hid_arr, &draft_ids, &draft_lp, d, root_id, cpu_s);
    defer a.free(got_cpu);
    const got_gpu = try lt.scoreWithEmbed(a, MockEmbed{ .table = emb_arr, .stream = s }, hid_arr, &draft_ids, &draft_lp, d, root_id, s);
    defer a.free(got_gpu);
    const want = try refLiteTreeScoreF64(
        a, cfg, emb.f64s, hid_in.f64s, &draft_ids, &draft_lp, d, root_id,
        w.f64s, wu.f64s, wv.f64s, wh.f64s, m.f64s, wm.f64s,
        g_w.f64s, gh_w.f64s, t_w.f64s, bn_w.f64s, eq_w.f64s, log_a_w.f64s,
        q_w.f64s, mlp0_w.f64s, mlp0_b.f64s, mlp2_w.f64s, mlp2_b.f64s,
    );
    defer a.free(want);

    for (want, got_cpu, got_gpu) |wv_i, cv_i, gv_i| {
        const w32: f32 = @floatCast(wv_i);
        try testing.expectApproxEqAbs(w32, cv_i, 1e-5);
        try testing.expectApproxEqAbs(w32, gv_i, 1e-2);
    }
}

test "solospec litetree: bestFirstTree expands highest cumulative log-prob branches first" {
    // d=2, k=2, ns=3. At row 0 (root slot 2): cand 0 = log(0.6), cand 1 = log(0.4).
    // At row 1: under slot 0 (cand 0): cand 0 = log(0.9) -> cum 0.54, cand 1 = log(0.1) -> cum 0.06.
    //           under slot 1 (cand 1): cand 0 = log(0.5) -> cum 0.20, cand 1 = log(0.5) -> cum 0.20.
    // Expected expansion order (4 draft nodes + root):
    //   1: (row 0, tok 10, parent 0, cum=0.60)
    //   2: (row 1, tok 30, parent 1, cum=0.54)
    //   3: (row 0, tok 20, parent 0, cum=0.40)
    //   4: (row 1, tok 30, parent 3, cum=0.20)
    const ids = [_]i32{ 10, 20, 30, 40 };
    const scores = [_]f32{
        // row 0: slot 0, slot 1, slot 2 (root)
        -10, -10,
        -10, -10,
        @log(@as(f32, 0.6)), @log(@as(f32, 0.4)),
        // row 1: slot 0, slot 1, slot 2
        @log(@as(f32, 0.9)), @log(@as(f32, 0.1)),
        @log(@as(f32, 0.5)), @log(@as(f32, 0.5)),
        -10, -10,
    };
    const tree = bestFirstTree(&ids, &scores, 2, 2, 99, 4);
    try testing.expectEqual(@as(usize, 5), tree.w);
    try testing.expectEqual(@as(i32, 2), tree.max_depth);
    try testing.expectEqualSlices(i32, &.{ -1, 0, 1, 0, 3 }, tree.parents[0..tree.w]);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 1, 2 }, tree.depth[0..tree.w]);
    try testing.expectEqualSlices(i32, &.{ 99, 10, 30, 20, 30 }, tree.toks[0..tree.w]);

    // Also test real LiteTree dimensions (d=15, k=20, max_nodes=15).
    const d15: usize = 15;
    const k20: usize = 20;
    const ns21: usize = k20 + 1;
    var ids15: [d15 * k20]i32 = undefined;
    for (0..d15 * k20) |idx| ids15[idx] = @intCast(idx + 100);
    var sc15: [d15 * ns21 * k20]f32 = undefined;
    for (0..d15) |row| {
        for (0..ns21) |sl| {
            for (0..k20) |c| {
                sc15[(row * ns21 + sl) * k20 + c] = -0.07 - 0.5 * @as(f32, @floatFromInt(c));
            }
        }
    }
    const t15 = bestFirstTree(&ids15, &sc15, d15, k20, 42, 15);
    try testing.expectEqual(@as(usize, 16), t15.w);
}

test "solospec litetree: applyGumbelHedge keeps valid log-probs and moves scores with seed" {
    const ids = [_]i32{ 10, 20, 30, 40 };
    const base = [_]f32{
        -0.5, -1.5, -0.5, -1.5, -0.5, -1.5,
        -0.4, -1.6, -0.4, -1.6, -0.4, -1.6,
    };
    var hedged = base;
    applyGumbelHedge(&hedged, &ids, 2, 2, 12345, 7, 0.5);
    try testing.expect(!std.mem.eql(f32, &base, &hedged));
    for (hedged) |v| try testing.expect(std.math.isFinite(v) and v <= 1e-5);
}

test "solospec litetree: bestFirstTree preorder puts primary spine at 0..depth and preserves collectCarryRows" {
    const collectCarryRows = @import("round.zig").collectCarryRows;
    // Construct a tree where best-first expands a sibling at depth 1 (tok 20, -0.7) BEFORE
    // deepening the primary spine (tok 10 -> 30 -> 50 at cum -0.5, -0.8, -0.9), and also expands
    // tok 20 -> 40 at cum -1.1.
    // Raw best-first order: 0(99), 1(10, p=0), 2(20, p=0), 3(30, p=1), 4(50, p=3), 5(40, p=2).
    // Preorder must lay out primary spine contiguously at 0,1,2,3 and secondary branch at 4,5.
    const d: usize = 3;
    const k: usize = 2;
    const ns: usize = 3;
    const ids = [_]i32{
        10, 20, // row 0
        30, 40, // row 1
        50, 60, // row 2
    };
    var scores: [d * ns * k]f32 = @splat(-10.0);
    // row 0 from root (slot 2): tok 10 (-0.5), tok 20 (-0.7)
    scores[(0 * ns + 2) * k + 0] = -0.5;
    scores[(0 * ns + 2) * k + 1] = -0.7;
    // row 1 from slot 0 (tok 10): tok 30 (-0.3 -> cum -0.8)
    scores[(1 * ns + 0) * k + 0] = -0.3;
    // row 1 from slot 1 (tok 20): tok 40 (-0.4 -> cum -1.1)
    scores[(1 * ns + 1) * k + 1] = -0.4;
    // row 2 from slot 0 (tok 30): tok 50 (-0.1 -> cum -0.9)
    scores[(2 * ns + 0) * k + 0] = -0.1;

    const tree = bestFirstTree(&ids, &scores, d, k, 99, 5);
    try testing.expectEqual(@as(usize, 6), tree.w);
    try testing.expectEqual(@as(i32, 3), tree.max_depth);
    // Primary branch 99 -> 10 -> 30 -> 50 sits at rows 0, 1, 2, 3 (no compactRows needed).
    try testing.expectEqualSlices(i32, &.{ -1, 0, 1, 2, 0, 4 }, tree.parents[0..tree.w]);
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 1, 2 }, tree.depth[0..tree.w]);
    try testing.expectEqualSlices(i32, &.{ 99, 10, 30, 50, 20, 40 }, tree.toks[0..tree.w]);

    // collectCarryRows from root 0 follows the primary spine [1, 2, 3], and from row 4 follows [5].
    var carry: [8]usize = undefined;
    const n0 = collectCarryRows(tree.parents[0..tree.w], 0, &carry);
    try testing.expectEqualSlices(usize, &.{ 1, 2, 3 }, carry[0..n0]);
    const n4 = collectCarryRows(tree.parents[0..tree.w], 4, &carry);
    try testing.expectEqualSlices(usize, &.{5}, carry[0..n4]);
}

test "solospec litetree: bestFirstTree builds valid W=32 preorder tree" {
    const d31: usize = 31;
    const k4: usize = 4;
    const ns5: usize = k4 + 1;
    var ids: [d31 * k4]i32 = undefined;
    for (0..d31 * k4) |i| ids[i] = @intCast(200 + i);
    var sc: [d31 * ns5 * k4]f32 = undefined;
    for (0..d31) |row| {
        for (0..ns5) |sl| {
            for (0..k4) |c| {
                // Strong primary path with occasional competitive branches at early depths.
                sc[(row * ns5 + sl) * k4 + c] = if (c == 0) -0.05 else -0.25 - 0.5 * @as(f32, @floatFromInt(c));
            }
        }
    }
    const t = bestFirstTree(&ids, &sc, d31, k4, 7, DFLASH_TREE_W - 1);
    try testing.expectEqual(@as(usize, DFLASH_TREE_W), t.w);
    try testing.expectEqual(@as(i32, -1), t.parents[0]);
    try testing.expectEqual(@as(i32, 0), t.depth[0]);
    // Every node is topological (parent < self) and depth = depth[parent] + 1.
    for (1..t.w) |i| {
        try testing.expect(t.parents[i] >= 0 and t.parents[i] < @as(i32, @intCast(i)));
        try testing.expectEqual(t.depth[@intCast(t.parents[i])] + 1, t.depth[i]);
    }
    // Primary branch from root 0 sits at contiguous rows 0, 1, 2, ... up to the first branch fork.
    var r: usize = 1;
    while (r < t.w and t.parents[r] == @as(i32, @intCast(r - 1))) : (r += 1) {}
    try testing.expect(r >= 10);
}
