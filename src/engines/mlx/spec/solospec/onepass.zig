//! One-Pass SoloSpec schedule (SoloSpec Sec. 3.6): a single fused forward pass over
//! `[V verify rows | D draft rows]` verifies the current proposal `V` causally/tree with
//! LoRA off (committing only `V` to KV/GDN) while simultaneously drafting `D` rows at
//! `anchor_pos + 2 .. anchor_pos + 1 + D` bidirectionally over `prefix + V + D` with LoRA on.
//! Works with both dedicated one-pass adapters and existing two-pass adapters.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const ops = @import("../../../../mlx/ops.zig");
const log = @import("../../../../sdk/util/log.zig");
const transformer_mod = @import("../../transformer.zig");
const plugin_driver = @import("../../plugin/driver.zig");
const Generator = @import("../../generate/generator.zig").Generator;
const DrafterStepResult = @import("../drafter.zig").DrafterStepResult;
const dflash_tree = @import("../dflash_tree.zig");
const trunk_hooks = @import("../trunk_hooks.zig");
const verify_mod = @import("../verify.zig");
const isEosId = @import("../../../../sdk/request/stops.zig").isEosId;
const config_mod = @import("config.zig");
const litetree_mod = @import("litetree.zig");
const round_mod = @import("round.zig");
const testing = std.testing;

const Array = mlx.mlx_array;
const Graph = ops.Graph;
const DFLASH_TREE_W = dflash_tree.DFLASH_TREE_W;
const VERIFY_PIPELINE_LAYERS = dflash_tree.VERIFY_PIPELINE_LAYERS;

var solospec_onepass_engaged_logged = false;

/// Per-request One-Pass SoloSpec state carried across consecutive fused rounds.
pub const OnePassCtx = struct {
    /// Whether `tree` holds a prepared draft proposal for the current pending token.
    has_proposal: bool = false,
    /// Prepared draft tree (`toks[0]` is stamped to `next_token_id` on entry).
    tree: litetree_mod.DraftTree = undefined,

    pub fn clear(self: *OnePassCtx) void {
        self.has_proposal = false;
    }
};

/// Number of drafted positions usable for the next round's proposal tree after accepting
/// `accepted` draft tokens. Because `D[0..d_len)` predicts `anchor_pos + 2 .. anchor_pos + 1 + d_len`
/// and `next_pending` sits at `anchor_pos + 1 + accepted`, the next round's proposal starts at
/// `D[accepted]` with `d_len -| accepted` positions remaining.
pub fn draftShiftAvailable(d_len: usize, accepted: u32) usize {
    return d_len -| @as(usize, accepted);
}

/// Build the `[1, v_rows + d_len, hidden]` combined input embeddings for one-pass SoloSpec:
///   rows `[0 .. v_rows)`: exact token embeddings of `v_toks`
///   rows `[v_rows .. v_rows + carry_len)`: Prediction Carry soft embeddings
///   remaining rows: mask token embedding
pub fn buildOnePassEmbeds(
    allocator: std.mem.Allocator,
    xfm: *const transformer_mod.Transformer,
    v_toks: []const i32,
    mask_id: u32,
    d_len: usize,
    carry: *const round_mod.SoloSpecCtx,
    s: mlx.mlx_stream,
) !Array {
    var g = Graph.init(allocator, s);
    defer g.deinit();

    const act = xfm.actDtype();
    const v_rows = v_toks.len;
    const clen = @min(carry.carry_len, d_len);
    const ck = carry.carry_k;
    const n_mask = d_len - clen;

    if (clen == 0) {
        var ids_buf: [DFLASH_TREE_W + config_mod.MAX_BLOCK_SIZE]i32 = undefined;
        @memcpy(ids_buf[0..v_rows], v_toks);
        for (v_rows .. v_rows + d_len) |i| ids_buf[i] = @intCast(mask_id);
        const ids = try g.fromSlice(i32, ids_buf[0 .. v_rows + d_len], &.{ 1, @intCast(v_rows + d_len) });
        const emb = try g.adopt(try xfm.embedding(ids));
        return g.escape(if (mlx.mlx_array_dtype(emb) == act) emb else try g.astype(emb, act));
    }

    const total_ids: usize = v_rows + clen * ck + (if (n_mask > 0) @as(usize, 1) else 0);
    var flat_ids: [DFLASH_TREE_W + round_mod.MAX_CARRY_ROWS * round_mod.MAX_CARRY_K + 1]i32 = undefined;
    @memcpy(flat_ids[0..v_rows], v_toks);
    for (0..clen) |j| {
        for (0..ck) |k| flat_ids[v_rows + j * ck + k] = carry.carry_ids[j][k];
    }
    if (n_mask > 0) flat_ids[v_rows + clen * ck] = @intCast(mask_id);

    const ids_arr = try g.fromSlice(i32, flat_ids[0..total_ids], &.{ 1, @intCast(total_ids) });
    const all_emb = try g.adopt(try xfm.embedding(ids_arr));
    const h_dim = mlx.getShape(all_emb)[2];

    const v_raw = try g.sliceAxis(all_emb, 1, 0, @intCast(v_rows));
    const v_act = if (mlx.mlx_array_dtype(v_raw) == act) v_raw else try g.astype(v_raw, act);

    const carry_slice = try g.sliceAxis(all_emb, 1, @intCast(v_rows), @intCast(v_rows + clen * ck));
    const carry_3d = try g.astype(try g.reshape(carry_slice, &.{ @intCast(clen), @intCast(ck), h_dim }), .float32);

    var w_flat: [round_mod.MAX_CARRY_ROWS * round_mod.MAX_CARRY_K]f32 = undefined;
    for (0..clen) |j| {
        for (0..ck) |k| w_flat[j * ck + k] = carry.carry_weights[j][k];
    }
    const w_arr = try g.fromSlice(f32, w_flat[0 .. clen * ck], &.{ @intCast(clen), @intCast(ck), 1 });
    const summed = try g.sum(try g.mul(carry_3d, w_arr), 1, false);
    const carry_rows = try g.astype(try g.reshape(summed, &.{ 1, @intCast(clen), h_dim }), act);

    if (n_mask == 0) return g.escape(try g.concat(&.{ v_act, carry_rows }, 1));
    const mask_one = try g.sliceAxis(all_emb, 1, @intCast(v_rows + clen * ck), @intCast(total_ids));
    const mask_act = if (mlx.mlx_array_dtype(mask_one) == act) mask_one else try g.astype(mask_one, act);
    const mask_rep = try g.broadcast(mask_act, &.{ 1, @intCast(n_mask), h_dim });
    return g.escape(try g.concat(&.{ v_act, carry_rows, mask_rep }, 1));
}

/// Mask `mask_id` (and optional `suppress_mask`) out of `[rows, vocab]` logits, then extract
/// descending top-`k` token ids and their exact `log_softmax` values.
fn extractDraftTopK(
    allocator: std.mem.Allocator,
    logits_2d: Array,
    rows: usize,
    k: usize,
    mask_id: u32,
    suppress_mask: ?Array,
    out_ids: []i32,
    out_lp: []f32,
    s: mlx.mlx_stream,
) !void {
    var g = Graph.init(allocator, s);
    defer g.deinit();

    const rc: c_int = @intCast(rows);
    const kc: c_int = @intCast(k);
    const vocab = mlx.getShape(logits_2d)[1];

    var f32_l = if (mlx.mlx_array_dtype(logits_2d) == .float32) logits_2d else try g.astype(logits_2d, .float32);
    if (suppress_mask) |sm| {
        const neg_val = try g.scalarLike(f32_l, -1.0e30);
        f32_l = try g.where(sm, neg_val, f32_l);
    }
    if (mask_id < @as(u32, @intCast(vocab))) {
        const neg_val = try g.adopt(mlx.mlx_array_new_float(-1.0e30));
        const neg_col = try g.broadcast(neg_val, &.{ rc, 1 });
        const mid: c_int = @intCast(mask_id);
        f32_l = try g.sliceUpdate(f32_l, neg_col, &.{ 0, mid }, &.{ rc, mid + 1 });
    }

    const part_idx = try g.argpartition(try g.neg(f32_l), kc - 1, 1);
    const top_idx = try g.astype(try g.sliceAxis(part_idx, 1, 0, kc), .int32);
    const top_logits = try g.takeAlong(f32_l, top_idx, 1);
    const lse = try g.call(mlx.mlx_logsumexp_axis, .{ f32_l, @as(c_int, 1), true });
    const top_lp = try g.contiguous(try g.sub(top_logits, lse));
    const top_idx_c = try g.contiguous(top_idx);

    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_vector_array_append_value(vec, top_idx_c));
    try mlx.check(mlx.mlx_vector_array_append_value(vec, top_lp));
    try mlx.check(mlx.mlx_eval(vec));

    const idx_ptr = mlx.mlx_array_data_int32(top_idx_c) orelse return error.MlxError;
    const val_ptr = mlx.mlx_array_data_float32(top_lp) orelse return error.MlxError;

    for (0..rows) |r| {
        const base = r * k;
        @memcpy(out_ids[base .. base + k], idx_ptr[base .. base + k]);
        @memcpy(out_lp[base .. base + k], val_ptr[base .. base + k]);
        var i: usize = 1;
        while (i < k) : (i += 1) {
            const key_v = out_lp[base + i];
            const key_id = out_ids[base + i];
            var j = i;
            while (j > 0 and out_lp[base + j - 1] < key_v) : (j -= 1) {
                out_lp[base + j] = out_lp[base + j - 1];
                out_ids[base + j] = out_ids[base + j - 1];
            }
            out_lp[base + j] = key_v;
            out_ids[base + j] = key_id;
        }
    }
}

/// Drive one SoloSpec one-pass speculative round on `self` (Generator).
pub fn nextSoloSpecOnePass(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    const model = self.solospec.?;
    if (self.done) return null;
    if (self.completion_tokens >= self.max_tokens) {
        self.done = true;
        self.finish_reason = "length";
        return null;
    }
    if (self.stall.expired(self.timer.read(), self.generated_ids.items.len, self.timeout_ns)) {
        self.done = true;
        self.finish_reason = "timeout";
        return null;
    }
    const t1 = self.next_token_id;
    if (isEosId(t1, self.eos_token_ids)) {
        self.done = true;
        self.finish_reason = "stop";
        return null;
    }

    const xfm = self.xfm;
    const s = xfm.s;
    const remaining = self.max_tokens - self.completion_tokens;
    const serial = self.sampling.keyed and self.sampling.temperature > 0.01 and self.sampling.seed != null;
    const stochastic_unkeyed = self.sampling.temperature > 0.01 and self.sampling.top_k != 1 and !serial;
    if (self.spec_disabled_runtime or remaining <= 1 or !trunk_hooks.solospecOnePassSupported(xfm) or stochastic_unkeyed) {
        self.solospec_onepass.clear();
        self.solospec_ctx.clear();
        const tok = (try self.next(allocator)) orelse return null;
        const out = try allocator.alloc(u32, 1);
        out[0] = tok;
        return .{ .tokens = out, .accepted_tokens = 0 };
    }

    const block_size: usize = @min(
        @max(@as(usize, self.drafter_block_size), 2),
        if (model.litetree) |*lt| @min(@as(usize, lt.cfg.depth) + 1, config_mod.MAX_BLOCK_SIZE) else config_mod.MAX_BLOCK_SIZE,
    );
    const d_len: usize = block_size - 1;
    const k: usize = if (model.litetree) |*lt| lt.cfg.k else @min(@as(usize, 16), xfm.config.vocab_size);

    if (!solospec_onepass_engaged_logged) {
        solospec_onepass_engaged_logged = true;
        log.info("[solospec] one-pass engaged (block_size={d}, litetree={}, carry_k={d}, mask_id={d})\n", .{
            block_size, model.litetree != null, model.config.carry_k, model.mask_token_id,
        });
    }

    // Current verify proposal V: either the previous round's drafted tree, or [t1] alone (round 0 / re-prime).
    var v_tree: litetree_mod.DraftTree = undefined;
    var has_tree = false;
    if (self.solospec_onepass.has_proposal and self.solospec_onepass.tree.w >= 2) {
        v_tree = self.solospec_onepass.tree;
        v_tree.toks[0] = @intCast(t1);
        has_tree = true;
    } else {
        v_tree.w = 1;
        v_tree.toks[0] = @intCast(t1);
        v_tree.parents[0] = -1;
        v_tree.depth[0] = 0;
        v_tree.max_depth = 0;
    }
    const v_rows = v_tree.w;
    const total_rows = v_rows + d_len;

    const hybrid_path = plugin_driver.positionsOf(xfm) != .kv_step;
    const anchor_pos: usize = if (hybrid_path) self.ctx.moe_seq_offset.* else self.ctx.cache.step;
    const kv_step_snap = self.ctx.cache.step;

    // 1. Build combined `[1, V + D, hidden]` embeddings: exact V rows followed by carried/masked D rows.
    const combined_embeds = try buildOnePassEmbeds(allocator, xfm, v_tree.toks[0..v_rows], model.mask_token_id, d_len, &self.solospec_ctx, s);
    defer _ = mlx.mlx_array_free(combined_embeds);

    var spec_tree: ?transformer_mod.SpecTree = if (has_tree)
        Generator.specTreeFor(v_tree.parents[0..v_rows], v_tree.depth[0..v_rows], v_tree.max_depth)
    else
        null;
    defer if (spec_tree) |*st| st.deinit();

    var dummy_ids: [DFLASH_TREE_W + config_mod.MAX_BLOCK_SIZE]i32 = undefined;
    @memcpy(dummy_ids[0..v_rows], v_tree.toks[0..v_rows]);
    for (v_rows..total_rows) |i| dummy_ids[i] = @intCast(model.mask_token_id);
    const input_ids = mlx.mlx_array_new_data(&dummy_ids, &[_]c_int{ 1, @intCast(total_rows) }, 2, .int32);
    defer _ = mlx.mlx_array_free(input_ids);

    var all_hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all_hidden);

    // 2. Single fused forward: V runs causal/tree with LoRA off and updates KV/GDN;
    //    D runs bidirectionally over prefix+V+D with LoRA on without mutating committed state.
    const all_logits = blk: {
        self.ctx.adapter_id = model.adapter_id;
        self.ctx.adapter_row_start = @intCast(v_rows);
        self.ctx.onepass_verify_rows = @intCast(v_rows);
        self.ctx.step_embeds = combined_embeds;
        self.ctx.capture_ssm_seq = has_tree and self.ctx.ssm_entries != null;
        self.ctx.tree = if (spec_tree) |*st| st else null;
        self.ctx.capture_hidden_all = if (model.litetree != null) &all_hidden else null;
        self.ctx.pipeline_build = VERIFY_PIPELINE_LAYERS;
        defer {
            self.ctx.adapter_id = 0;
            self.ctx.adapter_row_start = 0;
            self.ctx.onepass_verify_rows = 0;
            self.ctx.step_embeds = null;
            self.ctx.capture_ssm_seq = false;
            self.ctx.tree = null;
            self.ctx.capture_hidden_all = null;
            self.ctx.pipeline_build = 0;
        }
        break :blk try xfm.forwardWith(&self.ctx, input_ids);
    };
    defer _ = mlx.mlx_array_free(all_logits);
    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| transformer_mod.ssmFreeSpecCapture(entry);
    };
    self.solospec_attempted += 1;

    // 3. Verify V rows [0..v_rows) against bare-trunk target samples.
    var verify_logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(verify_logits);
    const all_sh = mlx.getShape(all_logits);
    try mlx.check(mlx.mlx_slice(&verify_logits, all_logits, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(v_rows), all_sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    var targets = if (serial)
        try self.verifySerialSamplesAt(verify_logits, v_rows, v_tree.depth[0..v_rows])
    else
        try verify_mod.verifyArgmax(verify_logits, self.sampling.suppress_mask, s);
    defer targets.deinit();
    try mlx.check(mlx.mlx_array_eval(targets.lazy()));
    const ids = try targets.ids(v_rows);

    var path_rows: [DFLASH_TREE_W]u32 = undefined;
    var accepted: u32 = 0;
    if (has_tree) {
        accepted = dflash_tree.walkTree(v_tree.parents[0..v_rows], v_tree.toks[0..v_rows], ids[0..v_rows], self.eos_token_ids, &path_rows);
        accepted = verify_mod.capAcceptedForTokenBudget(accepted, self.completion_tokens, self.max_tokens);
    } else {
        path_rows[0] = 0;
    }
    const next_pending: u32 = @intCast(ids[path_rows[accepted]]);
    if (serial) self.sampling.draw = self.generated_ids.items.len + accepted + 2;

    // 4. Commit accepted path of V to KV/GDN (D was never appended to KV or committed GDN state).
    const n_commit: usize = if (has_tree)
        try dflash_tree.commitTreePath(self, anchor_pos, kv_step_snap, hybrid_path, path_rows[0..], accepted, v_rows, s)
    else
        1;

    // 5. Update Prediction Carry for next round's D rows (at next_anchor + 2..) and slice shifted D for V_next.
    const next_remaining = self.max_tokens - (self.completion_tokens + @as(u32, @intCast(n_commit)));
    if (next_remaining <= 1 or isEosId(next_pending, self.eos_token_ids)) {
        self.solospec_onepass.clear();
        self.solospec_ctx.clear();
    } else {
        // Carry for next_D starts two steps past path_rows[accepted] (skipping its first child at next_anchor).
        if (has_tree) {
            var child1: [1]usize = undefined;
            if (round_mod.collectCarryRows(v_tree.parents[0..v_rows], path_rows[accepted], &child1) == 1) {
                try round_mod.updateCarryFromVerify(
                    allocator,
                    verify_logits,
                    v_tree.parents[0..v_rows],
                    @intCast(child1[0]),
                    model.mask_token_id,
                    model.config.carry_k,
                    d_len,
                    &self.solospec_ctx,
                    s,
                );
            } else {
                self.solospec_ctx.clear();
            }
        } else {
            self.solospec_ctx.clear();
        }

        const d_avail = draftShiftAvailable(d_len, accepted);
        if (d_avail == 0) {
            self.solospec_onepass.clear();
        } else {
            const shift: usize = @intCast(accepted);
            const draft_ids = try allocator.alloc(i32, d_avail * k);
            defer allocator.free(draft_ids);
            const draft_lp = try allocator.alloc(f32, d_avail * k);
            defer allocator.free(draft_lp);
            {
                var g = Graph.init(allocator, s);
                defer g.deinit();
                const d_slice = try g.sliceAxis(all_logits, 1, @intCast(v_rows + shift), @intCast(v_rows + d_len));
                const d_2d = try g.reshape(d_slice, &.{ @intCast(d_avail), all_sh[2] });
                try extractDraftTopK(allocator, d_2d, d_avail, k, model.mask_token_id, self.sampling.suppress_mask, draft_ids, draft_lp, s);
            }

            const next_max_nodes: usize = @min(dflash_tree.solospecTreeNodes(d_avail), next_remaining - 1);
            const next_tree: litetree_mod.DraftTree = if (model.litetree) |*lt| blk: {
                var g = Graph.init(allocator, s);
                defer g.deinit();
                if (all_hidden.ctx == null) return error.MissingDraftHidden;
                const ah_sh = mlx.getShape(all_hidden);
                const h_d = try g.reshape(try g.sliceAxis(all_hidden, 1, @intCast(v_rows + shift), @intCast(v_rows + d_len)), &.{ @intCast(d_avail), ah_sh[2] });
                const scores = try lt.score(allocator, xfm, h_d, draft_ids, draft_lp, d_avail, @intCast(next_pending), s);
                defer allocator.free(scores);
                if (serial) {
                    if (self.sampling.seed) |seed| {
                        const base_pos = self.sampling.position_base + self.generated_ids.items.len + n_commit + 1;
                        litetree_mod.applyGumbelHedge(scores, draft_ids, d_avail, k, seed, base_pos, round_mod.HEDGE_WEIGHT);
                    }
                }
                break :blk litetree_mod.bestFirstTree(draft_ids, scores, d_avail, k, next_pending, next_max_nodes);
            } else try litetree_mod.bestFirstMarginalTree(allocator, draft_ids, draft_lp, d_avail, k, next_pending, next_max_nodes);

            self.solospec_onepass = .{
                .has_proposal = next_tree.w >= 2,
                .tree = next_tree,
            };
        }
    }

    const tokens = try allocator.alloc(u32, n_commit);
    errdefer allocator.free(tokens);
    for (0..n_commit) |j| tokens[j] = @intCast(v_tree.toks[path_rows[j]]);
    for (tokens) |t| try self.generated_ids.append(allocator, t);
    self.solospec_accepted_tokens += accepted;
    self.next_token_id = next_pending;
    self.advanceStep(@intCast(n_commit));
    if (self.completion_tokens >= self.max_tokens) {
        self.done = true;
        self.finish_reason = "length";
    }
    return DrafterStepResult{ .tokens = tokens, .accepted_tokens = accepted };
}

// ── tests ──

test "solospec onepass: draftShiftAvailable aligns D[accepted..D) with next_anchor + 1" {
    try testing.expectEqual(@as(usize, 7), draftShiftAvailable(7, 0));
    try testing.expectEqual(@as(usize, 6), draftShiftAvailable(7, 1));
    try testing.expectEqual(@as(usize, 1), draftShiftAvailable(7, 6));
    try testing.expectEqual(@as(usize, 0), draftShiftAvailable(7, 7));
    try testing.expectEqual(@as(usize, 0), draftShiftAvailable(7, 12));
}

test "solospec onepass: OnePassCtx starts empty and clears cleanly" {
    var ctx: OnePassCtx = .{};
    try testing.expect(!ctx.has_proposal);
    ctx.has_proposal = true;
    ctx.clear();
    try testing.expect(!ctx.has_proposal);
}

test "solospec onepass: extractDraftTopK excludes mask_id and returns descending log-probabilities" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    // 2 draft rows, vocab 6. Mask token 2 has highest raw logit on both rows and must be suppressed.
    const raw = [_]f32{
        1.0, 4.0, 99.0, 2.0, -3.0, 0.0,
        5.0, -1.0, 50.0, 3.0, 2.0, 0.5,
    };
    const logits = mlx.mlx_array_new_data(&raw, &[_]c_int{ 2, 6 }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);

    var ids: [6]i32 = undefined;
    var lp: [6]f32 = undefined;
    try extractDraftTopK(a, logits, 2, 3, 2, null, &ids, &lp, s);

    // Row 0 top-3 excluding token 2: 1 (4.0), 3 (2.0), 0 (1.0).
    try testing.expectEqualSlices(i32, &.{ 1, 3, 0 }, ids[0..3]);
    // Row 1 top-3 excluding token 2: 0 (5.0), 3 (3.0), 4 (2.0).
    try testing.expectEqualSlices(i32, &.{ 0, 3, 4 }, ids[3..6]);
    for (0..2) |r| {
        const row_lp = lp[r * 3 .. (r + 1) * 3];
        try testing.expect(row_lp[0] > row_lp[1] and row_lp[1] > row_lp[2] and row_lp[0] <= 0);
    }
}
