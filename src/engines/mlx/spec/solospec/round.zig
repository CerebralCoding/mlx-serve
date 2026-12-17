//! SoloSpec two-pass decode round: Prediction Carry + bidirectional LoRA draft pass +
//! LiteTree (or marginal fallback) tree construction + base-trunk tree verification.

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
const model_mod = @import("model.zig");
const testing = std.testing;

const Array = mlx.mlx_array;
const Graph = ops.Graph;
const DFLASH_TREE_W = dflash_tree.DFLASH_TREE_W;
const VERIFY_PIPELINE_LAYERS = dflash_tree.VERIFY_PIPELINE_LAYERS;

pub const MAX_CARRY_ROWS: usize = config_mod.MAX_BLOCK_SIZE;
pub const MAX_CARRY_K: usize = 32;
pub const HEDGE_WEIGHT: f32 = 0.5;

var solospec_engaged_logged = false;

/// Per-request SoloSpec Prediction Carry state (carried across rounds of one generation).
pub const SoloSpecCtx = struct {
    carry_len: usize = 0,
    carry_k: usize = config_mod.DEFAULT_CARRY_K,
    carry_ids: [MAX_CARRY_ROWS][MAX_CARRY_K]i32 = undefined,
    carry_weights: [MAX_CARRY_ROWS][MAX_CARRY_K]f32 = undefined,

    pub fn clear(self: *SoloSpecCtx) void {
        self.carry_len = 0;
    }
};

/// Walk the first-child chain below `start_node` in a verify tree (`parents[0..w]`), writing
/// up to `out.len` verifier row indices. In a best-first tree, the lowest-index child of a node
/// is its highest-scoring continuation; when `start_node` is a leaf, returns 0.
pub fn collectCarryRows(parents: []const i32, start_node: u32, out: []usize) usize {
    var cur: i32 = @intCast(start_node);
    var n: usize = 0;
    while (n < out.len) {
        const next_child: ?usize = blk: {
            for (1..parents.len) |idx| {
                if (parents[idx] == cur) break :blk idx;
            }
            break :blk null;
        };
        const child = next_child orelse break;
        out[n] = child;
        n += 1;
        cur = @intCast(child);
    }
    return n;
}

/// Build the `[1, block_size, hidden]` draft input embeddings:
///   row 0: E[pending]
///   rows 1 .. 1 + carry_len: Σ_{k=0..carry_k-1} carry_weights[j][k] * E[carry_ids[j][k]]
///   remaining rows: E[mask_id]
pub fn buildDraftEmbeds(
    allocator: std.mem.Allocator,
    xfm: *const transformer_mod.Transformer,
    pending: u32,
    mask_id: u32,
    block_size: usize,
    carry: *const SoloSpecCtx,
    s: mlx.mlx_stream,
) !Array {
    var g = Graph.init(allocator, s);
    defer g.deinit();

    const act = xfm.actDtype();
    const clen = @min(carry.carry_len, if (block_size >= 2) block_size - 1 else 0);
    const ck = carry.carry_k;
    const n_mask = block_size - 1 - clen;

    // Gather row 0 (pending) and (when n_mask > 0) one mask embedding in a single call.
    if (clen == 0) {
        var ids_buf: [config_mod.MAX_BLOCK_SIZE]i32 = undefined;
        ids_buf[0] = @intCast(pending);
        for (1..block_size) |i| ids_buf[i] = @intCast(mask_id);
        const ids = try g.fromSlice(i32, ids_buf[0..block_size], &.{ 1, @intCast(block_size) });
        const emb = try g.adopt(try xfm.embedding(ids));
        return g.escape(if (mlx.mlx_array_dtype(emb) == act) emb else try g.astype(emb, act));
    }

    // Pack [pending, carry_ids (clen * ck), mask_id] into ONE embedding lookup (applying emb_scale when present).
    const total_ids: usize = 1 + clen * ck + (if (n_mask > 0) @as(usize, 1) else 0);
    var flat_ids: [1 + MAX_CARRY_ROWS * MAX_CARRY_K + 1]i32 = undefined;
    flat_ids[0] = @intCast(pending);
    for (0..clen) |j| {
        for (0..ck) |k| flat_ids[1 + j * ck + k] = carry.carry_ids[j][k];
    }
    if (n_mask > 0) flat_ids[1 + clen * ck] = @intCast(mask_id);

    const ids_arr = try g.fromSlice(i32, flat_ids[0..total_ids], &.{ 1, @intCast(total_ids) });
    const all_emb = try g.adopt(try xfm.embedding(ids_arr)); // [1, total_ids, H]
    const h_dim = mlx.getShape(all_emb)[2];

    const row0 = try g.sliceAxis(all_emb, 1, 0, 1); // [1, 1, H]
    const carry_slice = try g.sliceAxis(all_emb, 1, 1, @intCast(1 + clen * ck));
    const carry_3d = try g.astype(try g.reshape(carry_slice, &.{ @intCast(clen), @intCast(ck), h_dim }), .float32);

    var w_flat: [MAX_CARRY_ROWS * MAX_CARRY_K]f32 = undefined;
    for (0..clen) |j| {
        for (0..ck) |k| w_flat[j * ck + k] = carry.carry_weights[j][k];
    }
    const w_arr = try g.fromSlice(f32, w_flat[0 .. clen * ck], &.{ @intCast(clen), @intCast(ck), 1 });
    const weighted = try g.mul(carry_3d, w_arr);
    const summed = try g.sum(weighted, 1, false);
    const carry_rows = try g.astype(try g.reshape(summed, &.{ 1, @intCast(clen), h_dim }), act);

    const row0_act = if (mlx.mlx_array_dtype(row0) == act) row0 else try g.astype(row0, act);
    if (n_mask == 0) {
        return g.escape(try g.concat(&.{ row0_act, carry_rows }, 1));
    }
    const mask_one = try g.sliceAxis(all_emb, 1, @intCast(1 + clen * ck), @intCast(total_ids));
    const mask_act = if (mlx.mlx_array_dtype(mask_one) == act) mask_one else try g.astype(mask_one, act);
    const mask_rep = try g.broadcast(mask_act, &.{ 1, @intCast(n_mask), h_dim });
    return g.escape(try g.concat(&.{ row0_act, carry_rows, mask_rep }, 1));
}

/// Mask `mask_id` (and optional `suppress_mask`) out of `[rows, vocab]` f32 logits, then
/// extract descending top-`k` token ids and their exact `log_softmax` values (or softmax
/// weights when `want_probs == true`).
fn extractTopK(
    allocator: std.mem.Allocator,
    logits_2d: Array, // [rows, vocab]
    rows: usize,
    k: usize,
    mask_id: u32,
    suppress_mask: ?Array,
    want_probs: bool,
    extra_eval: ?Array,
    out_ids: []i32, // [rows * k]
    out_vals: []f32, // [rows * k]
    s: mlx.mlx_stream,
) !void {
    var g = Graph.init(allocator, s);
    defer g.deinit();

    const rc: c_int = @intCast(rows);
    const kc: c_int = @intCast(k);
    const sh = mlx.getShape(logits_2d);
    const vocab = sh[1];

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

    const neg_l = try g.neg(f32_l);
    const part_idx = try g.argpartition(neg_l, kc - 1, 1);
    const top_idx = try g.astype(try g.sliceAxis(part_idx, 1, 0, kc), .int32); // [rows, k]
    const top_logits = try g.takeAlong(f32_l, top_idx, 1); // [rows, k]

    const top_out = if (want_probs)
        try g.contiguous(top_logits)
    else blk: {
        const lse = try g.call(mlx.mlx_logsumexp_axis, .{ f32_l, @as(c_int, 1), true });
        break :blk try g.contiguous(try g.sub(top_logits, lse));
    };
    const top_idx_c = try g.contiguous(top_idx);

    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_vector_array_append_value(vec, top_idx_c));
    try mlx.check(mlx.mlx_vector_array_append_value(vec, top_out));
    if (extra_eval) |ex| if (ex.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(vec, ex));
    try mlx.check(mlx.mlx_eval(vec));

    const idx_ptr = mlx.mlx_array_data_int32(top_idx_c) orelse return error.MlxError;
    const val_ptr = mlx.mlx_array_data_float32(top_out) orelse return error.MlxError;

    // Sort each row's k candidates descending (k <= 20: tiny insertion sort).
    for (0..rows) |r| {
        const base = r * k;
        @memcpy(out_ids[base .. base + k], idx_ptr[base .. base + k]);
        @memcpy(out_vals[base .. base + k], val_ptr[base .. base + k]);
        var i: usize = 1;
        while (i < k) : (i += 1) {
            const key_v = out_vals[base + i];
            const key_id = out_ids[base + i];
            var j = i;
            while (j > 0 and out_vals[base + j - 1] < key_v) : (j -= 1) {
                out_vals[base + j] = out_vals[base + j - 1];
                out_ids[base + j] = out_ids[base + j - 1];
            }
            out_vals[base + j] = key_v;
            out_ids[base + j] = key_id;
        }
        if (want_probs) {
            // Convert top-k logits to normalized softmax weights over the top-k candidates.
            const max_v: f64 = @as(f64, out_vals[base]);
            var sum_e: f64 = 0;
            for (0..k) |j| sum_e += @exp(@as(f64, out_vals[base + j]) - max_v);
            const inv_s: f64 = if (sum_e > 0) 1.0 / sum_e else 1.0 / @as(f64, @floatFromInt(k));
            for (0..k) |j| out_vals[base + j] = @floatCast(@exp(@as(f64, out_vals[base + j]) - max_v) * inv_s);
        }
    }
}

/// Extract next-round Prediction Carry top-k ids & softmax weights from `verify_logits [1, W, V]`
/// along the first-child chain below `path_rows[accepted]`.
pub fn updateCarryFromVerify(
    allocator: std.mem.Allocator,
    verify_logits: Array, // [1, W, V]
    parents: []const i32,
    accepted_node: u32,
    mask_id: u32,
    carry_k: usize,
    max_carry: usize,
    carry: *SoloSpecCtx,
    s: mlx.mlx_stream,
) !void {
    carry.clear();
    if (max_carry == 0 or carry_k == 0) return;
    var rows_buf: [MAX_CARRY_ROWS]usize = undefined;
    const cap = @min(max_carry, MAX_CARRY_ROWS);
    const n_carry = collectCarryRows(parents, accepted_node, rows_buf[0..cap]);
    if (n_carry == 0) return;

    var g = Graph.init(allocator, s);
    defer g.deinit();
    var idx_i32: [MAX_CARRY_ROWS]i32 = undefined;
    for (0..n_carry) |i| idx_i32[i] = @intCast(rows_buf[i]);
    const idx_arr = try g.fromSlice(i32, idx_i32[0..n_carry], &.{@intCast(n_carry)});
    const v_sh = mlx.getShape(verify_logits);
    const logits_2d = try g.reshape(verify_logits, &.{ v_sh[1], v_sh[2] });
    const gathered = try g.take(logits_2d, idx_arr, 0); // [n_carry, V]

    const ck = @min(carry_k, @min(MAX_CARRY_K, @as(usize, @intCast(v_sh[2]))));
    const tmp_ids = try allocator.alloc(i32, n_carry * ck);
    defer allocator.free(tmp_ids);
    const tmp_w = try allocator.alloc(f32, n_carry * ck);
    defer allocator.free(tmp_w);
    try extractTopK(allocator, gathered, n_carry, ck, mask_id, null, true, null, tmp_ids, tmp_w, s);

    carry.carry_len = n_carry;
    carry.carry_k = ck;
    for (0..n_carry) |j| {
        @memcpy(carry.carry_ids[j][0..ck], tmp_ids[j * ck .. (j + 1) * ck]);
        @memcpy(carry.carry_weights[j][0..ck], tmp_w[j * ck .. (j + 1) * ck]);
    }
}

/// Drive one SoloSpec two-pass speculative round on `self` (Generator).
pub fn nextSoloSpec(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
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
    // Last token, unsupported tree backend, or unkeyed sampling falls back cleanly to one-token decode.
    if (self.spec_disabled_runtime or remaining <= 1 or !trunk_hooks.solospecTreeSupported(xfm) or stochastic_unkeyed) {
        const tok = (try self.next(allocator)) orelse return null;
        const out = try allocator.alloc(u32, 1);
        out[0] = tok;
        return .{ .tokens = out, .accepted_tokens = 0 };
    }

    const block_size: usize = @min(
        @max(@as(usize, self.drafter_block_size), 2),
        if (model.litetree) |*lt| @min(@as(usize, lt.cfg.depth) + 1, config_mod.MAX_BLOCK_SIZE) else config_mod.MAX_BLOCK_SIZE,
    );
    const d: usize = block_size - 1;
    const k: usize = if (model.litetree) |*lt| lt.cfg.k else @min(@as(usize, 16), xfm.config.vocab_size);
    const max_nodes: usize = @min(dflash_tree.solospecTreeNodes(d), remaining - 1);

    if (!solospec_engaged_logged) {
        solospec_engaged_logged = true;
        log.info("[solospec] two-pass engaged (block_size={d}, max_nodes={d}, litetree={}, carry_k={d}, mask_id={d})\n", .{
            block_size, max_nodes, model.litetree != null, model.config.carry_k, model.mask_token_id,
        });
    }

    const hybrid_path = plugin_driver.positionsOf(xfm) != .kv_step;
    const anchor_pos: usize = if (hybrid_path) self.ctx.moe_seq_offset.* else self.ctx.cache.step;
    const kv_step_snap = self.ctx.cache.step;
    const moe_off_snap = self.ctx.moe_seq_offset.*;

    // 1. Snapshot GDN recurrent state (zero-copy ref-bump) so the draft pass leaves committed state intact.
    var ssm_snaps: ?[]transformer_mod.SSMCacheEntrySnapshot = null;
    defer if (ssm_snaps) |snaps| {
        for (snaps) |*sn| transformer_mod.ssmSnapshotDeinit(sn);
        allocator.free(snaps);
    };
    if (self.ctx.ssm_entries) |entries| {
        const snaps = try allocator.alloc(transformer_mod.SSMCacheEntrySnapshot, entries.len);
        for (entries, snaps) |*e, *sn| sn.* = transformer_mod.ssmSnapshot(e);
        ssm_snaps = snaps;
    }

    // 2. Build soft draft input embeddings [1, block_size, hidden] with Prediction Carry.
    const draft_embeds = try buildDraftEmbeds(allocator, xfm, t1, model.mask_token_id, block_size, &self.solospec_ctx, s);
    defer _ = mlx.mlx_array_free(draft_embeds);

    var dummy_ids: [config_mod.MAX_BLOCK_SIZE]i32 = @splat(@intCast(t1));
    const draft_ids_arr = mlx.mlx_array_new_data(&dummy_ids, &[_]c_int{ 1, @intCast(block_size) }, 2, .int32);
    defer _ = mlx.mlx_array_free(draft_ids_arr);

    var draft_hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(draft_hidden);

    // 3. Pass 1 (Draft): bidirectional block forward with SoloSpec runtime LoRA active.
    const draft_logits = blk: {
        self.ctx.adapter_id = model.adapter_id;
        self.ctx.bidirectional = true;
        self.ctx.step_embeds = draft_embeds;
        self.ctx.capture_hidden_all = if (model.litetree != null) &draft_hidden else null;
        self.ctx.pipeline_build = VERIFY_PIPELINE_LAYERS;
        defer {
            self.ctx.adapter_id = 0;
            self.ctx.bidirectional = false;
            self.ctx.step_embeds = null;
            self.ctx.capture_hidden_all = null;
            self.ctx.pipeline_build = 0;
        }
        break :blk try xfm.forwardWith(&self.ctx, draft_ids_arr);
    };
    defer _ = mlx.mlx_array_free(draft_logits);

    // 4. Restore KV cache and GDN state immediately to anchor_pos before scoring/verifying.
    try self.ctx.cache.truncate(anchor_pos, s);
    if (hybrid_path) self.ctx.cache.step = kv_step_snap;
    self.ctx.moe_seq_offset.* = moe_off_snap;
    if (self.ctx.ssm_entries) |entries| {
        if (ssm_snaps) |snaps| {
            for (entries, snaps) |*e, *sn| {
                try transformer_mod.ssmRestore(e, sn);
                transformer_mod.ssmFreeSpecCapture(e);
            }
        }
    }

    // 5. Extract top-K draft candidates & log-probs for rows 1..block_size-1 (mask token suppressed).
    const draft_ids = try allocator.alloc(i32, d * k);
    defer allocator.free(draft_ids);
    const draft_lp = try allocator.alloc(f32, d * k);
    defer allocator.free(draft_lp);
    {
        var g = Graph.init(allocator, s);
        defer g.deinit();
        const dl_sh = mlx.getShape(draft_logits); // [1, block_size, V]
        const slice_d = try g.sliceAxis(draft_logits, 1, 1, @intCast(block_size));
        const dl_2d = try g.reshape(slice_d, &.{ @intCast(d), dl_sh[2] });
        try extractTopK(
            allocator,
            dl_2d,
            d,
            k,
            model.mask_token_id,
            self.sampling.suppress_mask,
            false,
            if (model.litetree != null and draft_hidden.ctx != null) draft_hidden else null,
            draft_ids,
            draft_lp,
            s,
        );
    }

    // 6. Score tree branches via LiteTree (+ Gumbel hedge when sampled) and build best-first tree.
    const tree: litetree_mod.DraftTree = if (model.litetree) |*lt| blk: {
        var g = Graph.init(allocator, s);
        defer g.deinit();
        if (draft_hidden.ctx == null) return error.MissingDraftHidden;
        const dh_sh = mlx.getShape(draft_hidden); // [1, block_size, H]
        const h_d = try g.reshape(try g.sliceAxis(draft_hidden, 1, 1, @intCast(block_size)), &.{ @intCast(d), dh_sh[2] });
        const scores = try lt.score(allocator, xfm, h_d, draft_ids, draft_lp, d, @intCast(t1), s);
        defer allocator.free(scores);
        if (serial) {
            if (self.sampling.seed) |seed| {
                const base_pos = self.sampling.position_base + self.generated_ids.items.len + 1;
                litetree_mod.applyGumbelHedge(scores, draft_ids, d, k, seed, base_pos, HEDGE_WEIGHT);
            }
        }
        break :blk litetree_mod.bestFirstTree(draft_ids, scores, d, k, t1, max_nodes);
    } else try litetree_mod.bestFirstMarginalTree(allocator, draft_ids, draft_lp, d, k, t1, max_nodes);

    // 7. Pass 2 (Verify): base trunk (adapter_id = 0) over the draft tree in one forward.
    const w = tree.w;
    const spec_tree = Generator.specTreeFor(tree.parents[0..w], tree.depth[0..w], tree.max_depth);
    defer spec_tree.deinit();
    const verify_input = mlx.mlx_array_new_data(&tree.toks, &[_]c_int{ 1, @intCast(w) }, 2, .int32);
    defer _ = mlx.mlx_array_free(verify_input);

    self.ctx.capture_ssm_seq = self.ctx.ssm_entries != null;
    self.ctx.spec_verify = true;
    self.ctx.tree = &spec_tree;
    self.ctx.pipeline_build = VERIFY_PIPELINE_LAYERS;
    const verify_res = xfm.forwardWith(&self.ctx, verify_input);
    self.ctx.capture_ssm_seq = false;
    self.ctx.spec_verify = false;
    self.ctx.tree = null;
    self.ctx.pipeline_build = 0;
    const verify_logits = try verify_res;
    defer _ = mlx.mlx_array_free(verify_logits);
    defer if (self.ctx.ssm_entries) |entries| {
        for (entries) |*entry| transformer_mod.ssmFreeSpecCapture(entry);
    };
    self.solospec_attempted += 1;

    var targets = if (serial)
        try self.verifySerialSamplesAt(verify_logits, w, tree.depth[0..w])
    else
        try verify_mod.verifyArgmax(verify_logits, self.sampling.suppress_mask, s);
    defer targets.deinit();
    try mlx.check(mlx.mlx_array_eval(targets.lazy()));
    const ids = try targets.ids(w);

    // 8. Walk target tokens down the tree, commit accepted path, and extract Prediction Carry.
    var path_rows: [DFLASH_TREE_W]u32 = undefined;
    var accepted: u32 = dflash_tree.walkTree(tree.parents[0..w], tree.toks[0..w], ids[0..w], self.eos_token_ids, &path_rows);
    accepted = verify_mod.capAcceptedForTokenBudget(accepted, self.completion_tokens, self.max_tokens);
    const next_pending: u32 = @intCast(ids[path_rows[accepted]]);
    if (serial) self.sampling.draw = self.generated_ids.items.len + accepted + 2;

    const max_carry = if (block_size >= 2) block_size - 1 else 0;
    try updateCarryFromVerify(
        allocator,
        verify_logits,
        tree.parents[0..w],
        path_rows[accepted],
        model.mask_token_id,
        model.config.carry_k,
        max_carry,
        &self.solospec_ctx,
        s,
    );

    const n_commit = try dflash_tree.commitTreePath(self, anchor_pos, kv_step_snap, hybrid_path, path_rows[0..], accepted, w, s);

    const tokens = try allocator.alloc(u32, n_commit);
    errdefer allocator.free(tokens);
    for (0..n_commit) |j| tokens[j] = @intCast(tree.toks[path_rows[j]]);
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

test "solospec round: collectCarryRows walks first-child chain and terminates at leaves" {
    // Tree: 0 -> 1 -> 2 -> 3; also 0 -> 4 -> 5.
    const parents = [_]i32{ -1, 0, 1, 2, 0, 4 };
    var out: [8]usize = undefined;

    // Rejected at root 0 -> follows 1, 2, 3.
    const n0 = collectCarryRows(&parents, 0, &out);
    try testing.expectEqual(@as(usize, 3), n0);
    try testing.expectEqualSlices(usize, &.{ 1, 2, 3 }, out[0..n0]);

    // Accepted up to node 4 -> follows 5 only.
    const n4 = collectCarryRows(&parents, 4, &out);
    try testing.expectEqual(@as(usize, 1), n4);
    try testing.expectEqualSlices(usize, &.{5}, out[0..n4]);

    // Accepted to leaf 3 -> zero carry rows.
    try testing.expectEqual(@as(usize, 0), collectCarryRows(&parents, 3, &out));
}

test "solospec round: updateCarryFromVerify suppresses mask_id and normalizes top-k softmax weights" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    // 3 tree rows, vocab 6. Mask token = 1 has the highest raw logit on row 1 (must be excluded).
    const raw = [_]f32{
        0, 0, 0, 0, 0, 0, // row 0 (root)
        1.0, 99.0, 3.0, 2.0, -5.0, -6.0, // row 1 (first child of 0)
        0.0, 50.0, -1.0, 4.0, 2.0, -2.0, // row 2 (first child of 1)
    };
    const logits = mlx.mlx_array_new_data(&raw, &[_]c_int{ 1, 3, 6 }, 3, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const parents = [_]i32{ -1, 0, 1 };

    var ctx: SoloSpecCtx = .{};
    try updateCarryFromVerify(a, logits, &parents, 0, 1, 3, 4, &ctx, s);
    try testing.expectEqual(@as(usize, 2), ctx.carry_len);
    try testing.expectEqual(@as(usize, 3), ctx.carry_k);
    // Row 1 top-3 excluding mask_id=1: tokens 2 (3.0), 3 (2.0), 0 (1.0).
    try testing.expectEqualSlices(i32, &.{ 2, 3, 0 }, ctx.carry_ids[0][0..3]);
    // Row 2 top-3 excluding mask_id=1: tokens 3 (4.0), 4 (2.0), 0 (0.0).
    try testing.expectEqualSlices(i32, &.{ 3, 4, 0 }, ctx.carry_ids[1][0..3]);
    // Weights sum to 1.0 and are strictly descending.
    for (0..2) |r| {
        const w = ctx.carry_weights[r][0..3];
        try testing.expect(w[0] > w[1] and w[1] > w[2] and w[2] > 0);
        try testing.expectApproxEqAbs(@as(f32, 1.0), w[0] + w[1] + w[2], 1e-5);
    }
}

test "solospec round: buildDraftEmbeds applies xfm.emb_scale when present" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    // 4-token vocab x 2 hidden: row t = [t + 1, (t + 1) * 2].
    const table_vals = [_]f32{ 1, 2, 2, 4, 3, 6, 4, 8 };
    const emb_w = mlx.mlx_array_new_data(&table_vals, &[_]c_int{ 4, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(emb_w);
    const scale_arr = mlx.mlx_array_new_float(2.0);
    defer _ = mlx.mlx_array_free(scale_arr);

    var xfm: transformer_mod.Transformer = undefined;
    xfm.s = s;
    xfm.config = .{ .model_type = "inkling2_loop", .hidden_size = 2 };
    xfm.emb_w = emb_w;
    xfm.emb_s = .{ .ctx = null };
    xfm.emb_b = .{ .ctx = null };
    xfm.emb_scale = scale_arr;
    xfm.rht = null;

    var ctx: SoloSpecCtx = .{};
    // Empty carry: row 0 = tok 1 ([2,4]*2=[4,8]), row 1 = mask 3 ([4,8]*2=[8,16]).
    const emb0 = try buildDraftEmbeds(a, &xfm, 1, 3, 2, &ctx, s);
    defer _ = mlx.mlx_array_free(emb0);
    var f0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f0);
    try mlx.check(mlx.mlx_astype(&f0, emb0, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f0));
    const p0 = mlx.mlx_array_data_float32(f0) orelse return error.MlxError;
    try testing.expectApproxEqAbs(@as(f32, 4.0), p0[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 8.0), p0[1], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 8.0), p0[2], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 16.0), p0[3], 1e-3);

    // Non-empty carry: row 0 = tok 0 ([2,4]), row 1 = 0.5*E[1]+0.5*E[2] = [5,10], row 2 = mask 3 ([8,16]).
    ctx.carry_len = 1;
    ctx.carry_k = 2;
    ctx.carry_ids[0][0] = 1;
    ctx.carry_ids[0][1] = 2;
    ctx.carry_weights[0][0] = 0.5;
    ctx.carry_weights[0][1] = 0.5;
    const emb1 = try buildDraftEmbeds(a, &xfm, 0, 3, 3, &ctx, s);
    defer _ = mlx.mlx_array_free(emb1);
    var f1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f1);
    try mlx.check(mlx.mlx_astype(&f1, emb1, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f1));
    const p1 = mlx.mlx_array_data_float32(f1) orelse return error.MlxError;
    try testing.expectApproxEqAbs(@as(f32, 2.0), p1[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 5.0), p1[2], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 10.0), p1[3], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 8.0), p1[4], 1e-3);
}
