//! Hermetic SoloSpec tests for `qwen4_exp`: runtime draft LoRA attachment and per-forward toggling,
//! bidirectional `.verify` blocks over cached prefixes (below and above the QSA budget) with rollback
//! safety, draft-tree verification parity across GDN + QSA + PLE, and two-pass SoloSpec greedy and
//! keyed-sampled token-for-token equivalence against serial decode.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const abi = @import("../../abi/plugin.zig");
const model = @import("../../sdk/config/model.zig");
const lora = @import("../../sdk/weights/lora.zig");
const Tensors = @import("../../sdk/testing/tensors.zig").Tensors;
const driver = @import("../../engines/mlx/plugin/driver.zig");
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const SSMCacheEntrySnapshot = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntrySnapshot;
const ssmSnapshot = @import("../../engines/mlx/ssm/entry.zig").ssmSnapshot;
const ssmSnapshotDeinit = @import("../../engines/mlx/ssm/entry.zig").ssmSnapshotDeinit;
const ssmRestore = @import("../../engines/mlx/ssm/entry.zig").ssmRestore;
const ssmFreeSpecCapture = @import("../../engines/mlx/ssm/entry.zig").ssmFreeSpecCapture;
const ssmCommitTreePath = @import("../../engines/mlx/ssm/entry.zig").ssmCommitTreePath;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const dflash_tree = @import("../../engines/mlx/spec/dflash_tree.zig");
const solospec_config = @import("../../engines/mlx/spec/solospec/config.zig");
const solospec_round = @import("../../engines/mlx/spec/solospec/round.zig");
const keyed_sample = @import("../../engines/mlx/sampling/keyed_sample.zig");
const materializedOwnedCopy = @import("../../mlx/array.zig").materializedOwnedCopy;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const QSA_RING_ROWS = @import("qsa/history.zig").QSA_RING_ROWS;
const qsaHistoryRows = @import("qsa/checkpoint.zig").qsaHistoryRows;
const fixture = @import("fixture.zig");

const testing = std.testing;
const Array = mlx.mlx_array;

const Pack = struct {
    tmp: testing.TmpDir,
    dir_buf: [std.fs.max_path_bytes]u8 = undefined,
    dir_len: usize = 0,
    scfg: model.ModelConfig,
    served: Transformer,

    fn open(precision: fixture.Precision, seed: u64, opts: fixture.Opts, draft_lora: ?DraftSpec) !*Pack {
        const a = testing.allocator;
        const io = testing.io;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const files = try fixture.filesWith(arena.allocator(), seed, precision, opts);
        const p = try a.create(Pack);
        errdefer a.destroy(p);
        p.* = .{ .tmp = testing.tmpDir(.{}), .scfg = undefined, .served = undefined };
        errdefer p.tmp.cleanup();
        for (files) |f| try p.tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
        p.dir_len = try p.tmp.dir.realPath(io, &p.dir_buf);

        var adir_buf: [std.fs.max_path_bytes]u8 = undefined;
        lora.clearDraftAdapter();
        defer lora.clearDraftAdapter();
        if (draft_lora) |spec| {
            try writeDraftAdapter(arena.allocator(), io, &p.tmp, spec, opts.dense);
            var sub = try p.tmp.dir.openDir(io, "draft_lora", .{});
            defer sub.close(io);
            const adir_len = try sub.realPath(io, &adir_buf);
            lora.setDraftAdapter(p.dir(), spec.id, adir_buf[0..adir_len]);
        }

        p.scfg = try model.parseConfig(io, a, p.dir());
        if (p.scfg.plugin == null) return error.NotServed;
        errdefer p.scfg.deinit(a);
        p.served = try driver.load(io, a, &p.scfg, p.dir(), mlx.gpuStream());
        return p;
    }

    fn dir(p: *Pack) []const u8 {
        return p.dir_buf[0..p.dir_len];
    }

    fn close(p: *Pack) void {
        p.served.deinit();
        p.scfg.deinit(testing.allocator);
        p.tmp.cleanup();
        testing.allocator.destroy(p);
    }
};

const DraftSpec = struct {
    id: u64 = solospec_config.SOLOSPEC_ADAPTER_ID,
    seed: u64 = 777,
    zero_b: bool = false,
};

fn addLoraPair(t: *Tensors, name: []const u8, out_dim: u64, in_dim: u64, rank: u64, zero_b: bool) !void {
    try t.rand("{s}.lora_A.weight", .{name}, &.{ rank, in_dim }, .BF16, 0.2);
    if (zero_b) {
        try t.fill("{s}.lora_B.weight", .{name}, &.{ out_dim, rank }, .BF16, 0.0);
    } else {
        try t.rand("{s}.lora_B.weight", .{name}, &.{ out_dim, rank }, .BF16, 0.2);
    }
}

fn writeDraftAdapter(a: std.mem.Allocator, io: std.Io, tmp: *testing.TmpDir, spec: DraftSpec, dense: bool) !void {
    try tmp.dir.createDir(io, "draft_lora", .default_dir);
    var t = Tensors.init(a, spec.seed);
    const rank: u64 = 4;
    // Cover GDN (including joined in/qz/ab), QSA full attention (including joined qkv + indexer), and MLP/shared_expert.
    try addLoraPair(&t, "language_model.model.layers.0.linear_attn.in_proj_qkv", 256, 64, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.0.linear_attn.in_proj_z", 128, 64, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.0.linear_attn.in_proj_a", 4, 64, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.0.linear_attn.in_proj_b", 4, 64, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.0.linear_attn.out_proj", 64, 128, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.1.self_attn.q_proj", 256, 64, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.1.self_attn.k_proj", 64, 64, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.1.self_attn.v_proj", 64, 64, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.1.self_attn.o_proj", 64, 128, rank, spec.zero_b);
    try addLoraPair(&t, "language_model.model.layers.1.self_attn.indexer.index_qk_proj", 48, 64, rank, spec.zero_b);
    if (dense) {
        try addLoraPair(&t, "language_model.model.layers.1.mlp.gate_proj", 96, 64, rank, spec.zero_b);
        try addLoraPair(&t, "language_model.model.layers.1.mlp.up_proj", 96, 64, rank, spec.zero_b);
        try addLoraPair(&t, "language_model.model.layers.1.mlp.down_proj", 64, 96, rank, spec.zero_b);
    } else {
        try addLoraPair(&t, "language_model.model.layers.1.mlp.shared_expert.gate_proj", 32, 64, rank, spec.zero_b);
        try addLoraPair(&t, "language_model.model.layers.1.mlp.shared_expert.up_proj", 32, 64, rank, spec.zero_b);
        try addLoraPair(&t, "language_model.model.layers.1.mlp.shared_expert.down_proj", 64, 32, rank, spec.zero_b);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "draft_lora/adapter_config.json", .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"target_modules\":[]}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "draft_lora/adapter_model.safetensors", .data = try t.bytes() });
}

const Slot = struct {
    kv: KVCache,
    ssm: []SSMCacheEntry,
    off: usize = 0,
    ctx: ForwardCtx = undefined,

    fn init(s: *Slot, layers: u32) !void {
        const ssm = try testing.allocator.alloc(SSMCacheEntry, layers);
        const gen = nextSsmMemberGen();
        for (ssm) |*e| e.* = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = false,
            .member_gen = gen,
        };
        s.* = .{ .kv = try KVCache.init(testing.allocator, layers), .ssm = ssm };
        s.ctx = .{
            .cache = &s.kv,
            .moe_seq_offset = &s.off,
            .ssm_entries = s.ssm,
            .ssm_member_gen = gen,
            .capture_hidden = null,
            .vision_embeddings = null,
        };
    }

    fn deinit(s: *Slot, x: *Transformer) void {
        x.discardDeferredPle(&s.ctx);
        @import("../../engines/mlx/plugin/settle.zig").release(x, &s.ctx);
        if (x.qwen4Trunk()) |tr| tr.ssmGroupDrop(s.ssm);
        for (s.ssm) |*e| {
            ssmFreeSpecCapture(e);
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        }
        testing.allocator.free(s.ssm);
        s.kv.deinit();
    }
};

fn tokenArr(ids: []const i32) Array {
    return mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
}

fn readF32(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const data = mlx.mlx_array_data_float32(f) orelse return error.MlxError;
    return a.dupe(f32, data[0..mlx.mlx_array_size(f)]);
}

fn argmaxRow(logits_f32: []const f32, row: usize, vocab: usize) u32 {
    const slice = logits_f32[row * vocab .. (row + 1) * vocab];
    var best: usize = 0;
    for (1..vocab) |i| if (slice[i] > slice[best]) {
        best = i;
    };
    return @intCast(best);
}

fn expectLogitsClose(ref: []const f32, got: []const f32) !void {
    try testing.expectEqual(ref.len, got.len);
    for (ref, got) |r, g| {
        // Multi-row bf16 GEMM vs 1-row GEMV across 4 layers can drift by a few bf16 ULPs.
        try testing.expectApproxEqAbs(r, g, 0.035 + 0.02 * @abs(r));
    }
}

/// Commit an accepted tree path into `slot` across KV, GDN, QSA, and PLE following the engine contract.
fn commitTreePathTest(
    slot: *Slot,
    anchor_pos: usize,
    path_rows: []const u32,
    accepted: u32,
    verify_len: usize,
    s: mlx.mlx_stream,
) !void {
    const n_commit: usize = accepted + 1;
    var path_i32: [dflash_tree.DFLASH_TREE_W]i32 = undefined;
    for (0..n_commit) |j| path_i32[j] = @intCast(path_rows[j]);

    // 1. KV cache: compact accepted tree rows into `[anchor_pos .. anchor_pos + n_commit)` and truncate.
    const kv_step_snap = slot.kv.step;
    var moved = false;
    for (1..n_commit) |j| if (path_rows[j] != j) {
        moved = true;
    };
    if (moved) try slot.kv.compactRows(anchor_pos, path_rows[1..n_commit], s);
    try slot.kv.truncate(anchor_pos + n_commit, s);
    slot.kv.step = kv_step_snap;

    // 2. SSM entries: QSA, PLE, and GDN commits.
    var conv_rows: [3]i32 = undefined;
    for (0..3) |j| {
        const back: usize = 3 - j;
        if (n_commit >= back) {
            conv_rows[j] = 3 + path_i32[n_commit - back];
        } else {
            conv_rows[j] = @intCast(j + n_commit);
        }
    }
    const p_arr = mlx.mlx_array_new_data(&path_i32, &[_]c_int{@intCast(n_commit)}, 1, .int32);
    defer _ = mlx.mlx_array_free(p_arr);

    for (slot.ssm) |*e| {
        // QSA full-attention layer: gather accepted raw keys and append onto aux_state.
        if ((e.conv_state.ctx == null or mlx.mlx_array_size(e.conv_state) == 0) and e.spec_conv_input.ctx != null) {
            var k_sel = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_sel);
            try mlx.check(mlx.mlx_take_axis(&k_sel, e.spec_conv_input, p_arr, 1, s));
            var merged = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(merged);
            if (e.aux_state.ctx != null) {
                const parts = [_]Array{ e.aux_state, k_sel };
                const vec = mlx.mlx_vector_array_new_data(&parts, 2);
                defer _ = mlx.mlx_vector_array_free(vec);
                try mlx.check(mlx.mlx_concatenate_axis(&merged, vec, 1, s));
            } else {
                try mlx.check(mlx.mlx_array_set(&merged, k_sel));
            }
            const new_hist: c_int = qsaHistoryRows(e) + @as(c_int, @intCast(n_commit));
            const nb_cached: c_int = if (e.qsa_pooled.ctx != null) mlx.getShape(e.qsa_pooled)[1] else 0;
            const unpooled: c_int = new_hist - nb_cached * @max(e.qsa_ratio, 1);
            const keep: c_int = @max(QSA_RING_ROWS, unpooled);
            const msh = mlx.getShape(merged);
            var trimmed = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(trimmed);
            if (msh[1] > keep) {
                try mlx.check(mlx.mlx_slice(&trimmed, merged, &[_]c_int{ 0, msh[1] - keep, 0 }, 3, &[_]c_int{ msh[0], msh[1], msh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            } else {
                try mlx.check(mlx.mlx_array_set(&trimmed, merged));
            }
            const owned = try materializedOwnedCopy(s, trimmed);
            if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
            if (e.qsa_key_buf.ctx != null) _ = mlx.mlx_array_free(e.qsa_key_buf);
            e.aux_state = owned;
            e.qsa_key_buf = .{ .ctx = null };
            e.qsa_key_rows = mlx.getShape(owned)[1];
            e.qsa_hist_rows = new_hist;
            continue;
        }
        // PLE layer: gather `state_len` rows along path into `aux_state` and update `ple_prev`.
        if (e.spec_ple_input.ctx != null and e.spec_ple_len > 0) {
            const psh = mlx.getShape(e.spec_ple_input);
            const state_len: usize = @intCast(psh[1] - @as(c_int, @intCast(verify_len)));
            var ple_idx: [32]i32 = undefined;
            for (0..state_len) |j| {
                const back: usize = state_len - j;
                if (n_commit >= back) {
                    ple_idx[j] = @as(i32, @intCast(state_len)) + path_i32[n_commit - back];
                } else {
                    ple_idx[j] = @intCast(j + n_commit);
                }
            }
            const ple_idx_arr = mlx.mlx_array_new_data(&ple_idx, &[_]c_int{@intCast(state_len)}, 1, .int32);
            defer _ = mlx.mlx_array_free(ple_idx_arr);
            var gathered = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gathered);
            try mlx.check(mlx.mlx_take_axis(&gathered, e.spec_ple_input, ple_idx_arr, 1, s));
            const owned = try materializedOwnedCopy(s, gathered);
            if (e.aux_state.ctx != null) _ = mlx.mlx_array_free(e.aux_state);
            e.aux_state = owned;

            const ctx_len: usize = @as(usize, e.spec_ple_len) - verify_len;
            var new_prev: [8]u32 = e.ple_prev;
            for (0..ctx_len) |j| {
                const back: usize = ctx_len - j;
                if (n_commit >= back) {
                    new_prev[j] = e.spec_ple_tokens[ctx_len + path_rows[n_commit - back]];
                } else {
                    new_prev[j] = e.spec_ple_tokens[j + n_commit];
                }
            }
            e.ple_prev = new_prev;
            e.ple_prev_valid = true;
        }
        // GDN layer commit.
        try ssmCommitTreePath(e, path_i32[0..n_commit], conv_rows, s);
    }
    slot.off = anchor_pos + n_commit;
}

// Bar: adapter_id=0 is bit-equal to bare trunk, adapter_id=SOLOSPEC_ADAPTER_ID applies LoRA across GDN/QSA/MLP,
// toggling back to 0 restores bare bits, zero-B adapter is bit-equal to bare, and unknown adapter_id is refused.
test "qwen4_exp runtime draft LoRA: adapter_id toggles draft adapter, leaves 0 bit-equal to bare trunk, rejects unknown id" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const cases = [_]struct { prec: fixture.Precision, opts: fixture.Opts }{
        .{ .prec = .bf16, .opts = .{} },
        .{ .prec = .q4, .opts = .{} },
        .{ .prec = .bf16, .opts = .{ .dense = true } },
    };

    for (cases, 0..) |tc, ci| {
        const seed: u64 = 4100 + ci * 17;
        const bare = try Pack.open(tc.prec, seed, tc.opts, null);
        defer bare.close();
        const wired = try Pack.open(tc.prec, seed, tc.opts, .{ .seed = 900 + ci });
        defer wired.close();

        const prompt = [_]i32{ 3, 11, 27, 42 };
        const step = [_]i32{19};

        // Bare reference: prefill 4 + decode 1.
        var bslot: Slot = undefined;
        try bslot.init(bare.scfg.num_hidden_layers);
        defer bslot.deinit(&bare.served);
        const p_arr = tokenArr(&prompt);
        defer _ = mlx.mlx_array_free(p_arr);
        const s_arr = tokenArr(&step);
        defer _ = mlx.mlx_array_free(s_arr);

        const bare_p = try bare.served.forwardWith(&bslot.ctx, p_arr);
        defer _ = mlx.mlx_array_free(bare_p);
        const bare_d = try bare.served.forwardWith(&bslot.ctx, s_arr);
        defer _ = mlx.mlx_array_free(bare_d);

        // Wired pack with adapter_id=0 must be bit-equal to bare on both prefill and decode.
        var wslot: Slot = undefined;
        try wslot.init(wired.scfg.num_hidden_layers);
        defer wslot.deinit(&wired.served);
        const w0_p = try wired.served.forwardWith(&wslot.ctx, p_arr);
        defer _ = mlx.mlx_array_free(w0_p);
        try ops.expectBitEqual(bare_p, w0_p);

        // Snapshot before draft LoRA toggle so we can compare adapter_id=draft vs adapter_id=0 at the same position.
        var snaps: [4]SSMCacheEntrySnapshot = undefined;
        for (wslot.ssm, &snaps) |*e, *sn| sn.* = ssmSnapshot(e);
        defer for (&snaps) |*sn| ssmSnapshotDeinit(sn);
        const kv_snap = wslot.kv.step;
        const off_snap = wslot.off;

        wslot.ctx.adapter_id = solospec_config.SOLOSPEC_ADAPTER_ID;
        const w_draft = try wired.served.forwardWith(&wslot.ctx, s_arr);
        defer _ = mlx.mlx_array_free(w_draft);
        wslot.ctx.adapter_id = 0;

        const bare_d_f32 = try readF32(testing.allocator, bare_d, s);
        defer testing.allocator.free(bare_d_f32);
        const draft_f32 = try readF32(testing.allocator, w_draft, s);
        defer testing.allocator.free(draft_f32);
        var max_diff: f32 = 0;
        for (bare_d_f32, draft_f32) |x, y| max_diff = @max(max_diff, @abs(x - y));
        try testing.expect(max_diff > 1e-3);

        // Restore state and run with adapter_id=0: must toggle back cleanly to bit-equal.
        for (wslot.ssm, &snaps) |*e, *sn| try ssmRestore(e, sn);
        try wslot.kv.truncate(off_snap, s);
        wslot.kv.step = kv_snap;
        wslot.off = off_snap;
        const w0_d = try wired.served.forwardWith(&wslot.ctx, s_arr);
        defer _ = mlx.mlx_array_free(w0_d);
        try ops.expectBitEqual(bare_d, w0_d);

        // Unknown adapter_id must be refused.
        wslot.ctx.adapter_id = 0xdead_beef;
        try testing.expectError(error.PluginForwardFailed, wired.served.forwardWith(&wslot.ctx, s_arr));
        wslot.ctx.adapter_id = 0;
    }

    // Zero-B draft adapter must leave logits bit-equal to bare even when active.
    const bare = try Pack.open(.bf16, 4201, .{}, null);
    defer bare.close();
    const zero_ad = try Pack.open(.bf16, 4201, .{}, .{ .zero_b = true });
    defer zero_ad.close();
    var s1: Slot = undefined;
    try s1.init(bare.scfg.num_hidden_layers);
    defer s1.deinit(&bare.served);
    var s2: Slot = undefined;
    try s2.init(zero_ad.scfg.num_hidden_layers);
    defer s2.deinit(&zero_ad.served);
    const ids = [_]i32{ 5, 9, 13 };
    const arr = tokenArr(&ids);
    defer _ = mlx.mlx_array_free(arr);
    const l1 = try bare.served.forwardWith(&s1.ctx, arr);
    defer _ = mlx.mlx_array_free(l1);
    s2.ctx.adapter_id = solospec_config.SOLOSPEC_ADAPTER_ID;
    const l2 = try zero_ad.served.forwardWith(&s2.ctx, arr);
    defer _ = mlx.mlx_array_free(l2);
    try ops.expectBitEqual(l1, l2);
}

// Bar: bidirectional .verify block over cached prefix lets later tokens move row 0 both below and above QSA budget;
// step_embeds matches token embeddings; post-mixer hidden has width `hidden`; rollback leaves QSA/PLE/GDN intact.
test "qwen4_exp bidirectional: verify block over cached prefix sees later rows below and above QSA budget without corrupting state" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const p = try Pack.open(.bf16, 4301, .{}, .{ .seed = 701 });
    defer p.close();
    const hidden: c_int = @intCast(p.scfg.hidden_size);

    // Test both prefix_len = 3 (below QSA budget=8) and prefix_len = 16 (above QSA budget, nb_prefix=4 > topk=2).
    const pfx_full = [_]i32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63 };
    const blk_a = [_]i32{ 12, 24, 36, 48, 60 };
    const blk_b = [_]i32{ 12, 24, 36, 48, 61 };

    for ([_]usize{ 3, 16 }) |pfx_len| {
        const runBlk = struct {
            fn f(pack: *Pack, pfx: []const i32, blk: []const i32, bidir: bool, want_h: bool, st: mlx.mlx_stream) !struct { r0: []f32, h_dim: c_int } {
                var slot: Slot = undefined;
                try slot.init(pack.scfg.num_hidden_layers);
                defer slot.deinit(&pack.served);
                const pa = tokenArr(pfx);
                defer _ = mlx.mlx_array_free(pa);
                const pl = try pack.served.forwardWith(&slot.ctx, pa);
                _ = mlx.mlx_array_free(pl);

                const ba = tokenArr(blk);
                defer _ = mlx.mlx_array_free(ba);
                var h_cap = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(h_cap);
                slot.ctx.bidirectional = bidir;
                slot.ctx.spec_verify = true;
                if (want_h) slot.ctx.capture_hidden_all = &h_cap;
                const bl = try pack.served.forwardWith(&slot.ctx, ba);
                defer _ = mlx.mlx_array_free(bl);
                const all = try readF32(testing.allocator, bl, st);
                defer testing.allocator.free(all);
                const vocab: usize = @intCast(pack.scfg.vocab_size);
                const h_dim: c_int = if (want_h) mlx.getShape(h_cap)[2] else 0;
                return .{ .r0 = try testing.allocator.dupe(f32, all[0..vocab]), .h_dim = h_dim };
            }
        }.f;

        const ca = try runBlk(p, pfx_full[0..pfx_len], &blk_a, false, false, s);
        defer a.free(ca.r0);
        const cb = try runBlk(p, pfx_full[0..pfx_len], &blk_b, false, false, s);
        defer a.free(cb.r0);
        try testing.expectEqualSlices(f32, ca.r0, cb.r0);

        const ba = try runBlk(p, pfx_full[0..pfx_len], &blk_a, true, true, s);
        defer a.free(ba.r0);
        const bb = try runBlk(p, pfx_full[0..pfx_len], &blk_b, true, true, s);
        defer a.free(bb.r0);
        try testing.expectEqual(hidden, ba.h_dim);
        try testing.expect(!std.mem.eql(f32, ba.r0, bb.r0));
    }

    // step_embeds produces bit-equal logits to passing token_ids directly, and rollback after a bidirectional
    // LoRA draft pass leaves QSA, PLE, and GDN state bit-identical to never running the draft pass.
    var clean: Slot = undefined;
    try clean.init(p.scfg.num_hidden_layers);
    defer clean.deinit(&p.served);
    var dirty: Slot = undefined;
    try dirty.init(p.scfg.num_hidden_layers);
    defer dirty.deinit(&p.served);

    const pa = tokenArr(&pfx_full);
    defer _ = mlx.mlx_array_free(pa);
    const cl0 = try p.served.forwardWith(&clean.ctx, pa);
    _ = mlx.mlx_array_free(cl0);
    const dl0 = try p.served.forwardWith(&dirty.ctx, pa);
    _ = mlx.mlx_array_free(dl0);

    var snaps: [4]SSMCacheEntrySnapshot = undefined;
    for (dirty.ssm, &snaps) |*e, *sn| sn.* = ssmSnapshot(e);
    defer for (&snaps) |*sn| ssmSnapshotDeinit(sn);
    const kv_snap = dirty.kv.step;
    const off_snap = dirty.off;

    const ba = tokenArr(&blk_a);
    defer _ = mlx.mlx_array_free(ba);
    const raw_emb = try p.served.rawEmbedding(ba);
    defer _ = mlx.mlx_array_free(raw_emb);

    // Compare token_ids vs step_embeds on a bidirectional pass.
    dirty.ctx.bidirectional = true;
    dirty.ctx.adapter_id = solospec_config.SOLOSPEC_ADAPTER_ID;
    const by_ids = try p.served.forwardWith(&dirty.ctx, ba);
    defer _ = mlx.mlx_array_free(by_ids);
    for (dirty.ssm, &snaps) |*e, *sn| try ssmRestore(e, sn);
    try dirty.kv.truncate(off_snap, s);
    dirty.kv.step = kv_snap;
    dirty.off = off_snap;

    dirty.ctx.step_embeds = raw_emb;
    const by_emb = try p.served.forwardWith(&dirty.ctx, ba);
    defer _ = mlx.mlx_array_free(by_emb);
    dirty.ctx.step_embeds = null;
    dirty.ctx.bidirectional = false;
    dirty.ctx.adapter_id = 0;
    try ops.expectBitEqual(by_ids, by_emb);

    // Roll back dirty slot and verify 6 subsequent serial steps are bit-equal to clean slot.
    for (dirty.ssm, &snaps) |*e, *sn| try ssmRestore(e, sn);
    try dirty.kv.truncate(off_snap, s);
    dirty.kv.step = kv_snap;
    dirty.off = off_snap;
    for ([_]i32{ 5, 17, 29, 41, 53, 65 }) |tok| {
        const ta = tokenArr(&.{tok});
        defer _ = mlx.mlx_array_free(ta);
        const lc = try p.served.forwardWith(&clean.ctx, ta);
        defer _ = mlx.mlx_array_free(lc);
        const ld = try p.served.forwardWith(&dirty.ctx, ta);
        defer _ = mlx.mlx_array_free(ld);
        try ops.expectBitEqual(lc, ld);
    }

    // Bidirectional prefill past pos 0 is refused directly on the plugin table.
    const ptbl = p.scfg.plugin.?.table;
    const model_ptr = p.served.plugin.?.model;
    const pos1 = [_]u32{3};
    const slot1 = [_]u32{1};
    const fw: abi.Forward = .{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = 2,
        .tokens = .{},
        .ids = .{ .ctx = ba.ctx },
        .slots = .of(&slot1),
        .positions = .of(&pos1),
        .bidirectional = true,
    };
    var fout: abi.ForwardOut = .{};
    const v = ptbl.forward(model_ptr, &fw, &fout);
    try testing.expect(!v.isOk());
}

// Bar: every tree row's logits match serial 1-token decode along its exact ancestor path across GDN, QSA block
// boundaries, and PLE (on both MoE and dense packs); post-commit steps match serial decode including QSA catchup.
test "qwen4_exp spec_tree: tree verify matches serial decode across GDN, QSA block boundaries, and PLE" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();

    const configs = [_]struct { opts: fixture.Opts, pfx_len: usize, seed: u64 }{
        .{ .opts = .{}, .pfx_len = 3, .seed = 4400 }, // MoE + PLE, below QSA budget
        .{ .opts = .{}, .pfx_len = 14, .seed = 4413 }, // MoE + PLE, above QSA budget + straddling block boundary (14 % 4 == 2)
        .{ .opts = .{ .dense = true }, .pfx_len = 14, .seed = 4430 }, // Dense Qwen4, above QSA budget + straddling block boundary
        .{ .opts = .{ .sign_head = true }, .pfx_len = 14, .seed = 4439 }, // Clear logit margin for exact argmax parity
    };
    const pfx_full = [_]i32{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54 };
    // Branching tree: 0 -> {1 -> 3, 2 -> 4 -> 5}.
    const parents = [_]i32{ -1, 0, 0, 1, 2, 4 };
    const depth = [_]i32{ 0, 1, 1, 2, 2, 3 };
    const tree_toks = [_]i32{ 7, 13, 29, 31, 43, 59 };
    const paths = [_][]const usize{
        &.{0},
        &.{ 0, 1 },
        &.{ 0, 2 },
        &.{ 0, 1, 3 },
        &.{ 0, 2, 4 },
        &.{ 0, 2, 4, 5 },
    };

    for (configs) |tc| {
        const p = try Pack.open(.bf16, tc.seed, tc.opts, null);
        defer p.close();
        const vocab: usize = @intCast(p.scfg.vocab_size);
        const pfx = pfx_full[0..tc.pfx_len];

        // Run tree verify in one forward after prefilling `pfx`.
        var tslot: Slot = undefined;
        try tslot.init(p.scfg.num_hidden_layers);
        defer tslot.deinit(&p.served);
        const pa = tokenArr(pfx);
        defer _ = mlx.mlx_array_free(pa);
        const pl = try p.served.forwardWith(&tslot.ctx, pa);
        _ = mlx.mlx_array_free(pl);

        const spec_tree = Generator.specTreeFor(&parents, &depth, 3);
        defer spec_tree.deinit();
        const ta = tokenArr(&tree_toks);
        defer _ = mlx.mlx_array_free(ta);
        tslot.ctx.tree = &spec_tree;
        tslot.ctx.spec_verify = true;
        tslot.ctx.capture_ssm_seq = true;
        const tlogits = try p.served.forwardWith(&tslot.ctx, ta);
        defer _ = mlx.mlx_array_free(tlogits);
        tslot.ctx.tree = null;
        tslot.ctx.spec_verify = false;
        tslot.ctx.capture_ssm_seq = false;

        const t_f32 = try readF32(a, tlogits, s);
        defer a.free(t_f32);

        // Compare every tree row against a fresh serial 1-token-at-a-time decode along its ancestor chain.
        for (paths, 0..) |chain, r| {
            var rslot: Slot = undefined;
            try rslot.init(p.scfg.num_hidden_layers);
            defer rslot.deinit(&p.served);
            const rpl = try p.served.forwardWith(&rslot.ctx, pa);
            _ = mlx.mlx_array_free(rpl);

            var last_logits = mlx.mlx_array{ .ctx = null };
            defer if (last_logits.ctx != null) {
                _ = mlx.mlx_array_free(last_logits);
            };
            for (chain) |node| {
                const tok_a = tokenArr(&.{tree_toks[node]});
                defer _ = mlx.mlx_array_free(tok_a);
                if (last_logits.ctx != null) _ = mlx.mlx_array_free(last_logits);
                last_logits = try p.served.forwardWith(&rslot.ctx, tok_a);
            }
            const ref_f32 = try readF32(a, last_logits, s);
            defer a.free(ref_f32);
            const got_row = t_f32[r * vocab .. (r + 1) * vocab];
            try expectLogitsClose(ref_f32, got_row);
            if (tc.opts.sign_head) try testing.expectEqual(argmaxRow(ref_f32, 0, vocab), argmaxRow(got_row, 0, vocab));
        }

        // Commit path [0, 2, 4] (3 tokens, crossing a QSA block boundary at pfx_len=14 -> 17) and check 4 more steps.
        const commit_path = [_]u32{ 0, 2, 4 };
        try commitTreePathTest(&tslot, tc.pfx_len, &commit_path, 2, tree_toks.len, s);
        for (tslot.ssm) |*e| ssmFreeSpecCapture(e);

        var rslot: Slot = undefined;
        try rslot.init(p.scfg.num_hidden_layers);
        defer rslot.deinit(&p.served);
        const rpl = try p.served.forwardWith(&rslot.ctx, pa);
        _ = mlx.mlx_array_free(rpl);
        for (commit_path) |node| {
            const tok_a = tokenArr(&.{tree_toks[node]});
            defer _ = mlx.mlx_array_free(tok_a);
            const l = try p.served.forwardWith(&rslot.ctx, tok_a);
            _ = mlx.mlx_array_free(l);
        }

        for ([_]i32{ 9, 21, 33, 45 }, 0..) |next_tok, si| {
            const na = tokenArr(&.{next_tok});
            defer _ = mlx.mlx_array_free(na);
            const lt = try p.served.forwardWith(&tslot.ctx, na);
            defer _ = mlx.mlx_array_free(lt);
            const lr = try p.served.forwardWith(&rslot.ctx, na);
            defer _ = mlx.mlx_array_free(lr);
            const ft = try readF32(a, lt, s);
            defer a.free(ft);
            const fr = try readF32(a, lr, s);
            defer a.free(fr);
            if (si == 0) {
                for (tslot.ssm, rslot.ssm) |*te, *re| {
                    try testing.expectEqual(qsaHistoryRows(re), qsaHistoryRows(te));
                    if (re.ple_prev_valid) {
                        try testing.expect(te.ple_prev_valid);
                        try testing.expectEqualSlices(u32, re.ple_prev[0..2], te.ple_prev[0..2]);
                    }
                }
            }
            try expectLogitsClose(fr, ft);
            if (tc.opts.sign_head) try testing.expectEqual(argmaxRow(fr, 0, vocab), argmaxRow(ft, 0, vocab));
        }
    }
}

/// Sample one row's token with either greedy argmax (`temperature == 0`) or keyed Gumbel-max (`seed != null`).
fn pickToken(logits_f32: []const f32, row: usize, vocab: usize, temperature: f32, seed: ?u64, abs_pos: u64) u32 {
    const slice = logits_f32[row * vocab .. (row + 1) * vocab];
    if (seed == null or temperature <= 0.01) return argmaxRow(logits_f32, row, vocab);
    const inv_t = 1.0 / temperature;
    var best: usize = 0;
    var best_score: f32 = slice[0] * inv_t + keyed_sample.gumbel(seed.?, abs_pos, 0);
    for (1..vocab) |i| {
        const sc = slice[i] * inv_t + keyed_sample.gumbel(seed.?, abs_pos, @intCast(i));
        if (sc > best_score) {
            best_score = sc;
            best = i;
        }
    }
    return @intCast(best);
}

// Bar: end-to-end SoloSpec two-pass decoding (Prediction Carry + bidirectional LoRA draft + rollback + tree verify +
// tree commit) matches serial 1-token decode token-for-token under both greedy and keyed Gumbel-max sampling, with >0
// speculative acceptances over a prompt past the QSA budget.
test "qwen4_exp solospec two-pass: greedy and keyed-sampled rounds match serial decode token-for-token" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    // sign_head gives clean logit margins so bf16 rounding cannot flip argmax ties while exercising the full trunk.
    const p = try Pack.open(.bf16, 4501, .{ .sign_head = true }, .{ .seed = 808 });
    defer p.close();
    const vocab: usize = @intCast(p.scfg.vocab_size);
    const prompt = [_]i32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28, 40, 41, 3, 7 };
    const n_gen: usize = 16;
    const mask_id: u32 = 1;
    const block_size: usize = 5;

    const arms = [_]struct { temp: f32, seed: ?u64 }{
        .{ .temp = 0.0, .seed = null },
        .{ .temp = 0.8, .seed = 0x5010_59ec },
    };

    for (arms) |arm| {
        // 1. Serial 1-token reference.
        var serial_out: [n_gen]u32 = undefined;
        {
            var rslot: Slot = undefined;
            try rslot.init(p.scfg.num_hidden_layers);
            defer rslot.deinit(&p.served);
            const pa = tokenArr(&prompt);
            defer _ = mlx.mlx_array_free(pa);
            const pl = try p.served.forwardWith(&rslot.ctx, pa);
            defer _ = mlx.mlx_array_free(pl);
            const pl_f32 = try readF32(a, pl, s);
            defer a.free(pl_f32);
            var cur = pickToken(pl_f32, prompt.len - 1, vocab, arm.temp, arm.seed, 0);
            for (0..n_gen) |i| {
                serial_out[i] = cur;
                if (i + 1 == n_gen) break;
                const ta = tokenArr(&.{@intCast(cur)});
                defer _ = mlx.mlx_array_free(ta);
                const nl = try p.served.forwardWith(&rslot.ctx, ta);
                defer _ = mlx.mlx_array_free(nl);
                const nl_f32 = try readF32(a, nl, s);
                defer a.free(nl_f32);
                cur = pickToken(nl_f32, 0, vocab, arm.temp, arm.seed, i + 1);
            }
        }

        // 2. SoloSpec two-pass loop (Prediction Carry + bidirectional LoRA draft + tree verify + tree commit).
        var spec_out: [n_gen]u32 = undefined;
        var emitted: usize = 0;
        var total_accepted: u32 = 0;
        {
            var sslot: Slot = undefined;
            try sslot.init(p.scfg.num_hidden_layers);
            defer sslot.deinit(&p.served);
            const pa = tokenArr(&prompt);
            defer _ = mlx.mlx_array_free(pa);
            const pl = try p.served.forwardWith(&sslot.ctx, pa);
            defer _ = mlx.mlx_array_free(pl);
            const pl_f32 = try readF32(a, pl, s);
            defer a.free(pl_f32);
            var pending = pickToken(pl_f32, prompt.len - 1, vocab, arm.temp, arm.seed, 0);
            var carry: solospec_round.SoloSpecCtx = .{};

            while (emitted < n_gen) {
                const anchor_pos = sslot.off;
                const kv_snap = sslot.kv.step;
                var snaps: [4]SSMCacheEntrySnapshot = undefined;
                for (sslot.ssm, &snaps) |*e, *sn| sn.* = ssmSnapshot(e);
                defer for (&snaps) |*sn| ssmSnapshotDeinit(sn);

                // Pass 1: bidirectional draft with Prediction Carry + runtime draft LoRA.
                const draft_embeds = try solospec_round.buildDraftEmbeds(a, &p.served, pending, mask_id, block_size, &carry, s);
                defer _ = mlx.mlx_array_free(draft_embeds);
                var dummy_ids: [block_size]i32 = @splat(@intCast(pending));
                const d_ids = tokenArr(&dummy_ids);
                defer _ = mlx.mlx_array_free(d_ids);
                var d_hidden = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(d_hidden);

                sslot.ctx.step_embeds = draft_embeds;
                sslot.ctx.bidirectional = true;
                sslot.ctx.adapter_id = solospec_config.SOLOSPEC_ADAPTER_ID;
                sslot.ctx.capture_hidden_all = &d_hidden;
                const d_logits = try p.served.forwardWith(&sslot.ctx, d_ids);
                defer _ = mlx.mlx_array_free(d_logits);
                sslot.ctx.step_embeds = null;
                sslot.ctx.bidirectional = false;
                sslot.ctx.adapter_id = 0;
                sslot.ctx.capture_hidden_all = null;

                // Roll back draft pass cleanly.
                for (sslot.ssm, &snaps) |*e, *sn| try ssmRestore(e, sn);
                try sslot.kv.truncate(anchor_pos, s);
                sslot.kv.step = kv_snap;
                sslot.off = anchor_pos;

                // Build a branching draft tree from Pass 1 logits: root 0, top-2 children at depth 1 (rows 1 & 2),
                // and greedy continuations below row 1 (rows 3 & 4).
                const dl_f32 = try readF32(a, d_logits, s);
                defer a.free(dl_f32);
                const c0 = pickToken(dl_f32, 0, vocab, arm.temp, arm.seed, emitted + 1);
                // Pick a distinct second branch at depth 1 (e.g. token 5 vs 6 on sign_head).
                const c1: u32 = if (c0 == 5) 6 else 5;
                const c2 = pickToken(dl_f32, 1, vocab, arm.temp, arm.seed, emitted + 2);
                const c3 = pickToken(dl_f32, 2, vocab, arm.temp, arm.seed, emitted + 3);
                const tree_parents = [_]i32{ -1, 0, 0, 1, 3 };
                const tree_depth = [_]i32{ 0, 1, 1, 2, 3 };
                const tree_toks = [_]i32{ @intCast(pending), @intCast(c0), @intCast(c1), @intCast(c2), @intCast(c3) };
                const w: usize = tree_toks.len;

                // Pass 2: target tree verify (adapter_id = 0).
                const spec_tree = Generator.specTreeFor(&tree_parents, &tree_depth, 3);
                defer spec_tree.deinit();
                const vt = tokenArr(&tree_toks);
                defer _ = mlx.mlx_array_free(vt);
                sslot.ctx.tree = &spec_tree;
                sslot.ctx.spec_verify = true;
                sslot.ctx.capture_ssm_seq = true;
                const v_logits = try p.served.forwardWith(&sslot.ctx, vt);
                defer _ = mlx.mlx_array_free(v_logits);
                sslot.ctx.tree = null;
                sslot.ctx.spec_verify = false;
                sslot.ctx.capture_ssm_seq = false;
                defer for (sslot.ssm) |*e| ssmFreeSpecCapture(e);

                const vl_f32 = try readF32(a, v_logits, s);
                defer a.free(vl_f32);
                var target_ids: [w]i32 = undefined;
                for (0..w) |r| {
                    const pos = emitted + 1 + @as(usize, @intCast(tree_depth[r]));
                    target_ids[r] = @intCast(pickToken(vl_f32, r, vocab, arm.temp, arm.seed, pos));
                }

                var path_rows: [dflash_tree.DFLASH_TREE_W]u32 = undefined;
                var accepted = dflash_tree.walkTree(&tree_parents, &tree_toks, &target_ids, &.{}, &path_rows);
                const rem = n_gen - emitted;
                if (accepted + 1 > rem) accepted = @intCast(rem - 1);
                const next_pending: u32 = @intCast(target_ids[path_rows[accepted]]);

                try solospec_round.updateCarryFromVerify(a, v_logits, &tree_parents, path_rows[accepted], mask_id, 4, block_size - 1, &carry, s);
                try commitTreePathTest(&sslot, anchor_pos, &path_rows, accepted, w, s);

                for (0..accepted + 1) |j| {
                    spec_out[emitted] = @intCast(tree_toks[path_rows[j]]);
                    emitted += 1;
                }
                total_accepted += accepted;
                pending = next_pending;
            }
        }

        try testing.expectEqualSlices(u32, &serial_out, &spec_out);
        try testing.expect(total_accepted > 0);
    }
}
