//! Hermetic TDD tests for SoloSpec target-plugin support on gemma4 (dense 31B, E-series, and 26B-A4B MoE):
//! runtime draft LoRA toggling, bidirectional verify blocks with sliding-window prefix masking, draft-tree verify
//! + KV compaction, MoE top-4 draft expert routing with exact top-8 verification, and two-pass Prediction Carry
//! greedy + keyed-sampled token-for-token equivalence against serial decode.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const fixture = @import("../../sdk/bases/proof/fixture.zig");
const proof = @import("../gemma3/proof_test.zig");
const g4proof = @import("proof_test.zig");
const gemma4 = @import("plugin.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const model = @import("../../sdk/config/model.zig");
const lora = @import("../../sdk/weights/lora.zig");
const Linear = @import("../../sdk/bases/blocks/linear.zig").Linear;
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const SamplingParams = @import("../../engines/mlx/sampling/params.zig").SamplingParams;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const solospec_mod = @import("../../engines/mlx/spec/solospec/solospec.zig");
const trunk_hooks = @import("../../engines/mlx/spec/trunk_hooks.zig");

const testing = std.testing;
const Array = mlx.mlx_array;
const H = g4proof.H;
const VOCAB = g4proof.VOCAB;
const INTER = g4proof.INTER;
const LoraTarget = g4proof.LoraTarget;
const writeAdapter = g4proof.writeAdapter;
const DRAFT_ID = solospec_mod.SOLOSPEC_ADAPTER_ID;

fn collectAttnTargets(m: *const gemma4.Loaded, prefix: []const u8, out: *std.ArrayList(LoraTarget), names: *std.ArrayList(u8)) !void {
    const a = testing.allocator;
    for (m.layers, 0..) |*L, i| {
        const Entry = struct { n: []const u8, l: *const Linear };
        var list: [4]Entry = undefined;
        var k: usize = 0;
        list[k] = .{ .n = "self_attn.q_proj", .l = &L.attn.q };
        k += 1;
        if (L.attn.kv_source == null) {
            list[k] = .{ .n = "self_attn.k_proj", .l = &L.attn.k };
            k += 1;
            if (!L.attn.k_eq_v) {
                list[k] = .{ .n = "self_attn.v_proj", .l = &L.attn.v };
                k += 1;
            }
        }
        list[k] = .{ .n = "self_attn.o_proj", .l = &L.attn.o };
        k += 1;
        for (list[0..k]) |x| {
            const at_off = names.items.len;
            try names.print(a, "{s}.layers.{d}.{s}", .{ prefix, i, x.n });
            const d = try lora.projDims(x.l);
            try out.append(a, .{ .name = names.items[at_off..], .in = d[0], .out = d[1] });
        }
    }
}

const LoadedPack = struct {
    tmp: testing.TmpDir,
    dir: []u8,
    cfg: model.ModelConfig,
    xfm: Transformer,

    fn open(p: *fixture.Pack, json: []const u8, draft_adapter_dir: ?[]const u8) !LoadedPack {
        const a = testing.allocator;
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
        var buf: [512]u8 = undefined;
        const dir = try a.dupe(u8, buf[0..try tmp.dir.realPath(io, &buf)]);
        errdefer a.free(dir);
        try p.save(dir);
        var cfg = try proof.bind(a, io, &gemma4.table, dir, json);
        errdefer cfg.deinit(a);
        if (draft_adapter_dir) |ad| lora.setDraftAdapter(dir, DRAFT_ID, ad);
        defer if (draft_adapter_dir != null) lora.clearDraftAdapter();
        const xfm = try driver.load(io, a, &cfg, dir, fixture.stream());
        return .{ .tmp = tmp, .dir = dir, .cfg = cfg, .xfm = xfm };
    }

    fn close(lp: *LoadedPack) void {
        lp.xfm.deinit();
        lp.cfg.deinit(testing.allocator);
        testing.allocator.free(lp.dir);
        lp.tmp.cleanup();
    }
};

fn readF32(a: std.mem.Allocator, arr: Array, s: mlx.mlx_stream) ![]f32 {
    var f32a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32a);
    try mlx.check(mlx.mlx_astype(&f32a, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f32a));
    const ptr = mlx.mlx_array_data_float32(f32a) orelse return error.MlxError;
    return a.dupe(f32, ptr[0..@intCast(mlx.mlx_array_size(f32a))]);
}

fn evalStep(a: std.mem.Allocator, xfm: *Transformer, toks: []const i32, adapter_id: u64, bidirectional: bool) ![]f32 {
    try xfm.resetCache();
    var ctx = xfm.defaultCtx();
    ctx.adapter_id = adapter_id;
    ctx.bidirectional = bidirectional;
    const ti = mlx.mlx_array_new_data(toks.ptr, &[_]c_int{ 1, @intCast(toks.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(ti);
    const lg = try xfm.forwardWith(&ctx, ti);
    defer _ = mlx.mlx_array_free(lg);
    return readF32(a, lg, xfm.s);
}

fn argmaxRow(row: []const f32) u32 {
    var best: usize = 0;
    for (row[1..], 1..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

// Bar: runtime draft LoRA leaves adapter_id=0 bit-equal to bare trunk, activates LoRA on adapter_id=DRAFT_ID
// (both joined-qkv decode width and multi-row width), restores cleanly on the next call, and refuses unknown ids.
test "gemma4 solospec: runtime draft adapter toggles cleanly on dense 31B, E-series, and 26B-A4B MoE" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const Case = enum { dense31b, e_series, a4b };
    inline for (.{ Case.dense31b, Case.e_series, Case.a4b }) |kind| {
        var p = fixture.Pack.init(@as(u64, 0x5010) + @intFromEnum(kind));
        defer p.deinit();
        const json: []const u8 = switch (kind) {
            .dense31b => blk: {
                try g4proof.writeGemma4(&p, null, 0, 0, true, true);
                break :blk g4proof.dense31b;
            },
            .e_series => blk: {
                try g4proof.writeGemma4(&p, .{}, 256, 2, true, false);
                break :blk g4proof.e_series;
            },
            .a4b => blk: {
                try g4proof.writeGemma4Moe(&p, .{}, "language_model.model", false);
                break :blk g4proof.a4b;
            },
        };

        var adir = testing.tmpDir(.{});
        defer adir.cleanup();
        var abuf: [512]u8 = undefined;
        const adapter_dir = abuf[0..try adir.dir.realPath(io, &abuf)];

        var targets: std.ArrayList(LoraTarget) = .empty;
        defer targets.deinit(a);
        var names: std.ArrayList(u8) = .empty;
        defer names.deinit(a);
        try names.ensureTotalCapacity(a, 4096);

        var bare1: []f32 = undefined;
        var bare4: []f32 = undefined;
        {
            var lp = try LoadedPack.open(&p, json, null);
            defer lp.close();
            try testing.expect(lp.cfg.plugin.?.parsed.caps.lora);
            try testing.expect(lp.cfg.plugin.?.parsed.caps.spec_tree);
            const m: *const gemma4.Loaded = @ptrCast(@alignCast(lp.xfm.plugin.?.model));
            try collectAttnTargets(m, "language_model.model", &targets, &names);
            bare1 = try evalStep(a, &lp.xfm, &.{17}, 0, false);
            bare4 = try evalStep(a, &lp.xfm, &.{ 3, 7, 11, 13 }, 0, false);
        }
        defer a.free(bare1);
        defer a.free(bare4);

        // Include unused K=V v_proj / KV-shared entries on E-series to verify they are accepted as no-ops.
        if (kind == .e_series) {
            try targets.appendSlice(a, &.{
                .{ .name = "language_model.model.layers.2.self_attn.v_proj", .in = H, .out = 512 },
                .{ .name = "language_model.model.layers.4.self_attn.k_proj", .in = H, .out = 256 },
                .{ .name = "language_model.model.layers.4.self_attn.v_proj", .in = H, .out = 256 },
            });
        }
        try writeAdapter(adapter_dir, targets.items, false, @as(u64, 31) + @intFromEnum(kind));

        var lp = try LoadedPack.open(&p, json, adapter_dir);
        defer lp.close();

        // adapter_id=0 is bit-equal to bare trunk (both 1-row joined qkv and 4-row multi-token).
        const r0_1 = try evalStep(a, &lp.xfm, &.{17}, 0, false);
        defer a.free(r0_1);
        try testing.expectEqualSlices(f32, bare1, r0_1);
        const r0_4 = try evalStep(a, &lp.xfm, &.{ 3, 7, 11, 13 }, 0, false);
        defer a.free(r0_4);
        try testing.expectEqualSlices(f32, bare4, r0_4);

        // adapter_id=DRAFT_ID activates LoRA on both 1-row (joined qkv) and 4-row widths.
        const rad_1 = try evalStep(a, &lp.xfm, &.{17}, DRAFT_ID, false);
        defer a.free(rad_1);
        try testing.expect(!std.mem.eql(f32, bare1, rad_1));
        const rad_4 = try evalStep(a, &lp.xfm, &.{ 3, 7, 11, 13 }, DRAFT_ID, false);
        defer a.free(rad_4);
        try testing.expect(!std.mem.eql(f32, bare4, rad_4));

        // Next call with adapter_id=0 restores bit-equal bare trunk cleanly (defer cleanup).
        const r0_after = try evalStep(a, &lp.xfm, &.{ 3, 7, 11, 13 }, 0, false);
        defer a.free(r0_after);
        try testing.expectEqualSlices(f32, bare4, r0_after);

        // Unknown adapter_id != 0 is refused.
        try testing.expectError(error.PluginForwardFailed, evalStep(a, &lp.xfm, &.{ 3, 7, 11, 13 }, 0xdead, false));
    }
}

/// Purely sliding-attention Gemma 4 pack (window = 4, 2 layers) for isolating sliding-window prefix masking.
const sliding_only_json =
    \\{"model_type":"gemma4_text","hidden_size":128,"intermediate_size":256,"num_hidden_layers":2,
    \\"num_attention_heads":2,"num_key_value_heads":1,"head_dim":256,"vocab_size":256,
    \\"rms_norm_eps":1e-6,"sliding_window":4,"tie_word_embeddings":true,
    \\"layer_types":["sliding_attention","sliding_attention"],
    \\"rope_parameters":{"full_attention":{"rope_theta":1000000.0,"rope_type":"proportional","partial_rotary_factor":0.25},
    \\"sliding_attention":{"rope_theta":10000.0}},"final_logit_softcapping":30.0,"max_position_embeddings":4096,
    \\"eos_token_id":1}
;

fn writeSlidingOnly(p: *fixture.Pack) !void {
    var buf: [192]u8 = undefined;
    const m = "language_model.model.";
    try proof.put(p, m ++ "embed_tokens", &.{ VOCAB, H }, null);
    try p.norm(m ++ "norm.weight", H);
    for (0..2) |i| {
        const L = struct {
            fn at(b: []u8, li: usize, leaf: []const u8) ![]const u8 {
                return std.fmt.bufPrint(b, "language_model.model.layers.{d}.{s}", .{ li, leaf });
            }
        };
        for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight" }) |nm|
            try p.norm(try L.at(&buf, i, nm), H);
        try p.dense(try L.at(&buf, i, "layer_scalar"), &.{1}, 0.2, 0.9);
        try proof.put(p, try L.at(&buf, i, "self_attn.q_proj"), &.{ 512, H }, null);
        try proof.put(p, try L.at(&buf, i, "self_attn.k_proj"), &.{ 256, H }, null);
        try proof.put(p, try L.at(&buf, i, "self_attn.v_proj"), &.{ 256, H }, null);
        try proof.put(p, try L.at(&buf, i, "self_attn.o_proj"), &.{ H, 512 }, null);
        try p.norm(try L.at(&buf, i, "self_attn.q_norm.weight"), 256);
        try p.norm(try L.at(&buf, i, "self_attn.k_norm.weight"), 256);
        try proof.put(p, try L.at(&buf, i, "mlp.gate_proj"), &.{ INTER, H }, null);
        try proof.put(p, try L.at(&buf, i, "mlp.up_proj"), &.{ INTER, H }, null);
        try proof.put(p, try L.at(&buf, i, "mlp.down_proj"), &.{ H, INTER }, null);
    }
}

fn runBlockAfterPrefix(a: std.mem.Allocator, xfm: *Transformer, pfx: []const i32, blk: []const i32, bidirectional: bool, via_embeds: bool) ![]f32 {
    try xfm.resetCache();
    var ctx = xfm.defaultCtx();
    const parr = mlx.mlx_array_new_data(pfx.ptr, &[_]c_int{ 1, @intCast(pfx.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(parr);
    const plg = try xfm.forwardWith(&ctx, parr);
    _ = mlx.mlx_array_free(plg);

    const barr = mlx.mlx_array_new_data(blk.ptr, &[_]c_int{ 1, @intCast(blk.len) }, 2, .int32);
    defer _ = mlx.mlx_array_free(barr);
    var emb: ?Array = null;
    defer if (emb) |e| {
        _ = mlx.mlx_array_free(e);
    };
    if (via_embeds) {
        emb = try xfm.embedding(barr);
        ctx.step_embeds = emb;
    }
    ctx.spec_verify = true;
    ctx.bidirectional = bidirectional;
    defer {
        ctx.spec_verify = false;
        ctx.bidirectional = false;
        ctx.step_embeds = null;
    }
    const blg = try xfm.forwardWith(&ctx, barr);
    defer _ = mlx.mlx_array_free(blg);
    return readF32(a, blg, xfm.s);
}

// Bar: bidirectional verify block after a cached prefix attends both ways inside the block (late token moves
// row 0), respects sliding_window over the prefix on sliding layers, and honors Forward.embeds identically.
test "gemma4 solospec: bidirectional verify block sees later block tokens and respects sliding window over prefix" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;

    // 1. Dense 31B pack (sliding + global K=V) after cached prefix past sliding_window=4.
    {
        var p = fixture.Pack.init(0x5021);
        defer p.deinit();
        try g4proof.writeGemma4(&p, null, 0, 0, true, true);
        var lp = try LoadedPack.open(&p, g4proof.dense31b, null);
        defer lp.close();

        const pfx = [_]i32{ 5, 9, 13, 17, 21, 25 };
        const base = [_]i32{ 31, 37, 41, 43 };
        var late = base;
        late[3] += 1;

        const c_a = try runBlockAfterPrefix(a, &lp.xfm, &pfx, &base, false, false);
        defer a.free(c_a);
        const c_b = try runBlockAfterPrefix(a, &lp.xfm, &pfx, &late, false, false);
        defer a.free(c_b);
        try testing.expectEqualSlices(f32, c_a[0..VOCAB], c_b[0..VOCAB]);

        const b_a = try runBlockAfterPrefix(a, &lp.xfm, &pfx, &base, true, false);
        defer a.free(b_a);
        const b_b = try runBlockAfterPrefix(a, &lp.xfm, &pfx, &late, true, false);
        defer a.free(b_b);
        try testing.expect(!std.mem.eql(f32, b_a[0..VOCAB], b_b[0..VOCAB]));

        // Forward.embeds with scaled embeddings matches token-id forward bit-for-bit.
        const b_emb = try runBlockAfterPrefix(a, &lp.xfm, &pfx, &base, true, true);
        defer a.free(b_emb);
        try testing.expectEqualSlices(f32, b_a, b_emb);
    }

    // 2. Purely sliding-attention pack (window=4, 2 layers): prefix len 6 -> pos 0, 1 are outside window
    //    for all block positions (6..9) and even past 2-layer receptive field? With 2 layers, layer 0 at pos 3
    //    attends pos 0..3 (window 4), so pos 0 reaches pos 3 in layer 0 and then pos 6 in layer 1!
    //    With prefix len 8 (positions 0..7) and window=4, pos 0 cannot reach any pos >= 4 in layer 0
    //    (max reach = 3), so pos 0 cannot reach pos 8 in layer 1 (8 - 3 = 5 >= 4)!
    {
        var p = fixture.Pack.init(0x5022);
        defer p.deinit();
        try writeSlidingOnly(&p);
        var lp = try LoadedPack.open(&p, sliding_only_json, null);
        defer lp.close();

        const pfx = [_]i32{ 5, 9, 13, 17, 21, 25, 29, 33 };
        var pfx_far = pfx;
        pfx_far[0] += 1; // pos 0: outside 2-layer sliding window of block [8..11]
        var pfx_near = pfx;
        pfx_near[7] += 1; // pos 7: directly inside window of block [8..11]
        const blk = [_]i32{ 41, 43, 47, 53 };
        var blk_late = blk;
        blk_late[3] += 1;

        const ref = try runBlockAfterPrefix(a, &lp.xfm, &pfx, &blk, true, false);
        defer a.free(ref);
        // Inside block: late token moves row 0.
        const moved_late = try runBlockAfterPrefix(a, &lp.xfm, &pfx, &blk_late, true, false);
        defer a.free(moved_late);
        try testing.expect(!std.mem.eql(f32, ref[0..VOCAB], moved_late[0..VOCAB]));
        // Outside sliding window over prefix: changing pos 0 leaves every block row bit-equal.
        const same_far = try runBlockAfterPrefix(a, &lp.xfm, &pfx_far, &blk, true, false);
        defer a.free(same_far);
        try testing.expectEqualSlices(f32, ref, same_far);
        // Inside sliding window over prefix: changing pos 7 moves row 0.
        const moved_near = try runBlockAfterPrefix(a, &lp.xfm, &pfx_near, &blk, true, false);
        defer a.free(moved_near);
        try testing.expect(!std.mem.eql(f32, ref[0..VOCAB], moved_near[0..VOCAB]));
    }
}

const tree_parents = [_]i32{ -1, 0, 1, 1, 3, 0, 5, 2 };
const tree_depth = [_]i32{ 0, 1, 2, 2, 3, 1, 2, 3 };
const tree_toks = [_]i32{ 88, 5, 61, 200, 12, 9, 33, 77 };
const tree_kept = [_]u32{ 0, 1, 3, 4 };

fn treePath(r: usize, out: *[4]i32) []const i32 {
    const d: usize = @intCast(tree_depth[r]);
    var cur: i32 = @intCast(r);
    var i = d + 1;
    while (cur >= 0) : (cur = tree_parents[@intCast(cur)]) {
        i -= 1;
        out[i] = tree_toks[@intCast(cur)];
    }
    return out[0 .. d + 1];
}

// Bar: spec_tree verify on dense 31B, E-series (PLE + KV-shared + K=V), and 26B-A4B MoE matches serial decode
// along every node's ancestor path (even past sliding_window), and compactRows + truncate commits cleanly.
test "gemma4 solospec: spec_tree verify matches serial decode along every ancestor path and commits compacted KV" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;

    const prompt = [_]i32{ 5, 9, 13, 17, 21, 25 };
    const Case = enum { dense31b, e_series, a4b };
    inline for (.{ Case.dense31b, Case.e_series, Case.a4b }) |kind| {
        var p = fixture.Pack.init(@as(u64, 0x5030) + @intFromEnum(kind));
        defer p.deinit();
        const json: []const u8 = switch (kind) {
            .dense31b => blk: {
                try g4proof.writeGemma4(&p, null, 0, 0, true, true);
                break :blk g4proof.dense31b;
            },
            .e_series => blk: {
                try g4proof.writeGemma4(&p, .{}, 256, 2, true, false);
                break :blk g4proof.e_series;
            },
            .a4b => blk: {
                try g4proof.writeGemma4Moe(&p, .{}, "language_model.model", false);
                break :blk g4proof.a4b;
            },
        };
        var lp = try LoadedPack.open(&p, json, null);
        defer lp.close();

        // Prefill prompt, then tree-verify 8 branching nodes.
        try lp.xfm.resetCache();
        var ctx = lp.xfm.defaultCtx();
        const parr = mlx.mlx_array_new_data(&prompt, &[_]c_int{ 1, prompt.len }, 2, .int32);
        defer _ = mlx.mlx_array_free(parr);
        const plg = try lp.xfm.forwardWith(&ctx, parr);
        _ = mlx.mlx_array_free(plg);
        const anchor = ctx.cache.step;

        const spec_tree = Generator.specTreeFor(&tree_parents, &tree_depth, 3);
        defer spec_tree.deinit();
        const tarr = mlx.mlx_array_new_data(&tree_toks, &[_]c_int{ 1, tree_toks.len }, 2, .int32);
        defer _ = mlx.mlx_array_free(tarr);
        ctx.tree = &spec_tree;
        ctx.spec_verify = true;
        const tree_lg = try lp.xfm.forwardWith(&ctx, tarr);
        ctx.tree = null;
        ctx.spec_verify = false;
        defer _ = mlx.mlx_array_free(tree_lg);
        const tree_f32 = try readF32(a, tree_lg, lp.xfm.s);
        defer a.free(tree_f32);

        // Compact non-trivial accepted branch {0, 1, 3, 4}, then run one more decode step.
        try ctx.cache.compactRows(anchor, tree_kept[1..], lp.xfm.s);
        try ctx.cache.truncate(anchor + tree_kept.len, lp.xfm.s);
        ctx.moe_seq_offset.* = anchor + tree_kept.len;
        const next_id = [_]i32{42};
        const narr = mlx.mlx_array_new_data(&next_id, &[_]c_int{ 1, 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(narr);
        const after_lg = try lp.xfm.forwardWith(&ctx, narr);
        defer _ = mlx.mlx_array_free(after_lg);
        const after_f32 = try readF32(a, after_lg, lp.xfm.s);
        defer a.free(after_f32);

        // Compare every tree node against serial decode along its exact ancestor path.
        for (0..tree_toks.len) |r| {
            var pbuf: [4]i32 = undefined;
            const path = treePath(r, &pbuf);
            try lp.xfm.resetCache();
            var sctx = lp.xfm.defaultCtx();
            const splg = try lp.xfm.forwardWith(&sctx, parr);
            _ = mlx.mlx_array_free(splg);
            var last: []f32 = &.{};
            for (path) |tk| {
                if (last.len > 0) a.free(last);
                const one = [_]i32{tk};
                const oarr = mlx.mlx_array_new_data(&one, &[_]c_int{ 1, 1 }, 2, .int32);
                defer _ = mlx.mlx_array_free(oarr);
                const olg = try lp.xfm.forwardWith(&sctx, oarr);
                defer _ = mlx.mlx_array_free(olg);
                last = try readF32(a, olg, lp.xfm.s);
            }
            defer a.free(last);
            const got_row = tree_f32[r * VOCAB .. (r + 1) * VOCAB];
            try testing.expectEqual(argmaxRow(last), argmaxRow(got_row));
            for (got_row, last) |gv, wv| try testing.expectApproxEqAbs(wv, gv, 0.08 + 0.03 * @abs(wv));
        }

        // Compare post-compaction decode step against serial decode along {0, 1, 3, 4} -> 42.
        try lp.xfm.resetCache();
        var sctx = lp.xfm.defaultCtx();
        const splg = try lp.xfm.forwardWith(&sctx, parr);
        _ = mlx.mlx_array_free(splg);
        for (tree_kept) |r| {
            const one = [_]i32{tree_toks[r]};
            const oarr = mlx.mlx_array_new_data(&one, &[_]c_int{ 1, 1 }, 2, .int32);
            defer _ = mlx.mlx_array_free(oarr);
            const olg = try lp.xfm.forwardWith(&sctx, oarr);
            _ = mlx.mlx_array_free(olg);
        }
        const want_after_lg = try lp.xfm.forwardWith(&sctx, narr);
        defer _ = mlx.mlx_array_free(want_after_lg);
        const want_after = try readF32(a, want_after_lg, lp.xfm.s);
        defer a.free(want_after);
        try testing.expectEqual(argmaxRow(want_after), argmaxRow(after_f32));
        for (after_f32, want_after) |gv, wv| try testing.expectApproxEqAbs(wv, gv, 0.08 + 0.03 * @abs(wv));
    }
}

fn writeGemma4Moe16(p: *fixture.Pack) !void {
    const E16 = 16;
    const MI = 128;
    var buf: [192]u8 = undefined;
    try proof.put(p, "language_model.model.embed_tokens", &.{ VOCAB, H }, null);
    try p.norm("language_model.model.norm.weight", H);
    for (0..2) |i| {
        const global = i == 1;
        const hd: c_int = if (global) 512 else 256;
        const L = struct {
            fn at(b: []u8, li: usize, leaf: []const u8) ![]const u8 {
                return std.fmt.bufPrint(b, "language_model.model.layers.{d}.{s}", .{ li, leaf });
            }
        };
        for ([_][]const u8{ "input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight", "pre_feedforward_layernorm_2.weight", "post_feedforward_layernorm_1.weight", "post_feedforward_layernorm_2.weight", "router.scale" }) |nm|
            try p.norm(try L.at(&buf, i, nm), H);
        try p.dense(try L.at(&buf, i, "layer_scalar"), &.{1}, 0.2, 0.9);
        try p.dense(try L.at(&buf, i, "router.per_expert_scale"), &.{E16}, 0.2, 0.9);
        try proof.put(p, try L.at(&buf, i, "self_attn.q_proj"), &.{ 2 * hd, H }, null);
        try proof.put(p, try L.at(&buf, i, "self_attn.o_proj"), &.{ H, 2 * hd }, null);
        try p.norm(try L.at(&buf, i, "self_attn.q_norm.weight"), hd);
        try proof.put(p, try L.at(&buf, i, "self_attn.k_proj"), &.{ hd, H }, null);
        if (!global) try proof.put(p, try L.at(&buf, i, "self_attn.v_proj"), &.{ hd, H }, null);
        try p.norm(try L.at(&buf, i, "self_attn.k_norm.weight"), hd);
        try proof.put(p, try L.at(&buf, i, "mlp.gate_proj"), &.{ INTER, H }, null);
        try proof.put(p, try L.at(&buf, i, "mlp.up_proj"), &.{ INTER, H }, null);
        try proof.put(p, try L.at(&buf, i, "mlp.down_proj"), &.{ H, INTER }, null);
        try proof.put(p, try L.at(&buf, i, "router.proj"), &.{ E16, H }, null);
        try proof.put(p, try L.at(&buf, i, "experts.switch_glu.gate_proj"), &.{ E16, MI, H }, null);
        try proof.put(p, try L.at(&buf, i, "experts.switch_glu.up_proj"), &.{ E16, MI, H }, null);
        try proof.put(p, try L.at(&buf, i, "experts.switch_glu.down_proj"), &.{ E16, H, MI }, null);
    }
}

fn moe16Config(comptime top_k: []const u8) []const u8 {
    return "{\"model_type\":\"gemma4\",\"text_config\":{\"model_type\":\"gemma4_text\",\"hidden_size\":128,\"intermediate_size\":256," ++
        "\"num_hidden_layers\":2,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":256,\"global_head_dim\":512," ++
        "\"num_global_key_value_heads\":1,\"attention_k_eq_v\":true,\"vocab_size\":256,\"rms_norm_eps\":1e-6,\"sliding_window\":4," ++
        "\"num_experts\":16,\"top_k_experts\":" ++ top_k ++ ",\"moe_intermediate_size\":128,\"enable_moe_block\":true,\"tie_word_embeddings\":true," ++
        "\"layer_types\":[\"sliding_attention\",\"full_attention\"]," ++
        "\"rope_parameters\":{\"full_attention\":{\"rope_theta\":1000000.0,\"rope_type\":\"proportional\",\"partial_rotary_factor\":0.25}," ++
        "\"sliding_attention\":{\"rope_theta\":10000.0}},\"final_logit_softcapping\":30.0,\"max_position_embeddings\":4096},\"eos_token_id\":[1,106]}";
}

// Bar: on a top-8 MoE pack with a zero-B runtime draft LoRA, (bidirectional=true, adapter_id=DRAFT_ID) routes
// top-4 (bit-equal to a top_k=4 trunk), while verify (adapter_id=0) and causal passes stay bit-exact top-8.
test "gemma4 solospec: MoE top-4 draft routing fires only on bidirectional draft pass while verify stays bit-exact top-8" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var p = fixture.Pack.init(0x5040);
    defer p.deinit();
    try writeGemma4Moe16(&p);

    var adir = testing.tmpDir(.{});
    defer adir.cleanup();
    var abuf: [512]u8 = undefined;
    const adapter_dir = abuf[0..try adir.dir.realPath(io, &abuf)];

    var targets: std.ArrayList(LoraTarget) = .empty;
    defer targets.deinit(a);
    var names: std.ArrayList(u8) = .empty;
    defer names.deinit(a);
    try names.ensureTotalCapacity(a, 4096);

    const pfx = [_]i32{ 5, 9, 13 };
    const blk = [_]i32{ 21, 25, 29, 33 };
    const runPass = struct {
        fn f(al: std.mem.Allocator, xfm: *Transformer, aid: u64, bidir: bool) ![]f32 {
            try xfm.resetCache();
            var ctx = xfm.defaultCtx();
            const parr = mlx.mlx_array_new_data(&pfx, &[_]c_int{ 1, pfx.len }, 2, .int32);
            defer _ = mlx.mlx_array_free(parr);
            const plg = try xfm.forwardWith(&ctx, parr);
            _ = mlx.mlx_array_free(plg);

            const barr = mlx.mlx_array_new_data(&blk, &[_]c_int{ 1, blk.len }, 2, .int32);
            defer _ = mlx.mlx_array_free(barr);
            ctx.spec_verify = true;
            ctx.adapter_id = aid;
            ctx.bidirectional = bidir;
            defer {
                ctx.spec_verify = false;
                ctx.adapter_id = 0;
                ctx.bidirectional = false;
            }
            const blg = try xfm.forwardWith(&ctx, barr);
            defer _ = mlx.mlx_array_free(blg);
            return readF32(al, blg, xfm.s);
        }
    }.f;

    var bare_causal8: []f32 = undefined;
    var bare_bidir8: []f32 = undefined;
    {
        var lp = try LoadedPack.open(&p, moe16Config("8"), null);
        defer lp.close();
        const m: *const gemma4.Loaded = @ptrCast(@alignCast(lp.xfm.plugin.?.model));
        try collectAttnTargets(m, "language_model.model", &targets, &names);
        bare_causal8 = try runPass(a, &lp.xfm, 0, false);
        bare_bidir8 = try runPass(a, &lp.xfm, 0, true);
    }
    defer a.free(bare_causal8);
    defer a.free(bare_bidir8);

    // Reference: exact same pack and top-8 prefix KV cache, with expert routing narrowed to top-4 on the block pass only.
    var ref_bidir4: []f32 = undefined;
    {
        var lp4 = try LoadedPack.open(&p, moe16Config("8"), null);
        defer lp4.close();
        try lp4.xfm.resetCache();
        var ctx = lp4.xfm.defaultCtx();
        const parr = mlx.mlx_array_new_data(&pfx, &[_]c_int{ 1, pfx.len }, 2, .int32);
        defer _ = mlx.mlx_array_free(parr);
        const plg = try lp4.xfm.forwardWith(&ctx, parr);
        _ = mlx.mlx_array_free(plg);

        const m4: *gemma4.Loaded = @ptrCast(@alignCast(lp4.xfm.plugin.?.model));
        for (m4.layers) |*L| if (L.moe) |*mt| {
            mt.experts.top_k = 4;
            mt.experts.route_fn = .{ .ctx = null };
        };
        const barr = mlx.mlx_array_new_data(&blk, &[_]c_int{ 1, blk.len }, 2, .int32);
        defer _ = mlx.mlx_array_free(barr);
        ctx.spec_verify = true;
        ctx.bidirectional = true;
        const blg = try lp4.xfm.forwardWith(&ctx, barr);
        defer _ = mlx.mlx_array_free(blg);
        ref_bidir4 = try readF32(a, blg, lp4.xfm.s);
    }
    defer a.free(ref_bidir4);
    try testing.expect(!std.mem.eql(f32, bare_bidir8, ref_bidir4));

    // Zero-B draft adapter isolates the routing switch: only (DRAFT_ID, bidir=true) switches to top-4.
    try writeAdapter(adapter_dir, targets.items, true, 41);
    var lp = try LoadedPack.open(&p, moe16Config("8"), adapter_dir);
    defer lp.close();

    const v0_causal = try runPass(a, &lp.xfm, 0, false);
    defer a.free(v0_causal);
    try testing.expectEqualSlices(f32, bare_causal8, v0_causal);

    const v0_bidir = try runPass(a, &lp.xfm, 0, true);
    defer a.free(v0_bidir);
    try testing.expectEqualSlices(f32, bare_bidir8, v0_bidir);

    const ad_causal = try runPass(a, &lp.xfm, DRAFT_ID, false);
    defer a.free(ad_causal);
    try testing.expectEqualSlices(f32, bare_causal8, ad_causal);

    const ad_bidir = try runPass(a, &lp.xfm, DRAFT_ID, true);
    defer a.free(ad_bidir);
    try testing.expectEqualSlices(f32, ref_bidir4, ad_bidir);

    const after_verify = try runPass(a, &lp.xfm, 0, false);
    defer a.free(after_verify);
    try testing.expectEqualSlices(f32, bare_causal8, after_verify);
}

// Bar: end-to-end SoloSpec two-pass via Generator.nextSoloSpec (Prediction Carry + emb_scale +
// bidirectional LoRA draft + tree verify + KV compaction) reproduces serial greedy and keyed-sampled
// decode token-for-token on dense 31B and MoE 26B-A4B packs.
test "gemma4 solospec: two-pass Prediction Carry + tree verify matches serial greedy and keyed-sampled token-for-token" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const prompt = [_]u32{ 5, 9, 13, 17, 21, 25 };
    const max_tokens: u32 = 12;
    const arms = [_]SamplingParams{
        .{ .temperature = 0.0 },
        .{ .temperature = 0.8, .top_p = 0.95, .top_k = 64, .seed = 42 },
    };

    const Case = enum { dense31b, a4b };
    inline for (.{ Case.dense31b, Case.a4b }) |kind| {
        var p = fixture.Pack.init(@as(u64, 0x5050) + @intFromEnum(kind));
        defer p.deinit();
        const json: []const u8 = switch (kind) {
            .dense31b => blk: {
                try g4proof.writeGemma4(&p, null, 0, 0, true, true);
                break :blk g4proof.dense31b;
            },
            .a4b => blk: {
                try g4proof.writeGemma4Moe(&p, .{}, "language_model.model", false);
                break :blk g4proof.a4b;
            },
        };

        var adir = testing.tmpDir(.{});
        defer adir.cleanup();
        var abuf: [512]u8 = undefined;
        const adapter_dir = abuf[0..try adir.dir.realPath(io, &abuf)];

        var targets: std.ArrayList(LoraTarget) = .empty;
        defer targets.deinit(a);
        var names: std.ArrayList(u8) = .empty;
        defer names.deinit(a);
        try names.ensureTotalCapacity(a, 4096);
        {
            var probe = try LoadedPack.open(&p, json, null);
            defer probe.close();
            const m: *const gemma4.Loaded = @ptrCast(@alignCast(probe.xfm.plugin.?.model));
            try collectAttnTargets(m, "language_model.model", &targets, &names);
        }
        try writeAdapter(adapter_dir, targets.items, false, @as(u64, 53) + @intFromEnum(kind));

        var lp = try LoadedPack.open(&p, json, adapter_dir);
        defer lp.close();

        var ss = try solospec_mod.loadSoloSpec(io, a, lp.xfm.s, adapter_dir);
        defer ss.deinit();
        try ss.bindWithMaskId(&lp.xfm, 0);
        try testing.expect(trunk_hooks.solospecTreeSupported(&lp.xfm));
        try testing.expect(!trunk_hooks.solospecOnePassSupported(&lp.xfm));

        // Direct one-pass forward is refused defensively; schedule=.one_pass falls back cleanly to two-pass.
        {
            try lp.xfm.resetCache();
            var fctx = lp.xfm.defaultCtx();
            fctx.onepass_verify_rows = 1;
            const bad = [_]i32{ 5, 0, 0 };
            const barr = mlx.mlx_array_new_data(&bad, &[_]c_int{ 1, 3 }, 2, .int32);
            defer _ = mlx.mlx_array_free(barr);
            try testing.expectError(error.PluginForwardFailed, lp.xfm.forwardWith(&fctx, barr));
        }

        var tok: Tokenizer = undefined;
        for (arms, 0..) |sp, ai| {
            try lp.xfm.resetCache();
            var serial_out: [max_tokens]u32 = undefined;
            {
                var gen = try Generator.initWithOptions(io, a, &lp.xfm, &tok, &prompt, max_tokens, sp, &.{}, .{});
                defer gen.deinit(a);
                for (&serial_out) |*out| out.* = (try gen.next(a)).?;
            }

            // Exercise schedule=.one_pass fallback to two-pass on arm 0, explicit .two_pass on arm 1.
            ss.config.schedule = if (ai == 0) .one_pass else .two_pass;
            try lp.xfm.resetCache();
            var ss_out: std.ArrayList(u32) = .empty;
            defer ss_out.deinit(a);
            var rounds: u64 = 0;
            {
                // drafter_block_size=6 keeps W <= 6 <= 8 so 4-bit affine stays in MLX's per-row qmv path.
                var gen = try Generator.initWithOptions(io, a, &lp.xfm, &tok, &prompt, max_tokens, sp, &.{}, .{
                    .solospec_enabled = true,
                    .solospec = &ss,
                    .drafter_block_size = 6,
                });
                defer gen.deinit(a);
                if (sp.seed != null) try testing.expect(gen.sampling.keyed);
                while (try gen.nextSoloSpec(a)) |res| {
                    defer a.free(res.tokens);
                    try ss_out.appendSlice(a, res.tokens);
                }
                rounds = gen.solospec_attempted;
            }
            try testing.expect(rounds > 0);
            try testing.expectEqualSlices(u32, &serial_out, ss_out.items);
        }
    }
}
