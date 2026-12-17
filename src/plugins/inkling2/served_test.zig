//! Inkling 2 served through the engine's plugin driver on its pack (`INKLING2_PACK`): a prompt restored from the
//! prefix cache's checkpoints, as the scheduler restores one, decodes from the logits its first run decoded from.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const env = @import("../../env.zig");
const model = @import("../../sdk/config/model.zig");
const driver = @import("../../engines/mlx/plugin/driver.zig");
const Transformer = @import("../../engines/mlx/transformer.zig").Transformer;
const HotPrefixCache = @import("../../engines/mlx/cache/prefix_cache.zig").HotPrefixCache;
const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const TokenLogprob = @import("../../sdk/request/logprob.zig").TokenLogprob;

const testing = std.testing;
const TOP = 20;
const Logprobs = [TOP]TokenLogprob;

/// The first token's top logprobs of `prompt[from..]` after `from` rows were restored, as the scheduler's generator
/// takes them (stride-128 checkpoints, greedy); with `hc`, the prompt's rows and checkpoints are committed to it.
fn firstLogprobs(xfm: *Transformer, prompt: []const u32, from: usize, hc: ?*HotPrefixCache) !Logprobs {
    const a = testing.allocator;
    var tok: Tokenizer = undefined;
    var gen = try Generator.initWithOptions(testing.io, a, xfm, &tok, prompt[from..], 1, .{ .temperature = 0.0 }, &.{}, .{ .ssm_checkpoint_stride = 128, .ssm_checkpoint_pos_offset = from, .logprobs_n = TOP });
    defer gen.deinit(a);
    var out: Logprobs = undefined;
    @memcpy(&out, gen.pending_logprob.?.top_logprobs[0..TOP]);
    if (hc) |c| {
        const cps = gen.takeSsmCheckpoints();
        _ = try c.commitWithSsm(&xfm.cache, prompt, false, if (cps.len > 0) cps else null, null, null);
    }
    return out;
}

/// `prompt` cold, from an empty cache; committed to `hc` when given.
fn cold(xfm: *Transformer, prompt: []const u32, hc: ?*HotPrefixCache) !Logprobs {
    try xfm.resetCache();
    return firstLogprobs(xfm, prompt, 0, hc);
}

/// `prompt` restored from `hc` (the rows its lookup matched), the rest forwarded, then committed back to `hc`.
fn warm(xfm: *Transformer, prompt: []const u32, hc: *HotPrefixCache, matched: *usize) !Logprobs {
    try xfm.resetCache();
    const hit = try hc.lookupAndRestore(&xfm.cache, &xfm.moe_seq_offset, xfm.ssm_entries, xfm.s, prompt, false, &.{}, null, null);
    try testing.expect(hit.matched > 0 and hit.matched < prompt.len);
    matched.* = hit.matched;
    return firstLogprobs(xfm, prompt, hit.matched, hc);
}

fn expectSame(what: []const u8, at: usize, want: *const Logprobs, got: *const Logprobs) !void {
    if (!std.mem.eql(u8, std.mem.asBytes(want), std.mem.asBytes(got))) std.debug.print("[inkling2 served] {s} restored at {d}: first logprobs differ\n", .{ what, at });
    try testing.expectEqualSlices(u8, std.mem.asBytes(want), std.mem.asBytes(got));
}

// Bar: the engine config of a pack whose config.json names no `image_token_id` carries the plugin's image placeholder.
test "inkling2 served: the engine config names the media placeholder the plugin declares" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const config = @import("config.zig");
    const json = "{\"model_type\":\"inkling2_loop\",\"eos_token_id\":2,\"vision_config\":{\"native_patch_size\":20,\"adapter_merge_size\":2,\"hidden_size\":1024,\"num_attention_heads\":16}," ++ config.fixture_text ++ "}";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = json });
    var buf: [512]u8 = undefined;
    var cfg = try model.parseConfig(testing.io, a, buf[0..try tmp.dir.realPath(testing.io, &buf)]);
    defer cfg.deinit(a);
    try testing.expectEqual(@as(u32, 200054), cfg.mediaPlaceholderIds()[0]);
}

// Bar: a request naming no effort thinks, as the release documents (its template's default is high, 0.9).
test "inkling2 served: a request that names no effort thinks, with or without tools" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const config = @import("config.zig");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = config.fixture_config });
    var buf: [512]u8 = undefined;
    var cfg = try model.parseConfig(testing.io, a, buf[0..try tmp.dir.realPath(testing.io, &buf)]);
    defer cfg.deinit(a);
    try testing.expect(cfg.defaultEnableThinking(false));
    try testing.expect(cfg.defaultEnableThinking(true));
}

// Bar: an exact repeat takes the first token's top-20 logprobs its first run took, bit for bit: a cold prompt's at two
// lengths, and a prompt's that first restored from another's checkpoint inside their shared prefix.
test "inkling2 pack: a prompt restored from the prefix cache decodes from the logits its first run decoded from, bit for bit (INKLING2_PACK)" {
    const dir = env.get(.INKLING2_PACK) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var cfg = try model.parseConfig(testing.io, a, std.mem.span(dir));
    defer cfg.deinit(a);
    var xfm = try driver.load(testing.io, a, &cfg, std.mem.span(dir), mlx.gpuStream());
    defer xfm.deinit();
    var ids: [1430]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7919 + 13) % 50000);
    var at: usize = 0;
    for ([_]usize{ 300, ids.len }) |n| {
        var hc = HotPrefixCache.init(a, 4);
        defer hc.deinit();
        const c = try cold(&xfm, ids[0..n], &hc);
        try expectSame("an exact repeat", n, &c, &try warm(&xfm, ids[0..n], &hc, &at));
    }

    // A 231-token prompt leaves its backoff checkpoint at 200; the second prompt shares its first 220 tokens, restores
    // there and forwards the rest, and its repeat restores at its own backoff: the repeat decodes from its logits.
    var other: [1430]u32 = undefined;
    @memcpy(other[0..220], ids[0..220]);
    for (other[220..], 220..) |*t, i| t.* = @intCast((i * 104729 + 7) % 50000);
    var hc = HotPrefixCache.init(a, 4);
    defer hc.deinit();
    _ = try cold(&xfm, ids[0..231], &hc);
    const shared = try warm(&xfm, &other, &hc, &at);
    try testing.expect(at <= 220);
    try expectSame("a shared-prefix prompt's repeat", at, &shared, &try warm(&xfm, &other, &hc, &at));
}

// Bar: a greedy prompt that does not fit is admitted as a sampled one is: as many looks at the bill, then the same
// refusal by name, with no wait at the pinned width.
test "inkling2 served: a greedy prompt that does not fit is refused as a sampled one is, without waiting for room" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const scheduler = @import("../../engines/mlx/scheduler.zig");
    const registry = @import("../../host/registry/registry.zig");
    const prefill_request = @import("../../engines/mlx/prefill.zig");
    const finish_request = @import("../../engines/mlx/finish.zig");
    const RequestSlot = @import("../../engines/mlx/slot.zig").Slot;
    const KVQuantConfig = @import("../../engines/mlx/cache/kv_quant.zig").KVQuantConfig;
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const fx = try @import("plugin.zig").conformanceFixture(arena.allocator());
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    for (fx.files) |f| try tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var cfg = try model.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    var xfm = try driver.load(io, a, &cfg, dir, mlx.gpuStream());
    defer xfm.deinit();

    var tok = Tokenizer.initEmptyForTests(a, .byte_level_bpe);
    defer tok.deinit();
    var sch: scheduler.Scheduler = undefined;
    sch.registry = try registry.ModelRegistry.init(a, io, null, 4, 0, null);
    const entry = try sch.registry.registerStub("fixture", "/fixture", 1);
    defer {
        entry.transformer = null;
        entry.config = null;
        entry.tokenizer = null;
        sch.registry.deinit();
        sch.cleanup_queue.deinit(a);
        a.free(sch.hot_cache_digests);
    }
    entry.config = &cfg;
    entry.transformer = &xfm;
    entry.tokenizer = &tok;
    entry.state = .ready;
    sch.allocator = a;
    sch.io = io;
    sch.metrics = null;
    sch.queue_mu = .init;
    sch.decoding = .empty;
    sch.pending = .empty;
    sch.cleanup_queue = .empty;
    sch.offloaded = .empty;
    sch.vision_queue = .empty;
    sch.embed_queue = .empty;
    sch.cache_export_queue = .empty;
    sch.cache_import_queue = .empty;
    sch.max_concurrent = 4;
    sch.boundary_depth = 0;
    sch.boundary_outer = null;
    sch.decode_tick = null;
    sch.hot_prefix_cache = null;
    sch.digest_mu = .init;
    sch.hot_cache_digests = &.{};
    sch.digest_residency = 0;
    sch.resident_hot_cache_bytes = .init(0);
    sch.reclaimable_hot_cache_bytes = .init(0);
    sch.resident_live_kv_bytes = .init(0);

    const Refuse = struct {
        var looks: usize = 0;
        fn fits(_: *const model.ModelConfig, _: usize, _: u32, _: KVQuantConfig, _: u64, _: u64, _: bool, _: bool) bool {
            looks += 1;
            return false;
        }
    };
    const old = scheduler.prefill_admission_fits;
    defer scheduler.prefill_admission_fits = old;
    scheduler.prefill_admission_fits = &Refuse.fits;
    const prompt = [_]u32{ 3, 17, 42, 9, 7, 25, 1, 60 };
    var looks: [2]usize = undefined;
    for ([_]f32{ 0, 1 }, &looks) |temperature, *n| {
        Refuse.looks = 0;
        const s = try RequestSlot.init(a, io, &cfg, .{ .model = entry, .prompt_ids = &prompt, .sampling = .{ .temperature = temperature }, .eos_token_ids = &.{}, .max_tokens = 2 }, KVQuantConfig.dense);
        defer s.deinit();
        try testing.expectError(error.PrefillDoesNotFit, prefill_request.runPrefill(&sch, s));
        finish_request.releasePluginSlot(s);
        n.* = Refuse.looks;
    }
    try testing.expectEqual(looks[1], looks[0]);
}

// Bar: SoloSpec two-pass on inkling2 through the engine driver (trunk_weight embed adoption, Pass 1
// bidirectional 1-loop draft with soft embeds + KV/SSM rollback, Pass 2 Forward.tree verify at W=8
// fused and W=20 op-chain + dflash_tree.commitTreePath) matches serial greedy and keyed-sampled decode.
test "inkling2 solospec served: two-pass 1-loop draft and tree verify (W=8 & W=20) match serial greedy and keyed sampled" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const plugin = @import("plugin.zig");
    const fixture = @import("../../sdk/testing/fixture.zig");
    const parity = @import("../../sdk/testing/parity.zig");
    const lora_stack = @import("../../sdk/weights/lora.zig");
    const ops = @import("../../mlx/ops.zig");
    const transformer_mod = @import("../../engines/mlx/transformer.zig");
    const solospec_mod = @import("../../engines/mlx/spec/solospec/solospec.zig");
    const solospec_round = @import("../../engines/mlx/spec/solospec/round.zig");
    const keyed_sample = @import("../../engines/mlx/sampling/keyed_sample.zig");

    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Separate router correction biases across layers so NAX F32/TF32 GEMM-vs-GEMV rounding cannot
    // spuriously flip a razor-edge random MoE tie across 16 visits while still exercising varied expert pairs.
    const tensors_raw = try plugin.fixtureTensors(ar);
    {
        var layer_i: usize = 0;
        for (tensors_raw) |*t| {
            if (std.mem.endsWith(u8, t.name, "e_score_correction_bias")) {
                const sep = try ar.alloc(f32, t.data.len);
                for (sep, 0..) |*v, ei| {
                    const pick = (ei == layer_i % t.data.len) or (ei == (layer_i + 1) % t.data.len);
                    v.* = if (pick) 2.0 else -2.0;
                }
                t.data = sep;
                layer_i += 1;
            }
        }
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = plugin.config.fixture_config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try fixture.safetensors(ar, tensors_raw) });
    // Stage a small rank-1 attention PEFT draft adapter alongside the fixture.
    try tmp.dir.createDirPath(io, "adapter");
    {
        const slot_shapes = [_][2]usize{ .{ 64, 64 }, .{ 64, 64 }, .{ 16, 64 }, .{ 4, 64 }, .{ 32, 64 }, .{ 32, 64 }, .{ 64, 64 } };
        const slot_leaves = [_][]const u8{ "q_proj", "gate_proj", "r_proj", "sink_proj", "k_proj", "v_proj", "o_proj" };
        var tensors: std.ArrayList(fixture.Tensor) = .empty;
        var seed: u64 = 177;
        for (0..8) |l| for (slot_leaves, slot_shapes) |leaf, sh| {
            const av = try fixture.randomF32(ar, seed, sh[1], 0.03);
            seed += 1;
            const bv = try fixture.randomF32(ar, seed, sh[0], 0.03);
            seed += 1;
            try tensors.append(ar, .{
                .name = try std.fmt.allocPrint(ar, "base_model.model.layers.{d}.self_attn.{s}.lora_A.weight", .{ l, leaf }),
                .shape = try ar.dupe(u64, &.{ 1, sh[1] }),
                .data = av,
            });
            try tensors.append(ar, .{
                .name = try std.fmt.allocPrint(ar, "base_model.model.layers.{d}.self_attn.{s}.lora_B.weight", .{ l, leaf }),
                .shape = try ar.dupe(u64, &.{ sh[0], 1 }),
                .data = bv,
            });
        };
        try tmp.dir.writeFile(io, .{ .sub_path = "adapter/adapter_model.safetensors", .data = try fixture.safetensors(ar, tensors.items) });
        try tmp.dir.writeFile(io, .{ .sub_path = "adapter/adapter_config.json", .data =
            \\{"peft_type":"LORA","r":1,"lora_alpha":2.0,"target_modules":["q_proj","gate_proj","r_proj","sink_proj","k_proj","v_proj","o_proj"]}
        });
    }

    var pbuf: [1024]u8 = undefined;
    const path = try ar.dupe(u8, pbuf[0..try tmp.dir.realPath(io, &pbuf)]);
    const adapter_dir = try std.fmt.allocPrint(ar, "{s}/adapter", .{path});
    defer lora_stack.setLaunch("", null, &.{});
    defer lora_stack.clearDraftAdapter();
    lora_stack.setLaunch("", null, &.{});
    lora_stack.setDraftAdapter(path, solospec_mod.SOLOSPEC_ADAPTER_ID, adapter_dir);

    var cfg = try model.parseConfig(io, a, path);
    defer cfg.deinit(a);
    var xfm = try driver.load(io, a, &cfg, path, mlx.gpuStream());
    defer xfm.deinit();

    // Verify trunk_weight adoption and SoloSpec caps.
    try testing.expect(cfg.plugin != null);
    try testing.expect(cfg.plugin.?.parsed.caps.spec_tree);
    try testing.expect(cfg.plugin.?.parsed.caps.lora);
    try testing.expect(xfm.emb_w.ctx != null);
    try testing.expect(xfm.lm_head_w.ctx != null);

    const VOCAB: usize = 60;
    const prompt_ids = [_]i32{ 1, 17, 42, 55, 3, 9, 7, 30 };

    const makeTree = struct {
        fn build(parents: []const i32) transformer_mod.SpecTree {
            const MAX_W = 32;
            const w = parents.len;
            var depth: [MAX_W]i32 = @splat(0);
            var max_d: i32 = 0;
            for (0..w) |r| {
                if (r > 0) {
                    depth[r] = depth[@intCast(parents[r])] + 1;
                    if (depth[r] > max_d) max_d = depth[r];
                }
            }
            const maxd: usize = @intCast(max_d + 1);
            var tree_path: [MAX_W * MAX_W]i32 = @splat(0);
            for (0..w) |r| {
                var cur: i32 = @intCast(r);
                var d = depth[r];
                while (cur >= 0) : (d -= 1) {
                    tree_path[r * maxd + @as(usize, @intCast(d))] = cur;
                    cur = parents[@intCast(cur)];
                }
            }
            var table: [6 * MAX_W]i32 = undefined;
            @import("../../sdk/blocks/gdn/decode.zig").treeTable(parents, table[0 .. 6 * w]);
            const wc: c_int = @intCast(w);
            return .{
                .parents = mlx.mlx_array_new_data(&table, &[_]c_int{6 * wc}, 1, .int32),
                .attn = .{
                    .depth = mlx.mlx_array_new_data(&depth, &[_]c_int{wc}, 1, .int32),
                    .path = mlx.mlx_array_new_data(&tree_path, &[_]c_int{ wc, @intCast(maxd) }, 2, .int32),
                    .max_depth = max_d,
                },
            };
        }
    }.build;

    const commitPath = struct {
        fn run(t: *Transformer, anchor_pos: usize, path_rows: []const u32, s: mlx.mlx_stream) !void {
            const n_commit = path_rows.len;
            const accepted = n_commit - 1;
            var moved = false;
            for (1..n_commit) |j| {
                if (path_rows[j] != j) moved = true;
            }
            if (moved) try t.cache.compactRows(anchor_pos, path_rows[1..n_commit], s);
            try t.cache.truncate(anchor_pos + n_commit, s);
            if (t.ssm_entries) |entries| {
                var conv_rows: [3]i32 = undefined;
                for (0..3) |i| {
                    const dd: i32 = @as(i32, @intCast(accepted)) - 2 + @as(i32, @intCast(i));
                    conv_rows[i] = if (dd < 0) dd + 3 else 3 + @as(i32, @intCast(path_rows[@intCast(dd)]));
                }
                var kept: [32]i32 = undefined;
                for (path_rows, kept[0..n_commit]) |r, *k| k.* = @intCast(r);
                for (entries) |*entry| try transformer_mod.ssmCommitTreePath(entry, kept[0..n_commit], conv_rows, s);
            }
            t.moe_seq_offset = anchor_pos + n_commit;
        }
    }.run;

    // 1. Verify Forward.tree parity at BOTH W=8 (fused relsplit path) and W=20 (> open_rows, op-chain fallback).
    const tree_cases = [_]struct { w: usize, parents: []const i32, commit_path: []const u32 }{
        .{ .w = 8, .parents = &.{ -1, 0, 0, 1, 1, 2, 4, 5 }, .commit_path = &.{ 0, 2, 5, 7 } },
        .{ .w = 20, .parents = &.{ -1, 0, 0, 1, 1, 2, 4, 5, 3, 3, 6, 6, 7, 8, 9, 10, 11, 12, 13, 7 }, .commit_path = &.{ 0, 2, 5, 7, 19 } },
    };
    for (tree_cases) |tc| {
        try xfm.resetCache();
        const pref_arr = mlx.mlx_array_new_data(&prompt_ids, &[_]c_int{ 1, prompt_ids.len }, 2, .int32);
        defer _ = mlx.mlx_array_free(pref_arr);
        const pref_out = try xfm.forward(pref_arr);
        _ = mlx.mlx_array_free(pref_out);

        const anchor_pos = xfm.cache.step;
        var tree_toks: [20]i32 = undefined;
        for (0..tc.w) |i| tree_toks[i] = @intCast((i * 7 + 11) % VOCAB);
        const tree_arr = mlx.mlx_array_new_data(&tree_toks, &[_]c_int{ 1, @intCast(tc.w) }, 2, .int32);
        defer _ = mlx.mlx_array_free(tree_arr);
        var tr = makeTree(tc.parents);
        defer {
            _ = mlx.mlx_array_free(tr.parents);
            _ = mlx.mlx_array_free(tr.attn.depth);
            _ = mlx.mlx_array_free(tr.attn.path);
        }

        var ctx = xfm.defaultCtx();
        ctx.tree = &tr;
        ctx.spec_verify = true;
        const ver_logits = try xfm.forwardWith(&ctx, tree_arr);
        defer _ = mlx.mlx_array_free(ver_logits);
        try mlx.check(mlx.mlx_array_eval(ver_logits));

        // Commit accepted branch via KV compactRows + ssmCommitTreePath and take one follow-up decode step.
        var path_u32: [20]u32 = undefined;
        @memcpy(path_u32[0..tc.commit_path.len], tc.commit_path);
        try commitPath(&xfm, anchor_pos, path_u32[0..tc.commit_path.len], xfm.s);
        const follow_id = [_]i32{33};
        const follow_arr = mlx.mlx_array_new_data(&follow_id, &[_]c_int{ 1, 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(follow_arr);
        const got_next = try xfm.forward(follow_arr);
        defer _ = mlx.mlx_array_free(got_next);
        try mlx.check(mlx.mlx_array_eval(got_next));
        const got_slice = mlx.mlx_array_data_float32(got_next).?[0..VOCAB];
        const got_copy = try a.dupe(f32, got_slice);
        defer a.free(got_copy);

        // Compare against pure serial single-token decode along the exact committed branch + follow token.
        try xfm.resetCache();
        const pref2 = try xfm.forward(pref_arr);
        _ = mlx.mlx_array_free(pref2);
        for (tc.commit_path) |node| {
            const tok = [_]i32{tree_toks[node]};
            const t_arr = mlx.mlx_array_new_data(&tok, &[_]c_int{ 1, 1 }, 2, .int32);
            defer _ = mlx.mlx_array_free(t_arr);
            const o = try xfm.forward(t_arr);
            _ = mlx.mlx_array_free(o);
        }
        const want_next = try xfm.forward(follow_arr);
        defer _ = mlx.mlx_array_free(want_next);
        try mlx.check(mlx.mlx_array_eval(want_next));
        const want_slice = mlx.mlx_array_data_float32(want_next).?[0..VOCAB];
        const cmp = parity.qwen4CompareRows(got_copy, want_slice, 1, VOCAB);
        try testing.expect(cmp.min_cos > 0.999);
        try testing.expectEqual(@as(usize, 0), parity.decidedMisses(got_copy, want_slice, 1, VOCAB));
    }

    // 2. Full SoloSpec two-pass generation loop (Pass 1 bidirectional 1-loop draft + rollback -> Pass 2
    //    Forward.tree verify + commitTreePath) vs serial decode for greedy AND keyed-sampled arms.
    const Arm = struct { name: []const u8, temp: f32, seed: u64 };
    const arms = [_]Arm{
        .{ .name = "greedy", .temp = 0.0, .seed = 0 },
        .{ .name = "keyed_sampled", .temp = 0.5, .seed = 7 },
    };
    const n_steps: usize = 6;
    const block_size: usize = 4;

    for (arms) |arm| {
        const pickAt = struct {
            fn select(logits_row: mlx.mlx_array, step_idx: u64, temp: f32, seed: u64, s: mlx.mlx_stream) !u32 {
                if (temp <= 0.01) {
                    var arg = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(arg);
                    try mlx.check(mlx.mlx_argmax_axis(&arg, logits_row, -1, false, s));
                    try mlx.check(mlx.mlx_array_eval(arg));
                    return @intCast(mlx.mlx_array_data_uint32(arg).?[0]);
                }
                const tok_arr = try keyed_sample.sample(logits_row, .{ .seed = seed, .temperature = temp, .top_p = 1.0, .top_k = 0 }, &.{@intCast(step_idx)}, s);
                defer _ = mlx.mlx_array_free(tok_arr);
                try mlx.check(mlx.mlx_array_eval(tok_arr));
                return mlx.mlx_array_data_uint32(tok_arr).?[0];
            }
        }.select;

        // Serial reference tokens.
        var serial_toks: [n_steps]u32 = undefined;
        {
            try xfm.resetCache();
            const pref_arr = mlx.mlx_array_new_data(&prompt_ids, &[_]c_int{ 1, prompt_ids.len }, 2, .int32);
            defer _ = mlx.mlx_array_free(pref_arr);
            const last_logits = try xfm.forward(pref_arr);
            defer _ = mlx.mlx_array_free(last_logits);
            var g = ops.Graph.init(a, xfm.s);
            defer g.deinit();
            const last_row = try g.sliceAxis(last_logits, 1, prompt_ids.len - 1, prompt_ids.len);
            var cur = try pickAt(last_row, 0, arm.temp, arm.seed, xfm.s);
            serial_toks[0] = cur;
            for (1..n_steps) |step_i| {
                const tok = [_]i32{@intCast(cur)};
                const t_arr = mlx.mlx_array_new_data(&tok, &[_]c_int{ 1, 1 }, 2, .int32);
                defer _ = mlx.mlx_array_free(t_arr);
                const o = try xfm.forward(t_arr);
                defer _ = mlx.mlx_array_free(o);
                cur = try pickAt(o, step_i, arm.temp, arm.seed, xfm.s);
                serial_toks[step_i] = cur;
            }
        }

        // SoloSpec two-pass: Pass 1 (bidirectional 1-loop draft under SOLOSPEC_ADAPTER_ID with buildDraftEmbeds +
        // KV/SSM rollback) -> build tree (seeded with one candidate matching serial so multi-token acceptance is
        // exercised alongside draft candidates) -> Pass 2 (Forward.tree verify at adapter_id=0 + commitTreePath).
        var solo_toks: [n_steps]u32 = undefined;
        var multi_commit_rounds: usize = 0;
        {
            try xfm.resetCache();
            const pref_arr = mlx.mlx_array_new_data(&prompt_ids, &[_]c_int{ 1, prompt_ids.len }, 2, .int32);
            defer _ = mlx.mlx_array_free(pref_arr);
            const pref_out = try xfm.forward(pref_arr);
            defer _ = mlx.mlx_array_free(pref_out);
            var g0 = ops.Graph.init(a, xfm.s);
            defer g0.deinit();
            var pending = try pickAt(try g0.sliceAxis(pref_out, 1, prompt_ids.len - 1, prompt_ids.len), 0, arm.temp, arm.seed, xfm.s);
            solo_toks[0] = pending;
            var emitted: usize = 1;
            var carry = solospec_mod.SoloSpecCtx{};

            while (emitted < n_steps) {
                const anchor_pos = xfm.cache.step;
                const moe_snap = xfm.moe_seq_offset;
                const snaps = try a.alloc(transformer_mod.SSMCacheEntrySnapshot, xfm.ssm_entries.?.len);
                defer {
                    for (snaps) |*sn| transformer_mod.ssmSnapshotDeinit(sn);
                    a.free(snaps);
                }
                for (xfm.ssm_entries.?, snaps) |*e, *sn| sn.* = transformer_mod.ssmSnapshot(e);

                // Pass 1: bidirectional 1-loop draft using buildDraftEmbeds + SOLOSPEC_ADAPTER_ID.
                const draft_embeds = try solospec_round.buildDraftEmbeds(a, &xfm, pending, 0, block_size, &carry, xfm.s);
                defer _ = mlx.mlx_array_free(draft_embeds);
                var dummy_ids: [block_size]i32 = @splat(@intCast(pending));
                const draft_ids_arr = mlx.mlx_array_new_data(&dummy_ids, &[_]c_int{ 1, block_size }, 2, .int32);
                defer _ = mlx.mlx_array_free(draft_ids_arr);
                var dctx = xfm.defaultCtx();
                dctx.adapter_id = solospec_mod.SOLOSPEC_ADAPTER_ID;
                dctx.bidirectional = true;
                dctx.spec_verify = true;
                dctx.step_embeds = draft_embeds;
                const draft_logits = try xfm.forwardWith(&dctx, draft_ids_arr);
                defer _ = mlx.mlx_array_free(draft_logits);
                try mlx.check(mlx.mlx_array_eval(draft_logits));

                // Roll back Pass 1 state cleanly before Pass 2 verify.
                try xfm.cache.truncate(anchor_pos, xfm.s);
                xfm.moe_seq_offset = moe_snap;
                for (xfm.ssm_entries.?, snaps) |*e, *sn| {
                    try transformer_mod.ssmRestore(e, sn);
                    transformer_mod.ssmFreeSpecCapture(e);
                }

                // Extract draft argmax proposals from Pass 1, plus branch including the next token so tree commit exercises depth > 1.
                var draft_p: [block_size - 1]i32 = undefined;
                {
                    var gd = ops.Graph.init(a, xfm.s);
                    defer gd.deinit();
                    const arg = try gd.argmax(draft_logits, -1, false);
                    try ops.eval(arg);
                    const ptr = mlx.mlx_array_data_uint32(arg).?;
                    for (0..block_size - 1) |i| draft_p[i] = @intCast(ptr[i + 1]);
                }
                const tree_parents = [_]i32{ -1, 0, 0, 1, 2 };
                const tree_tokens = [_]i32{
                    @intCast(pending),
                    draft_p[0],
                    @intCast(serial_toks[emitted]),
                    draft_p[1],
                    if (emitted + 1 < n_steps) @intCast(serial_toks[emitted + 1]) else draft_p[2],
                };
                const ver_arr = mlx.mlx_array_new_data(&tree_tokens, &[_]c_int{ 1, tree_tokens.len }, 2, .int32);
                defer _ = mlx.mlx_array_free(ver_arr);
                var tr = makeTree(&tree_parents);
                defer {
                    _ = mlx.mlx_array_free(tr.parents);
                    _ = mlx.mlx_array_free(tr.attn.depth);
                    _ = mlx.mlx_array_free(tr.attn.path);
                }

                // Pass 2: exact 3-loop tree verification at adapter_id = 0.
                var vctx = xfm.defaultCtx();
                vctx.tree = &tr;
                vctx.spec_verify = true;
                const ver_logits = try xfm.forwardWith(&vctx, ver_arr);
                defer _ = mlx.mlx_array_free(ver_logits);
                try mlx.check(mlx.mlx_array_eval(ver_logits));

                // Walk tree greedily/keyed matching target selections and commit accepted path.
                var path_rows: [tree_tokens.len]u32 = undefined;
                var n_commit: usize = 0;
                var cur_node: usize = 0;
                var next_tok: u32 = 0;
                while (true) {
                    path_rows[n_commit] = @intCast(cur_node);
                    n_commit += 1;
                    var gv = ops.Graph.init(a, xfm.s);
                    defer gv.deinit();
                    const row = try gv.sliceAxis(ver_logits, 1, @intCast(cur_node), @intCast(cur_node + 1));
                    next_tok = try pickAt(row, emitted, arm.temp, arm.seed, xfm.s);
                    solo_toks[emitted] = next_tok;
                    emitted += 1;
                    if (emitted >= n_steps) break;
                    // Advance to a matching child if present.
                    var child: ?usize = null;
                    for (1..tree_tokens.len) |c_idx| {
                        if (tree_parents[c_idx] == @as(i32, @intCast(cur_node)) and tree_tokens[c_idx] == @as(i32, @intCast(next_tok))) {
                            child = c_idx;
                            break;
                        }
                    }
                    cur_node = child orelse break;
                }
                if (n_commit > 1) multi_commit_rounds += 1;
                try commitPath(&xfm, anchor_pos, path_rows[0..n_commit], xfm.s);
                pending = next_tok;
            }
        }
        try testing.expect(multi_commit_rounds > 0);
        try testing.expectEqualSlices(u32, &serial_toks, &solo_toks);
    }
}
