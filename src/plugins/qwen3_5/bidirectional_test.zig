//! `Forward.bidirectional` on the qwen3_5 trunk: a prompt from an empty cache whose gated-attention layers read every
//! row; the GatedDeltaNet layers stay causal, so only the attention layers carry a late token back to row 0.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const sdk = @import("../../sdk/root.zig");
const trunk_mod = @import("../../sdk/bases/trunk.zig");
const qwen3_5 = @import("plugin.zig");

const testing = std.testing;

fn rowZero(a: std.mem.Allocator, trunk: *trunk_mod.Trunk, ids: []const u32, bidirectional: bool) ![]f32 {
    var cache = try trunk_mod.Cache.init(a, trunk.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const shape = [_]c_int{ 1, @intCast(ids.len) };
    const arr = mlx.mlx_array_new_data(ids.ptr, &shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(arr);
    const h = try trunk.forward(&cache, arr, .{ .bidirectional = bidirectional });
    defer _ = mlx.mlx_array_free(h);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, h, .float32, trunk.s));
    try mlx.check(mlx.mlx_array_eval(f));
    const data = mlx.mlx_array_data_float32(f) orelse return error.MlxError;
    return a.dupe(f32, data[0..sdk.tiny_qwen35.hidden]);
}

// Bar: a changed last token leaves row 0 bit-equal causally and moves it bidirectionally, at the fused-SDPA row
// count and below it; a continuation is refused.
test "qwen3_5 bidirectional: a late token reaches row 0 only when the prompt is read both ways" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var t = sdk.tensors.Tensors.init(arena.allocator(), 91);
    try sdk.tiny_qwen35.weights(&t);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = sdk.tiny_qwen35.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try t.bytes() });
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var trunk = try trunk_mod.Trunk.parse(io, a, dir, &.{&qwen3_5.table}, "{}");
    var loaded = false;
    defer trunk.close(loaded);
    try trunk.load(io, a, dir, mlx.gpuStream(), null);
    loaded = true;

    for ([_]usize{ 16, 5 }) |n| {
        var base: [16]u32 = undefined;
        for (base[0..n], 0..) |*x, i| x.* = @intCast(40 + 7 * i);
        var late = base;
        late[n - 1] += 1;
        const causal_a = try rowZero(a, &trunk, base[0..n], false);
        defer a.free(causal_a);
        const causal_b = try rowZero(a, &trunk, late[0..n], false);
        defer a.free(causal_b);
        try testing.expectEqualSlices(f32, causal_a, causal_b);
        const both_a = try rowZero(a, &trunk, base[0..n], true);
        defer a.free(both_a);
        const both_b = try rowZero(a, &trunk, late[0..n], true);
        defer a.free(both_b);
        try testing.expect(!std.mem.eql(f32, both_a, both_b));
    }

    // A continuation past position 0 cannot be read both ways: refused (`BidirectionalNeedsWholePrompt`), not run causally.
    var cache = try trunk_mod.Cache.init(a, trunk.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const ids = [_]u32{ 40, 47, 54 };
    const shape = [_]c_int{ 1, 3 };
    const arr = mlx.mlx_array_new_data(&ids, &shape, 2, .uint32);
    defer _ = mlx.mlx_array_free(arr);
    const h = try trunk.forward(&cache, arr, .{});
    _ = mlx.mlx_array_free(h);
    try testing.expectError(error.TrunkForwardFailed, trunk.forward(&cache, arr, .{ .bidirectional = true }));
}

// Bar: a bidirectional verify block after a cached prefix attends both ways inside the block (late token moves row 0),
// while a causal verify block at the same position does not.
test "qwen3_5 bidirectional: verify block after cached prefix attends both ways inside block" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const abi = @import("../../abi/plugin.zig");
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var t = sdk.tensors.Tensors.init(arena.allocator(), 97);
    try sdk.tiny_qwen35.weights(&t);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = sdk.tiny_qwen35.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try t.bytes() });
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var trunk = try trunk_mod.Trunk.parse(io, a, dir, &.{&qwen3_5.table}, "{}");
    var loaded = false;
    defer trunk.close(loaded);
    try trunk.load(io, a, dir, mlx.gpuStream(), null);
    loaded = true;

    const runBlock = struct {
        fn f(al: std.mem.Allocator, tr: *trunk_mod.Trunk, block: []const u32, bidirectional: bool) ![]f32 {
            const Ops = @import("../../sdk/kv/cache_ops.zig").For(@import("../../sdk/kv/cache_ops.zig").Entry);
            var cache = try trunk_mod.Cache.init(al, tr.parsed.shell.num_hidden_layers);
            defer cache.deinit();
            // Prefill a 3-token prefix first so block runs at pos == 3 > 0.
            const pfx = [_]u32{ 11, 17, 23 };
            const psh = [_]c_int{ 1, 3 };
            const parr = mlx.mlx_array_new_data(&pfx, &psh, 2, .uint32);
            defer _ = mlx.mlx_array_free(parr);
            const ph = try tr.forward(&cache, parr, .{});
            _ = mlx.mlx_array_free(ph);

            const bsh = [_]c_int{ 1, @intCast(block.len) };
            const barr = mlx.mlx_array_new_data(block.ptr, &bsh, 2, .uint32);
            defer _ = mlx.mlx_array_free(barr);
            cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
            const handles = [_]abi.Handle{cache.slot.handle()};
            const slot_ids = [_]u32{cache.id};
            const pos = [_]u32{3};
            const fw: abi.Forward = .{
                .mode = .verify,
                .logits = .none,
                .want_hidden = true,
                .rows = @intCast(block.len),
                .tokens = .{},
                .ids = .{ .ctx = barr.ctx },
                .slots = .of(&slot_ids),
                .positions = .of(&pos),
                .caches = .of(&handles),
                .cache_ops = &Ops.ops,
                .bidirectional = bidirectional,
            };
            var out: abi.ForwardOut = .{};
            const v = tr.table.forward(tr.model, &fw, &out);
            if (!v.isOk()) return error.TrunkForwardFailed;
            const h: mlx.mlx_array = .{ .ctx = out.hidden.ctx };
            defer _ = mlx.mlx_array_free(h);
            var f32h = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f32h);
            try mlx.check(mlx.mlx_astype(&f32h, h, .float32, tr.s));
            try mlx.check(mlx.mlx_array_eval(f32h));
            const data = mlx.mlx_array_data_float32(f32h) orelse return error.MlxError;
            return al.dupe(f32, data[0..sdk.tiny_qwen35.hidden]);
        }
    }.f;

    const base = [_]u32{ 31, 37, 41, 43, 47 };
    var late = base;
    late[4] += 1;

    const causal_a = try runBlock(a, &trunk, &base, false);
    defer a.free(causal_a);
    const causal_b = try runBlock(a, &trunk, &late, false);
    defer a.free(causal_b);
    try testing.expectEqualSlices(f32, causal_a, causal_b);

    const both_a = try runBlock(a, &trunk, &base, true);
    defer a.free(both_a);
    const both_b = try runBlock(a, &trunk, &late, true);
    defer a.free(both_b);
    try testing.expect(!std.mem.eql(f32, both_a, both_b));
}

// Bar: SoloSpec two-pass decode at block_size=32 (W=32 verify tree on NAX, W=16 off NAX) produces
// token-for-token identical output to serial decode under both greedy and keyed-sampled decoding.
test "qwen3_5 bidirectional: SoloSpec W=32 verify tree matches serial greedy and keyed-sampled token-for-token" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const abi = @import("../../abi/plugin.zig");
    const fixture = @import("../../sdk/bases/proof/fixture.zig");
    const pack = @import("../../sdk/bases/proof/qwen35_pack.zig");
    const model = @import("../../sdk/config/model.zig");
    const driver = @import("../../engines/mlx/plugin/driver.zig");
    const plugin_config = @import("../../engines/mlx/plugin/config.zig");
    const lora = @import("../../sdk/weights/lora.zig");
    const solospec_mod = @import("../../engines/mlx/spec/solospec/solospec.zig");
    const Generator = @import("../../engines/mlx/generate/generator.zig").Generator;
    const Tokenizer = @import("../../sdk/tokenizer/tokenizer.zig").Tokenizer;
    const SamplingParams = @import("../../engines/mlx/sampling/params.zig").SamplingParams;

    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var adir = testing.tmpDir(.{});
    defer adir.cleanup();
    var abuf: [512]u8 = undefined;
    const adapter_dir = abuf[0..try adir.dir.realPath(io, &abuf)];
    defer lora.clearDraftAdapter();

    // Write a small PEFT-style LoRA adapter targeting mlp.down_proj on all 4 layers (in=512, out=256).
    {
        const r: c_int = 4;
        var prng = std.Random.DefaultPrng.init(0x5010_3232);
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        var keys: std.ArrayList([:0]u8) = .empty;
        defer {
            for (keys.items) |k| a.free(k);
            keys.deinit(a);
        }
        for (0..4) |layer| {
            for ([_][2]c_int{ .{ 512, r }, .{ r, 256 } }, [_][]const u8{ "lora_a", "lora_b" }) |sh, suf| {
                const buf = try a.alloc(f32, @intCast(sh[0] * sh[1]));
                defer a.free(buf);
                for (buf) |*v| v.* = prng.random().floatNorm(f32) * 0.05;
                const arr = mlx.mlx_array_new_data(buf.ptr, &sh, 2, .float32);
                defer _ = mlx.mlx_array_free(arr);
                const key = try std.fmt.allocPrintSentinel(a, "language_model.model.layers.{d}.mlp.down_proj.{s}", .{ layer, suf }, 0);
                try keys.append(a, key);
                try mlx.check(mlx.mlx_map_string_to_array_insert(map, key.ptr, arr));
            }
        }
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        const file = try std.fmt.allocPrintSentinel(a, "{s}/adapters.safetensors", .{adapter_dir}, 0);
        defer a.free(file);
        try mlx.check(mlx.mlx_save_safetensors(file.ptr, map, meta));
        const cfg_path = try std.fmt.allocPrint(a, "{s}/adapter_config.json", .{adapter_dir});
        defer a.free(cfg_path);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = "{\"fine_tune_type\":\"lora\",\"lora_parameters\":{\"rank\":4,\"scale\":2.0}}" });
    }

    var pk = fixture.Pack.init(0x5e32);
    defer pk.deinit();
    try pack.writePack(&pk, false, true, 8);
    var mtmp = testing.tmpDir(.{});
    defer mtmp.cleanup();
    var mbuf: [512]u8 = undefined;
    const mdir = mbuf[0..try mtmp.dir.realPath(io, &mbuf)];
    try pk.save(mdir);

    lora.setDraftAdapter(mdir, solospec_mod.SOLOSPEC_ADAPTER_ID, adapter_dir);
    const json = pack.config(false, true, 8);
    const b = try a.create(plugin_config.Binding);
    b.* = .{ .table = &qwen3_5.table };
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const pd = mem.packDir();
    try testing.expect(qwen3_5.table.parse(&pd, abi.Str.of(json), .{}, null, false, &b.parsed).isOk());
    var cfg = try model.parseConfigFromJson(a, json);
    cfg.plugin = b;
    defer cfg.deinit(a);
    var xfm = try driver.load(io, a, &cfg, mdir, fixture.stream());
    defer xfm.deinit();
    lora.clearDraftAdapter();

    var ss = try solospec_mod.loadSoloSpec(io, a, xfm.s, adapter_dir);
    defer ss.deinit();
    try ss.bindWithMaskId(&xfm, 0);
    _ = try xfm.tileLaneWeights();

    const prompt = [_]u32{ 5, 9, 13, 17, 21, 25, 29, 33 };
    const max_toks: u32 = 40;
    var tok: Tokenizer = undefined;

    // 1. Greedy W=32 verify tree vs serial decode.
    try xfm.resetCache();
    var serial_g: [max_toks]u32 = undefined;
    {
        var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, max_toks, .{ .temperature = 0.0 }, &.{}, .{});
        defer gen.deinit(a);
        for (&serial_g) |*out| out.* = (try gen.next(a)).?;
    }
    try xfm.resetCache();
    var ss_g: std.ArrayList(u32) = .empty;
    defer ss_g.deinit(a);
    var rounds_g: u64 = 0;
    {
        var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, max_toks, .{ .temperature = 0.0 }, &.{}, .{
            .solospec_enabled = true,
            .solospec = &ss,
            .drafter_block_size = 32,
        });
        defer gen.deinit(a);
        while (try gen.nextSoloSpec(a)) |res| {
            defer a.free(res.tokens);
            try ss_g.appendSlice(a, res.tokens);
        }
        rounds_g = gen.solospec_attempted;
    }
    try testing.expect(rounds_g > 0);
    try testing.expectEqualSlices(u32, &serial_g, ss_g.items);

    // 2. Keyed-sampled W=32 verify tree vs serial decode.
    const sp_sampled: SamplingParams = .{
        .temperature = 0.8,
        .top_p = 0.95,
        .seed = 42,
    };
    try xfm.resetCache();
    var serial_s: [max_toks]u32 = undefined;
    {
        var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, max_toks, sp_sampled, &.{}, .{});
        defer gen.deinit(a);
        for (&serial_s) |*out| out.* = (try gen.next(a)).?;
    }
    try xfm.resetCache();
    var ss_s: std.ArrayList(u32) = .empty;
    defer ss_s.deinit(a);
    var rounds_s: u64 = 0;
    {
        var gen = try Generator.initWithOptions(io, a, &xfm, &tok, &prompt, max_toks, sp_sampled, &.{}, .{
            .solospec_enabled = true,
            .solospec = &ss,
            .drafter_block_size = 32,
        });
        defer gen.deinit(a);
        try testing.expect(gen.sampling.keyed);
        while (try gen.nextSoloSpec(a)) |res| {
            defer a.free(res.tokens);
            try ss_s.appendSlice(a, res.tokens);
        }
        rounds_s = gen.solospec_attempted;
    }
    try testing.expect(rounds_s > 0);
    try testing.expectEqualSlices(u32, &serial_s, ss_s.items);
}
