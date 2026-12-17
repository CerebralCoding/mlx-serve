//! SoloSpec configuration and directory detection.
//!
//! A SoloSpec checkpoint directory carries a PEFT LoRA adapter (`adapter_config.json` +
//! `adapter_model.safetensors`) and optionally a LiteTree head (`litetree/config.json` +
//! `litetree/head.safetensors`) and `manifest.json`. Detection keys on the PEFT adapter
//! contract without a full model `config.json`, never on model-family names.

const std = @import("std");
const lora = @import("../../../../sdk/weights/lora.zig");
const testing = std.testing;

/// Stable non-zero `Forward.adapter_id` reserved for the SoloSpec draft LoRA.
pub const SOLOSPEC_ADAPTER_ID: u64 = 0x536f_6c6f_5370_6563;

pub const DEFAULT_BLOCK_SIZE: u32 = 16;
pub const DEFAULT_CARRY_K: u32 = 8;
pub const DEFAULT_MASK_TOKEN: []const u8 = "<|fim_pad|>";
pub const MAX_BLOCK_SIZE: u32 = 32;

/// SoloSpec execution schedule: two-pass (separate draft + verify forwards) or
/// one-pass (fused `[V verify | D draft]` forward with row-sliced LoRA).
pub const Schedule = enum(u8) { two_pass, one_pass };

pub fn parseSchedule(name: []const u8) ?Schedule {
    if (std.mem.eql(u8, name, "one_pass") or std.mem.eql(u8, name, "one-pass") or std.mem.eql(u8, name, "onepass")) return .one_pass;
    if (std.mem.eql(u8, name, "two_pass") or std.mem.eql(u8, name, "two-pass") or std.mem.eql(u8, name, "twopass")) return .two_pass;
    return null;
}

fn scheduleFromObject(obj: std.json.ObjectMap) ?Schedule {
    for ([_][]const u8{ "schedule", "solospec_schedule" }) |key| {
        if (obj.get(key)) |v| if (v == .string) if (parseSchedule(v.string)) |sc| return sc;
    }
    if (obj.get("one_pass")) |v| if (v == .bool) return if (v.bool) .one_pass else .two_pass;
    return null;
}

pub const LiteTreeConfig = struct {
    k: u32,
    d_embed: u32,
    d_h: u32,
    depth: u32,
    hid: u32,
    m_h: u32,
    r: u32,

    pub fn numSlots(self: *const LiteTreeConfig) u32 {
        return self.k + 1;
    }

    pub fn ctxDim(self: *const LiteTreeConfig) u32 {
        return 2 * self.k + 1 + self.depth;
    }

    pub fn mlpInDim(self: *const LiteTreeConfig) u32 {
        return self.ctxDim() + self.numSlots() + 1 + self.numSlots() + self.m_h;
    }
};

pub const SoloSpecConfig = struct {
    adapter_dir: []u8,
    block_size: u32 = DEFAULT_BLOCK_SIZE,
    carry_k: u32 = DEFAULT_CARRY_K,
    schedule: Schedule = .two_pass,
    mask_token: []u8,
    litetree: ?LiteTreeConfig = null,
    litetree_weights_path: ?[]u8 = null,

    pub fn deinit(self: *SoloSpecConfig, allocator: std.mem.Allocator) void {
        allocator.free(self.adapter_dir);
        allocator.free(self.mask_token);
        if (self.litetree_weights_path) |p| allocator.free(p);
    }
};

fn readSmallFile(io: std.Io, allocator: std.mem.Allocator, dir: []const u8, rel: []const u8) ![]u8 {
    const path = try std.fs.path.join(allocator, &.{ dir, rel });
    defer allocator.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 20));
}

fn fileExists(io: std.Io, allocator: std.mem.Allocator, dir: []const u8, rel: []const u8) bool {
    const path = std.fs.path.join(allocator, &.{ dir, rel }) catch return false;
    defer allocator.free(path);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

/// True iff `dir` is a SoloSpec adapter directory: resolvable LoRA weights + valid
/// `adapter_config.json`, and no full-model `config.json` declaring `model_type`.
pub fn probeIsSoloSpec(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) bool {
    if (dir.len == 0) return false;
    const weights = lora.resolveAdapterWeights(io, allocator, dir) catch return false;
    defer allocator.free(weights);
    _ = lora.peekAdapterConfig(io, allocator, weights) catch return false;

    // A full model or DFlash sidecar carries config.json with model_type; never steal those.
    if (readSmallFile(io, allocator, dir, "config.json")) |cfg_bytes| {
        defer allocator.free(cfg_bytes);
        if (std.json.parseFromSlice(std.json.Value, allocator, cfg_bytes, .{})) |doc| {
            defer doc.deinit();
            if (doc.value == .object and doc.value.object.get("model_type") != null) return false;
        } else |_| {}
    } else |_| {}
    return true;
}

fn jsonU32(val: std.json.Value) !u32 {
    return switch (val) {
        .integer => |i| std.math.cast(u32, i) orelse error.InvalidSoloSpecConfig,
        else => error.InvalidSoloSpecConfig,
    };
}

pub fn parseLiteTreeConfigJson(allocator: std.mem.Allocator, content: []const u8) !LiteTreeConfig {
    var doc = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer doc.deinit();
    if (doc.value != .object) return error.InvalidSoloSpecConfig;
    const o = doc.value.object;
    const cfg: LiteTreeConfig = .{
        .k = try jsonU32(o.get("K") orelse return error.IncompleteLiteTreeConfig),
        .d_embed = try jsonU32(o.get("d_embed") orelse return error.IncompleteLiteTreeConfig),
        .d_h = try jsonU32(o.get("d_h") orelse return error.IncompleteLiteTreeConfig),
        .depth = try jsonU32(o.get("depth") orelse return error.IncompleteLiteTreeConfig),
        .hid = try jsonU32(o.get("hid") orelse return error.IncompleteLiteTreeConfig),
        .m_h = try jsonU32(o.get("m_h") orelse return error.IncompleteLiteTreeConfig),
        .r = try jsonU32(o.get("r") orelse return error.IncompleteLiteTreeConfig),
    };
    if (cfg.k == 0 or cfg.k > 64 or cfg.depth == 0 or cfg.depth > 64 or
        cfg.d_embed == 0 or cfg.d_h == 0 or cfg.hid == 0 or cfg.m_h == 0 or cfg.r == 0)
    {
        return error.InvalidSoloSpecConfig;
    }
    return cfg;
}

pub fn parseConfig(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) !SoloSpecConfig {
    if (!probeIsSoloSpec(io, allocator, dir)) return error.NotSoloSpecDir;

    var block_size: u32 = DEFAULT_BLOCK_SIZE;
    var carry_k: u32 = DEFAULT_CARRY_K;
    var schedule: ?Schedule = null;
    var mask_token: []const u8 = DEFAULT_MASK_TOKEN;
    var mask_owned: ?[]u8 = null;
    errdefer if (mask_owned) |m| allocator.free(m);

    // Optional manifest.json overrides if present.
    if (readSmallFile(io, allocator, dir, "manifest.json")) |mf| {
        defer allocator.free(mf);
        if (std.json.parseFromSlice(std.json.Value, allocator, mf, .{})) |doc| {
            defer doc.deinit();
            if (doc.value == .object) {
                if (doc.value.object.get("block_size")) |v| {
                    if (jsonU32(v)) |bs| {
                        if (bs >= 2 and bs <= MAX_BLOCK_SIZE) block_size = bs;
                    } else |_| {}
                }
                if (doc.value.object.get("carry_k")) |v| {
                    if (jsonU32(v)) |ck| {
                        if (ck >= 1 and ck <= 32) carry_k = ck;
                    } else |_| {}
                }
                if (doc.value.object.get("mask_token")) |v| {
                    if (v == .string and v.string.len > 0) {
                        mask_owned = try allocator.dupe(u8, v.string);
                        mask_token = mask_owned.?;
                    }
                }
                if (scheduleFromObject(doc.value.object)) |sc| schedule = sc;
            }
        } else |_| {}
    } else |_| {}

    // Fall back to adapter_config.json schedule metadata when manifest.json does not name one.
    if (schedule == null) {
        if (readSmallFile(io, allocator, dir, "adapter_config.json")) |ac| {
            defer allocator.free(ac);
            if (std.json.parseFromSlice(std.json.Value, allocator, ac, .{})) |doc| {
                defer doc.deinit();
                if (doc.value == .object) {
                    if (scheduleFromObject(doc.value.object)) |sc| schedule = sc;
                }
            } else |_| {}
        } else |_| {}
    }

    var lt_cfg: ?LiteTreeConfig = null;
    var lt_weights: ?[]u8 = null;
    errdefer if (lt_weights) |p| allocator.free(p);

    if (readSmallFile(io, allocator, dir, "litetree/config.json")) |lt_json| {
        defer allocator.free(lt_json);
        lt_cfg = try parseLiteTreeConfigJson(allocator, lt_json);
        if (!fileExists(io, allocator, dir, "litetree/head.safetensors")) return error.LiteTreeWeightsMissing;
        lt_weights = try std.fs.path.join(allocator, &.{ dir, "litetree/head.safetensors" });
    } else |_| {}

    const adir = try allocator.dupe(u8, dir);
    errdefer allocator.free(adir);
    const mtok = mask_owned orelse try allocator.dupe(u8, mask_token);
    mask_owned = null;

    return .{
        .adapter_dir = adir,
        .block_size = block_size,
        .carry_k = carry_k,
        .schedule = schedule orelse .two_pass,
        .mask_token = mtok,
        .litetree = lt_cfg,
        .litetree_weights_path = lt_weights,
    };
}

// ── tests ──

test "solospec config: probeIsSoloSpec accepts PEFT LoRA dir and rejects model/dflash dirs" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    // Empty dir is not SoloSpec.
    try testing.expect(!probeIsSoloSpec(io, a, dir));

    // Adapter config + weights makes it a valid SoloSpec dir.
    try tmp.dir.writeFile(io, .{
        .sub_path = "adapter_config.json",
        .data = "{\"peft_type\":\"LORA\",\"r\":128,\"lora_alpha\":256,\"target_modules\":[\"o_proj\",\"out_proj\"]}",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_model.safetensors", .data = "stub" });
    try testing.expect(probeIsSoloSpec(io, a, dir));

    // Adding a model config.json with model_type disqualifies it (full model or DFlash).
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5\"}" });
    try testing.expect(!probeIsSoloSpec(io, a, dir));
}

test "solospec config: parseLiteTreeConfigJson validates dimensions and derived sizes" {
    const a = testing.allocator;
    const cfg = try parseLiteTreeConfigJson(a,
        \\{"K":20,"d_embed":5120,"d_h":5120,"depth":31,"hid":512,"m_h":32,"r":512}
    );
    try testing.expectEqual(@as(u32, 20), cfg.k);
    try testing.expectEqual(@as(u32, 21), cfg.numSlots());
    try testing.expectEqual(@as(u32, 72), cfg.ctxDim());
    try testing.expectEqual(@as(u32, 147), cfg.mlpInDim());

    try testing.expectError(error.IncompleteLiteTreeConfig, parseLiteTreeConfigJson(a, "{\"K\":20}"));
    try testing.expectError(error.InvalidSoloSpecConfig, parseLiteTreeConfigJson(a,
        \\{"K":0,"d_embed":5120,"d_h":5120,"depth":31,"hid":512,"m_h":32,"r":512}
    ));
}

test "solospec config: schedule detects manifest.json, adapter_config.json fallback, and defaults to two_pass" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    try tmp.dir.writeFile(io, .{ .sub_path = "adapter_model.safetensors", .data = "stub" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "adapter_config.json",
        .data = "{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"target_modules\":[\"o_proj\"]}",
    });

    // Default: two_pass.
    {
        var cfg = try parseConfig(io, a, dir);
        defer cfg.deinit(a);
        try testing.expectEqual(Schedule.two_pass, cfg.schedule);
    }
    // adapter_config.json fallback: solospec_schedule = one_pass.
    try tmp.dir.writeFile(io, .{
        .sub_path = "adapter_config.json",
        .data = "{\"peft_type\":\"LORA\",\"r\":8,\"lora_alpha\":16,\"target_modules\":[\"o_proj\"],\"solospec_schedule\":\"one_pass\"}",
    });
    {
        var cfg = try parseConfig(io, a, dir);
        defer cfg.deinit(a);
        try testing.expectEqual(Schedule.one_pass, cfg.schedule);
    }
    // manifest.json overrides adapter_config.json.
    try tmp.dir.writeFile(io, .{ .sub_path = "manifest.json", .data = "{\"schedule\":\"two_pass\"}" });
    {
        var cfg = try parseConfig(io, a, dir);
        defer cfg.deinit(a);
        try testing.expectEqual(Schedule.two_pass, cfg.schedule);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "manifest.json", .data = "{\"one_pass\":true,\"block_size\":8}" });
    {
        var cfg = try parseConfig(io, a, dir);
        defer cfg.deinit(a);
        try testing.expectEqual(Schedule.one_pass, cfg.schedule);
        try testing.expectEqual(@as(u32, 8), cfg.block_size);
    }
}
