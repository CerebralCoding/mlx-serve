//! Runtime and launch LoRA adapters for qwen4_exp: binds PEFT/mlx-lm LoRA pairs onto the trunk's
//! attention, QSA indexer, GDN, dense MLP, and MoE shared-expert projections (including joined
//! `FusedRows` groups) without modifying base weights.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const log = @import("../../sdk/util/log.zig");
const lora_sdk = @import("../../sdk/weights/lora.zig");
const Trunk = @import("trunk.zig").Trunk;
const FusedRows = @import("../../sdk/blocks/linear/fused_rows.zig").FusedRows;
const fp8_rows = @import("../../sdk/quant/fp8_rows.zig");
const mlx_gguf = @import("../../sdk/quant/gguf/root.zig");

pub const Adapter = struct {
    id: u64 = 0,
    map: std.AutoHashMapUnmanaged(usize, lora_sdk.Ref) = .empty,
    owned: std.ArrayList(mlx.mlx_array) = .empty,

    pub fn deinit(self: *Adapter, a: std.mem.Allocator) void {
        for (self.owned.items) |arr| {
            if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
        }
        self.owned.deinit(a);
        self.map.deinit(a);
        self.id = 0;
    }

    pub fn get(self: *const Adapter, w: mlx.mlx_array) ?lora_sdk.Ref {
        const ctx = w.ctx orelse return null;
        return self.map.get(@intFromPtr(ctx));
    }

    fn put(self: *Adapter, a: std.mem.Allocator, w: mlx.mlx_array, ref: lora_sdk.Ref) !void {
        const ctx = w.ctx orelse {
            _ = mlx.mlx_array_free(ref.at);
            _ = mlx.mlx_array_free(ref.bt);
            return;
        };
        errdefer {
            _ = mlx.mlx_array_free(ref.at);
            _ = mlx.mlx_array_free(ref.bt);
        }
        try self.owned.ensureUnusedCapacity(a, 2);
        try self.map.put(a, @intFromPtr(ctx), ref);
        self.owned.appendAssumeCapacity(ref.at);
        self.owned.appendAssumeCapacity(ref.bt);
    }
};

/// Apply any active base (`--lora`) and/or runtime draft (`Forward.adapter_id`) LoRA deltas onto
/// `y` (owned by caller; replaced on delta application). Zero overhead when neither is armed.
pub inline fn apply(
    base: ?*const Adapter,
    runtime: ?*const Adapter,
    y: mlx.mlx_array,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    if (base == null and runtime == null) return y;
    var refs: [2]lora_sdk.Ref = undefined;
    var n: usize = 0;
    if (base) |ad| if (ad.get(w)) |r| {
        refs[n] = r;
        n += 1;
    };
    if (runtime) |ad| if (ad.get(w)) |r| {
        refs[n] = r;
        n += 1;
    };
    if (n == 0) return y;
    const out = try lora_sdk.addTo(y, x, refs[0..n], s);
    _ = mlx.mlx_array_free(y);
    return out;
}

/// Attach the launch's `--lora` adapter for `model_dir` if configured; null when none applies.
pub fn attachLaunch(a: std.mem.Allocator, trunk: *const Trunk, model_dir: []const u8, s: mlx.mlx_stream) !?Adapter {
    const lv = lora_sdk.launchFor(model_dir);
    if (!lv.any()) return null;
    if (lv.modules.len > 0) {
        log.err("[lora] {s}: --lora-module is not served on qwen4_exp; pass the adapter as --lora\n", .{model_dir});
        return error.LoraModules;
    }
    const single = lv.single.?;
    var loaded = try attachPath(a, trunk, single.path, single.scale, 0, s);
    errdefer loaded.adapter.deinit(a);
    const meta = try std.heap.c_allocator.alloc(lora_sdk.AdapterMeta, 1);
    meta[0] = .{
        .alias = "",
        .name = try std.heap.c_allocator.dupe(u8, loaded.name),
        .scale = loaded.scale,
        .folded = false,
        .digest = loaded.digest,
    };
    lora_sdk.publishProps(model_dir, meta);
    a.free(loaded.name);
    log.info("[lora] qwen4_exp: attached {d} projections/groups, scale {d}, {s}\n", .{ loaded.adapter.map.count(), loaded.scale, @tagName(trunk.actDtype()) });
    return loaded.adapter;
}

/// Attach a runtime-only draft LoRA (SoloSpec) under `da.id`, active only when `Forward.adapter_id == da.id`.
pub fn attachDraft(a: std.mem.Allocator, trunk: *const Trunk, da: lora_sdk.DraftAdapter, s: mlx.mlx_stream) !Adapter {
    var loaded = try attachPath(a, trunk, da.path, null, da.id, s);
    defer a.free(loaded.name);
    log.info("[solospec] qwen4_exp: attached runtime draft LoRA: {d} projections/groups, scale {d}, {s}\n", .{ loaded.adapter.map.count(), loaded.scale, @tagName(trunk.actDtype()) });
    return loaded.adapter;
}

const Loaded = struct {
    adapter: Adapter,
    name: []u8,
    scale: f32,
    digest: u64,
};

fn attachPath(a: std.mem.Allocator, trunk: *const Trunk, path: []const u8, scale_override: ?f32, id: u64, s: mlx.mlx_stream) !Loaded {
    const io = std.Io.Threaded.global_single_threaded.io();
    var ad = try lora_sdk.loadPeft(io, a, path, .generic, scale_override, false);
    defer {
        a.free(ad.name);
        ad.file.deinit();
    }
    if (ad.file.entries.len == 0) return error.EmptyAdapter;
    if (ad.file.incomplete > 0) return error.IncompleteAdapter;
    for (ad.file.entries) |*e| {
        if (mlx.getShape(e.at)[1] != mlx.getShape(e.bt)[0]) return error.BadLoraShape;
    }

    const act = trunk.actDtype();
    var out: Adapter = .{ .id = id };
    errdefer out.deinit(a);

    var taken: usize = 0;
    const cfg = &trunk.config;
    const hidden = cfg.hidden_size;
    const hv_dv = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    const attn_in = cfg.num_attention_heads * cfg.head_dim;

    for (trunk.moe_layers, 0..) |*lw, i| {
        switch (lw.attn) {
            .linear => |*la| {
                if (la.combined_proj) {
                    if (findLayerEntry(&ad.file, i, "linear_attn.in_proj_qkv") != null or
                        findLayerEntry(&ad.file, i, "linear_attn.in_proj_z") != null or
                        findLayerEntry(&ad.file, i, "linear_attn.in_proj_a") != null or
                        findLayerEntry(&ad.file, i, "linear_attn.in_proj_b") != null or
                        findLayerEntry(&ad.file, i, "linear_attn.out_proj") != null)
                    {
                        return error.LoraUnsupportedLayout;
                    }
                } else {
                    const r_qkv = try bindProj(a, trunk, &ad.file, &out, &taken, i, "linear_attn.in_proj_qkv", la.qkv_w, la.qkv_s, hidden, act, s);
                    const r_z = try bindProj(a, trunk, &ad.file, &out, &taken, i, "linear_attn.in_proj_z", la.z_w, la.z_s, hidden, act, s);
                    const r_a = try bindProj(a, trunk, &ad.file, &out, &taken, i, "linear_attn.in_proj_a", la.a_w, la.a_s, hidden, act, s);
                    const r_b = try bindProj(a, trunk, &ad.file, &out, &taken, i, "linear_attn.in_proj_b", la.b_w, la.b_s, hidden, act, s);
                    _ = try bindProj(a, trunk, &ad.file, &out, &taken, i, "linear_attn.out_proj", la.out_w, la.out_s, hv_dv, act, s);
                    try bindJoined(a, &out, &la.in, &.{ refPtr(&r_qkv), refPtr(&r_z), refPtr(&r_a), refPtr(&r_b) }, s);
                    try bindJoined(a, &out, &la.in_qz, &.{ refPtr(&r_qkv), refPtr(&r_z) }, s);
                    try bindJoined(a, &out, &la.in_ab, &.{ refPtr(&r_a), refPtr(&r_b) }, s);
                }
            },
            .full => |*fa| {
                const r_q = try bindProj(a, trunk, &ad.file, &out, &taken, i, "self_attn.q_proj", fa.q_w, fa.q_s, hidden, act, s);
                const r_k = try bindProj(a, trunk, &ad.file, &out, &taken, i, "self_attn.k_proj", fa.k_w, fa.k_s, hidden, act, s);
                const r_v = try bindProj(a, trunk, &ad.file, &out, &taken, i, "self_attn.v_proj", fa.v_w, fa.v_s, hidden, act, s);
                _ = try bindProj(a, trunk, &ad.file, &out, &taken, i, "self_attn.o_proj", fa.o_w, fa.o_s, attn_in, act, s);
                if (fa.idx_qk_w.ctx != null) {
                    _ = try bindProj(a, trunk, &ad.file, &out, &taken, i, "self_attn.indexer.index_qk_proj", fa.idx_qk_w, fa.idx_qk_s, hidden, act, s);
                }
                try bindJoined(a, &out, &fa.qkv, &.{ refPtr(&r_q), refPtr(&r_k), refPtr(&r_v) }, s);
            },
        }
        switch (lw.mlp) {
            .dense => |*dw| {
                const r_gate = try bindProj(a, trunk, &ad.file, &out, &taken, i, "mlp.gate_proj", dw.gate_w, dw.gate_s, hidden, act, s);
                const r_up = try bindProj(a, trunk, &ad.file, &out, &taken, i, "mlp.up_proj", dw.up_w, dw.up_s, hidden, act, s);
                _ = try bindProj(a, trunk, &ad.file, &out, &taken, i, "mlp.down_proj", dw.down_w, dw.down_s, cfg.intermediate_size, act, s);
                try bindJoined(a, &out, &dw.gu, &.{ refPtr(&r_gate), refPtr(&r_up) }, s);
            },
            .moe => |*mw| {
                if (mw.shared_gate_w.ctx != null) {
                    const r_sg = try bindProj(a, trunk, &ad.file, &out, &taken, i, "mlp.shared_expert.gate_proj", mw.shared_gate_w, mw.shared_gate_s, hidden, act, s);
                    const r_su = try bindProj(a, trunk, &ad.file, &out, &taken, i, "mlp.shared_expert.up_proj", mw.shared_up_w, mw.shared_up_s, hidden, act, s);
                    _ = try bindProj(a, trunk, &ad.file, &out, &taken, i, "mlp.shared_expert.down_proj", mw.shared_down_w, mw.shared_down_s, cfg.shared_expert_intermediate_size, act, s);
                    try bindJoined(a, &out, &mw.shared_gu, &.{ refPtr(&r_sg), refPtr(&r_su) }, s);
                }
            },
        }
    }

    if (taken != ad.file.entries.len) {
        log.err("[lora] {s}: {d} of {d} adapter modules name no projection of this qwen4_exp pack\n", .{ ad.name, ad.file.entries.len - taken, ad.file.entries.len });
        return error.LoraUnmatched;
    }

    return .{
        .adapter = out,
        .name = try a.dupe(u8, ad.name),
        .scale = ad.scale,
        .digest = ad.digest,
    };
}

fn refPtr(opt: *const ?lora_sdk.Ref) ?*const lora_sdk.Ref {
    return if (opt.*) |*r| r else null;
}

fn findLayerEntry(file: *const lora_sdk.File, layer: usize, leaf: []const u8) ?*const lora_sdk.Entry {
    const prefixes = [_][]const u8{
        "layers.",
        "language_model.model.layers.",
        "model.language_model.layers.",
        "model.layers.",
    };
    var nb: [192]u8 = undefined;
    for (prefixes) |pfx| {
        const key = std.fmt.bufPrint(&nb, "{s}{d}.{s}", .{ pfx, layer, leaf }) catch continue;
        if (file.find(key)) |e| return e;
    }
    return null;
}

fn projDims(trunk: *const Trunk, w: mlx.mlx_array, sc: mlx.mlx_array, in_hint: u32) ![2]c_int {
    if (trunk.outsideLinear(w) != null) return error.LoraUnsupportedLayout;
    const sh = mlx.getShape(w);
    if (sh.len != 2) return error.LoraUnsupportedLayout;
    if (sc.ctx == null) return .{ sh[0], sh[1] };
    if (fp8_rows.isRowScaledFp8(w, sc)) return .{ sh[1], sh[0] };
    if (mlx_gguf.kernels.infoOf(w, sc) != null) return .{ @intCast(in_hint), sh[0] };
    const qp = trunk.quantParamsHinted(w, sc, in_hint);
    if (qp.bits == 0) return error.LoraUnsupportedLayout;
    return .{ @divExact(sh[1] * 32, @as(c_int, @intCast(qp.bits))), sh[0] };
}

fn bindProj(
    a: std.mem.Allocator,
    trunk: *const Trunk,
    file: *const lora_sdk.File,
    out: *Adapter,
    taken: *usize,
    layer: usize,
    leaf: []const u8,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    in_hint: u32,
    act: mlx.mlx_dtype,
    s: mlx.mlx_stream,
) !?lora_sdk.Ref {
    const e = findLayerEntry(file, layer, leaf) orelse return null;
    if (w.ctx == null) return error.LoraUnsupportedLayout;
    taken.* += 1;
    const dims = try projDims(trunk, w, sc, in_hint);
    const ash = mlx.getShape(e.at);
    const bsh = mlx.getShape(e.bt);
    if (ash[0] != dims[0] or bsh[1] != dims[1]) {
        log.err("[lora] layers.{d}.{s}: A {any} / B {any} do not fit [{d} -> {d}]\n", .{ layer, leaf, ash, bsh, dims[0], dims[1] });
        return error.LoraShape;
    }
    const ref = try lora_sdk.textRef(e.at, e.bt, null, 0, e.scale, act, s);
    try out.put(a, w, ref);
    return ref;
}

fn bindJoined(
    a: std.mem.Allocator,
    out: *Adapter,
    group: *const FusedRows,
    parts: []const ?*const lora_sdk.Ref,
    s: mlx.mlx_stream,
) !void {
    if (group.w.ctx == null or group.count != parts.len) return;
    if (try lora_sdk.joinRefs(parts, group.widths[0..parts.len], s)) |joined| {
        try out.put(a, group.w, joined);
    }
}
