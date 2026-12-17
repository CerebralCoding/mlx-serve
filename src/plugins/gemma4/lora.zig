//! Launch (`--lora`) and runtime-only draft (SoloSpec) LoRA adapters on a Gemma 4 pack, served unfused
//! (`lora.LaunchAttach`): each named projection gets a `lora.Ref` that `Linear.forward` adds. A joined q|k|v or
//! gate|up carries its parts' refs block-diagonal.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const bases = @import("../../sdk/bases/bases.zig");
const lora = @import("../../sdk/weights/lora.zig");
const log = @import("../../sdk/util/log.zig");
const plugin = @import("plugin.zig");

const Linear = bases.blocks.linear.Linear;
const gpa = std.heap.c_allocator;

/// Runtime-only LoRA adapter (e.g. SoloSpec), applied only when `Forward.adapter_id == id`.
pub const RuntimeAdapter = struct {
    id: u64 = 0,
    slots: []Slot = &.{},

    pub const Slot = struct { lin: *Linear, ref: lora.Ref };

    pub fn deinit(r: *RuntimeAdapter) void {
        if (r.slots.len > 0) gpa.free(r.slots);
        r.* = .{};
    }

    pub fn activate(r: *const RuntimeAdapter) void {
        for (r.slots) |sl| {
            sl.lin.lora_refs[sl.lin.lora_count] = sl.ref;
            sl.lin.lora_count += 1;
        }
    }

    pub fn deactivate(r: *const RuntimeAdapter) void {
        for (r.slots) |sl| {
            sl.lin.lora_count -= 1;
            sl.lin.lora_refs[sl.lin.lora_count] = lora.no_ref;
        }
    }
};

const Owner = struct {
    m: *plugin.Loaded,
    pub fn own(o: Owner, a: mlx.mlx_array) !void {
        try o.m.owned.list.append(gpa, a);
    }
};

/// Attach the launch's `--lora` adapter for `model_dir` to the loaded trunk `m` (a no-op when the launch names none).
pub fn attach(m: *plugin.Loaded, model_dir: []const u8) !void {
    if (!lora.launchFor(model_dir).any()) return;
    const s = m.base.s;
    var at = (try lora.LaunchAttach.open(model_dir, .gemma4, .bfloat16, s)) orelse return;
    defer at.deinit();
    try bindLayers(m, &at, null, s);
    try at.finish(model_dir);
}

/// Attach a runtime-only draft adapter (`Forward.adapter_id == da.id`) into `m.runtime_adapter` without altering
/// base `Linear.lora_count` during unadapted forwards.
pub fn attachRuntime(m: *plugin.Loaded, da: lora.DraftAdapter) !void {
    const s = m.base.s;
    var at = try lora.LaunchAttach.openPath(da.path, .gemma4, null, .bfloat16, s);
    defer at.deinit();
    var slots: std.ArrayList(RuntimeAdapter.Slot) = .empty;
    errdefer slots.deinit(gpa);
    try bindLayers(m, &at, &slots, s);
    try at.verifyAllTaken();
    m.runtime_adapter = .{ .id = da.id, .slots = try slots.toOwnedSlice(gpa) };
    log.info("[solospec] attached gemma4 runtime draft LoRA: {d} projections, scale {d}, bfloat16\n", .{ m.runtime_adapter.slots.len, at.ad.scale });
}

fn put(at: *lora.LaunchAttach, o: Owner, runtime: ?*std.ArrayList(RuntimeAdapter.Slot), l: *Linear, r: lora.Ref) !void {
    if (runtime) |list| {
        if (l.lora_count >= lora.MAX_LORAS) {
            _ = mlx.mlx_array_free(r.at);
            _ = mlx.mlx_array_free(r.bt);
            return error.TooManyLoras;
        }
        o.own(r.at) catch |e| {
            _ = mlx.mlx_array_free(r.at);
            _ = mlx.mlx_array_free(r.bt);
            return e;
        };
        o.own(r.bt) catch |e| {
            _ = mlx.mlx_array_free(r.bt);
            return e;
        };
        try list.append(gpa, .{ .lin = l, .ref = r });
        at.n += 1;
    } else {
        try at.set(o, l, r);
    }
}

fn bind(at: *lora.LaunchAttach, o: Owner, runtime: ?*std.ArrayList(RuntimeAdapter.Slot), i: usize, name: []const u8, l: *Linear) !?lora.Ref {
    if (l.w.ctx == null) return null;
    const in, const out = try lora.projDims(l);
    const r = (try at.ref(i, name, in, out, null, 0)) orelse return null;
    try put(at, o, runtime, l, r);
    return r;
}

fn refPtr(opt: *const ?lora.Ref) ?*const lora.Ref {
    return if (opt.*) |*r| r else null;
}

fn bindLayers(m: *plugin.Loaded, at: *lora.LaunchAttach, runtime: ?*std.ArrayList(RuntimeAdapter.Slot), s: mlx.mlx_stream) !void {
    const o: Owner = .{ .m = m };
    for (m.layers, 0..) |*L, i| {
        const r_q = try bind(at, o, runtime, i, "self_attn.q_proj", &L.attn.q);
        var r_k: ?lora.Ref = null;
        var r_v: ?lora.Ref = null;
        if (L.attn.kv_source == null) {
            r_k = try bind(at, o, runtime, i, "self_attn.k_proj", &L.attn.k);
            // A K=V global layer aliases `v` to `k`; mirror `k`'s refs and absorb any `v_proj` entry as a no-op.
            if (L.attn.k_eq_v) {
                if (runtime) |list| {
                    if (r_k) |rk| {
                        if (L.attn.v.lora_count >= lora.MAX_LORAS) return error.TooManyLoras;
                        try list.append(gpa, .{ .lin = &L.attn.v, .ref = rk });
                    }
                } else {
                    L.attn.v.lora_refs = L.attn.k.lora_refs;
                    L.attn.v.lora_count = L.attn.k.lora_count;
                }
                try at.skip(i, "self_attn.v_proj");
            } else {
                r_v = try bind(at, o, runtime, i, "self_attn.v_proj", &L.attn.v);
            }
        } else {
            // KV-shared layers never project k or v; accept `mlx-lm` adapter entries for them as no-ops.
            try at.skip(i, "self_attn.k_proj");
            try at.skip(i, "self_attn.v_proj");
        }
        _ = try bind(at, o, runtime, i, "self_attn.o_proj", &L.attn.o);
        if (L.attn.qkv.built()) {
            if (try lora.joinRefs(&.{ refPtr(&r_q), refPtr(&r_k), refPtr(&r_v) }, L.attn.qkv.widths[0..3], s)) |j|
                try put(at, o, runtime, &L.attn.qkv.lin, j);
        }
        const r_gate = try bind(at, o, runtime, i, "mlp.gate_proj", &L.mlp.gate);
        const r_up = try bind(at, o, runtime, i, "mlp.up_proj", &L.mlp.up);
        _ = try bind(at, o, runtime, i, "mlp.down_proj", &L.mlp.down);
        if (L.mlp.gu.built()) {
            if (try lora.joinRefs(&.{ refPtr(&r_gate), refPtr(&r_up) }, L.mlp.gu.widths[0..2], s)) |j|
                try put(at, o, runtime, &L.mlp.gu.lin, j);
        }
        if (L.ple) |*ple| {
            _ = try bind(at, o, runtime, i, "per_layer_input_gate", &ple.gate);
            _ = try bind(at, o, runtime, i, "per_layer_projection", &ple.proj);
        }
    }
}
