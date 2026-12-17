//! Qwen3.5 LoopRes kernel contract: `msv_loopres_inv_rms` (per-row FP32 inverse RMS) and `msv_loopres_depth_attn`
//! (fused FP32 multi-head depth-wise attention with on-the-fly key normalization). Listed in `kernel_contract/registry.zig`.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const kc = @import("../../sdk/testing/kernel_contract/root.zig");
const lk = @import("loopres_kernels.zig");

const spec = kc.spec;
const metal = kc.metal;
const Shape = spec.Shape;

const EPS: f32 = 1e-6;
const HEADS: usize = 8;

fn elemOf(dt: mlx.mlx_dtype) spec.Elem {
    return switch (dt) {
        .float32 => .f32,
        .float16 => .f16,
        else => .bf16,
    };
}

fn fillVals(rng: std.Random, out: []f64, dt: mlx.mlx_dtype, lo: f64, hi: f64) void {
    const e = elemOf(dt);
    for (out) |*v| v.* = spec.roundTo(e, lo + (hi - lo) * rng.float(f64));
}

// ── msv_loopres_inv_rms ──────────────────────────────────────────────────────

/// Threadgroup bytes: `sg_sum[8]` (f32).
const inv_rms_launch = metal.Launch{
    .name = "msv_loopres_inv_rms",
    .inputs = &.{ "X", "EPS" },
    .outputs = &.{"OUT"},
    .source = lk.INV_RMS_SOURCE,
    .tg_bytes = 32,
    .m1 = 1024,
    .m2 = 1024,
};

const InvRms = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    x: []f64 = &.{},
    args: [2]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype) InvRms {
        return .{ .rig = metal.Rig.init(a), .launch = &inv_rms_launch, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *InvRms) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const InvRms, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.k == 0) return null;
        const rows: c_int = @intCast(shape.rows);
        var g = metal.Geometry{ .grid = .{ lk.INV_RMS_TG, rows, 1 }, .tg = .{ lk.INV_RMS_TG, 1, 1 } };
        g.out(&.{rows}, .float32);
        g.dtype("T", self.dt);
        return g;
    }

    pub fn prepare(self: *InvRms, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const d = shape.k;
        self.x = try a.alloc(f64, rows * d);
        fillVals(rng, self.x, self.dt, -2.0, 2.0);
        switch (fill) {
            .random => {},
            .nonfinite => {
                self.x[0] = std.math.nan(f64);
                if (rows > 1) self.x[1 * d] = std.math.inf(f64);
                if (rows > 2) self.x[2 * d] = -std.math.inf(f64);
                if (rows > 3 and d > 1) {
                    self.x[3 * d] = std.math.inf(f64);
                    self.x[3 * d + 1] = -std.math.inf(f64);
                }
            },
            // Exact in fp32 in any order: squares are 4096 (i%4==0) and 4 (else); overflows fp16 and drops all 4s in bf16.
            .stress => {
                for (0..rows) |r| for (0..d) |i| {
                    self.x[r * d + i] = if (i % 4 == 0) 64.0 else 2.0;
                };
            },
        }
        const rig = &self.rig;
        rig.reset();
        self.args = .{
            try rig.input(self.dt, &.{ @intCast(rows), @intCast(d) }, self.x),
            try rig.input(.float32, &.{1}, &.{@as(f64, EPS)}),
        };
        return true;
    }

    pub fn run(self: *InvRms) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const InvRms) usize {
        return self.shape.rows;
    }

    fn eval(self: *const InvRms, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const rows = self.shape.rows;
        const d = self.shape.k;
        const sq: []f64 = if (acc != null) try self.rig.a.alloc(f64, d) else &.{};
        defer if (sq.len > 0) self.rig.a.free(sq);
        for (0..rows) |r| {
            const row = self.x[r * d ..][0..d];
            const ss = if (acc) |ac| blk: {
                for (row, sq) |v, *s| s.* = v * v;
                break :blk spec.sumIn(ac, order, sq);
            } else blk: {
                var s: f64 = 0;
                for (row) |v| s += v * v;
                break :blk s;
            };
            const val = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(d)) + @as(f64, EPS));
            want[r] = val;
            if (mag) |m| m[r] = @abs(val);
        }
    }

    pub fn reference(self: *const InvRms, want: []f64, mag: []f64) !void {
        try self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const InvRms, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.eval(out, null, acc, order);
    }
};

fn invRmsDepth(s: Shape) usize {
    return (s.k + 255) / 256 + 13;
}

// ── msv_loopres_depth_attn ───────────────────────────────────────────────────

/// Threadgroup bytes: `sg_sum[4]` + `probs[128]` (f32).
const depth_attn_launch = metal.Launch{
    .name = "msv_loopres_depth_attn",
    .inputs = &.{ "Q", "V", "INV_RMS", "NK_SCALE", "K_LOOP", "REL_BIAS" },
    .outputs = &.{"OUT"},
    .source = lk.DEPTH_ATTN_SOURCE,
    .tg_bytes = 528,
    .m1 = 1024,
    .m2 = 1024,
};

const DepthAttn = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    dt: mlx.mlx_dtype,
    arena: std.heap.ArenaAllocator,
    shape: Shape = undefined,
    q: []f64 = &.{},
    v: []f64 = &.{},
    inv_rms: []f64 = &.{},
    nk_scale: []f64 = &.{},
    k_loop: []f64 = &.{},
    rel_bias: []f64 = &.{},
    args: [6]mlx.mlx_array = undefined,

    fn init(a: std.mem.Allocator, dt: mlx.mlx_dtype) DepthAttn {
        return .{ .rig = metal.Rig.init(a), .launch = &depth_attn_launch, .dt = dt, .arena = .init(a) };
    }

    pub fn deinit(self: *DepthAttn) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn geometry(self: *const DepthAttn, shape: Shape) ?metal.Geometry {
        if (shape.rows == 0 or shape.n == 0 or shape.n > @as(usize, @intCast(lk.MAX_K)) or shape.k == 0) return null;
        const rows: c_int = @intCast(shape.rows);
        const heads: c_int = @intCast(HEADS);
        const dh: c_int = @intCast(shape.k);
        var g = metal.Geometry{ .grid = .{ lk.DEPTH_ATTN_TG, rows, heads }, .tg = .{ lk.DEPTH_ATTN_TG, 1, 1 } };
        g.out(&.{ rows, heads, dh }, self.dt);
        g.dtype("T", self.dt);
        return g;
    }

    pub fn prepare(self: *DepthAttn, shape: Shape, fill: spec.Fill, seed: u64) !bool {
        if (self.geometry(shape) == null) return false;
        self.shape = shape;
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.rows;
        const k = shape.n;
        const dh = shape.k;
        self.q = try a.alloc(f64, n * HEADS * dh);
        self.v = try a.alloc(f64, k * n * HEADS * dh);
        self.inv_rms = try a.alloc(f64, k * n);
        self.nk_scale = try a.alloc(f64, HEADS * dh);
        self.k_loop = try a.alloc(f64, k * HEADS * dh);
        self.rel_bias = try a.alloc(f64, HEADS * k);

        fillVals(rng, self.q, .float32, -1.0, 1.0);
        fillVals(rng, self.v, self.dt, -1.5, 1.5);
        fillVals(rng, self.inv_rms, .float32, 0.5, 1.5);
        fillVals(rng, self.nk_scale, .float32, 0.5, 1.5);
        fillVals(rng, self.k_loop, .float32, -0.5, 0.5);
        fillVals(rng, self.rel_bias, .float32, -1.0, 1.0);

        switch (fill) {
            .random => {},
            .nonfinite => {
                // Head 0: NaN query; Head 1: +Inf bias; Head 2: -Inf bias (if K > 1); Head 3: +Inf/-Inf values.
                self.q[0] = std.math.nan(f64);
                self.rel_bias[1 * k] = std.math.inf(f64);
                if (k > 1) self.rel_bias[2 * k] = -std.math.inf(f64);
                if (k > 1) {
                    self.q[3 * dh] = 0.0;
                    self.v[0 * n * HEADS * dh + 3 * dh] = std.math.inf(f64);
                    self.v[1 * n * HEADS * dh + 3 * dh] = -std.math.inf(f64);
                }
            },
            // Exact in fp32 across all orders: source 0 dot sums (+4096, 1, -4096, 1) in 32-wide blocks (= 320 at DH=640),
            // shifting softmax weight from 0.99997 (fp32) to 1/K (fp16/bf16), beating even bf16 output rounding by >200x.
            .stress => {
                @memset(self.q, 1.0);
                @memset(self.v, 0.0);
                for (0..n * HEADS * dh) |idx| self.v[idx] = 1.0;
                @memset(self.inv_rms, 0.0);
                @memset(self.nk_scale, 1.0);
                @memset(self.k_loop, 0.0);
                @memset(self.rel_bias, 0.0);
                for (0..HEADS) |h| for (0..dh) |d| {
                    self.k_loop[h * dh + d] = switch ((d / 32) % 4) {
                        0 => 4096.0,
                        2 => -4096.0,
                        else => 1.0,
                    };
                };
            },
        }

        const rig = &self.rig;
        rig.reset();
        const nc: c_int = @intCast(n);
        const kc_i: c_int = @intCast(k);
        const hc: c_int = @intCast(HEADS);
        const dhc: c_int = @intCast(dh);
        self.args = .{
            try rig.input(.float32, &.{ nc, hc, dhc }, self.q),
            try rig.input(self.dt, &.{ kc_i, nc, hc, dhc }, self.v),
            try rig.input(.float32, &.{ kc_i, nc }, self.inv_rms),
            try rig.input(.float32, &.{ hc, dhc }, self.nk_scale),
            try rig.input(.float32, &.{ kc_i, hc, dhc }, self.k_loop),
            try rig.input(.float32, &.{ hc, kc_i }, self.rel_bias),
        };
        return true;
    }

    pub fn run(self: *DepthAttn) !void {
        try self.rig.launch(self.launch, self.geometry(self.shape).?, &self.args);
    }

    pub fn count(self: *const DepthAttn) usize {
        return self.shape.rows * HEADS * self.shape.k;
    }

    fn eval(self: *const DepthAttn, want: []f64, mag: ?[]f64, acc: ?spec.Accum, order: spec.Order) !void {
        const n = self.shape.rows;
        const k = self.shape.n;
        const dh = self.shape.k;
        const nh_stride = HEADS * dh;
        const v_k_stride = n * nh_stride;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dh)));

        const dot_terms: []f64 = if (acc != null) try self.rig.a.alloc(f64, dh) else &.{};
        defer if (dot_terms.len > 0) self.rig.a.free(dot_terms);
        var logits: [lk.MAX_K]f64 = undefined;
        var probs: [lk.MAX_K]f64 = undefined;
        var val_terms: [lk.MAX_K]f64 = undefined;

        for (0..n) |row| for (0..HEADS) |h| {
            const row_h = row * nh_stride + h * dh;
            const h_off = h * dh;
            var m: f64 = -std.math.inf(f64);
            var max_dot_abs: f64 = 0;
            for (0..k) |j| {
                const inv = self.inv_rms[j * n + row];
                const vj_off = j * v_k_stride + row_h;
                const kl_off = j * nh_stride + h_off;
                const dot = if (acc) |ac| blk: {
                    for (0..dh) |d| {
                        const vn = self.v[vj_off + d] * inv * self.nk_scale[h_off + d];
                        dot_terms[d] = self.q[row_h + d] * (vn + self.k_loop[kl_off + d]);
                    }
                    break :blk spec.sumIn(ac, order, dot_terms);
                } else blk: {
                    var s: f64 = 0;
                    var a_s: f64 = 0;
                    for (0..dh) |d| {
                        const vn = self.v[vj_off + d] * inv * self.nk_scale[h_off + d];
                        const term = self.q[row_h + d] * (vn + self.k_loop[kl_off + d]);
                        s += term;
                        a_s += @abs(term);
                    }
                    if (a_s > max_dot_abs) max_dot_abs = a_s;
                    break :blk s;
                };
                logits[j] = dot * scale + self.rel_bias[h * k + j];
                if (j == 0 or std.math.isNan(logits[j]) or (!std.math.isNan(m) and logits[j] > m)) m = logits[j];
            }
            var sum_e: f64 = 0;
            for (0..k) |j| {
                probs[j] = @exp(logits[j] - m);
                sum_e += probs[j];
            }
            for (0..k) |j| probs[j] /= sum_e;

            for (0..dh) |d| {
                const out_val = if (acc) |ac| blk: {
                    for (0..k) |j| val_terms[j] = probs[j] * self.v[j * v_k_stride + row_h + d];
                    break :blk spec.sumIn(ac, order, val_terms[0..k]);
                } else blk: {
                    var s: f64 = 0;
                    for (0..k) |j| s += probs[j] * self.v[j * v_k_stride + row_h + d];
                    break :blk s;
                };
                want[row_h + d] = out_val;
                if (mag) |mg| {
                    var v_abs: f64 = 0;
                    var v_max: f64 = 0;
                    for (0..k) |j| {
                        const av = @abs(self.v[j * v_k_stride + row_h + d]);
                        v_abs += probs[j] * av;
                        if (av > v_max) v_max = av;
                    }
                    // Include dot-product sum magnitude propagated through softmax (sensitivity <= 1) into value mix.
                    mg[row_h + d] = v_abs + max_dot_abs * scale * v_max;
                }
            }
        };
    }

    pub fn reference(self: *const DepthAttn, want: []f64, mag: []f64) !void {
        try self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *const DepthAttn, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        try self.eval(out, null, acc, order);
    }
};

fn depthAttnDepth(s: Shape) usize {
    return (s.k + 127) / 128 + 9 + s.n;
}

pub fn register(set: *kc.Set) !void {
    const a = set.a;
    const inv_served = [_]Shape{
        .{ .rows = 1, .n = 1, .k = 5120 },
        .{ .rows = 16, .n = 1, .k = 5120 },
        .{ .rows = 64, .n = 1, .k = 5120 },
    };
    const inv_tiles = [3]spec.Tile{ .{}, .{}, .{ .size = 256, .step = 1, .min = 1 } };
    inline for (.{
        .{ mlx.mlx_dtype.bfloat16, "qwen3_5 loopres_inv_rms bf16" },
        .{ mlx.mlx_dtype.float16, "qwen3_5 loopres_inv_rms f16" },
        .{ mlx.mlx_dtype.float32, "qwen3_5 loopres_inv_rms f32" },
    }) |cfg| {
        try set.add(InvRms, .init(a, cfg[0]), .{
            .name = cfg[1],
            .accum = .f32,
            .depth = invRmsDepth,
            .ops = 6,
            .out = .f32,
            .tiles = inv_tiles,
            .served = &inv_served,
        }, null);
    }

    const da_served = [_]Shape{
        .{ .rows = 1, .n = 9, .k = 640 },
        .{ .rows = 1, .n = 17, .k = 640 },
        .{ .rows = 16, .n = 17, .k = 640 },
        .{ .rows = 1, .n = 9, .k = 1152 },
    };
    const da_tiles = [3]spec.Tile{ .{}, .{ .size = 16, .step = 1, .min = 1 }, .{ .size = 128, .step = 1, .min = 1 } };
    inline for (.{
        .{ mlx.mlx_dtype.bfloat16, spec.Elem.bf16, "qwen3_5 loopres_depth_attn bf16" },
        .{ mlx.mlx_dtype.float16, spec.Elem.f16, "qwen3_5 loopres_depth_attn f16" },
        .{ mlx.mlx_dtype.float32, spec.Elem.f32, "qwen3_5 loopres_depth_attn f32" },
    }) |cfg| {
        try set.add(DepthAttn, .init(a, cfg[0]), .{
            .name = cfg[2],
            .accum = .f32,
            .depth = depthAttnDepth,
            // Scale rsqrt, bias add, softmax exp + sum + div, weighted sum.
            .ops = 12,
            .out = cfg[1],
            .tiles = da_tiles,
            .served = &da_served,
        }, null);
    }
}

// ── tests ──

test "kernel contract qwen3_5: gates 1-4 pass" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}

test "kernel contract qwen3_5 offline: M1/M2 limits match metal-tt" {
    const offline = @import("../../sdk/testing/kernel_contract/offline.zig");
    var set = kc.Set.init(std.testing.allocator);
    defer set.deinit();
    try register(&set);
    try offline.check(std.testing.allocator, std.testing.io, set.kernels.items);
}

test "kernel contract qwen3_5: declared launches match the shipped LoopRes wrappers byte for byte" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const a = std.testing.allocator;
    inline for (.{ mlx.mlx_dtype.bfloat16, mlx.mlx_dtype.float16, mlx.mlx_dtype.float32 }) |dt| {
        {
            var t = InvRms.init(a, dt);
            defer t.deinit();
            try std.testing.expect(try t.prepare(.{ .rows = 7, .n = 1, .k = 5120 }, .random, 7));
            try t.run();
            const ours = try a.dupe(u8, t.rig.outputBytes());
            defer a.free(ours);
            const w = (try lk.invRms(t.args[0], t.args[1], t.rig.stream())) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(w);
            try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{w}), ours);
        }
        {
            var t = DepthAttn.init(a, dt);
            defer t.deinit();
            try std.testing.expect(try t.prepare(.{ .rows = 4, .n = 9, .k = 640 }, .random, 11));
            try t.run();
            const ours = try a.dupe(u8, t.rig.outputBytes());
            defer a.free(ours);
            const w = (try lk.depthAttn(t.args[0], t.args[1], t.args[2], t.args[3], t.args[4], t.args[5], t.rig.stream())) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(w);
            try std.testing.expectEqualSlices(u8, try t.rig.bytesOf(&.{w}), ours);
        }
    }
}
