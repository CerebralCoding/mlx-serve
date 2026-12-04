//! sdk/blocks/linear/verify_qmm_nax.
//! Owns vqmm_nax_avail_cache, verifyQmmNaxAvailable, vqmm_tile_cache, verifyQmmTile, vqmm_nax_env_cache, naxLaneEnvEnabled, and 19 more.

const std = @import("std");
const env = @import("../../../env.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const KernelCfgCache = @import("../../../mlx/kernel_cache.zig").KernelCfgCache;
const verify_qmm = @import("verify_qmm.zig");
const computeNaxAvailable = @import("../../../mlx/device.zig").computeNaxAvailable;
const gpuArchitecture = @import("../../../mlx/device.zig").gpuArchitecture;
const macosProductVersion = @import("../../../mlx/device.zig").macosProductVersion;
const VqmmTile = @import("verify_qmm.zig").VqmmTile;
const cachedScalarInt = @import("verify_qmm.zig").cachedScalarInt;
const verifyQmmEnabled = @import("verify_qmm.zig").verifyQmmEnabled;
const vqmmLaneFor = @import("verify_qmm.zig").vqmmLaneFor;
const vqmmTileFrom = @import("verify_qmm.zig").vqmmTileFrom;

var vqmm_nax_avail_cache: ?bool = null;

/// M5-class NAX units present: "applegpu_g17" GPU + macOS >= 26.2.
/// diag force-gpu-family-fallback pretends the units are absent so
/// an M5 can rehearse the exact M1-M4 plain-SIMD path (QA switch, mirrored
/// from MTPLX). Cached for the process lifetime (inference-thread caller
/// discipline, same as the kernel caches).
pub fn verifyQmmNaxAvailable() bool {
    if (vqmm_nax_probe_override) |v| return v;
    if (vqmm_nax_avail_cache) |v| return v;
    const ok = computeNaxAvailable();
    vqmm_nax_avail_cache = ok;
    return ok;
}

var vqmm_tile_cache: ?VqmmTile = null;

/// The matmul2d tile this process dispatches.
pub fn verifyQmmTile() VqmmTile {
    if (vqmm_nax_probe_override) |v| return if (v) .nax else .off;
    if (vqmm_tile_cache) |v| return v;
    var arch_buf: [128]u8 = undefined;
    const arch = gpuArchitecture(&arch_buf) orelse "";
    var ver_buf: [64]u8 = undefined;
    const ver = macosProductVersion(&ver_buf) orelse "";
    const tile = vqmmTileFrom(verifyQmmNaxAvailable(), arch, ver);
    vqmm_tile_cache = tile;
    return tile;
}

/// Where the NAX tile takes over from the plain-SIMD lanes: the byte-per-value q8 tile wins already at M=7 (+6.09%
/// over the plain lane, five thermally-settled counterbalanced pairs); packed q4/q6 still lose there, so M=8.
pub fn naxMinMForBits(bits: u32) c_int {
    return if (bits == 8) 7 else 8;
}

fn naxMinM() c_int {
    return naxMinMForBits(4);
}

/// Exact NAX-dispatch predicate, pure over the runtime gates and shape. Keep
/// controller policy behind this seam so a takeover-width tweak or ineligible
/// projection geometry can never advertise a NAX cost profile while verifyQmm
/// would actually fall through to stock qmm.
pub fn verifyQmmNaxEnabledForMFrom(
    m: c_int,
    K: c_int,
    N: c_int,
    verify_on: bool,
    available: bool,
    min_m: c_int,
) bool {
    return verify_on and vqmmLaneFor(m, K, N, available, min_m) == .nax;
}

/// Runtime form of verifyQmmNaxEnabledForMFrom.
pub fn verifyQmmNaxEnabledForM(m: c_int, K: c_int, N: c_int) bool {
    return verifyQmmNaxEnabledForMFrom(
        m,
        K,
        N,
        verifyQmmEnabled(),
        verifyQmmNaxAvailable(),
        naxMinM(),
    );
}

pub const VQMM_NAX_HEADER: [:0]const u8 = kernelSource("kernels/linear/vqmm_nax_header.metal");

/// NAX verify tile (derived from MTPLX's nax_verify.py, Apache-2.0): NSGC (4 for N >= 2048, else 8) simdgroups each
/// own K/NSGC, staging dequantized BK=32 x BN=32 tiles in unioned smem for matmul2d (BMT x 32 x 32, fp32 accumulate),
/// reading/writing MREAL rows directly when `x` is >= 4 KB. T/BITS/GS/KCONST/BMT/MREAL/NSGC are template args.
pub const VQMM_NAX_SOURCE: [:0]const u8 = kernelSource("kernels/linear/vqmm_nax.metal");

var vqmm_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// ONLY call where `verifyQmmTile()` is live — see the never-build rule.
fn getVerifyQmmNaxKernel() !mlx.mlx_fast_metal_kernel {
    if (vqmm_nax_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "w_q", "scales", "biases", "N_size" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "mlxserve_vqmm_nax_m16",
        in_vec,
        out_vec,
        VQMM_NAX_SOURCE,
        VQMM_NAX_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    vqmm_nax_kernel = kernel;
    return kernel;
}

/// The M-padding half of the NAX host contract, split out so it can be
/// exercised hermetically on non-M5 machines (the scaffolding test wraps
/// it around STOCK qmm — zero pad rows must produce zero output rows):
/// collapse the caller's leading shape to [m, K] (mirrors MTPLX's
/// x.reshape(m, k) so row padding is well-defined for every batch shape),
/// then zero-pad the row axis to the tile's row height. Owned handle.
pub fn naxPadRows(s: mlx.mlx_stream, x: mlx.mlx_array, m: c_int, tile: c_int, K: c_int, xd: mlx.mlx_dtype) !mlx.mlx_array {
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    const x2_shape = [_]c_int{ m, K };
    try mlx.check(mlx.mlx_reshape(&x2, x, &x2_shape, 2, s));
    var x16 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(x16);
    if (m < tile) {
        var zero = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(zero);
        const zdims = [_]c_int{};
        try mlx.check(mlx.mlx_zeros(&zero, &zdims, 0, xd, s));
        const pad_axes = [_]c_int{0};
        const pad_low = [_]c_int{0};
        const pad_high = [_]c_int{tile - m};
        try mlx.check(mlx.mlx_pad(&x16, x2, &pad_axes, 1, &pad_low, 1, &pad_high, 1, zero, "constant", s));
    } else {
        try mlx.check(mlx.mlx_array_set(&x16, x2));
    }
    return x16;
}

/// The slice-back half: first m rows of the [tile, N] output (pad rows
/// dropped). Owned handle.
pub fn naxSliceRows(s: mlx.mlx_stream, y16: mlx.mlx_array, m: c_int, tile: c_int, N: c_int) !mlx.mlx_array {
    var ym = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ym);
    if (m < tile) {
        const start = [_]c_int{ 0, 0 };
        const stop = [_]c_int{ m, N };
        const strides = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_slice(&ym, y16, &start, 2, &stop, 2, &strides, 2, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&ym, y16));
    }
    return ym;
}

const VqmmNaxKey = struct { m_real: c_int, tile: c_int, k: c_int, n: c_int, nsg: c_int, bits: u32, gs: u32, dtype: mlx.mlx_dtype };
var vqmm_nax_cfgs = KernelCfgCache(VqmmNaxKey, 1, 64){};

/// Run the NAX tile directly over the caller's M rows (no pad/slice when `x` is >= 4 KB so MLX binds it in `device` space),
/// with BK=32 vectorized loads, unioned B_tile/partial smem, and cached launch configs.
pub fn runVerifyQmmNax(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,
    bits: u32,
    group_size: u32,
    m: c_int,
    tile: c_int,
    K: c_int,
    N: c_int,
    xd: mlx.mlx_dtype,
    xsh: []const c_int,
) !?mlx.mlx_array {
    if (!verify_qmm.vqmm_nax_engaged) {
        verify_qmm.vqmm_nax_engaged = true;
        log.info("[vqmm] NAX verify lane engaged at {d}-bit ({s} tile, {d} rows): M={d} K={d} N={d} gs={d}\n", .{ bits, @tagName(verifyQmmTile()), tile, m, K, N, group_size });
    }
    // MLX binds buffers < 4 KB in Metal `constant` address space, incompatible with `device` NAX tensors.
    const direct_io = m * K * 2 >= 4096;
    const m_real: c_int = if (direct_io) m else tile;
    const xin = if (direct_io) x else try naxPadRows(s, x, m, tile, K, xd);
    defer if (!direct_io) {
        _ = mlx.mlx_array_free(xin);
    };

    const nsg: c_int = if (N >= 2048) 4 else 8;
    const N_arr = cachedScalarInt(N);
    const key = VqmmNaxKey{ .m_real = m_real, .tile = tile, .k = K, .n = N, .nsg = nsg, .bits = bits, .gs = group_size, .dtype = xd };
    const config = if (vqmm_nax_cfgs.get(key)) |hit| hit[0] else blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const y_shape = [_]c_int{ m_real, N };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &y_shape, 2, xd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * nsg, @divExact(N, 32), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * nsg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", xd));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(group_size)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KCONST", K));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BMT", tile));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MREAL", m_real));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSGC", nsg));
        vqmm_nax_cfgs.put(key, .{cfg});
        break :blk cfg;
    };

    const inputs_arr = [_]mlx.mlx_array{ xin, w, sc, bi, N_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);

    const kernel = try getVerifyQmmNaxKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, config, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var y_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_raw);
    try mlx.check(mlx.mlx_vector_array_get(&y_raw, outputs_vec, 0));

    const ym = if (direct_io) y_raw else try naxSliceRows(s, y_raw, m, tile, N);
    defer if (!direct_io) {
        _ = mlx.mlx_array_free(ym);
    };

    var out_shape_buf: [8]c_int = undefined;
    const ndim = xsh.len;
    if (ndim > out_shape_buf.len) return error.UnsupportedShape;
    for (xsh[0 .. ndim - 1], 0..) |d, i| out_shape_buf[i] = d;
    out_shape_buf[ndim - 1] = N;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_reshape(&y, ym, out_shape_buf[0..ndim].ptr, @intCast(ndim), s));
    return y;
}

/// Test seam: force the NAX availability probe (null = real probe). Only
/// ever force FALSE on non-G17 machines — forcing true would let dispatch
/// build a kernel whose matmul2d pipeline cannot be created off M5-class
/// hardware.
pub var vqmm_nax_probe_override: ?bool = null;

// ── tests ──

/// Family-wide NAX readiness: the verify family is on and the hardware probe passes. This intentionally says nothing about a specific
/// M/K/N dispatch; controller decisions use verifyQmmNaxEnabledForM instead.
pub fn verifyQmmNaxEnabled() bool {
    return verifyQmmEnabled() and verifyQmmNaxAvailable();
}

// Bar: `direct_io` with `m < tile` (`MREAL != BMT`) and `N >= 2048` (`NSGC = 4`) matches MLX's `quantized_matmul`
// within bf16 rounding, exercising `A.slice(k0, 0)` and the 4-SG wide-N path.
test "vqmm_nax: direct_io partial-tile (MREAL < BMT) and NSG=4 (N >= 2048) match MLX qmm" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !verifyQmmNaxAvailable()) return error.SkipZigTest;
    const ops = @import("../../../mlx/ops.zig");
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    var g = ops.Graph.init(a, s);
    defer g.deinit();

    var prng = std.Random.DefaultPrng.init(0x9a16);
    const rng = prng.random();
    const M: c_int = 10; // M * K * 2 = 10240 >= 4096 (direct_io) and M < 16 (MREAL != BMT)
    const K: c_int = 512;
    const N: c_int = 2048; // >= 2048 -> NSGC = 4

    const x_buf = try a.alloc(f32, @intCast(M * K));
    defer a.free(x_buf);
    const w_buf = try a.alloc(f32, @intCast(N * K));
    defer a.free(w_buf);
    for (x_buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    for (w_buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.1;

    const x = try g.astype(try g.fromSlice(f32, x_buf, &.{ 1, M, K }), .bfloat16);
    const w_dense = try g.astype(try g.fromSlice(f32, w_buf, &.{ N, K }), .bfloat16);
    var parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    try mlx.check(mlx.mlx_quantize(&parts, w_dense, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(4), "affine", .{}, s));
    var wq = mlx.mlx_array_new();
    var sc = mlx.mlx_array_new();
    var bi = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&wq, parts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&sc, parts, 1));
    try mlx.check(mlx.mlx_vector_array_get(&bi, parts, 2));
    const wq_g = try g.adopt(wq);
    const sc_g = try g.adopt(sc);
    const bi_g = try g.adopt(bi);
    try ops.evalMany(&.{ x, wq_g, sc_g, bi_g });

    const want = try g.astype(try g.qmm(x, wq_g, sc_g, bi_g, 64, 4), .float32);
    const got_raw = (try runVerifyQmmNax(s, x, wq_g, sc_g, bi_g, 4, 64, M, 16, K, N, .bfloat16, &.{ 1, M, K })) orelse return error.TestUnexpectedResult;
    const got = try g.astype(try g.adopt(got_raw), .float32);
    try ops.evalMany(&.{ want, got });

    const wp = mlx.mlx_array_data_float32(want).?[0..@intCast(M * N)];
    const gp = mlx.mlx_array_data_float32(got).?[0..@intCast(M * N)];
    var max_diff: f32 = 0;
    for (wp, gp) |w, y| max_diff = @max(max_diff, @abs(w - y));
    try std.testing.expect(max_diff <= 0.15);
}

