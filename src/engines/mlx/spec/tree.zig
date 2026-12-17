//! Draft-tree verify inputs (GDN tree table and ancestor paths).
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const transformer_mod = @import("../transformer.zig");
const gdn_decode = @import("../../../sdk/blocks/gdn/decode.zig");
const DFLASH_TREE_W = @import("dflash_tree.zig").DFLASH_TREE_W;
const MtpBatchedGraph = @import("mtp/batched_graph.zig").MtpBatchedGraph;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const AcceptParam = @import("../../../sdk/spec/mtp_acceptance.zig").Param;

/// The verify forward's inputs for a draft tree of `parents` (row 0 the root,
/// -1) at `depth`: the GDN tree table and each row's ancestor path.
pub fn specTreeFor(parents: []const i32, depth: []const i32, max_depth: i32) transformer_mod.SpecTree {
    const MAX_W = DFLASH_TREE_W;
    const w = parents.len;
    std.debug.assert(w >= 1 and w <= MAX_W);
    const maxd: usize = @intCast(max_depth + 1);
    var path: [MAX_W * MAX_W]i32 = @splat(0);
    for (0..w) |r| {
        var cur: i32 = @intCast(r);
        var d = depth[r];
        while (cur >= 0) : (d -= 1) {
            path[r * maxd + @as(usize, @intCast(d))] = cur;
            cur = parents[@intCast(cur)];
        }
    }
    const wc: c_int = @intCast(w);
    var table: [6 * MAX_W]i32 = undefined;
    gdn_decode.treeTable(parents, table[0 .. 6 * w]);
    return .{
        .parents = mlx.mlx_array_new_data(&table, &[_]c_int{6 * wc}, 1, .int32),
        .attn = .{
            .depth = mlx.mlx_array_new_data(depth.ptr, &[_]c_int{wc}, 1, .int32),
            .path = mlx.mlx_array_new_data(&path, &[_]c_int{ wc, @intCast(maxd) }, 2, .int32),
            .max_depth = max_depth,
        },
    };
}

pub const MtpGraphFn = *const fn (mlx.mlx_array, []const mlx.mlx_array, ?[]const mlx.mlx_array, u32, AcceptParam, SamplingParams, mlx.mlx_stream) anyerror!MtpBatchedGraph;

test "specTreeFor builds valid path and GDN table up to W=32" {
    const testing = std.testing;
    // Preorder 32-node tree: primary spine 0..19, side branch 0 -> 20 -> 21..25, another 2 -> 26..31.
    var parents: [DFLASH_TREE_W]i32 = undefined;
    var depth: [DFLASH_TREE_W]i32 = undefined;
    parents[0] = -1;
    depth[0] = 0;
    for (1..20) |i| {
        parents[i] = @intCast(i - 1);
        depth[i] = @intCast(i);
    }
    parents[20] = 0;
    depth[20] = 1;
    for (21..26) |i| {
        parents[i] = @intCast(i - 1);
        depth[i] = depth[i - 1] + 1;
    }
    parents[26] = 2;
    depth[26] = 3;
    for (27..DFLASH_TREE_W) |i| {
        parents[i] = @intCast(i - 1);
        depth[i] = depth[i - 1] + 1;
    }
    const max_depth: i32 = 19;
    const st = specTreeFor(&parents, &depth, max_depth);
    defer st.deinit();

    try testing.expectEqual(@as(c_int, 6 * DFLASH_TREE_W), mlx.getShape(st.parents)[0]);
    try testing.expectEqual(@as(c_int, DFLASH_TREE_W), mlx.getShape(st.attn.depth)[0]);
    const psh = mlx.getShape(st.attn.path);
    try testing.expectEqual(@as(c_int, DFLASH_TREE_W), psh[0]);
    try testing.expectEqual(@as(c_int, max_depth + 1), psh[1]);

    // Check ancestor path of row 27 (0 -> 1 -> 2 -> 26 -> 27, depth 4).
    const path_data = mlx.mlx_array_data_int32(st.attn.path) orelse return error.MlxError;
    const stride: usize = @intCast(max_depth + 1);
    const row27 = path_data[27 * stride ..][0..5];
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 26, 27 }, row27);
}
