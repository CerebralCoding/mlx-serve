//! SoloSpec model: holds parsed configuration, optional LiteTree head, adapter id,
//! and tokenizer-resolved mask token id bound to a target `Transformer`.

const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const log = @import("../../../../sdk/util/log.zig");
const Tokenizer = @import("../../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Transformer = @import("../../transformer.zig").Transformer;
const config_mod = @import("config.zig");
const litetree_mod = @import("litetree.zig");

pub const SoloSpecConfig = config_mod.SoloSpecConfig;
pub const LiteTree = litetree_mod.LiteTree;
pub const SOLOSPEC_ADAPTER_ID = config_mod.SOLOSPEC_ADAPTER_ID;

pub const SoloSpecModel = struct {
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    config: SoloSpecConfig,
    adapter_id: u64 = SOLOSPEC_ADAPTER_ID,
    litetree: ?LiteTree = null,
    mask_token_id: u32 = 0,
    bound: bool = false,

    pub fn deinit(self: *SoloSpecModel) void {
        if (self.litetree) |*lt| lt.deinit();
        self.config.deinit(self.allocator);
    }

    /// Resolve mask token, validate target capabilities and hidden size, and arm
    /// row-exact / tree verify mode on `target`.
    pub fn bind(self: *SoloSpecModel, target: *Transformer, tok: *const Tokenizer) !void {
        const pb = target.config.plugin orelse {
            log.err("[solospec] target '{s}' is not served by a plugin\n", .{target.config.model_type});
            return error.SoloSpecTargetUnsupported;
        };
        if (!pb.parsed.caps.lora) {
            log.err("[solospec] target '{s}' ({s}) does not support runtime LoRA adapters\n", .{ target.config.model_type, pb.table.name.slice() });
            return error.SoloSpecTargetUnsupported;
        }
        if (target.emb_w.ctx == null) {
            log.err("[solospec] target '{s}' has no accessible embedding table\n", .{target.config.model_type});
            return error.SoloSpecTargetUnsupported;
        }
        if (self.litetree) |*lt| {
            if (lt.cfg.d_embed != target.config.hidden_size or lt.cfg.d_h != target.config.hidden_size) {
                log.err("[solospec] LiteTree hidden dims ({d}/{d}) do not match target hidden_size ({d})\n", .{
                    lt.cfg.d_embed, lt.cfg.d_h, target.config.hidden_size,
                });
                return error.SoloSpecTargetMismatch;
            }
        }
        self.mask_token_id = try resolveMaskTokenId(self.allocator, tok, self.config.mask_token, target.config.vocab_size);
        target.config.dflash_bound = true;
        self.bound = true;
    }

    pub fn bindWithMaskId(self: *SoloSpecModel, target: *Transformer, mask_token_id: u32) !void {
        if (mask_token_id >= target.config.vocab_size) return error.SoloSpecMaskOutOfRange;
        if (self.litetree) |*lt| {
            if (lt.cfg.d_embed != target.config.hidden_size or lt.cfg.d_h != target.config.hidden_size) {
                return error.SoloSpecTargetMismatch;
            }
        }
        self.mask_token_id = mask_token_id;
        target.config.dflash_bound = true;
        self.bound = true;
    }
};

pub fn resolveMaskTokenId(allocator: std.mem.Allocator, tok: *const Tokenizer, mask_str: []const u8, vocab_size: u32) !u32 {
    if (tok.specialTokenId(mask_str)) |id| {
        if (id < vocab_size) return id;
    }
    const ids = try tok.encode(allocator, mask_str);
    defer allocator.free(ids);
    if (ids.len == 1 and ids[0] < vocab_size) return ids[0];
    log.err("[solospec] mask token '{s}' did not resolve to a single vocab id\n", .{mask_str});
    return error.SoloSpecMaskTokenMissing;
}

/// Load a SoloSpec checkpoint directory (config + optional LiteTree head weights).
/// The LoRA adapter itself is loaded by the target plugin via `lora.setDraftAdapter`.
pub fn loadSoloSpec(io: std.Io, allocator: std.mem.Allocator, s: mlx.mlx_stream, dir: []const u8) !SoloSpecModel {
    var cfg = try config_mod.parseConfig(io, allocator, dir);
    errdefer cfg.deinit(allocator);

    var lt: ?LiteTree = null;
    errdefer if (lt) |*l| l.deinit();
    if (cfg.litetree) |lt_cfg| {
        const path = cfg.litetree_weights_path orelse return error.LiteTreeWeightsMissing;
        lt = try LiteTree.load(allocator, lt_cfg, path, s);
    }

    return .{
        .allocator = allocator,
        .s = s,
        .config = cfg,
        .adapter_id = SOLOSPEC_ADAPTER_ID,
        .litetree = lt,
    };
}
