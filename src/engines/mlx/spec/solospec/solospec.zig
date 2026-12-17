//! SoloSpec self-speculative decoding: two-pass and one-pass bidirectional LoRA drafting,
//! Prediction Carry, and LiteTree conditional draft-tree scoring.

const std = @import("std");
const Generator = @import("../../generate/generator.zig").Generator;
const DrafterStepResult = @import("../drafter.zig").DrafterStepResult;
const trunk_hooks = @import("../trunk_hooks.zig");

pub const config = @import("config.zig");
pub const litetree = @import("litetree.zig");
pub const model = @import("model.zig");
pub const onepass = @import("onepass.zig");
pub const round = @import("round.zig");

pub const SOLOSPEC_ADAPTER_ID = config.SOLOSPEC_ADAPTER_ID;
pub const Schedule = config.Schedule;
pub const SoloSpecConfig = config.SoloSpecConfig;
pub const LiteTreeConfig = config.LiteTreeConfig;
pub const LiteTree = litetree.LiteTree;
pub const SoloSpecModel = model.SoloSpecModel;
pub const SoloSpecCtx = round.SoloSpecCtx;
pub const OnePassCtx = onepass.OnePassCtx;

pub const probeIsSoloSpec = config.probeIsSoloSpec;
pub const loadSoloSpec = model.loadSoloSpec;
pub const nextSoloSpecOnePass = onepass.nextSoloSpecOnePass;

pub fn nextSoloSpec(self: *Generator, allocator: std.mem.Allocator) !?DrafterStepResult {
    const m = self.solospec.?;
    return switch (m.config.schedule) {
        .two_pass => round.nextSoloSpec(self, allocator),
        .one_pass => if (trunk_hooks.solospecOnePassSupported(self.xfm))
            onepass.nextSoloSpecOnePass(self, allocator)
        else
            round.nextSoloSpec(self, allocator),
    };
}

test {
    _ = config;
    _ = litetree;
    _ = model;
    _ = onepass;
    _ = round;
}
