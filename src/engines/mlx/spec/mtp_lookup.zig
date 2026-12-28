//! Prompt-lookup drafts for the MTP / DFlash / DSpark rounds.
//! Uses a cache-line-compact online Suffix Automaton (SAM) with 4 inline edges + flat open-addressed
//! spill table for exact O(L) longest-suffix matching across arbitrary repetition depths (no 8-candidate
//! blind spot), preserves `Passage` single-token rename tracking, and supports optional shadow diff
//! (`+` / ` ` line-prefixed) and JSON-escaped prompt views for code-edit and tool-call workloads.

const std = @import("std");
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;

pub const NGRAM: usize = 4;
/// Shorter context matches land too few drafts to pay for their verify.
pub const MIN_SUFFIX: u32 = 8;
/// Keeps an ordinary lookup's verify at S <= 8, inside the fused paths.
pub const MAX_DRAFT: u32 = 7;
/// S=16 verifies disproportionately slower than S=15.
pub const MAX_DRAFT_STRONG: u32 = 14;
/// A 16-token agreement already marks a quoted span; waiting for 32 spent the
/// quote's first rounds at the short cap.
pub const STRONG_SUFFIX: u32 = 16;
const SUFFIX_CAP: u32 = 64;
/// Longest copy a lookup drafts.
const MAX_COPY: usize = 16;
/// Per-draft MTP head cost, in `verifyCost` units; lookup drafts are free.
const MTP_DRAFT_COST: f32 = 0.75;
/// Boundary sentinel separating independent shadow views so matches never span across views.
pub const SHADOW_SEP: u32 = std.math.maxInt(u32);
/// Maximum trailing prompt tokens decoded for shadow diff/JSON views.
const MAX_SHADOW_TOKENS: usize = 8192;

/// Relative verify cost over `rows` positions: linear, with a step where verify
/// leaves the fused MoE rows and GDN recurSeq paths. Fitted on an M5 Ultra; the
/// gate uses it only where `Costs` has no measurement yet.
fn verifyCost(rows: u32) f32 {
    const r: f32 = @floatFromInt(rows);
    if (rows <= 8) return 11.4 + 2.6 * (r - 1);
    return 37.0 + 1.8 * (r - 9);
}

/// Fitted MTP round cost at `width` drafts, in `verifyCost` units.
fn mtpFitCost(width: u32) f32 {
    return verifyCost(width + 1) + MTP_DRAFT_COST * @as(f32, @floatFromInt(width));
}

/// Round ms measured on this machine and model (`round_cost.Table`), null until measured.
pub const Costs = struct {
    /// An MTP round at the chain's width.
    mtp_ms: ?f32 = null,
    /// A lookup round, by draft count.
    lookup_ms: [MAX_DRAFT_STRONG + 1]?f32 = @splat(null),
};

/// Accepted drafts per round, smoothed.
pub fn emaStep(ema: f32, accepted: u32) f32 {
    return 0.7 * ema + 0.3 * @as(f32, @floatFromInt(accepted));
}

/// Pulls the lookup EMA back toward its prior on MTP rounds, so lookups get retried.
pub fn driftStep(ema: f32) f32 {
    return 0.98 * ema + 0.02 * @as(f32, @floatFromInt(MAX_DRAFT));
}

pub const Match = struct {
    /// Borrowed from the index until its next lookup.
    draft: []const u32,
    /// Where the draft starts in the index (main or shadow buffer).
    start: usize = 0,
    /// Tokens the two sites agree on going back, n-gram included. `matchBest` stops counting at `SUFFIX_CAP`; a passage
    /// counts on, replaced tokens included.
    suffix: u32,
    /// True when this match comes from `shadow_toks` rather than `toks`.
    in_shadow: bool = false,
};

/// The earlier passage a reply copies, followed past a single token the reply replaces, as a rename does.
const Passage = struct {
    /// Where in the index the reply's next token is expected. Null when it copies nothing.
    at: ?usize = null,
    suffix: u32 = 0,
    in_shadow: bool = false,
    /// The last token that differed, until `SURE` after it agree: an insertion or a deletion does not get that far.
    changed: ?struct { old: u32, new: u32, agreed: u32 = 0 } = null,

    const SURE = 2;
    const Replaced = std.AutoHashMapUnmanaged(u32, u32);

    fn read(p: *const Passage, known: *const Replaced, old: u32) u32 {
        if (p.changed) |c| if (c.old == old) return c.new;
        return known.get(old) orelse old;
    }

    fn sure(p: *const Passage) bool {
        return if (p.changed) |c| c.agreed >= SURE else true;
    }

    /// The passage after the reply's token `id`.
    fn after(p: *const Passage, known: *const Replaced, toks: []const u32, id: u32) Passage {
        const at = p.at orelse return .{};
        if (at >= toks.len) return .{};
        const old = toks[at];
        if (p.in_shadow and old == SHADOW_SEP) return .{};
        var next: Passage = .{ .at = at + 1, .suffix = p.suffix + 1, .in_shadow = p.in_shadow, .changed = p.changed };
        if (p.read(known, old) == id) {
            // The new token again where it always stood says nothing: after a deletion a run of it agrees too.
            if (next.changed) |*c| c.agreed += @intFromBool(old != c.new);
        } else {
            if (!p.sure()) return .{};
            // A replaced token that comes back as it was is known at once.
            next.changed = .{ .old = old, .new = id, .agreed = if (old == id) SURE else 0 };
        }
        return next;
    }
};

/// Cache-line-compact online Suffix Automaton (SAM) with 4 inline edges per state and a flat open-addressed
/// spill map for high-degree states. Tracks `(last_pos, prev_pos)` per state so both `matchBest` and
/// `tailAgreement` (excluding the self-occurrence at the end) run in O(SUFFIX_CAP).
const Sam = struct {
    const none: u32 = std.math.maxInt(u32);
    const empty_key: u64 = std.math.maxInt(u64);

    const State = struct {
        len: u32 = 0,
        link: i32 = -1,
        last_pos: u32 = none,
        prev_pos: u32 = none,
        inline_keys: [4]u32 = @splat(none),
        inline_vals: [4]u32 = @splat(none),
        spill_head: u32 = none,
        inline_len: u8 = 0,
    };

    const SpillNode = struct {
        tok: u32,
        next: u32,
    };

    const SpillSlot = struct {
        key: u64 = empty_key,
        val: u32 = none,
    };

    states: std.ArrayList(State) = .empty,
    spill_nodes: std.ArrayList(SpillNode) = .empty,
    spill_slots: []SpillSlot = &.{},
    spill_count: usize = 0,
    last: u32 = 0,

    fn deinit(self: *Sam, a: std.mem.Allocator) void {
        self.states.deinit(a);
        self.spill_nodes.deinit(a);
        if (self.spill_slots.len > 0) a.free(self.spill_slots);
        self.* = .{};
    }

    fn ensureInit(self: *Sam, a: std.mem.Allocator) !void {
        if (self.states.items.len == 0) {
            try self.states.append(a, .{});
            self.last = 0;
        }
    }

    inline fn packKey(st: u32, tok: u32) u64 {
        return (@as(u64, st) << 32) | tok;
    }

    inline fn hashKey(k: u64) usize {
        var x = k;
        x ^= x >> 30;
        x *%= 0xbf58476d1ce4e5b9;
        x ^= x >> 27;
        x *%= 0x94d049bb133111eb;
        x ^= x >> 31;
        return @truncate(x);
    }

    fn spillGet(self: *const Sam, st: u32, tok: u32) u32 {
        if (self.spill_slots.len == 0) return none;
        const mask = self.spill_slots.len - 1;
        const k = packKey(st, tok);
        var idx = hashKey(k) & mask;
        while (true) {
            const sl = self.spill_slots[idx];
            if (sl.key == k) return sl.val;
            if (sl.key == empty_key) return none;
            idx = (idx + 1) & mask;
        }
    }

    fn spillGrow(self: *Sam, a: std.mem.Allocator) !void {
        const new_cap = if (self.spill_slots.len == 0) 64 else self.spill_slots.len * 2;
        const new_slots = try a.alloc(SpillSlot, new_cap);
        @memset(new_slots, .{});
        const mask = new_cap - 1;
        for (self.spill_slots) |sl| {
            if (sl.key == empty_key) continue;
            var idx = hashKey(sl.key) & mask;
            while (new_slots[idx].key != empty_key) idx = (idx + 1) & mask;
            new_slots[idx] = sl;
        }
        if (self.spill_slots.len > 0) a.free(self.spill_slots);
        self.spill_slots = new_slots;
    }

    fn spillPut(self: *Sam, a: std.mem.Allocator, st: u32, tok: u32, val: u32) !bool {
        if (self.spill_count * 2 >= self.spill_slots.len) try self.spillGrow(a);
        const mask = self.spill_slots.len - 1;
        const k = packKey(st, tok);
        var idx = hashKey(k) & mask;
        while (true) {
            const cur_k = self.spill_slots[idx].key;
            if (cur_k == k) {
                self.spill_slots[idx].val = val;
                return false;
            }
            if (cur_k == empty_key) {
                self.spill_slots[idx] = .{ .key = k, .val = val };
                self.spill_count += 1;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    fn getEdge(self: *const Sam, st_idx: u32, tok: u32) u32 {
        const st = &self.states.items[st_idx];
        const n: usize = st.inline_len;
        for (0..n) |i| {
            if (st.inline_keys[i] == tok) return st.inline_vals[i];
        }
        if (st.spill_head == none) return none;
        return self.spillGet(st_idx, tok);
    }

    fn setEdge(self: *Sam, a: std.mem.Allocator, st_idx: u32, tok: u32, val: u32) !void {
        const st = &self.states.items[st_idx];
        const n: usize = st.inline_len;
        for (0..n) |i| {
            if (st.inline_keys[i] == tok) {
                st.inline_vals[i] = val;
                return;
            }
        }
        if (n < 4) {
            st.inline_keys[n] = tok;
            st.inline_vals[n] = val;
            st.inline_len = @intCast(n + 1);
            return;
        }
        const inserted = try self.spillPut(a, st_idx, tok, val);
        if (inserted) {
            const node_idx: u32 = @intCast(self.spill_nodes.items.len);
            try self.spill_nodes.append(a, .{ .tok = tok, .next = self.states.items[st_idx].spill_head });
            self.states.items[st_idx].spill_head = node_idx;
        }
    }

    fn pushPos(st: *State, pos: u32) void {
        if (st.last_pos == pos) return;
        st.prev_pos = st.last_pos;
        st.last_pos = pos;
    }

    fn extendOne(self: *Sam, a: std.mem.Allocator, tok: u32, pos: u32) !void {
        try self.ensureInit(a);
        const cur: u32 = @intCast(self.states.items.len);
        const prev_len = self.states.items[self.last].len;
        try self.states.append(a, .{ .len = prev_len + 1, .link = 0, .last_pos = pos });

        var p: i32 = @intCast(self.last);
        while (p >= 0 and self.getEdge(@intCast(p), tok) == none) {
            try self.setEdge(a, @intCast(p), tok, cur);
            p = self.states.items[@intCast(p)].link;
        }

        if (p >= 0) {
            const pu: u32 = @intCast(p);
            const q = self.getEdge(pu, tok);
            if (self.states.items[pu].len + 1 == self.states.items[q].len) {
                self.states.items[cur].link = @intCast(q);
            } else {
                const clone: u32 = @intCast(self.states.items.len);
                const q_copy = self.states.items[q];
                try self.states.append(a, .{
                    .len = self.states.items[pu].len + 1,
                    .link = q_copy.link,
                    .last_pos = q_copy.last_pos,
                    .prev_pos = q_copy.prev_pos,
                    .inline_keys = q_copy.inline_keys,
                    .inline_vals = q_copy.inline_vals,
                    .inline_len = q_copy.inline_len,
                    .spill_head = none,
                });
                // Clone spilled edges of `q` into `clone`.
                var node_i = q_copy.spill_head;
                while (node_i != none) {
                    const node = self.spill_nodes.items[node_i];
                    const target = self.spillGet(q, node.tok);
                    if (target != none) {
                        const ins = try self.spillPut(a, clone, node.tok, target);
                        if (ins) {
                            const ni: u32 = @intCast(self.spill_nodes.items.len);
                            try self.spill_nodes.append(a, .{ .tok = node.tok, .next = self.states.items[clone].spill_head });
                            self.states.items[clone].spill_head = ni;
                        }
                    }
                    node_i = node.next;
                }
                while (p >= 0 and self.getEdge(@intCast(p), tok) == q) {
                    try self.setEdge(a, @intCast(p), tok, clone);
                    p = self.states.items[@intCast(p)].link;
                }
                self.states.items[q].link = @intCast(clone);
                self.states.items[cur].link = @intCast(clone);
            }
        }

        // Propagate latest occurrence up suffix links for all states of length >= NGRAM (bounded by SUFFIX_CAP).
        var anc = self.states.items[cur].link;
        var hops: u32 = 0;
        while (anc > 0 and hops < SUFFIX_CAP) : (hops += 1) {
            const st = &self.states.items[@intCast(anc)];
            if (st.len < NGRAM) break;
            pushPos(st, pos);
            anc = st.link;
        }
        self.last = cur;
    }

    /// Queries the SAM for the longest suffix (in `[NGRAM, SUFFIX_CAP]`) of `query_prefix ++ {t1}` whose
    /// continuation starts strictly before `max_end_exclusive` inside `backing`.
    fn query(
        self: *const Sam,
        backing: []const u32,
        query_prefix: []const u32,
        t1: u32,
        max_end_exclusive: usize,
        max_draft: u32,
        in_shadow: bool,
    ) ?Match {
        if (self.states.items.len <= 1 or query_prefix.len < NGRAM - 1 or max_draft == 0) return null;
        const tail_keep = @min(query_prefix.len, SUFFIX_CAP - 1);
        const tail = query_prefix[query_prefix.len - tail_keep ..];

        var cur: u32 = 0;
        var matched: u32 = 0;
        for (tail) |c| {
            while (cur != 0 and self.getEdge(cur, c) == none) {
                cur = @intCast(self.states.items[cur].link);
                matched = self.states.items[cur].len;
            }
            const nxt = self.getEdge(cur, c);
            if (nxt != none) {
                cur = nxt;
                matched += 1;
            } else {
                cur = 0;
                matched = 0;
            }
        }
        while (cur != 0 and self.getEdge(cur, t1) == none) {
            cur = @intCast(self.states.items[cur].link);
            matched = self.states.items[cur].len;
        }
        const nxt1 = self.getEdge(cur, t1);
        if (nxt1 == none) return null;
        cur = nxt1;
        matched += 1;

        var st_i: i32 = @intCast(cur);
        while (st_i > 0) {
            var st = &self.states.items[@intCast(st_i)];
            // At the SUFFIX_CAP ceiling, walk to the shallowest state still >= SUFFIX_CAP so ties pick the latest site.
            if (matched >= SUFFIX_CAP) {
                while (st.link > 0 and self.states.items[@intCast(st.link)].len >= SUFFIX_CAP) {
                    st_i = st.link;
                    st = &self.states.items[@intCast(st_i)];
                }
            }
            const eff = @min(matched, @min(st.len, SUFFIX_CAP));
            if (eff < NGRAM) break;

            const cand_pos: ?u32 = blk: {
                if (st.last_pos != none and @as(usize, st.last_pos) + 1 < max_end_exclusive) break :blk st.last_pos;
                if (st.prev_pos != none and @as(usize, st.prev_pos) + 1 < max_end_exclusive) break :blk st.prev_pos;
                break :blk null;
            };
            if (cand_pos) |pos| {
                const start: usize = @as(usize, pos) + 1;
                var end: usize = @min(start + max_draft, max_end_exclusive);
                if (in_shadow) {
                    var j = start;
                    while (j < end and backing[j] != SHADOW_SEP) : (j += 1) {}
                    end = j;
                }
                if (end > start) {
                    return .{
                        .draft = backing[start..end],
                        .start = start,
                        .suffix = eff,
                        .in_shadow = in_shadow,
                    };
                }
            }
            st_i = st.link;
            if (st_i > 0) matched = @min(matched, self.states.items[@intCast(st_i)].len);
        }
        return null;
    }
};

/// Prefixes every line of `text` with `prefix` (e.g. `'+'` or `' '` for unified diffs).
pub fn buildDiffView(allocator: std.mem.Allocator, text: []const u8, prefix: u8) ![]u8 {
    if (text.len == 0) return try allocator.alloc(u8, 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, text.len + text.len / 16 + 16);
    var at_line_start = true;
    for (text) |ch| {
        if (at_line_start) {
            try out.append(allocator, prefix);
            at_line_start = false;
        }
        try out.append(allocator, ch);
        if (ch == '\n') at_line_start = true;
    }
    return out.toOwnedSlice(allocator);
}

/// JSON-escapes `text` (`\n`, `\r`, `\t`, `"`, `\`) so code blocks match when emitted inside JSON tool arguments.
pub fn buildJsonEscapedView(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    if (text.len == 0) return try allocator.alloc(u8, 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, text.len + text.len / 8 + 16);
    for (text) |ch| {
        switch (ch) {
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            else => try out.append(allocator, ch),
        }
    }
    return out.toOwnedSlice(allocator);
}

pub const Index = struct {
    allocator: std.mem.Allocator,
    toks: std.ArrayList(u32) = .empty,
    sam: Sam = .{},
    shadow_toks: std.ArrayList(u32) = .empty,
    shadow_sam: Sam = .{},
    passage: Passage = .{},
    /// What the reply wrote in place of a token of the passages it copied.
    replaced: Passage.Replaced = .empty,
    copy: [MAX_COPY]u32 = undefined,

    pub fn init(allocator: std.mem.Allocator) Index {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Index) void {
        self.replaced.deinit(self.allocator);
        self.toks.deinit(self.allocator);
        self.sam.deinit(self.allocator);
        self.shadow_toks.deinit(self.allocator);
        self.shadow_sam.deinit(self.allocator);
    }

    pub fn extend(self: *Index, ids: []const u32) !void {
        try self.toks.ensureUnusedCapacity(self.allocator, ids.len);
        for (ids) |id| {
            try self.follow(id);
            const pos: u32 = @intCast(self.toks.items.len);
            self.toks.appendAssumeCapacity(id);
            try self.sam.extendOne(self.allocator, id, pos);
        }
    }

    /// Indexes an alternate tokenization view (e.g. `+`-prefixed diff lines or JSON-escaped text) into the
    /// shadow SAM, separated by `SHADOW_SEP` so matches never span disjoint views.
    pub fn addShadowTokens(self: *Index, ids: []const u32) !void {
        if (ids.len <= NGRAM) return;
        try self.shadow_toks.ensureUnusedCapacity(self.allocator, ids.len + 2);
        if (self.shadow_toks.items.len == 0 or self.shadow_toks.items[self.shadow_toks.items.len - 1] != SHADOW_SEP) {
            const sep_pos: u32 = @intCast(self.shadow_toks.items.len);
            self.shadow_toks.appendAssumeCapacity(SHADOW_SEP);
            try self.shadow_sam.extendOne(self.allocator, SHADOW_SEP, sep_pos);
        }
        for (ids) |id| {
            if (id == SHADOW_SEP) continue;
            const pos: u32 = @intCast(self.shadow_toks.items.len);
            self.shadow_toks.appendAssumeCapacity(id);
            try self.shadow_sam.extendOne(self.allocator, id, pos);
        }
        const end_pos: u32 = @intCast(self.shadow_toks.items.len);
        self.shadow_toks.appendAssumeCapacity(SHADOW_SEP);
        try self.shadow_sam.extendOne(self.allocator, SHADOW_SEP, end_pos);
    }

    /// Indexes diff (`+`, ` `) and JSON-escaped shadow views of multi-line prompts (code/config/structured blocks).
    /// No-op on empty/test tokenizers or short/single-line prompts.
    pub fn indexPromptShadows(self: *Index, tok: *const Tokenizer, prompt_ids: []const u32) !void {
        if (tok.id_to_token.count() == 0 or prompt_ids.len < 32) return;
        const take = @min(prompt_ids.len, MAX_SHADOW_TOKENS);
        const slice = prompt_ids[prompt_ids.len - take ..];
        const text = try tok.decode(self.allocator, slice, false);
        defer self.allocator.free(text);
        var newlines: usize = 0;
        for (text) |ch| {
            if (ch == '\n') {
                newlines += 1;
                if (newlines >= 4) break;
            }
        }
        if (newlines < 4) return;

        for ([_]u8{ '+', ' ' }) |pfx| {
            const diff_text = try buildDiffView(self.allocator, text, pfx);
            defer self.allocator.free(diff_text);
            const diff_ids = try tok.encode(self.allocator, diff_text);
            defer self.allocator.free(diff_ids);
            try self.addShadowTokens(diff_ids);
        }
        const json_text = try buildJsonEscapedView(self.allocator, text);
        defer self.allocator.free(json_text);
        const json_ids = try tok.encode(self.allocator, json_text);
        defer self.allocator.free(json_ids);
        try self.addShadowTokens(json_ids);
    }

    fn passageBuf(self: *const Index, in_shadow: bool) []const u32 {
        return if (in_shadow) self.shadow_toks.items else self.toks.items;
    }

    fn follow(self: *Index, id: u32) !void {
        if (self.passage.at == null) return;
        self.passage = self.passage.after(&self.replaced, self.passageBuf(self.passage.in_shadow), id);
        const c = self.passage.changed orelse return;
        if (!self.passage.sure()) return;
        try self.replaced.put(self.allocator, c.old, c.new);
        self.passage.changed = null;
    }

    /// Whether the committed reply copies an earlier passage that goes on.
    pub fn copying(self: *const Index) bool {
        const at = self.passage.at orelse return false;
        const buf = self.passageBuf(self.passage.in_shadow);
        return at < buf.len and (!self.passage.in_shadow or buf[at] != SHADOW_SEP) and self.passage.sure();
    }

    /// The reply's likely continuation after `t1` (not yet committed): that of the passage it copies, with the tokens it
    /// replaced there, or of an earlier occurrence that agrees `min_suffix` tokens back and is the passage from then on.
    /// Ask about the token that is committed next.
    pub fn copyAfter(self: *Index, t1: u32, max_draft: u32, min_suffix: u32) ?Match {
        var p = self.passage.after(&self.replaced, self.passageBuf(self.passage.in_shadow), t1);
        const p_buf = self.passageBuf(p.in_shadow);
        if (p.at == null or p.at.? >= p_buf.len or (p.in_shadow and p_buf[p.at.?] == SHADOW_SEP) or !p.sure() or p.suffix < min_suffix) {
            const m = self.matchBest(t1, max_draft) orelse return null;
            if (m.suffix < min_suffix) return null;
            self.passage = .{ .at = m.start - 1, .suffix = m.suffix - 1, .in_shadow = m.in_shadow };
            p = self.passage.after(&self.replaced, self.passageBuf(m.in_shadow), t1);
        }
        const buf = self.passageBuf(p.in_shadow);
        const from = buf[p.at.?..];
        var avail = from.len;
        if (p.in_shadow) {
            avail = 0;
            while (avail < from.len and from[avail] != SHADOW_SEP) : (avail += 1) {}
        }
        const n = @min(avail, @min(max_draft, MAX_COPY));
        if (n == 0) return null;
        for (self.copy[0..n], from[0..n]) |*id, old| id.* = p.read(&self.replaced, old);
        return .{ .draft = self.copy[0..n], .start = p.at.?, .suffix = p.suffix, .in_shadow = p.in_shadow };
    }

    /// Longest-suffix continuation after an earlier occurrence of the committed tail plus `t1` (not yet committed).
    /// Queries both the committed SAM and any indexed shadow views, returning the longest suffix (latest on tie,
    /// main stream preferred on equal suffix length).
    pub fn matchBest(self: *const Index, t1: u32, max_draft: u32) ?Match {
        const toks = self.toks.items;
        const main_m = self.sam.query(toks, toks, t1, toks.len, max_draft, false);
        const shadow_m = if (self.shadow_toks.items.len > NGRAM)
            self.shadow_sam.query(self.shadow_toks.items, toks, t1, self.shadow_toks.items.len, max_draft, true)
        else
            null;
        if (main_m) |mm| {
            if (shadow_m) |sm| {
                if (sm.suffix > mm.suffix) return sm;
            }
            return mm;
        }
        return shadow_m;
    }

    /// How far back the newest committed tokens agree with their best earlier occurrence (`matchBest` with the
    /// newest as `t1`): a copy is likely at the next round. 0 when there is none.
    pub fn tailAgreement(self: *const Index) u32 {
        const toks = self.toks.items;
        if (toks.len < NGRAM) return 0;
        const prefix = toks[0 .. toks.len - 1];
        const t1 = toks[toks.len - 1];
        const main_s: u32 = if (self.sam.query(prefix, prefix, t1, prefix.len, 1, false)) |m| m.suffix else 0;
        const shadow_s: u32 = if (self.shadow_toks.items.len > NGRAM)
            (if (self.shadow_sam.query(self.shadow_toks.items, prefix, t1, self.shadow_toks.items.len, 1, true)) |m| m.suffix else 0)
        else
            0;
        return @max(main_s, shadow_s);
    }
};

/// Draft length for a match, or 0 to run MTP: sized to what lookups have been
/// landing, or to the cap right after one landed every draft (`streak`), and
/// taken only when it promises more tokens per cost than an MTP chain of
/// `mtp_width` drafts. Never past `remaining` or the draft itself.
pub fn gate(m: ?Match, remaining: u32, lookup_ema: f32, mtp_ema: f32, mtp_width: u32, streak: bool, costs: Costs) u32 {
    const got = m orelse return 0;
    if (got.suffix < MIN_SUFFIX) return 0;
    const cap = if (got.suffix >= STRONG_SUFFIX) MAX_DRAFT_STRONG else MAX_DRAFT;
    const sized: u32 = if (streak) cap else @as(u32, @intFromFloat(@ceil(@max(lookup_ema, 0)))) + 2;
    const k = @min(@min(cap, sized), @min(@as(u32, @intCast(got.draft.len)), remaining));
    if (k == 0) return 0;
    const kf: f32 = @floatFromInt(k);
    const lookup_fit = verifyCost(k + 1);
    const mtp_fit = mtpFitCost(mtp_width);
    // A measured side gives this machine's ms per fit unit; a side not yet measured is its fit in that unit.
    const unit: f32 = if (costs.mtp_ms) |ms| ms / mtp_fit else if (costs.lookup_ms[k]) |ms| ms / lookup_fit else 1;
    const lookup_cost = costs.lookup_ms[k] orelse lookup_fit * unit;
    const mtp_cost = costs.mtp_ms orelse mtp_fit * unit;
    const lookup_rate = ((if (streak) kf else @min(lookup_ema, kf)) + 1) / lookup_cost;
    return if (lookup_rate > (mtp_ema + 1) / mtp_cost) k else 0;
}

const testing = std.testing;

test "lookup: an earlier continuation, keyed on the tail plus t1, with how far back it agrees" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    // Two earlier "1 2 3 4" sites; the later one agrees back through "0 11 12 13".
    try idx.extend(&.{ 1, 2, 3, 4, 10, 50, 0, 11, 12, 13, 1, 2, 3, 4, 77, 5 });
    try idx.extend(&.{ 60, 0, 11, 12, 13, 1, 2, 3 });
    const m = idx.matchBest(4, 3) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 77, 5, 60 }, m.draft);
    try testing.expectEqual(@as(u32, 8), m.suffix);
    try testing.expect(idx.matchBest(9, 3) == null);
}

test "lookup gate: a 16-token agreement takes the strong cap" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(.{ .draft = &d, .suffix = 16 }, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(MAX_DRAFT, gate(.{ .draft = &d, .suffix = 15 }, 100, 8.4, 4.6, 6, true, .{}));
}

test "lookup gate: short matches, weak lookups and exhausted budgets run MTP" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    try testing.expectEqual(@as(u32, 0), gate(.{ .draft = &d, .suffix = MIN_SUFFIX - 1 }, 100, 14, 0, 6, true, .{}));
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 3.5, 4.6, 6, false, .{}));
    try testing.expectEqual(@as(u32, 0), gate(ordinary, 100, 4.0, 5.3, 6, false, .{}));
    try testing.expectEqual(@as(u32, 0), gate(strong, 0, 14, 0, 6, true, .{}));
}

test "lookup gate: a landing streak drafts to the cap; otherwise the draft tracks the EMA" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(strong, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(MAX_DRAFT, gate(.{ .draft = &d, .suffix = MIN_SUFFIX }, 100, 8.4, 4.6, 6, true, .{}));
    try testing.expectEqual(@as(u32, 11), gate(strong, 100, 9.0, 1.0, 3, false, .{}));
    try testing.expectEqual(@as(u32, 5), gate(strong, 5, 9.0, 1.0, 3, true, .{}));
}

test "lookup gate: one measured side only sets the unit, so the answers match the cold gate" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    const cases = [_]struct { m: Match, le: f32, me: f32, w: u32, s: bool }{
        .{ .m = strong, .le = 3.5, .me = 4.6, .w = 6, .s = false },
        .{ .m = ordinary, .le = 4.0, .me = 5.3, .w = 6, .s = false },
        .{ .m = strong, .le = 9.0, .me = 1.0, .w = 3, .s = false },
        .{ .m = strong, .le = 8.4, .me = 4.6, .w = 6, .s = true },
    };
    for (cases) |c| {
        const cold = gate(c.m, 100, c.le, c.me, c.w, c.s, .{});
        try testing.expectEqual(cold, gate(c.m, 100, c.le, c.me, c.w, c.s, .{ .mtp_ms = 3.7 * mtpFitCost(c.w) }));
        var only_lookup = Costs{};
        for (&only_lookup.lookup_ms, 0..) |*ms, k| ms.* = 0.8 * verifyCost(@intCast(k + 1));
        try testing.expectEqual(cold, gate(c.m, 100, c.le, c.me, c.w, c.s, only_lookup));
    }
}

test "lookup gate: measured prices on both sides decide" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    // Cold, MTP wins (5 / 27.0 against 6.3 / 31.5); a lookup measured cheap on this chip wins.
    var cheap = Costs{ .mtp_ms = 31.5 };
    cheap.lookup_ms[6] = 20.0;
    try testing.expectEqual(@as(u32, 6), gate(ordinary, 100, 4.0, 5.3, 6, false, cheap));
    // Cold, lookup wins at 11 drafts; measured dear, MTP runs.
    var dear = Costs{ .mtp_ms = 21.45 };
    dear.lookup_ms[11] = 200.0;
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 9.0, 1.0, 3, false, dear));
}

test "lookup: matchBest takes the earlier occurrence that agrees further back over the latest one" {
    var ix = Index.init(testing.allocator);
    defer ix.deinit();
    try ix.extend(&.{ 9, 9, 9, 1, 2, 3, 4, 50, 51, 52, 53, 54, 7, 1, 2, 3, 4, 60, 61, 70, 9, 9, 9, 1, 2, 3 });
    const best = ix.matchBest(4, 4).?;
    try testing.expectEqual(@as(u32, 50), best.draft[0]);
    try testing.expectEqual(@as(u32, 7), best.suffix);
    // Alone, or with the latest already best, it is the latest.
    var one = Index.init(testing.allocator);
    defer one.deinit();
    try one.extend(&.{ 1, 2, 3, 4, 5, 6, 1, 2, 3 });
    try testing.expectEqual(@as(u32, 5), one.matchBest(4, 3).?.draft[0]);
}

test "lookup: the committed tail's agreement with an earlier occurrence that goes on, 0 for a tail seen once" {
    var idx = Index.init(std.testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    try std.testing.expectEqual(@as(u32, 0), idx.tailAgreement());
    try idx.extend(&.{ 0, 3, 4, 5, 6 });
    try std.testing.expectEqual(@as(u32, 4), idx.tailAgreement());
    try idx.extend(&.{7});
    try std.testing.expectEqual(@as(u32, 5), idx.tailAgreement());
}

/// The four tokens `idx` expects after `t1`, or none.
fn expectCopy(idx: *Index, t1: u32, want: []const u32) !void {
    const m = idx.copyAfter(t1, 4, MIN_SUFFIX);
    try testing.expectEqualSlices(u32, want, if (m) |x| x.draft else &.{});
}

/// An index of `10..17`, `passage` and `10..16`: a reply about to write 17 copies `passage`.
fn quoting(passage: []const u32) !Index {
    var idx: Index = .init(testing.allocator);
    errdefer idx.deinit();
    const quote = [MIN_SUFFIX]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    try idx.extend(&quote);
    try idx.extend(passage);
    try idx.extend(quote[0 .. quote.len - 1]);
    return idx;
}

test "lookup copy: a replaced token is learned from two that agree, used from then on, dropped when the old one returns" {
    var idx = try quoting(&.{ 1, 7, 2, 3, 7, 4, 7, 5, 7, 6, 8, 9 });
    defer idx.deinit();
    try expectCopy(&idx, 17, &.{ 1, 7, 2, 3 });
    try idx.extend(&.{ 17, 1 });
    try expectCopy(&idx, 70, &.{});
    try idx.extend(&.{70});
    try expectCopy(&idx, 2, &.{});
    try testing.expect(!idx.copying());
    try idx.extend(&.{2});
    try expectCopy(&idx, 3, &.{ 70, 4, 70, 5 });
    // A round may ask twice.
    try expectCopy(&idx, 3, &.{ 70, 4, 70, 5 });
    try idx.extend(&.{ 3, 70, 4 });
    try testing.expect(idx.copying());
    try expectCopy(&idx, 7, &.{ 5, 7, 6, 8 });
    try idx.extend(&.{ 7, 5 });
    try expectCopy(&idx, 7, &.{ 6, 8, 9, 10 });
}

test "lookup copy: the new token next to its second use counts as agreement" {
    var idx = try quoting(&.{ 7, 2, 7, 3, 7, 4 });
    defer idx.deinit();
    try expectCopy(&idx, 17, &.{ 7, 2, 7, 3 });
    try idx.extend(&.{ 17, 70, 2 });
    try expectCopy(&idx, 70, &.{ 3, 70, 4, 10 });
}

test "lookup copy: a deletion before a run of one token teaches no replacement" {
    var idx = try quoting(&.{ 7, 2, 2, 2, 3, 4 });
    defer idx.deinit();
    try expectCopy(&idx, 17, &.{ 7, 2, 2, 2 });
    try idx.extend(&.{ 17, 2, 2, 2, 3 });
    try testing.expectEqual(0, idx.replaced.count());
}

test "lookup copy: a passage found again drops a replacement its own token takes back" {
    var idx = try quoting(&.{ 7, 7, 1, 2 });
    defer idx.deinit();
    try idx.replaced.put(testing.allocator, 7, 70);
    try idx.extend(&.{17});
    try testing.expectEqualSlices(u32, &.{ 7, 1, 2, 10 }, idx.copyAfter(7, 4, MIN_SUFFIX).?.draft);
}

test "lookup copy: an insertion, a deletion and two changes in a row end the copy and teach nothing" {
    for ([_][3]u32{ .{ 99, 1, 2 }, .{ 2, 3, 4 }, .{ 98, 99, 3 } }) |reply| {
        var idx = try quoting(&.{ 1, 2, 3, 4, 5, 6 });
        defer idx.deinit();
        try expectCopy(&idx, 17, &.{ 1, 2, 3, 4 });
        try idx.extend(&.{17});
        try idx.extend(reply[0..2]);
        try expectCopy(&idx, reply[2], &.{});
        try testing.expect(idx.passage.at == null and idx.replaced.count() == 0);
    }
}

test "lookup copy: a followed passage agrees further back with each token" {
    var idx = try quoting(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    defer idx.deinit();
    try testing.expectEqual(MIN_SUFFIX, idx.copyAfter(17, 4, MIN_SUFFIX).?.suffix);
    try testing.expectEqual(null, idx.copyAfter(17, 4, MIN_SUFFIX + 1));
    // The replaced 1 is in the count, so no exact occurrence goes back that far.
    try idx.extend(&.{ 17, 91, 2, 3, 4, 5, 6 });
    try testing.expectEqual(null, idx.copyAfter(7, 4, STRONG_SUFFIX));
    try idx.extend(&.{7});
    try testing.expectEqual(STRONG_SUFFIX, idx.copyAfter(8, 4, STRONG_SUFFIX).?.suffix);
}

// Bar: SAM finds a deep-history longest suffix buried behind 32 later decoy occurrences of the same 4-gram
// (a blind spot for an 8-candidate linked list) and exercises SpillMap + state cloning cleanly.
test "lookup SAM: finds longest suffix past 32 later 4-gram decoys and handles SpillMap cloning" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();

    // Earliest site has a unique 12-token prefix ending in [1, 2, 3, 4], followed by [777, 888, 999].
    try idx.extend(&.{ 101, 102, 103, 104, 105, 106, 107, 108, 1, 2, 3, 4, 777, 888, 999 });
    // Bury it under 32 later occurrences of [1, 2, 3, 4] with distinct prefixes & continuations (also spilling state edges).
    for (0..32) |i| {
        const tag: u32 = @intCast(5000 + i * 10);
        try idx.extend(&.{ tag, tag + 1, 1, 2, 3, 4, tag + 2, tag + 3 });
    }
    // Query ends with the 12-token prefix of the earliest site.
    try idx.extend(&.{ 101, 102, 103, 104, 105, 106, 107, 108, 1, 2, 3 });
    const m = idx.matchBest(4, 3) orelse return error.NoMatch;
    try testing.expectEqual(@as(u32, 12), m.suffix);
    try testing.expectEqualSlices(u32, &.{ 777, 888, 999 }, m.draft);
}

// Bar: shadow views match diff/JSON-escaped output tokens without crossing view boundaries and support Passage following.
test "lookup shadow: diff/JSON view builders, boundary isolation, and shadow Passage following" {
    const src = "fn add(a: i32) i32 {\n    return a + 1;\n}\n";
    const diff_plus = try buildDiffView(testing.allocator, src, '+');
    defer testing.allocator.free(diff_plus);
    try testing.expectEqualStrings("+fn add(a: i32) i32 {\n+    return a + 1;\n+}\n", diff_plus);

    const json_esc = try buildJsonEscapedView(testing.allocator, "a\nb\t\"c\"\\d");
    defer testing.allocator.free(json_esc);
    try testing.expectEqualStrings("a\\nb\\t\\\"c\\\"\\\\d", json_esc);

    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    // Prompt has raw tokens [10..19]; shadow view 1 has diff-tokenized [201..212], view 2 has [301..308].
    try idx.extend(&.{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 });
    try idx.addShadowTokens(&.{ 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212 });
    try idx.addShadowTokens(&.{ 301, 302, 303, 304, 305, 306, 307, 308 });

    // Model begins emitting diff tokens [201..207] (not present in main prompt tokens!).
    try idx.extend(&.{ 201, 202, 203, 204, 205, 206, 207 });
    const m = idx.copyAfter(208, 6, MIN_SUFFIX) orelse return error.NoShadowMatch;
    try testing.expect(m.in_shadow);
    try testing.expectEqual(@as(u32, 8), m.suffix);
    // Clipped at the end of shadow view 1 (must NOT bleed across SHADOW_SEP into view 2's 301!).
    try testing.expectEqualSlices(u32, &.{ 209, 210, 211, 212 }, m.draft);
}
