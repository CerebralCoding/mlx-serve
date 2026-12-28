//! Tokenizer loading: tokenizer.json and tiktoken files, the pre-tokenizer regex probes.

const std = @import("std");
const log = @import("../util/log.zig");
const large_page = @import("../util/large_page_allocator.zig");
const mlx_gguf = @import("../quant/gguf/claim.zig");
const io_util = @import("../util/io_util.zig");

const TokenizerType = @import("tokenizer.zig").TokenizerType;
const FlaggedSpecial = @import("tokenizer.zig").FlaggedSpecial;
const PretokStyle = @import("tokenizer.zig").PretokStyle;
const IsolatedRuns = @import("tokenizer.zig").IsolatedRuns;
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const buildBytesToUnicode = @import("pretokenize.zig").buildBytesToUnicode;
const hasByteLevel = @import("tokenizer_test.zig").hasByteLevel;

/// The folder holding the pack's tokenizer files (caller frees): `model_dir`, or its `tokenizer-compat/` when only
/// that holds a `tokenizer.json` (Qwen4's release: a tiktoken tokenizer at the root, the HF one beside it).
pub fn tokenizerDir(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) ![]u8 {
    const own = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{model_dir});
    defer allocator.free(own);
    const compat = try std.fmt.allocPrint(allocator, "{s}/tokenizer-compat", .{model_dir});
    errdefer allocator.free(compat);
    const compat_file = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{compat});
    defer allocator.free(compat_file);
    if (std.Io.Dir.accessAbsolute(io, own, .{})) |_| {} else |_| if (std.Io.Dir.accessAbsolute(io, compat_file, .{})) |_| return compat else |_| {}
    allocator.free(compat);
    return allocator.dupe(u8, model_dir);
}

/// Parse tokenizer.json and return a Tokenizer.
pub fn loadTokenizer(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const file_alloc = large_page.scoped(allocator);
    const content = (try mlx_gguf.sidecar(io, file_alloc, model_dir, .tokenizer)) orelse blk: {
        const dir = try tokenizerDir(io, allocator, model_dir);
        defer allocator.free(dir);
        const path = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{dir});
        defer allocator.free(path);

        const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
        defer file.close(io);

        var read_buf: [4096]u8 = undefined;
        var reader_state = file.reader(io, &read_buf);
        break :blk try reader_state.interface.allocRemaining(file_alloc, .limited(256 * 1024 * 1024));
    };
    defer file_alloc.free(content);
    return parseTokenizerContent(io, allocator, content);
}

/// Load a byte-level BPE tokenizer from the SLOW HF format (`vocab.json` +
/// `merges.txt`), for checkpoints that ship no `tokenizer.json` (e.g.
/// Qwen3-TTS). Synthesizes the equivalent `tokenizer.json` content and reuses
/// `parseTokenizerContent` so arena lifetime is handled identically.
pub fn loadTokenizerSlow(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const vocab_path = try std.fmt.allocPrint(allocator, "{s}/vocab.json", .{model_dir});
    defer allocator.free(vocab_path);
    const vocab_json = try readFileAllocTok(io, allocator, vocab_path);
    defer allocator.free(vocab_json);

    const merges_path = try std.fmt.allocPrint(allocator, "{s}/merges.txt", .{model_dir});
    defer allocator.free(merges_path);
    const merges_txt = try readFileAllocTok(io, allocator, merges_path);
    defer allocator.free(merges_txt);

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try buf.appendSlice(allocator, "{\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":");
    try buf.appendSlice(allocator, std.mem.trim(u8, vocab_json, " \t\r\n"));
    try buf.appendSlice(allocator, ",\"merges\":[");
    var first = true;
    var lines = std.mem.splitScalar(u8, merges_txt, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (!first) try buf.append(allocator, ',');
        first = false;
        try buf.append(allocator, '"');
        try appendJsonEscapedTok(allocator, &buf, line);
        try buf.append(allocator, '"');
    }
    try buf.appendSlice(allocator, "]},\"added_tokens\":");
    try appendAddedTokens(io, allocator, &buf, model_dir);
    try buf.append(allocator, '}');
    return parseTokenizerContent(io, allocator, buf.items);
}

/// The slow format's added tokens (chat markers, `<think>`, Qwen3-ASR's `<asr_text>`) live in
/// tokenizer_config.json's `added_tokens_decoder`, keyed by id; `[]` when it has none.
fn appendAddedTokens(io: std.Io, allocator: std.mem.Allocator, buf: *std.ArrayList(u8), model_dir: []const u8) !void {
    const path = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{model_dir});
    defer allocator.free(path);
    const bytes = readFileAllocTok(io, allocator, path) catch |e| switch (e) {
        error.FileNotFound => return buf.appendSlice(allocator, "[]"),
        else => return e,
    };
    defer allocator.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
    defer parsed.deinit();
    try buf.append(allocator, '[');
    const decoder = if (parsed.value == .object) parsed.value.object.get("added_tokens_decoder") else null;
    if (decoder) |d| if (d == .object) {
        var it = d.object.iterator();
        var first = true;
        while (it.next()) |e| {
            const id = std.fmt.parseInt(u32, e.key_ptr.*, 10) catch continue;
            if (e.value_ptr.* != .object) continue;
            const content = e.value_ptr.object.get("content") orelse continue;
            if (content != .string) continue;
            const special = if (e.value_ptr.object.get("special")) |v| v == .bool and v.bool else false;
            if (!first) try buf.append(allocator, ',');
            first = false;
            try buf.print(allocator, "{{\"id\":{d},\"special\":{},\"content\":\"", .{ id, special });
            try appendJsonEscapedTok(allocator, buf, content.string);
            try buf.appendSlice(allocator, "\"}");
        }
    };
    try buf.append(allocator, ']');
}

/// Load an OpenAI tiktoken rank file (`<base64 bytes> <rank>` per line, ranks
/// dense from 0) as a byte-level BPE tokenizer, through the equivalent
/// synthesized `tokenizer.json`. No special tokens: callers add control ids.
pub fn loadTiktoken(io: std.Io, allocator: std.mem.Allocator, path: []const u8) !Tokenizer {
    const file_bytes = try readFileAllocTok(io, allocator, path);
    defer allocator.free(file_bytes);
    const json = try tiktokenToTokenizerJson(allocator, file_bytes);
    defer allocator.free(json);
    return parseTokenizerContent(io, allocator, json);
}

/// Every split of a token whose halves are both tokens is a merge, ordered by
/// the merged token's rank then its halves' (transformers' tiktoken converter).
pub fn tiktokenToTokenizerJson(allocator: std.mem.Allocator, file_bytes: []const u8) ![]u8 {
    return tiktokenToTokenizerJsonWith(allocator, file_bytes, .{});
}

const default_pre_tokenizer = "{\"type\":\"ByteLevel\"}";

pub const TiktokenJson = struct {
    pre_tokenizer: []const u8 = default_pre_tokenizer,
    ignore_merges: bool = false,
    /// A JSON `added_tokens` array, or empty for none.
    added_tokens: []const u8 = "",
};

pub fn tiktokenToTokenizerJsonWith(allocator: std.mem.Allocator, file_bytes: []const u8, opts: TiktokenJson) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var toks: std.ArrayList([]const u8) = .empty;
    var ranks = std.StringHashMap(u32).init(arena);
    var lines = std.mem.splitScalar(u8, file_bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.BadTiktoken;
        const dec = std.base64.standard.Decoder;
        const bytes = try arena.alloc(u8, dec.calcSizeForSlice(line[0..sp]) catch return error.BadTiktoken);
        dec.decode(bytes, line[0..sp]) catch return error.BadTiktoken;
        const rank = std.fmt.parseInt(u32, line[sp + 1 ..], 10) catch return error.BadTiktoken;
        if (rank != toks.items.len) return error.BadTiktoken;
        try toks.append(arena, bytes);
        try ranks.put(bytes, rank);
    }

    const b2u = buildBytesToUnicode();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const Emit = struct {
        fn token(a: std.mem.Allocator, o: *std.ArrayList(u8), map: *const [256]u21, bytes: []const u8) !void {
            var enc: std.ArrayList(u8) = .empty;
            defer enc.deinit(a);
            for (bytes) |b| {
                var utf8: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(map[b], &utf8) catch unreachable;
                try enc.appendSlice(a, utf8[0..n]);
            }
            try appendJsonEscapedTok(a, o, enc.items);
        }
    };
    try out.print(allocator, "{{\"pre_tokenizer\":{s},\"model\":{{\"type\":\"BPE\",\"ignore_merges\":{},\"vocab\":{{", .{ opts.pre_tokenizer, opts.ignore_merges });
    for (toks.items, 0..) |t, rank| {
        if (rank > 0) try out.append(allocator, ',');
        try out.append(allocator, '"');
        try Emit.token(allocator, &out, &b2u, t);
        try out.print(allocator, "\":{d}", .{rank});
    }
    try out.appendSlice(allocator, "},\"merges\":[");
    var first = true;
    for (toks.items) |t| {
        const Cand = struct { l: u32, r: u32, at: usize };
        var cands: std.ArrayList(Cand) = .empty;
        for (1..t.len) |at| {
            const l = ranks.get(t[0..at]) orelse continue;
            const r = ranks.get(t[at..]) orelse continue;
            try cands.append(arena, .{ .l = l, .r = r, .at = at });
        }
        std.mem.sort(Cand, cands.items, {}, struct {
            fn lt(_: void, a: Cand, b: Cand) bool {
                return if (a.l != b.l) a.l < b.l else a.r < b.r;
            }
        }.lt);
        for (cands.items) |c| {
            if (!first) try out.append(allocator, ',');
            first = false;
            try out.append(allocator, '"');
            try Emit.token(allocator, &out, &b2u, t[0..c.at]);
            try out.append(allocator, ' ');
            try Emit.token(allocator, &out, &b2u, t[c.at..]);
            try out.append(allocator, '"');
        }
    }
    try out.appendSlice(allocator, "]}");
    if (opts.added_tokens.len != 0) {
        try out.appendSlice(allocator, ",\"added_tokens\":");
        try out.appendSlice(allocator, opts.added_tokens);
    }
    try out.append(allocator, '}');
    return out.toOwnedSlice(allocator);
}

fn readFileAllocTok(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var rb: [4096]u8 = undefined;
    var rs = file.reader(io, &rb);
    return rs.interface.allocRemaining(allocator, .limited(256 * 1024 * 1024));
}

fn appendJsonEscapedTok(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |c| switch (c) {
        '"' => try buf.appendSlice(allocator, "\\\""),
        '\\' => try buf.appendSlice(allocator, "\\\\"),
        else => {
            if (c < 0x20) {
                var tmp: [8]u8 = undefined;
                try buf.appendSlice(allocator, std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{c}) catch unreachable);
            } else try buf.append(allocator, c);
        },
    };
}

/// Try `tokenizer.json`, then Mistral's `tekken.json`, then `tiktoken.model`, then slow vocab.json+merges.txt.
pub fn loadTokenizerAny(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    return loadTokenizer(io, allocator, model_dir) catch |e| {
        if (e != error.FileNotFound) return e;
        return loadTekken(io, allocator, model_dir) catch |ke| {
            if (ke != error.FileNotFound) return ke;
            return loadTiktokenPack(io, allocator, model_dir) catch |te| {
                if (te == error.FileNotFound) return loadTokenizerSlow(io, allocator, model_dir);
                return te;
            };
        };
    };
}

/// Load a Mistral Tekken tokenizer (`tekken.json`, v15+).
pub fn loadTekken(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const file_alloc = large_page.scoped(allocator);
    const path = try std.fmt.allocPrint(allocator, "{s}/tekken.json", .{model_dir});
    defer allocator.free(path);
    const content = try readFileAllocTok(io, file_alloc, path);
    defer file_alloc.free(content);
    return parseTekkenContent(io, allocator, content);
}

/// Parse a Mistral `tekken.json` document directly into a `Tokenizer` using rank-based byte-level BPE.
/// Special tokens occupy IDs `0 .. default_num_special_tokens - 1`, and regular vocab entries map to
/// `rank + default_num_special_tokens`.
pub fn parseTekkenContent(io: std.Io, allocator: std.mem.Allocator, content: []const u8) !Tokenizer {
    const parse_alloc = large_page.scoped(allocator);
    var sw = io_util.Stopwatch.init(io);
    const parsed = try std.json.parseFromSlice(std.json.Value, parse_alloc, content, .{});
    defer parsed.deinit();
    log.info("  parsed tekken tokenizer ({d} MB) in {d}ms\n", .{ content.len / (1024 * 1024), sw.read() / std.time.ns_per_ms });

    if (parsed.value != .object) return error.BadTekken;
    const root = parsed.value.object;
    const cfg_val = root.get("config") orelse return error.BadTekken;
    if (cfg_val != .object) return error.BadTekken;
    const cfg = cfg_val.object;

    const num_specials: u32 = blk: {
        if (cfg.get("default_num_special_tokens")) |v| if (v == .integer and v.integer >= 0) {
            break :blk std.math.cast(u32, v.integer) orelse return error.BadTekken;
        };
        break :blk 1000;
    };
    const default_vocab_size: ?u32 = blk: {
        if (cfg.get("default_vocab_size")) |v| if (v == .integer and v.integer > 0) {
            break :blk std.math.cast(u32, v.integer) orelse return error.BadTekken;
        };
        break :blk null;
    };
    const vocab_val = root.get("vocab") orelse return error.BadTekken;
    if (vocab_val != .array) return error.BadTekken;
    const vocab_items = vocab_val.array.items;
    const max_vocab_count: usize = if (default_vocab_size) |dvs|
        (if (dvs > num_specials) @min(vocab_items.len, dvs - num_specials) else 0)
    else
        vocab_items.len;

    const specials_items: []const std.json.Value = if (root.get("special_tokens")) |sv|
        (if (sv == .array) sv.array.items else return error.BadTekken)
    else
        &.{};

    const b2u = buildBytesToUnicode();
    const dec = std.base64.standard.Decoder;

    // Pass 1: exact slab size for byte-level-encoded vocab tokens + special token strings.
    var slab_bytes: usize = 0;
    var flagged_count: usize = 0;
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(allocator);

    for (vocab_items[0..max_vocab_count]) |item| {
        if (item != .object) return error.BadTekken;
        const b64_val = item.object.get("token_bytes") orelse return error.BadTekken;
        if (b64_val != .string) return error.BadTekken;
        const dec_len = dec.calcSizeForSlice(b64_val.string) catch return error.BadTekken;
        try scratch.resize(allocator, dec_len);
        dec.decode(scratch.items, b64_val.string) catch return error.BadTekken;
        for (scratch.items) |b| {
            slab_bytes += std.unicode.utf8CodepointSequenceLength(b2u[b]) catch unreachable;
        }
    }
    for (specials_items) |item| {
        if (item != .object) continue;
        const rank_val = item.object.get("rank") orelse continue;
        if (rank_val != .integer or rank_val.integer < 0) continue;
        const id = std.math.cast(u32, rank_val.integer) orelse continue;
        if (id >= num_specials) continue;
        const s_val = item.object.get("token_str") orelse continue;
        if (s_val != .string or s_val.string.len == 0) continue;
        slab_bytes += s_val.string.len;
        const is_ctrl = if (item.object.get("is_control")) |v| v == .bool and v.bool else false;
        if (is_ctrl) flagged_count += 1;
    }

    const slab = try allocator.alloc(u8, slab_bytes);
    errdefer allocator.free(slab);
    var slab_pos: usize = 0;

    var vocab = std.StringHashMap(u32).init(allocator);
    errdefer vocab.deinit();
    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    errdefer id_to_token.deinit();
    const merge_ranks = @FieldType(Tokenizer, "merge_ranks").init(allocator);
    var special_tokens = std.StringHashMap(u32).init(allocator);
    errdefer special_tokens.deinit();
    var unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator);
    errdefer unicode_to_byte.deinit();

    try vocab.ensureTotalCapacity(@intCast(max_vocab_count));
    try id_to_token.ensureTotalCapacity(@intCast(max_vocab_count + specials_items.len));
    try special_tokens.ensureTotalCapacity(@intCast(specials_items.len));

    for (b2u, 0..) |cp, b| {
        try unicode_to_byte.put(cp, @intCast(b));
    }

    // Pass 2: populate vocab (rank + num_specials) and specials (0 .. num_specials - 1).
    for (vocab_items[0..max_vocab_count]) |item| {
        const rank_val = item.object.get("rank") orelse return error.BadTekken;
        if (rank_val != .integer or rank_val.integer < 0) return error.BadTekken;
        const rank = std.math.cast(u32, rank_val.integer) orelse return error.BadTekken;
        const id = std.math.add(u32, rank, num_specials) catch return error.BadTekken;
        const b64 = item.object.get("token_bytes").?.string;
        const dec_len = dec.calcSizeForSlice(b64) catch return error.BadTekken;
        try scratch.resize(allocator, dec_len);
        dec.decode(scratch.items, b64) catch return error.BadTekken;
        const start = slab_pos;
        for (scratch.items) |b| {
            var utf8: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(b2u[b], &utf8) catch unreachable;
            @memcpy(slab[slab_pos .. slab_pos + n], utf8[0..n]);
            slab_pos += n;
        }
        const tok_str = slab[start..slab_pos];
        try vocab.put(tok_str, id);
        try id_to_token.put(id, tok_str);
    }

    const flagged: []FlaggedSpecial = if (flagged_count > 0) try allocator.alloc(FlaggedSpecial, flagged_count) else &.{};
    errdefer if (flagged.len > 0) allocator.free(flagged);
    var flagged_pos: usize = 0;
    var bos_id: ?u32 = null;
    var eos_id: ?u32 = null;
    var unk_id: ?u32 = null;

    for (specials_items) |item| {
        if (item != .object) continue;
        const rank_val = item.object.get("rank") orelse continue;
        if (rank_val != .integer or rank_val.integer < 0) continue;
        const id = std.math.cast(u32, rank_val.integer) orelse continue;
        if (id >= num_specials) continue;
        const s_val = item.object.get("token_str") orelse continue;
        if (s_val != .string or s_val.string.len == 0) continue;
        const tok_str = slabCopy(slab, &slab_pos, s_val.string);
        try special_tokens.put(tok_str, id);
        try id_to_token.put(id, tok_str);
        const is_ctrl = if (item.object.get("is_control")) |v| v == .bool and v.bool else false;
        if (is_ctrl) {
            flagged[flagged_pos] = .{ .id = id, .content = tok_str };
            flagged_pos += 1;
        }
        if (std.mem.eql(u8, tok_str, "<s>")) bos_id = id;
        if (std.mem.eql(u8, tok_str, "</s>")) eos_id = id;
        if (std.mem.eql(u8, tok_str, "<unk>")) unk_id = id;
    }

    const special_index = try Tokenizer.SpecialIndex.init(allocator, &special_tokens);

    log.info("  tekken tokenizer: {d} vocab + {d} specials (offset {d}, bos={?}, eos={?})\n", .{
        vocab.count(), special_tokens.count(), num_specials, bos_id, eos_id,
    });

    return Tokenizer{
        .vocab = vocab,
        .id_to_token = id_to_token,
        .merge_ranks = merge_ranks,
        .allocator = allocator,
        .special_tokens = special_tokens,
        .tok_type = .byte_level_bpe,
        .digit_group = 3,
        .pretok_style = .tekken,
        .ignore_merges = true,
        .rank_bpe = true,
        .unk_id = unk_id,
        .byte_to_unicode = b2u,
        .unicode_to_byte = unicode_to_byte,
        .bos_id = bos_id,
        .eos_id = eos_id,
        .string_slab = slab,
        .flagged_specials = flagged,
        .special_index = special_index,
    };
}

/// A pack whose only tokenizer is `tiktoken.model` (Qwen4 as oMLX ships it), with its specials in
/// tokenizer_config.json's `added_tokens_decoder` and its split regex in `pretokenize_regex`: the HF
/// `tokenizer.json` the same files convert to (`ignore_merges`: tiktoken emits a vocabulary word whole).
/// A pack whose regex lives only in Python code is refused: a guessed regex tokenizes it wrong silently.
fn loadTiktokenPack(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const tik_path = try std.fmt.allocPrint(allocator, "{s}/tiktoken.model", .{model_dir});
    defer allocator.free(tik_path);
    const ranks = try readFileAllocTok(io, allocator, tik_path);
    defer allocator.free(ranks);
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/tokenizer_config.json", .{model_dir});
    defer allocator.free(cfg_path);
    const cfg = readFileAllocTok(io, allocator, cfg_path) catch |e| return if (e == error.FileNotFound) error.TiktokenNoSplitRegex else e;
    defer allocator.free(cfg);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, cfg, .{});
    defer parsed.deinit();
    const regex = if (parsed.value == .object) parsed.value.object.get("pretokenize_regex") else null;
    if (regex == null or regex.? != .string) return error.TiktokenNoSplitRegex;
    var pre: std.ArrayList(u8) = .empty;
    defer pre.deinit(allocator);
    try pre.appendSlice(allocator, "{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":\"");
    try appendJsonEscapedTok(allocator, &pre, regex.?.string);
    try pre.appendSlice(allocator, "\"},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}]}");
    var added: std.ArrayList(u8) = .empty;
    defer added.deinit(allocator);
    try appendAddedTokens(io, allocator, &added, model_dir);
    const json = try tiktokenToTokenizerJsonWith(allocator, ranks, .{
        .pre_tokenizer = pre.items,
        .ignore_merges = true,
        .added_tokens = added.items,
    });
    defer allocator.free(json);
    return parseTokenizerContent(io, allocator, json);
}

fn slabCopy(slab: []u8, pos: *usize, s: []const u8) []const u8 {
    const dst = slab[pos.* .. pos.* + s.len];
    @memcpy(dst, s);
    pos.* += s.len;
    return dst;
}

const MergeMark = struct { byte_off: usize, rank: u32 };

const MergeCapture = struct {
    /// Full `[...]` slice of `"merges"` in the source buffer.
    raw: []const u8 = "",
    marks: [256]MergeMark = undefined,
    mark_count: usize = 0,
};

const VocabEntry = struct { off: usize, len: usize, id: u32 };
const AddedEntry = struct { off: usize, len: usize, id: u32, special: bool };
const ResolvedMerge = struct { key: u64, rank: u32, id: u32 };

/// Zero-DOM streaming RFC 8259 JSON cursor for large `tokenizer.json` files.
const JsonCursor = struct {
    src: []const u8,
    pos: usize = 0,

    inline fn skipWs(self: *JsonCursor) void {
        const s = self.src;
        var p = self.pos;
        while (p < s.len) : (p += 1) {
            switch (s[p]) {
                ' ', '\t', '\r', '\n' => {},
                else => break,
            }
        }
        self.pos = p;
    }

    inline fn peek(self: *JsonCursor) ?u8 {
        self.skipWs();
        return if (self.pos < self.src.len) self.src[self.pos] else null;
    }

    inline fn expectByte(self: *JsonCursor, ch: u8) !void {
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] != ch) return error.InvalidTokenizerJson;
        self.pos += 1;
    }

    fn parseHex4(self: *JsonCursor) !u16 {
        if (self.pos + 4 > self.src.len) return error.InvalidTokenizerJson;
        var val: u16 = 0;
        for (self.src[self.pos .. self.pos + 4]) |ch| {
            const d: u16 = switch (ch) {
                '0'...'9' => ch - '0',
                'a'...'f' => ch - 'a' + 10,
                'A'...'F' => ch - 'A' + 10,
                else => return error.InvalidTokenizerJson,
            };
            val = (val << 4) | d;
        }
        self.pos += 4;
        return val;
    }

    fn appendEscapedTail(self: *JsonCursor, a: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        const s = self.src;
        var seg_start = self.pos;
        while (self.pos < s.len) {
            const c = s[self.pos];
            if (c == '"') {
                if (self.pos > seg_start) try out.appendSlice(a, s[seg_start..self.pos]);
                self.pos += 1;
                return;
            }
            if (c < 0x20) return error.InvalidTokenizerJson;
            if (c == '\\') {
                if (self.pos > seg_start) try out.appendSlice(a, s[seg_start..self.pos]);
                self.pos += 1;
                if (self.pos >= s.len) return error.InvalidTokenizerJson;
                const esc = s[self.pos];
                self.pos += 1;
                switch (esc) {
                    '"' => try out.append(a, '"'),
                    '\\' => try out.append(a, '\\'),
                    '/' => try out.append(a, '/'),
                    'b' => try out.append(a, 0x08),
                    'f' => try out.append(a, 0x0C),
                    'n' => try out.append(a, '\n'),
                    'r' => try out.append(a, '\r'),
                    't' => try out.append(a, '\t'),
                    'u' => {
                        const cu1 = try self.parseHex4();
                        var cp: u21 = cu1;
                        if (cu1 >= 0xD800 and cu1 <= 0xDBFF) {
                            if (self.pos + 2 > s.len or s[self.pos] != '\\' or s[self.pos + 1] != 'u') return error.InvalidTokenizerJson;
                            self.pos += 2;
                            const cu2 = try self.parseHex4();
                            if (cu2 < 0xDC00 or cu2 > 0xDFFF) return error.InvalidTokenizerJson;
                            cp = 0x10000 + ((@as(u21, cu1 - 0xD800) << 10) | @as(u21, cu2 - 0xDC00));
                        } else if (cu1 >= 0xDC00 and cu1 <= 0xDFFF) {
                            return error.InvalidTokenizerJson;
                        }
                        var ubuf: [4]u8 = undefined;
                        const ulen = std.unicode.utf8Encode(cp, &ubuf) catch return error.InvalidTokenizerJson;
                        try out.appendSlice(a, ubuf[0..ulen]);
                    },
                    else => return error.InvalidTokenizerJson,
                }
                seg_start = self.pos;
            } else {
                self.pos += 1;
            }
        }
        return error.InvalidTokenizerJson;
    }

    fn parseStringAppend(self: *JsonCursor, a: std.mem.Allocator, out: *std.ArrayList(u8)) !struct { off: usize, len: usize } {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '"') return error.InvalidTokenizerJson;
        self.pos += 1;
        const off = out.items.len;
        const start = self.pos;
        while (self.pos < s.len) {
            const c = s[self.pos];
            if (c == '"') {
                try out.appendSlice(a, s[start..self.pos]);
                self.pos += 1;
                return .{ .off = off, .len = out.items.len - off };
            }
            if (c < 0x20) return error.InvalidTokenizerJson;
            if (c == '\\') {
                if (self.pos > start) try out.appendSlice(a, s[start..self.pos]);
                try self.appendEscapedTail(a, out);
                return .{ .off = off, .len = out.items.len - off };
            }
            self.pos += 1;
        }
        return error.InvalidTokenizerJson;
    }

    fn parseStringSlice(self: *JsonCursor, a: std.mem.Allocator, scratch: *std.ArrayList(u8)) ![]const u8 {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '"') return error.InvalidTokenizerJson;
        self.pos += 1;
        const start = self.pos;
        while (self.pos < s.len) {
            const c = s[self.pos];
            if (c == '"') {
                const slice = s[start..self.pos];
                self.pos += 1;
                return slice;
            }
            if (c < 0x20) return error.InvalidTokenizerJson;
            if (c == '\\') {
                scratch.clearRetainingCapacity();
                if (self.pos > start) try scratch.appendSlice(a, s[start..self.pos]);
                try self.appendEscapedTail(a, scratch);
                return scratch.items;
            }
            self.pos += 1;
        }
        return error.InvalidTokenizerJson;
    }

    fn parseU32(self: *JsonCursor) !u32 {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] < '0' or s[self.pos] > '9') return error.InvalidTokenizerJson;
        var val: u64 = 0;
        while (self.pos < s.len and s[self.pos] >= '0' and s[self.pos] <= '9') : (self.pos += 1) {
            val = val * 10 + (s[self.pos] - '0');
            if (val > std.math.maxInt(u32)) return error.InvalidTokenizerJson;
        }
        return @intCast(val);
    }

    fn parseBoolOrSkip(self: *JsonCursor) !bool {
        const ch = self.peek() orelse return error.InvalidTokenizerJson;
        if (ch == 't' and std.mem.startsWith(u8, self.src[self.pos..], "true")) {
            self.pos += 4;
            return true;
        }
        if (ch == 'f' and std.mem.startsWith(u8, self.src[self.pos..], "false")) {
            self.pos += 5;
            return false;
        }
        try self.skipValue();
        return false;
    }

    fn skipString(self: *JsonCursor) !void {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '"') return error.InvalidTokenizerJson;
        self.pos += 1;
        while (self.pos < s.len) {
            const c = s[self.pos];
            if (c == '"') {
                self.pos += 1;
                return;
            }
            if (c == '\\') {
                self.pos += 2;
                if (self.pos > s.len) return error.InvalidTokenizerJson;
            } else {
                self.pos += 1;
            }
        }
        return error.InvalidTokenizerJson;
    }

    fn skipValue(self: *JsonCursor) !void {
        _ = try self.skipValueSlice();
    }

    fn skipValueSlice(self: *JsonCursor) ![]const u8 {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len) return error.InvalidTokenizerJson;
        const start = self.pos;
        const c0 = s[self.pos];
        if (c0 == '"') {
            try self.skipString();
            return s[start..self.pos];
        }
        if (c0 == '{' or c0 == '[') {
            var depth: usize = 1;
            self.pos += 1;
            var in_str = false;
            while (self.pos < s.len and depth > 0) : (self.pos += 1) {
                const c = s[self.pos];
                if (in_str) {
                    if (c == '\\') {
                        self.pos += 1;
                        if (self.pos >= s.len) return error.InvalidTokenizerJson;
                    } else if (c == '"') {
                        in_str = false;
                    }
                } else switch (c) {
                    '"' => in_str = true,
                    '{', '[' => depth += 1,
                    '}', ']' => depth -= 1,
                    else => {},
                }
            }
            if (depth != 0) return error.InvalidTokenizerJson;
            return s[start..self.pos];
        }
        while (self.pos < s.len) : (self.pos += 1) {
            switch (s[self.pos]) {
                ' ', '\t', '\r', '\n', ',', '}', ']' => break,
                else => {},
            }
        }
        if (self.pos == start) return error.InvalidTokenizerJson;
        return s[start..self.pos];
    }

    /// Scans `"merges": [...]` in one pass and records up to 256 evenly spaced top-level element
    /// boundary checkpoints so parallel workers can slice the array in O(1).
    fn captureMergesArray(self: *JsonCursor) !MergeCapture {
        self.skipWs();
        const s = self.src;
        if (self.pos >= s.len or s[self.pos] != '[') return error.InvalidTokenizerJson;
        const start = self.pos;
        self.pos += 1;
        var cap = MergeCapture{};
        var depth: usize = 0;
        var in_str = false;
        var elem_rank: u32 = 0;
        const est_elems: usize = @max(1, (s.len - start) / 14);
        const stride: u32 = @intCast(@max(256, est_elems / 240));
        var next_mark_rank: u32 = stride;

        while (self.pos < s.len) : (self.pos += 1) {
            const c = s[self.pos];
            if (in_str) {
                if (c == '\\') {
                    self.pos += 1;
                    if (self.pos >= s.len) return error.InvalidTokenizerJson;
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            switch (c) {
                '"' => in_str = true,
                '[', '{' => depth += 1,
                '}' => {
                    if (depth == 0) return error.InvalidTokenizerJson;
                    depth -= 1;
                },
                ']' => {
                    if (depth == 0) {
                        self.pos += 1;
                        cap.raw = s[start..self.pos];
                        return cap;
                    }
                    depth -= 1;
                },
                ',' => if (depth == 0) {
                    elem_rank += 1;
                    if (elem_rank >= next_mark_rank and cap.mark_count < cap.marks.len) {
                        cap.marks[cap.mark_count] = .{ .byte_off = self.pos - start, .rank = elem_rank };
                        cap.mark_count += 1;
                        next_mark_rank += stride;
                    }
                },
                else => {},
            }
        }
        return error.InvalidTokenizerJson;
    }
};

fn parseSmallJson(a: std.mem.Allocator, raw: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, a, raw, .{});
}

fn parseOneMergeEntry(
    cur: *JsonCursor,
    a: std.mem.Allocator,
    left_scratch: *std.ArrayList(u8),
    right_scratch: *std.ArrayList(u8),
) !?Tokenizer.MergePair {
    const ch = cur.peek() orelse return error.InvalidTokenizerJson;
    if (ch == '[') {
        const arr_start = cur.pos;
        cur.pos += 1;
        if (cur.peek() != '"') {
            cur.pos = arr_start;
            try cur.skipValue();
            return null;
        }
        const left = try cur.parseStringSlice(a, left_scratch);
        if (cur.peek() != ',') {
            while (cur.peek()) |c| {
                if (c == ']') {
                    cur.pos += 1;
                    return null;
                }
                if (c == ',') cur.pos += 1;
                try cur.skipValue();
            }
            return error.InvalidTokenizerJson;
        }
        cur.pos += 1;
        if (cur.peek() != '"') {
            while (cur.peek()) |c| {
                if (c == ']') {
                    cur.pos += 1;
                    return null;
                }
                if (c == ',') cur.pos += 1;
                try cur.skipValue();
            }
            return error.InvalidTokenizerJson;
        }
        const right = try cur.parseStringSlice(a, right_scratch);
        while (cur.peek()) |c| {
            if (c == ']') {
                cur.pos += 1;
                return .{ .left = left, .right = right };
            }
            if (c == ',') {
                cur.pos += 1;
                try cur.skipValue();
            } else return error.InvalidTokenizerJson;
        }
        return error.InvalidTokenizerJson;
    }
    if (ch == '"') {
        const line = try cur.parseStringSlice(a, left_scratch);
        const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return null;
        return .{ .left = line[0..sp], .right = line[sp + 1 ..] };
    }
    try cur.skipValue();
    return null;
}

const MergeChunkTask = struct {
    allocator: std.mem.Allocator,
    vocab: *const std.StringHashMap(u32),
    slice: []const u8,
    base_rank: u32,
    out: std.ArrayList(ResolvedMerge) = .empty,
    all_id_ok: bool = true,
    err: ?anyerror = null,

    fn run(self: *MergeChunkTask) void {
        resolveMergeChunk(self.allocator, self.vocab, self.slice, self.base_rank, &self.out, &self.all_id_ok) catch |e| {
            self.err = e;
        };
    }
};

fn resolveMergeChunk(
    a: std.mem.Allocator,
    vocab: *const std.StringHashMap(u32),
    slice: []const u8,
    base_rank: u32,
    out: *std.ArrayList(ResolvedMerge),
    all_id_ok: *bool,
) !void {
    if (slice.len >= 256) try out.ensureTotalCapacity(a, slice.len / 14 + 32);
    var cur = JsonCursor{ .src = slice };
    var ls: std.ArrayList(u8) = .empty;
    defer ls.deinit(a);
    var rs: std.ArrayList(u8) = .empty;
    defer rs.deinit(a);
    var buf: [512]u8 = undefined;

    if (cur.peek() == null) return;
    var rank = base_rank;
    while (true) {
        if (try parseOneMergeEntry(&cur, a, &ls, &rs)) |pair| {
            const l = vocab.get(pair.left);
            const r = vocab.get(pair.right);
            const n = pair.left.len + pair.right.len;
            if (l == null or r == null or n > buf.len) {
                all_id_ok.* = false;
                return;
            }
            @memcpy(buf[0..pair.left.len], pair.left);
            @memcpy(buf[pair.left.len..n], pair.right);
            const id = vocab.get(buf[0..n]) orelse {
                all_id_ok.* = false;
                return;
            };
            try out.append(a, .{ .key = (@as(u64, l.?) << 32) | r.?, .rank = rank, .id = id });
        }
        rank += 1;
        const next = cur.peek() orelse break;
        if (next != ',') return error.InvalidTokenizerJson;
        cur.pos += 1;
        if (cur.peek() == null) break;
    }
}

fn resolveMergesParallel(
    a: std.mem.Allocator,
    vocab: *const std.StringHashMap(u32),
    cap: *const MergeCapture,
) !?std.HashMapUnmanaged(u64, Tokenizer.IdMerge, Tokenizer.IdPairContext, std.hash_map.default_max_load_percentage) {
    var table: std.HashMapUnmanaged(u64, Tokenizer.IdMerge, Tokenizer.IdPairContext, std.hash_map.default_max_load_percentage) = .empty;
    errdefer table.deinit(a);
    if (cap.raw.len < 2) return table;
    const inner = cap.raw[1 .. cap.raw.len - 1];
    var check_cur = JsonCursor{ .src = inner };
    if (check_cur.peek() == null) return table;

    const max_workers = 12;
    const cpu_count = std.Thread.getCpuCount() catch 6;
    const desired: usize = if (inner.len >= 32 * 1024 and cap.mark_count >= 2)
        @min(max_workers, @min(cpu_count, cap.mark_count + 1))
    else
        1;

    var tasks: [max_workers]MergeChunkTask = undefined;
    var threads: [max_workers]?std.Thread = @splat(null);
    var num_chunks: usize = 0;

    if (desired == 1) {
        tasks[0] = .{ .allocator = a, .vocab = vocab, .slice = inner, .base_rank = 0 };
        num_chunks = 1;
    } else {
        var cur_start: usize = 0;
        var cur_rank: u32 = 0;
        for (1..desired) |ci| {
            const mi = (ci * cap.mark_count) / desired;
            const mark = cap.marks[mi];
            // `mark.byte_off` is the offset of the byte AFTER `,` relative to `cap.raw[0]` (`[` at 0 -> inner starts at 1).
            const inner_end = mark.byte_off - 1; // `,` position in `inner`
            if (inner_end > cur_start and inner_end + 1 < inner.len) {
                tasks[num_chunks] = .{ .allocator = a, .vocab = vocab, .slice = inner[cur_start..inner_end], .base_rank = cur_rank };
                num_chunks += 1;
                cur_start = inner_end + 1;
                cur_rank = mark.rank;
            }
        }
        tasks[num_chunks] = .{ .allocator = a, .vocab = vocab, .slice = inner[cur_start..], .base_rank = cur_rank };
        num_chunks += 1;
    }

    defer {
        for (0..num_chunks) |i| {
            if (threads[i]) |t| {
                t.join();
                threads[i] = null;
            }
        }
        for (0..num_chunks) |i| tasks[i].out.deinit(a);
    }

    for (1..num_chunks) |i| {
        threads[i] = std.Thread.spawn(.{}, MergeChunkTask.run, .{&tasks[i]}) catch null;
    }
    tasks[0].run();
    for (1..num_chunks) |i| {
        if (threads[i] == null) tasks[i].run();
    }
    for (1..num_chunks) |i| {
        if (threads[i]) |t| {
            t.join();
            threads[i] = null;
        }
    }

    var total: usize = 0;
    for (0..num_chunks) |i| {
        if (tasks[i].err) |e| return e;
        if (!tasks[i].all_id_ok) return null;
        total += tasks[i].out.items.len;
    }

    try table.ensureTotalCapacity(a, @intCast(total));
    for (0..num_chunks) |i| {
        for (tasks[i].out.items) |m| {
            const got = table.getOrPutAssumeCapacity(m.key);
            if (got.found_existing) {
                table.deinit(a);
                return null;
            }
            got.value_ptr.* = .{ .rank = m.rank, .id = m.id };
        }
    }
    return table;
}

const StringMergeEntry = struct { loff: usize, llen: usize, roff: usize, rlen: usize, rank: u32 };

/// Fallback when a merge's halves or merged result are absent from `vocab` (or duplicate id pair):
/// appends merge strings onto `slab_buf` and populates string-keyed `merge_ranks`.
fn populateStringMerges(
    a: std.mem.Allocator,
    raw: []const u8,
    slab_buf: *std.ArrayList(u8),
    merge_ranks: *std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage),
) ![]StringMergeEntry {
    if (raw.len < 2) return &.{};
    const inner = raw[1 .. raw.len - 1];
    var cur = JsonCursor{ .src = inner };
    if (cur.peek() == null) return &.{};
    var ls: std.ArrayList(u8) = .empty;
    defer ls.deinit(a);
    var rs: std.ArrayList(u8) = .empty;
    defer rs.deinit(a);
    var entries: std.ArrayList(StringMergeEntry) = .empty;
    errdefer entries.deinit(a);
    var rank: u32 = 0;
    while (true) {
        if (try parseOneMergeEntry(&cur, a, &ls, &rs)) |pair| {
            const loff = slab_buf.items.len;
            try slab_buf.appendSlice(a, pair.left);
            const roff = slab_buf.items.len;
            try slab_buf.appendSlice(a, pair.right);
            try entries.append(a, .{ .loff = loff, .llen = pair.left.len, .roff = roff, .rlen = pair.right.len, .rank = rank });
        }
        rank += 1;
        const next = cur.peek() orelse break;
        if (next != ',') return error.InvalidTokenizerJson;
        cur.pos += 1;
        if (cur.peek() == null) break;
    }
    try merge_ranks.ensureTotalCapacity(@intCast(entries.items.len));
    return entries.toOwnedSlice(a);
}

/// Parse a `tokenizer.json`-shaped JSON document into a `Tokenizer`. Split out
/// from `loadTokenizer` so the slow-format loader (`loadTokenizerSlow`) can feed
/// synthesized content. Streams `vocab`, `added_tokens`, and `merges` without
/// building a full JSON DOM, packs strings into one flat `Tokenizer.string_slab`,
/// and resolves BPE merges into `id_merges` in parallel.
pub fn parseTokenizerContent(io: std.Io, allocator: std.mem.Allocator, content: []const u8) !Tokenizer {
    const parse_alloc = large_page.scoped(allocator);
    var sw = io_util.Stopwatch.init(io);
    var cur = JsonCursor{ .src = content };
    var key_scratch: std.ArrayList(u8) = .empty;
    defer key_scratch.deinit(parse_alloc);
    var val_scratch: std.ArrayList(u8) = .empty;
    defer val_scratch.deinit(parse_alloc);

    var slab_buf: std.ArrayList(u8) = .empty;
    errdefer slab_buf.deinit(allocator);
    try slab_buf.ensureTotalCapacity(allocator, @min(content.len / 4, 8 * 1024 * 1024));

    var vocab_entries: std.ArrayList(VocabEntry) = .empty;
    defer vocab_entries.deinit(parse_alloc);
    var added_entries: std.ArrayList(AddedEntry) = .empty;
    defer added_entries.deinit(parse_alloc);

    var merges_cap: ?MergeCapture = null;
    var pre_tok_raw: ?[]const u8 = null;
    var decoder_raw: ?[]const u8 = null;
    var normalizer_raw: ?[]const u8 = null;
    var post_proc_raw: ?[]const u8 = null;

    var tok_type: TokenizerType = .sentencepiece_bpe;
    var byte_fallback = false;
    var ignore_merges = false;
    var wordpiece_max_chars: usize = 100;
    var fuse_unk = false;
    var unk_token_buf: std.ArrayList(u8) = .empty;
    defer unk_token_buf.deinit(parse_alloc);
    var has_unk_token = false;

    try cur.expectByte('{');
    if (cur.peek() != '}') {
        while (true) {
            const top_key = try cur.parseStringSlice(parse_alloc, &key_scratch);
            try cur.expectByte(':');
            if (std.mem.eql(u8, top_key, "model")) {
                try cur.expectByte('{');
                if (cur.peek() != '}') {
                    while (true) {
                        const mk = try cur.parseStringSlice(parse_alloc, &key_scratch);
                        try cur.expectByte(':');
                        if (std.mem.eql(u8, mk, "type")) {
                            if (cur.peek() == '"') {
                                const mv = try cur.parseStringSlice(parse_alloc, &val_scratch);
                                if (std.mem.eql(u8, mv, "WordPiece")) tok_type = .wordpiece;
                            } else {
                                try cur.skipValue();
                            }
                        } else if (std.mem.eql(u8, mk, "vocab")) {
                            try cur.expectByte('{');
                            if (cur.peek() != '}') {
                                while (true) {
                                    const s = try cur.parseStringAppend(allocator, &slab_buf);
                                    try cur.expectByte(':');
                                    const id = try cur.parseU32();
                                    try vocab_entries.append(parse_alloc, .{ .off = s.off, .len = s.len, .id = id });
                                    const nc = cur.peek() orelse return error.InvalidTokenizerJson;
                                    if (nc == ',') {
                                        cur.pos += 1;
                                    } else if (nc == '}') {
                                        break;
                                    } else return error.InvalidTokenizerJson;
                                }
                            }
                            try cur.expectByte('}');
                        } else if (std.mem.eql(u8, mk, "merges")) {
                            if (cur.peek() == '[') {
                                merges_cap = try cur.captureMergesArray();
                            } else {
                                try cur.skipValue();
                            }
                        } else if (std.mem.eql(u8, mk, "byte_fallback")) {
                            byte_fallback = try cur.parseBoolOrSkip();
                        } else if (std.mem.eql(u8, mk, "ignore_merges")) {
                            ignore_merges = try cur.parseBoolOrSkip();
                        } else if (std.mem.eql(u8, mk, "fuse_unk")) {
                            fuse_unk = try cur.parseBoolOrSkip();
                        } else if (std.mem.eql(u8, mk, "max_input_chars_per_word")) {
                            const ch = cur.peek() orelse return error.InvalidTokenizerJson;
                            if (ch >= '1' and ch <= '9') {
                                wordpiece_max_chars = try cur.parseU32();
                            } else {
                                try cur.skipValue();
                            }
                        } else if (std.mem.eql(u8, mk, "unk_token")) {
                            if (cur.peek() == '"') {
                                unk_token_buf.clearRetainingCapacity();
                                _ = try cur.parseStringAppend(parse_alloc, &unk_token_buf);
                                has_unk_token = true;
                            } else {
                                try cur.skipValue();
                            }
                        } else {
                            try cur.skipValue();
                        }
                        const nc = cur.peek() orelse return error.InvalidTokenizerJson;
                        if (nc == ',') {
                            cur.pos += 1;
                        } else if (nc == '}') {
                            break;
                        } else return error.InvalidTokenizerJson;
                    }
                }
                try cur.expectByte('}');
            } else if (std.mem.eql(u8, top_key, "added_tokens")) {
                if (cur.peek() == '[') {
                    cur.pos += 1;
                    if (cur.peek() != ']') {
                        while (true) {
                            try cur.expectByte('{');
                            var entry_off: usize = 0;
                            var entry_len: usize = 0;
                            var entry_id: u32 = 0;
                            var entry_special = false;
                            if (cur.peek() != '}') {
                                while (true) {
                                    const ak = try cur.parseStringSlice(parse_alloc, &key_scratch);
                                    try cur.expectByte(':');
                                    if (std.mem.eql(u8, ak, "content")) {
                                        const s = try cur.parseStringAppend(allocator, &slab_buf);
                                        entry_off = s.off;
                                        entry_len = s.len;
                                    } else if (std.mem.eql(u8, ak, "id")) {
                                        entry_id = try cur.parseU32();
                                    } else if (std.mem.eql(u8, ak, "special")) {
                                        entry_special = try cur.parseBoolOrSkip();
                                    } else {
                                        try cur.skipValue();
                                    }
                                    const nc = cur.peek() orelse return error.InvalidTokenizerJson;
                                    if (nc == ',') {
                                        cur.pos += 1;
                                    } else if (nc == '}') {
                                        break;
                                    } else return error.InvalidTokenizerJson;
                                }
                            }
                            try cur.expectByte('}');
                            try added_entries.append(parse_alloc, .{ .off = entry_off, .len = entry_len, .id = entry_id, .special = entry_special });
                            const nc = cur.peek() orelse return error.InvalidTokenizerJson;
                            if (nc == ',') {
                                cur.pos += 1;
                            } else if (nc == ']') {
                                break;
                            } else return error.InvalidTokenizerJson;
                        }
                    }
                    try cur.expectByte(']');
                } else {
                    try cur.skipValue();
                }
            } else if (std.mem.eql(u8, top_key, "pre_tokenizer")) {
                pre_tok_raw = try cur.skipValueSlice();
            } else if (std.mem.eql(u8, top_key, "decoder")) {
                decoder_raw = try cur.skipValueSlice();
            } else if (std.mem.eql(u8, top_key, "normalizer")) {
                normalizer_raw = try cur.skipValueSlice();
            } else if (std.mem.eql(u8, top_key, "post_processor")) {
                post_proc_raw = try cur.skipValueSlice();
            } else {
                try cur.skipValue();
            }
            const nc = cur.peek() orelse return error.InvalidTokenizerJson;
            if (nc == ',') {
                cur.pos += 1;
            } else if (nc == '}') {
                break;
            } else return error.InvalidTokenizerJson;
        }
    }
    try cur.expectByte('}');
    log.info("  streamed tokenizer ({d} MB) in {d}ms\n", .{ content.len / (1024 * 1024), sw.read() / std.time.ns_per_ms });

    var pre_tok_parsed: ?std.json.Parsed(std.json.Value) = if (pre_tok_raw) |raw| try parseSmallJson(parse_alloc, raw) else null;
    defer if (pre_tok_parsed) |*p| p.deinit();
    var decoder_parsed: ?std.json.Parsed(std.json.Value) = if (decoder_raw) |raw| try parseSmallJson(parse_alloc, raw) else null;
    defer if (decoder_parsed) |*p| p.deinit();
    var normalizer_parsed: ?std.json.Parsed(std.json.Value) = if (normalizer_raw) |raw| try parseSmallJson(parse_alloc, raw) else null;
    defer if (normalizer_parsed) |*p| p.deinit();
    var post_proc_parsed: ?std.json.Parsed(std.json.Value) = if (post_proc_raw) |raw| try parseSmallJson(parse_alloc, raw) else null;
    defer if (post_proc_parsed) |*p| p.deinit();

    if (tok_type != .wordpiece) {
        if (pre_tok_parsed) |p| if (p.value == .object and hasByteLevel(p.value)) {
            tok_type = .byte_level_bpe;
        };
    }

    var string_slab = try slab_buf.toOwnedSlice(allocator);
    errdefer allocator.free(string_slab);

    var vocab = std.StringHashMap(u32).init(allocator);
    errdefer vocab.deinit();
    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    errdefer id_to_token.deinit();
    try vocab.ensureTotalCapacity(@intCast(vocab_entries.items.len + added_entries.items.len));
    try id_to_token.ensureTotalCapacity(@intCast(vocab_entries.items.len + added_entries.items.len));

    sw = io_util.Stopwatch.init(io);
    for (vocab_entries.items) |e| {
        const key = string_slab[e.off .. e.off + e.len];
        vocab.putAssumeCapacity(key, e.id);
        id_to_token.putAssumeCapacity(e.id, key);
    }

    var special_tokens = std.StringHashMap(u32).init(allocator);
    errdefer special_tokens.deinit();
    try special_tokens.ensureTotalCapacity(@intCast(added_entries.items.len));
    var flagged = std.ArrayList(FlaggedSpecial).empty;
    errdefer flagged.deinit(allocator);
    for (added_entries.items) |e| {
        const content_str = string_slab[e.off .. e.off + e.len];
        special_tokens.putAssumeCapacity(content_str, e.id);
        if (e.special) try flagged.append(allocator, .{ .id = e.id, .content = content_str });
        if (!vocab.contains(content_str)) {
            vocab.putAssumeCapacity(content_str, e.id);
            id_to_token.putAssumeCapacity(e.id, content_str);
        }
    }
    log.info("  loaded {d} vocab entries in {d}ms\n", .{ vocab.count(), sw.read() / std.time.ns_per_ms });

    var merge_ranks = std.HashMap(
        Tokenizer.MergePair,
        u32,
        Tokenizer.MergePairContext,
        std.hash_map.default_max_load_percentage,
    ).init(allocator);
    errdefer merge_ranks.deinit();

    var id_merges: ?std.HashMapUnmanaged(u64, Tokenizer.IdMerge, Tokenizer.IdPairContext, std.hash_map.default_max_load_percentage) = null;
    errdefer if (id_merges) |*m| m.deinit(allocator);

    sw = io_util.Stopwatch.init(io);
    if (merges_cap) |*cap| {
        if (try resolveMergesParallel(allocator, &vocab, cap)) |resolved| {
            id_merges = resolved;
            log.info("  loaded {d} merges (parallel id_merges) in {d}ms\n", .{ resolved.count(), sw.read() / std.time.ns_per_ms });
        } else {
            // Rare fallback: a merge's half or result is absent from `vocab` (or duplicate id pair);
            // combine base slab + merge strings into one `string_slab` and remap existing slices.
            var combined: std.ArrayList(u8) = .empty;
            errdefer combined.deinit(allocator);
            try combined.appendSlice(allocator, string_slab);
            const merge_entries = try populateStringMerges(allocator, cap.raw, &combined, &merge_ranks);
            defer allocator.free(merge_entries);
            const new_slab = try combined.toOwnedSlice(allocator);
            allocator.free(string_slab);
            string_slab = new_slab;

            vocab.clearRetainingCapacity();
            id_to_token.clearRetainingCapacity();
            special_tokens.clearRetainingCapacity();
            flagged.clearRetainingCapacity();
            for (vocab_entries.items) |e| {
                const key = string_slab[e.off .. e.off + e.len];
                vocab.putAssumeCapacity(key, e.id);
                id_to_token.putAssumeCapacity(e.id, key);
            }
            for (added_entries.items) |e| {
                const content_str = string_slab[e.off .. e.off + e.len];
                special_tokens.putAssumeCapacity(content_str, e.id);
                if (e.special) try flagged.append(allocator, .{ .id = e.id, .content = content_str });
                if (!vocab.contains(content_str)) {
                    vocab.putAssumeCapacity(content_str, e.id);
                    id_to_token.putAssumeCapacity(e.id, content_str);
                }
            }
            for (merge_entries) |me| {
                try merge_ranks.put(.{
                    .left = string_slab[me.loff .. me.loff + me.llen],
                    .right = string_slab[me.roff .. me.roff + me.rlen],
                }, me.rank);
            }
            log.info("  loaded {d} merges (string fallback) in {d}ms\n", .{ merge_ranks.count(), sw.read() / std.time.ns_per_ms });
        }
    } else {
        id_merges = .empty;
    }

    const bos_id = special_tokens.get("<bos>") orelse special_tokens.get("<|startoftext|>") orelse special_tokens.get("[CLS]");
    const eos_id = special_tokens.get("<eos>") orelse special_tokens.get("<|im_end|>") orelse special_tokens.get("<|endoftext|>") orelse special_tokens.get("[SEP]");

    const byte_to_unicode = buildBytesToUnicode();
    var unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator);
    errdefer unicode_to_byte.deinit();
    for (0..256) |b| {
        try unicode_to_byte.put(byte_to_unicode[b], @intCast(b));
    }

    const total_merges = if (id_merges) |m| m.count() else merge_ranks.count();
    log.info("Tokenizer loaded: {d} vocab, {d} merges, {d} special tokens ({s})\n", .{
        vocab.count(),
        total_merges,
        special_tokens.count(),
        switch (tok_type) {
            .byte_level_bpe => "byte-level BPE",
            .sentencepiece_bpe => "SentencePiece BPE",
            .wordpiece => "WordPiece",
        },
    });

    var special_index = try Tokenizer.SpecialIndex.init(allocator, &special_tokens);
    errdefer special_index.deinit(allocator);
    const pt_val: ?std.json.Value = if (pre_tok_parsed) |p| p.value else null;
    const dec_val: ?std.json.Value = if (decoder_parsed) |p| p.value else null;
    const norm_val: ?std.json.Value = if (normalizer_parsed) |p| p.value else null;
    const pp_val: ?std.json.Value = if (post_proc_parsed) |p| p.value else null;

    var built: Tokenizer = .{
        .special_index = special_index,
        .vocab = vocab,
        .id_to_token = id_to_token,
        .merge_ranks = merge_ranks,
        .id_merges = id_merges,
        .allocator = allocator,
        .special_tokens = special_tokens,
        .flagged_specials = try flagged.toOwnedSlice(allocator),
        .tok_type = tok_type,
        .digit_group = if (pt_val) |pt| digitGroupFromPreTokenizer(pt) else 1,
        .pretok_style = if (pt_val) |pt| pretokStyleFromPreTokenizer(pt) else .gpt2,
        .isolated_runs = if (pt_val) |pt| isolatedRunsFromPreTokenizer(pt) else .{},
        .metaspace_prepend = if (pt_val) |pt| metaspaceFromPreTokenizer(pt).prepend else .never,
        .metaspace_split = if (pt_val) |pt| metaspaceFromPreTokenizer(pt).split else false,
        .byte_fallback = byte_fallback,
        .ignore_merges = ignore_merges,
        .wordpiece_max_chars = wordpiece_max_chars,
        .fuse_unk = fuse_unk,
        .unk_id = if (has_unk_token) vocab.get(unk_token_buf.items) else null,
        .byte_fallback_decode = if (dec_val) |d| decoderHasByteFallback(d) else false,
        .nfc = if (norm_val) |n| normalizerHasNfc(n) else false,
        .appended_special = if (pp_val) |pp| appendedSpecialId(pp, &special_tokens) else null,
        .byte_to_unicode = byte_to_unicode,
        .unicode_to_byte = unicode_to_byte,
        .bos_id = bos_id,
        .eos_id = eos_id,
        .string_slab = string_slab,
    };
    if (built.installMarkerAliases()) log.info("Tokenizer: K2-Horizon markers alias to <think> / GLM tool tags\n", .{});
    return built;
}

/// Digits per pre-token from the tokenizer.json `pre_tokenizer` spec: a
/// `Split` rule (top-level or inside a `Sequence`) whose regex is exactly
/// `\p{N}{1,3}` selects 3-digit grouping; anything else keeps the GPT-2
/// single-digit rule. Deliberately exact-match — an unrecognized digit rule
/// keeps the conservative behavior rather than guessing.
pub fn digitGroupFromPreTokenizer(pt: std.json.Value) u8 {
    if (pt != .object) return 1;
    if (splitRegexIsDigits13(pt)) return 3;
    var group: u8 = 1;
    if (pt.object.get("pretokenizers")) |list| {
        if (list == .array) {
            for (list.array.items) |sub| {
                if (sub != .object) continue;
                if (splitRegexIsDigits13(sub)) group = 3;
                // A later `Digits(individual_digits)` rule re-splits every
                // group the {1,3} rule formed (Spark-X2.5).
                if (isIndividualDigitsRule(sub)) group = 1;
            }
        }
    }
    return group;
}

fn isIndividualDigitsRule(node: std.json.Value) bool {
    const t = node.object.get("type") orelse return false;
    if (t != .string or !std.mem.eql(u8, t.string, "Digits")) return false;
    const ind = node.object.get("individual_digits") orelse return false;
    return ind == .bool and ind.bool;
}

/// Pre-tokenizer grammar from the tokenizer.json Split regex. The muse /
/// Llama-3 family ships ONE combined pattern whose signature is the attached
/// contraction group PLUS the {1,3} digit rule — the exact-match digit
/// detection alone misses it because `\p{N}{1,3}` is an alternation branch,
/// not the whole regex (live: "84" served per-digit, the model
/// echoed "8 4" — the DSV4 echo-precision class on a new spelling).
pub fn pretokStyleFromPreTokenizer(pt: std.json.Value) PretokStyle {
    if (pt != .object) return .gpt2;
    if (casedStyleOf(pt)) |style| return style;
    if (pt.object.get("pretokenizers")) |list| {
        if (list == .array) {
            for (list.array.items) |sub| {
                if (sub != .object) continue;
                if (casedStyleOf(sub)) |style| return style;
            }
        }
    }
    return .gpt2;
}

/// Only a Sequence entry whose regex IS the class isolates it; the same class as a branch of a
/// combined regex (Llama-3's `\p{N}{1,3}`) does not.
pub fn isolatedRunsFromPreTokenizer(pt: std.json.Value) IsolatedRuns {
    var runs: IsolatedRuns = .{};
    if (pt != .object) return runs;
    const list = pt.object.get("pretokenizers") orelse return runs;
    if (list != .array) return runs;
    for (list.array.items) |sub| {
        if (sub != .object) continue;
        const rx = splitRegexOf(sub) orelse continue;
        if (std.mem.eql(u8, rx, "\\p{N}{1,3}")) runs.digits = true;
        if (std.mem.eql(u8, rx, "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+")) runs.cjk = true;
    }
    return runs;
}

fn casedStyleOf(node: std.json.Value) ?PretokStyle {
    const rx = splitRegexOf(node) orelse return null;
    if (!llama3StyleFromSplitRegex(rx)) return null;
    return if (std.mem.indexOf(u8, rx, "[\\r\\n/]") != null) .llama3 else .cased;
}

/// The cased grammar (Muse; Flint, whose digits are a Split of their own): the plain Llama-3
/// regex (`\p{L}+`, no case classes) is the gpt2 grammar with 3-digit groups.
pub fn llama3StyleFromSplitRegex(rx: []const u8) bool {
    return std.mem.indexOf(u8, rx, "'s|'t|'re|'ve|'m|'ll|'d") != null and
        std.mem.indexOf(u8, rx, "\\p{Lu}") != null;
}

fn splitRegexOf(node: std.json.Value) ?[]const u8 {
    const obj = node.object;
    const ty = obj.get("type") orelse return null;
    if (ty != .string or !std.mem.eql(u8, ty.string, "Split")) return null;
    const pat = obj.get("pattern") orelse return null;
    if (pat != .object) return null;
    const rx = pat.object.get("Regex") orelse return null;
    if (rx != .string) return null;
    return rx.string;
}

/// The digit rule is a BRANCH, not necessarily the whole pattern: DeepSeek-V4
/// gives `\p{N}{1,3}` its own Split entry, while LFM2.5-VL / Llama-3 bury it in
/// one combined alternation. An exact-match test reads the combined spelling as
/// per-digit, which puts every number in the prompt off-distribution — and the
/// style detector cannot stand in for it, since a checkpoint can carry this
/// digit rule with a non-Llama-3 contraction group (LFM2.5-VL does).
fn splitRegexIsDigits13(node: std.json.Value) bool {
    const rx = splitRegexOf(node) orelse return false;
    return std.mem.indexOf(u8, rx, "\\p{N}{1,3}") != null;
}

/// Parse one BPE merge entry, accepting both on-disk formats:
///   - 2-element array `["left","right"]` (newer HF: Qwen3, Gemma 4)
///   - space-joined string `"left right"` (GPT-2-style: Qwen2.5, many Llama/Mistral)
/// Returns null for malformed entries (skip). The returned slices borrow from
/// `merge_val`'s backing arena, same lifetime as the array-format halves.
pub fn parseMergePair(merge_val: std.json.Value) ?Tokenizer.MergePair {
    switch (merge_val) {
        .array => |pair| {
            if (pair.items.len < 2) return null;
            if (pair.items[0] != .string or pair.items[1] != .string) return null;
            return .{ .left = pair.items[0].string, .right = pair.items[1].string };
        },
        .string => |s| {
            // Split on the FIRST space: byte-level BPE encodes spaces as 'Ġ',
            // so neither half contains a literal space separator.
            const sp = std.mem.indexOfScalar(u8, s, ' ') orelse return null;
            return .{ .left = s[0..sp], .right = s[sp + 1 ..] };
        },
        else => return null,
    }
}

/// Check if a pre_tokenizer JSON value contains a ByteLevel type.
pub const MetaspacePrepend = enum { never, first, always };
pub const MetaspaceOpts = struct { prepend: MetaspacePrepend = .never, split: bool = false };

/// `Metaspace` pre-tokenizer options from tokenizer.json (top-level or inside
/// a `Sequence`). Absent → both false, which is the pre-existing behaviour
/// (Gemma 4's `Split " " MergedWithPrevious` never reaches here).
/// `<0xNN>` -> NN, null for any other token.
pub fn byteTokenValue(token: []const u8) ?u8 {
    if (token.len != 6 or !std.mem.startsWith(u8, token, "<0x") or token[5] != '>') return null;
    return std.fmt.parseInt(u8, token[3..5], 16) catch null;
}

pub fn flushByteRun(allocator: std.mem.Allocator, out: *std.ArrayList(u8), pending: *std.ArrayList(u8)) !void {
    if (pending.items.len == 0) return;
    if (std.unicode.utf8ValidateSlice(pending.items)) {
        try out.appendSlice(allocator, pending.items);
    } else {
        for (pending.items) |_| try out.appendSlice(allocator, "\xef\xbf\xbd");
    }
    pending.clearRetainingCapacity();
}

/// True when the tokenizer.json `decoder` is `ByteFallback` or a `Sequence`
/// containing one.
pub fn decoderHasByteFallback(dec: std.json.Value) bool {
    if (dec != .object) return false;
    const t = dec.object.get("type") orelse return false;
    if (t == .string and std.mem.eql(u8, t.string, "ByteFallback")) return true;
    if (t == .string and std.mem.eql(u8, t.string, "Sequence")) {
        const subs = dec.object.get("decoders") orelse return false;
        if (subs != .array) return false;
        for (subs.array.items) |sub| if (decoderHasByteFallback(sub)) return true;
    }
    return false;
}

/// The `normalizer` is `NFC` or a `Sequence` holding one.
pub fn normalizerHasNfc(n: std.json.Value) bool {
    if (n != .object) return false;
    const t = n.object.get("type") orelse return false;
    if (t != .string) return false;
    if (std.mem.eql(u8, t.string, "NFC")) return true;
    if (!std.mem.eql(u8, t.string, "Sequence")) return false;
    const subs = n.object.get("normalizers") orelse return false;
    if (subs != .array) return false;
    for (subs.array.items) |sub| if (normalizerHasNfc(sub)) return true;
    return false;
}

/// The id of the `SpecialToken` a `TemplateProcessing` (top-level or inside a `Sequence`) puts
/// LAST in its `single` template, or null when nothing is appended.
pub fn appendedSpecialId(pp: std.json.Value, specials: *const std.StringHashMap(u32)) ?u32 {
    if (pp != .object) return null;
    const t = pp.object.get("type") orelse return null;
    if (t != .string) return null;
    if (std.mem.eql(u8, t.string, "Sequence")) {
        const subs = pp.object.get("processors") orelse return null;
        if (subs != .array) return null;
        for (subs.array.items) |sub| if (appendedSpecialId(sub, specials)) |id| return id;
        return null;
    }
    if (!std.mem.eql(u8, t.string, "TemplateProcessing")) return null;
    const single = pp.object.get("single") orelse return null;
    if (single != .array or single.array.items.len == 0) return null;
    const last = single.array.items[single.array.items.len - 1];
    if (last != .object) return null;
    const st = last.object.get("SpecialToken") orelse return null;
    if (st != .object) return null;
    const name = st.object.get("id") orelse return null;
    return if (name == .string) specials.get(name.string) else null;
}

pub fn metaspaceFromPreTokenizer(pt: std.json.Value) MetaspaceOpts {
    if (pt != .object) return .{};
    const t = pt.object.get("type") orelse return .{};
    if (t != .string) return .{};
    if (std.mem.eql(u8, t.string, "Sequence")) {
        if (pt.object.get("pretokenizers")) |pts| {
            if (pts == .array) for (pts.array.items) |sub| {
                const o = metaspaceFromPreTokenizer(sub);
                if (o.prepend != .never or o.split) return o;
            };
        }
        return .{};
    }
    if (!std.mem.eql(u8, t.string, "Metaspace")) return .{};
    var opts = MetaspaceOpts{ .prepend = .always, .split = true };
    if (pt.object.get("prepend_scheme")) |ps| {
        if (ps == .string) opts.prepend = std.meta.stringToEnum(MetaspacePrepend, ps.string) orelse .always;
    }
    if (pt.object.get("split")) |sp| {
        if (sp == .bool) opts.split = sp.bool;
    }
    return opts;
}

test "tokenizerDir: the root's tokenizer.json, else tokenizer-compat/ when only it holds one (Qwen4's release)" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];

    const none = try tokenizerDir(io, a, root);
    defer a.free(none);
    try std.testing.expectEqualStrings(root, none);

    try tmp.dir.createDirPath(io, "tokenizer-compat");
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = "{}" });
    const compat = try tokenizerDir(io, a, root);
    defer a.free(compat);
    try std.testing.expect(std.mem.endsWith(u8, compat, "/tokenizer-compat"));

    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    const own = try tokenizerDir(io, a, root);
    defer a.free(own);
    try std.testing.expectEqualStrings(root, own);
}

fn buildMiniTekkenJson(a: std.mem.Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"version\":\"v15\",\"default_num_special_tokens\":1000,\"default_vocab_size\":1269},\"vocab\":[");
    const enc = std.base64.standard.Encoder;
    var b64: [32]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try buf.append(a, ',');
        const single = [_]u8{@intCast(b)};
        const s = enc.encode(&b64, &single);
        try buf.print(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, s });
    }
    const extras = [_][]const u8{ "he", "ll", "lo", "llo", "hello", " world", "12", "345", "Москва", "Россия", "книга", "Αθήνα", "Ελλάδα" };
    for (extras, 0..) |tok, idx| {
        const s = enc.encode(&b64, tok);
        try buf.print(a, ",{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ 256 + idx, s });
    }
    try buf.appendSlice(a,
        \\],"special_tokens":[
        \\{"rank":0,"token_str":"<unk>","is_control":true},
        \\{"rank":1,"token_str":"<s>","is_control":true},
        \\{"rank":2,"token_str":"</s>","is_control":true},
        \\{"rank":3,"token_str":"[INST]","is_control":true},
        \\{"rank":4,"token_str":"[/INST]","is_control":true},
        \\{"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},
        \\{"rank":32,"token_str":"[ARGS]","is_control":true},
        \\{"rank":34,"token_str":"[THINK]","is_control":false},
        \\{"rank":35,"token_str":"[/THINK]","is_control":false},
        \\{"rank":38,"token_str":"<SPECIAL_38>","is_control":true}
        \\]}
    );
    return buf.toOwnedSlice(a);
}

test "parseTekkenContent: ID offset, rank BPE, RTL digits, specials, and round-trip" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const raw = try buildMiniTekkenJson(a);
    defer a.free(raw);

    var tok = try parseTekkenContent(io, a, raw);
    defer tok.deinit();

    try std.testing.expectEqual(@as(?u32, 0), tok.unk_id);
    try std.testing.expectEqual(@as(?u32, 1), tok.bos_id);
    try std.testing.expectEqual(@as(?u32, 2), tok.eos_id);
    try std.testing.expectEqual(@as(?u32, 34), tok.specialTokenId("[THINK]"));
    try std.testing.expectEqual(@as(?u32, 35), tok.specialTokenId("[/THINK]"));
    try std.testing.expectEqual(@as(?u32, 9), tok.specialTokenId("[TOOL_CALLS]"));
    try std.testing.expectEqual(@as(?u32, 32), tok.specialTokenId("[ARGS]"));

    // Whole-word vocab hit ("hello" = rank 260 -> id 1260; " world" = rank 261 -> id 1261)
    const hw = try tok.encode(a, "hello world");
    defer a.free(hw);
    try std.testing.expectEqualSlices(u32, &.{ 1260, 1261 }, hw);

    // Partial BPE merge ("hell" -> "he"(1256) + "ll"(1257), because "he" & "ll" exist in vocab)
    const partial = try tok.encode(a, "hell");
    defer a.free(partial);
    try std.testing.expectEqualSlices(u32, &.{ 1256, 1257 }, partial);

    // RTL 3-digit grouping: "12345" -> "12" (rank 262 -> 1262) + "345" (rank 263 -> 1263)
    const num = try tok.encode(a, "12345");
    defer a.free(num);
    try std.testing.expectEqualSlices(u32, &.{ 1262, 1263 }, num);

    // Unicode General Category case boundaries: "МоскваРоссия" -> ["Москва"(1264), "Россия"(1265)],
    // "книгаМосква" -> ["книга"(1266), "Москва"(1264)], "ΑθήναΕλλάδα" -> ["Αθήνα"(1267), "Ελλάδα"(1268)].
    const ru1 = try tok.encode(a, "МоскваРоссия");
    defer a.free(ru1);
    try std.testing.expectEqualSlices(u32, &.{ 1264, 1265 }, ru1);
    const ru2 = try tok.encode(a, "книгаМосква");
    defer a.free(ru2);
    try std.testing.expectEqualSlices(u32, &.{ 1266, 1264 }, ru2);
    const gr = try tok.encode(a, "ΑθήναΕλλάδα");
    defer a.free(gr);
    try std.testing.expectEqualSlices(u32, &.{ 1267, 1268 }, gr);

    // Specials + round-trip decode
    const prompt = "<s>[INST]hello world[/INST][THINK]hell[/THINK][TOOL_CALLS]hello[ARGS]{}</s>";
    const ids = try tok.encode(a, prompt);
    defer a.free(ids);
    try std.testing.expectEqual(@as(u32, 1), ids[0]);
    try std.testing.expectEqual(@as(u32, 3), ids[1]);
    try std.testing.expectEqual(@as(u32, 2), ids[ids.len - 1]);
    const decoded = try tok.decode(a, ids, false);
    defer a.free(decoded);
    try std.testing.expectEqualStrings(prompt, decoded);

    // `is_control: true` specials are flagged; `[THINK]`/`[/THINK]` (`is_control: false`) are not.
    var has_special38 = false;
    var has_think = false;
    for (tok.flagged_specials) |fs| {
        if (fs.id == 38) has_special38 = true;
        if (fs.id == 34 or fs.id == 35) has_think = true;
    }
    try std.testing.expect(has_special38 and !has_think);
}

test "loadTokenizerAny: loads tekken.json when tokenizer.json is absent" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const raw = try buildMiniTekkenJson(a);
    defer a.free(raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = raw });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = buf[0..try tmp.dir.realPath(io, &buf)];

    var tok = try loadTokenizerAny(io, a, dir_path);
    defer tok.deinit();
    try std.testing.expectEqual(@as(?u32, 1), tok.bos_id);
    try std.testing.expectEqual(@as(?u32, 2), tok.eos_id);
}

test "tekkenPreTokenize: RTL 3-digit grouping and no English contraction suffix" {
    const a = std.testing.allocator;
    const tekkenPreTokenize = @import("pretokenize.zig").tekkenPreTokenize;
    var words: std.ArrayList([]const u8) = .empty;
    defer {
        for (words.items) |w| a.free(w);
        words.deinit(a);
    }
    try tekkenPreTokenize(a, "don't 1234 12345 123456", &words);
    const want = [_][]const u8{ "don", "'t", " ", "1", "234", " ", "12", "345", " ", "123", "456" };
    try std.testing.expectEqual(want.len, words.items.len);
    for (want, words.items) |w, g| try std.testing.expectEqualStrings(w, g);
}

test "parseTokenizerContent streaming: escapes, parallel id_merges (>32KB), and string fallback" {
    const io = std.testing.io;
    const a = std.testing.allocator;

    // 1. Escapes (including \u0120 and surrogate pair U+1F600) + parallel >32KB merges array.
    var doc: std.ArrayList(u8) = .empty;
    defer doc.deinit(a);
    try doc.appendSlice(a, "{\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},\"model\":{\"type\":\"BPE\",\"vocab\":{");
    try doc.appendSlice(a, "\"\\u0120\":0,\"\\uD83D\\uDE00\":1,\"\\\"\":2");
    const n_pairs: usize = 2500;
    var next_id: u32 = 3;
    for (0..n_pairs) |i| {
        try doc.print(a, ",\"p{d}\":{d},\"q{d}\":{d},\"p{d}q{d}\":{d}", .{ i, next_id, i, next_id + 1, i, i, next_id + 2 });
        next_id += 3;
    }
    try doc.appendSlice(a, "},\"merges\":[");
    for (0..n_pairs) |i| {
        if (i > 0) try doc.append(a, ',');
        if (i % 2 == 0) {
            try doc.print(a, "[\"p{d}\",\"q{d}\"]", .{ i, i });
        } else {
            try doc.print(a, "\"p{d} q{d}\"", .{ i, i });
        }
    }
    try doc.appendSlice(a, "]},\"added_tokens\":[{\"id\":99999,\"content\":\"<|end|>\",\"special\":true}]}");

    var tok = try parseTokenizerContent(io, a, doc.items);
    defer tok.deinit();
    try std.testing.expectEqual(@as(?u32, 0), tok.vocab.get("\xc4\xa0"));
    try std.testing.expectEqual(@as(?u32, 1), tok.vocab.get("\xf0\x9f\x98\x80"));
    try std.testing.expectEqual(@as(?u32, 2), tok.vocab.get("\""));
    const idm = tok.id_merges orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(n_pairs, idm.count());
    try std.testing.expectEqual(n_pairs, tok.mergeCount());
    for (0..n_pairs) |i| {
        const lid: u32 = @intCast(3 + i * 3);
        const rid: u32 = lid + 1;
        const mid: u32 = lid + 2;
        const got = idm.get((@as(u64, lid) << 32) | rid) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, @intCast(i)), got.rank);
        try std.testing.expectEqual(mid, got.id);
    }

    // 2. Fallback to string merge_ranks when a merge references a token missing from vocab.
    const fb_raw =
        \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"],["missing","b"]]},
        \\"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
        \\"added_tokens":[{"id":3,"content":"<|end|>","special":true}]}
    ;
    var fb = try parseTokenizerContent(io, a, fb_raw);
    defer fb.deinit();
    try std.testing.expect(fb.id_merges == null);
    try std.testing.expectEqual(@as(usize, 2), fb.merge_ranks.count());
    try std.testing.expectEqual(@as(?u32, 0), fb.merge_ranks.get(.{ .left = "a", .right = "b" }));
    try std.testing.expectEqual(@as(?u32, 1), fb.merge_ranks.get(.{ .left = "missing", .right = "b" }));
}
