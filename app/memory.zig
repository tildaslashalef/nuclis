//! `inspect --context`: the memory a file needs at a context length, from
//! its tensors alone. Weights are the sum of every tensor's bytes across all
//! shards (family-agnostic: a family that keeps a shard off-GPU still has all
//! shards summed here); the cache is, per token, the output widths of each
//! block's own K and V projections, stored at the engine's cache precisions
//! A sparse attention's indexer keeps only its completed pooled block keys
//! (`1 / ratio` of `indexer.k_proj` per token, the block's entry of
//! `attention.compress_ratios`), stored at F16 beside an F16 cache and F32
//! beside a Q8_0 cache (the 16-row raw partial-block ring is constant). A block without its own K/V (shared KV)
//! adds nothing; a recurrent block's state is constant per sequence and is not
//! counted. A declared sliding window is not applied (which blocks slide is
//! the adapter's knowledge), so the cache is an upper bound whenever one is
//! declared. Pure, except `machineMemory`.
const std = @import("std");
const builtin = @import("builtin");
const inference = @import("inference");
const compare = @import("inventory.zig");

const Precision = inference.session.Precision;

pub const Row = struct {
    context: u64,
    cache_f16: u64,
    cache_q8_0: u64,
    total_f16: u64,
    total_q8_0: u64,
};

pub const Memory = struct {
    weights: u64,
    /// Number of weight shards summed into `weights` (1 for a single file).
    shards: u32 = 1,
    /// Blocks with their own K and V projections, and the values one token
    /// adds to all of them together, an indexer's keys and shares included.
    cache_blocks: u32,
    values_per_token: u64,
    /// Blocks holding recurrent state (`ssm_*` tensors), not counted.
    recurrent_blocks: u32,
    /// The declared window, when the file names one: the rows are then an
    /// upper bound.
    sliding_window: ?u64,
    declared_context: ?u64,
    rows: []const Row,
    /// This machine's memory (macOS `hw.memsize`); null where unknown.
    machine: ?u64,
};

/// The most context lengths one `--context` lists.
pub const max_contexts = 8;

/// `spec` is a comma-separated list of token counts and `max` (the declared
/// context length). Fails with `InvalidContext` on anything else, a zero,
/// `max` without a declared length, or more than `max_contexts` items.
pub fn estimate(arena: std.mem.Allocator, inv: compare.Inventory, weights: u64, spec: []const u8, machine: ?u64) !Memory {
    const declared = declaredContext(inv);
    var contexts: std.ArrayList(u64) = .empty;
    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |raw| {
        const item = std.mem.trim(u8, raw, " ");
        if (contexts.items.len == max_contexts) return error.InvalidContext;
        const n = if (std.mem.eql(u8, item, "max")) declared orelse return error.InvalidContext else std.fmt.parseInt(u64, item, 10) catch return error.InvalidContext;
        if (n == 0) return error.InvalidContext;
        try contexts.append(arena, n);
    }
    if (contexts.items.len == 0) return error.InvalidContext;

    // Per block: the K and V output widths, the indexer's key width, and
    // whether it is recurrent.
    const Block = struct { k: u64 = 0, v: u64 = 0, index: u64 = 0, recurrent: bool = false };
    var blocks: std.AutoArrayHashMapUnmanaged(u32, Block) = .empty;
    for (inv.tensors) |t| {
        const f = try compare.fold(arena, t.name, null);
        const block = f.block orelse continue;
        const b = try blocks.getOrPutValue(arena, block, .{});
        if (isIndexerKey(f.name)) {
            b.value_ptr.index += outputWidth(t.shape, inv.outermost_first);
        } else {
            if (isProjection(f.name, .k)) b.value_ptr.k += outputWidth(t.shape, inv.outermost_first);
            if (isProjection(f.name, .v)) b.value_ptr.v += outputWidth(t.shape, inv.outermost_first);
        }
        if (std.mem.indexOf(u8, f.name, ".ssm_") != null or std.mem.indexOf(u8, f.name, ".linear_attn.") != null) b.value_ptr.recurrent = true;
    }
    const ratios = try compressRatios(arena, inv);
    var cache_blocks: u32 = 0;
    var recurrent: u32 = 0;
    var per_token_f16: u64 = 0;
    var per_token_q8: u64 = 0;
    var values: u64 = 0;
    for (blocks.keys(), blocks.values()) |block, b| {
        if (b.recurrent) recurrent += 1;
        if (b.k == 0 and b.index == 0) continue;
        cache_blocks += 1;
        const share = blockKeyShare(b.index, if (block < ratios.len) ratios[block] else 0);
        const index = if (share != 0) share else b.index;
        values += b.k + b.v + index;
        per_token_f16 += Precision.f16.bytes(@intCast(b.k)) + Precision.f16.bytes(@intCast(b.v)) + Precision.f16.bytes(@intCast(index));
        per_token_q8 += Precision.q8_0.bytes(@intCast(b.k)) + Precision.q8_0.bytes(@intCast(b.v)) + Precision.f32.bytes(@intCast(index));
    }
    const rows = try arena.alloc(Row, contexts.items.len);
    for (contexts.items, rows) |n, *r| {
        const half = try std.math.mul(u64, n, per_token_f16);
        const q8 = try std.math.mul(u64, n, per_token_q8);
        r.* = .{ .context = n, .cache_f16 = half, .cache_q8_0 = q8, .total_f16 = try std.math.add(u64, weights, half), .total_q8_0 = try std.math.add(u64, weights, q8) };
    }
    return .{
        .weights = weights,
        .cache_blocks = cache_blocks,
        .values_per_token = values,
        .recurrent_blocks = recurrent,
        .sliding_window = slidingWindow(inv),
        .declared_context = declared,
        .rows = rows,
        .machine = machine,
    };
}

const Projection = enum { k, v };

/// `attn_k.weight` / `self_attn.k_proj.weight` and their V twins; a fused
/// QKV is not a cache (Qwen 3.5's is the recurrent block's).
fn isProjection(folded: []const u8, which: Projection) bool {
    const names: []const []const u8 = switch (which) {
        .k => &.{ ".attn_k.weight", ".k_proj.weight" },
        .v => &.{ ".attn_v.weight", ".v_proj.weight" },
    };
    for (names) |n| if (std.mem.endsWith(u8, folded, n)) return true;
    return false;
}

/// A sparse attention indexer's key projection, which `isProjection` would
/// otherwise count as the block's K.
fn isIndexerKey(folded: []const u8) bool {
    return std.mem.endsWith(u8, folded, ".indexer.k_proj.weight");
}

/// Values per row of a block's pooled key: an indexer key `width` wide
/// pooled over `ratio` rows, spread across them. None without a ratio, or
/// one that does not divide the key.
fn blockKeyShare(width: u64, ratio: u64) u64 {
    if (width == 0 or ratio == 0 or width % ratio != 0) return 0;
    return width / ratio;
}

/// Each block's `attention.compress_ratios` entry, by block; empty when the
/// file has none or the inventory does not spell the array out.
fn compressRatios(arena: std.mem.Allocator, inv: compare.Inventory) ![]const u64 {
    for (inv.keys) |k| {
        if (!std.mem.endsWith(u8, k.name, ".attention.compress_ratios")) continue;
        const text = k.value;
        if (text.len < 2 or text[0] != '[' or text[text.len - 1] != ']') return &.{};
        var out: std.ArrayList(u64) = .empty;
        var it = std.mem.splitScalar(u8, text[1 .. text.len - 1], ',');
        while (it.next()) |raw| {
            const n = std.fmt.parseInt(u64, std.mem.trim(u8, raw, " "), 10) catch return &.{};
            try out.append(arena, n);
        }
        return out.items;
    }
    return &.{};
}

/// A projection's output width: GGUF stores the innermost (input) dimension
/// first, safetensors the outermost (output) first.
fn outputWidth(shape: []const u64, outermost_first: bool) u64 {
    if (shape.len < 2) return 0;
    return if (outermost_first) shape[0] else shape[shape.len - 1];
}

fn declaredContext(inv: compare.Inventory) ?u64 {
    for (inv.keys) |k| {
        const base = if (std.mem.lastIndexOfScalar(u8, k.name, '.')) |i| k.name[i + 1 ..] else k.name;
        if (std.mem.eql(u8, base, "context_length") or std.mem.eql(u8, k.name, "max_position_embeddings") or std.mem.eql(u8, k.name, "text_config.max_position_embeddings")) {
            return std.fmt.parseInt(u64, k.value, 10) catch continue;
        }
    }
    return null;
}

fn slidingWindow(inv: compare.Inventory) ?u64 {
    for (inv.keys) |k| {
        const base = if (std.mem.lastIndexOfScalar(u8, k.name, '.')) |i| k.name[i + 1 ..] else k.name;
        if (std.mem.eql(u8, base, "sliding_window")) {
            const n = std.fmt.parseInt(u64, k.value, 10) catch continue;
            if (n > 0) return n;
        }
    }
    return null;
}

/// This machine's memory: macOS's `hw.memsize`; null elsewhere or when the
/// call fails.
pub fn machineMemory() ?u64 {
    if (comptime builtin.os.tag == .macos) {
        var value: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &value, &len, null, 0) != 0) return null;
        return value;
    }
    return null;
}

const testing = std.testing;

fn fixture(arena: std.mem.Allocator, document: anytype) !compare.Inventory {
    var doc = try document(testing.allocator);
    defer doc.deinit();
    return compare.fromGguf(arena, doc);
}

test "the cache counts blocks with their own K and V, at the engine's precisions" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const models = inference.chat.test_inventory;
    // Qwen4: 10 attention blocks and the MTP block hold K/V, 512 values each
    // at the cache's precision, and the sparse attention's compact block-key
    // share (128 / 4 = 32 values/token, F16 beside F16 and F32 beside Q8_0).
    // The 30 recurrent blocks and 16-row raw index rings hold constant state.
    const qwen = try estimate(a, try fixture(a, models.qwen4), 1000, "4096,max", null);
    try testing.expectEqual(@as(u32, 11), qwen.cache_blocks);
    try testing.expectEqual(@as(u32, 30), qwen.recurrent_blocks);
    try testing.expectEqual(@as(u64, 11 * (2 * 512 + 32)), qwen.values_per_token);
    try testing.expectEqual(@as(u64, 4096 * 11 * (2 * 512 * 2 + 32 * 2)), qwen.rows[0].cache_f16);
    try testing.expectEqual(@as(u64, 4096 * 11 * (2 * 512 / 32 * 34 + 32 * 4)), qwen.rows[0].cache_q8_0);
    try testing.expectEqual(qwen.rows[0].cache_f16 + 1000, qwen.rows[0].total_f16);
    try testing.expectEqual(@as(u64, 1048576), qwen.rows[1].context);
    try testing.expect(qwen.rows[0].cache_q8_0 < qwen.rows[0].cache_f16);
    // Gemma 4 E4B: the shared-KV blocks add nothing; a window is declared.
    const e4b = try estimate(a, try fixture(a, models.gemma4_e4b), 0, "1024", null);
    try testing.expect(e4b.cache_blocks > 0 and e4b.cache_blocks < 42);
    try testing.expect(e4b.sliding_window != null);
    try testing.expectError(error.InvalidContext, estimate(a, try fixture(a, models.qwen4), 0, "0", null));
    try testing.expectError(error.InvalidContext, estimate(a, try fixture(a, models.qwen4), 0, "4k", null));
    try testing.expectError(error.InvalidContext, estimate(a, try fixture(a, models.qwen4), 0, "1,2,3,4,5,6,7,8,9", null));
}

test "an indexer's pooled share comes from its block's compress ratio" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try testing.expect(isIndexerKey("blk.N.indexer.k_proj.weight"));
    try testing.expect(!isIndexerKey("blk.N.attn_k.weight"));
    try testing.expectEqual(@as(u64, 32), blockKeyShare(128, 4));
    try testing.expectEqual(@as(u64, 0), blockKeyShare(128, 0));
    try testing.expectEqual(@as(u64, 0), blockKeyShare(128, 3));
    try testing.expectEqual(@as(u64, 0), blockKeyShare(0, 4));
    const keys = [_]compare.Key{
        .{ .name = "general.architecture", .value = "x" },
        .{ .name = "x.attention.compress_ratios", .value = "[0, 4, 0, 8]" },
    };
    const ratios = try compressRatios(a, .{ .architecture = "x", .keys = &keys, .tensors = &.{} });
    try testing.expectEqualSlices(u64, &.{ 0, 4, 0, 8 }, ratios);
    // An array the inventory cut short, or only typed, gives no ratios.
    for ([_][]const u8{ "[4, 4, … 99 in all]", "int32[99]", "[]" }) |value| {
        const cut = [_]compare.Key{.{ .name = "x.attention.compress_ratios", .value = value }};
        try testing.expectEqual(@as(usize, 0), (try compressRatios(a, .{ .architecture = "x", .keys = &cut, .tensors = &.{} })).len);
    }
    try testing.expectEqual(@as(usize, 0), (try compressRatios(a, .{ .architecture = "x", .keys = &.{}, .tensors = &.{} })).len);
}
