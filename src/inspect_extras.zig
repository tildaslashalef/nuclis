//! What `inspect --layout`, `--context`, and `--against` print: the text
//! form of `app.layout.Layout`, `app.memory.Memory`, and
//! `app.inventory.Diff`. The JSON form serializes the same values. Text
//! from files is cleaned.
const std = @import("std");
const inference = @import("inference");
const kit = @import("term").ui;
const app = @import("app");
const compare = app.inventory;
const layouts = app.layout;
const memories = app.memory;

pub fn renderLayout(l: layouts.Layout, arena: std.mem.Allocator, out: *std.Io.Writer, ui: kit.Ui) !void {
    try kit.blocks.detail(out, ui, &.{.{ .fields = &.{
        .{ .key = "Blocks", .value = try std.fmt.allocPrint(arena, "{d} · {d} template{s}", .{ l.block_count, l.templates.len, if (l.templates.len == 1) "" else "s" }) },
        .{ .key = "Schedule", .value = if (l.schedule.len > 0) l.schedule else kit.values.missing, .role = .id },
    } }});
    for (l.templates) |t| {
        try out.print("\n{s}{s}{s}  {s}blocks {s}{s}\n", .{ ui.on(.id), t.letter, ui.off(.id), ui.on(.muted), t.blocks, ui.off(.muted) });
        try renderEntries(arena, out, ui, t.entries);
    }
    if (l.outside.len > 0) {
        try out.print("\n{s}outside blocks{s}\n", .{ ui.on(.muted), ui.off(.muted) });
        try renderEntries(arena, out, ui, l.outside);
    }
}

fn renderEntries(arena: std.mem.Allocator, out: *std.Io.Writer, ui: kit.Ui, list: []const layouts.Entry) !void {
    const rows = try arena.alloc([]const kit.table.Cell, list.len);
    for (list, rows) |e, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = if (e.count > 1) try std.fmt.allocPrint(arena, "{s} × {d}", .{ try kit.text.clean(arena, e.name), e.count }) else try kit.text.clean(arena, e.name), .role = .id },
        .{ .text = try kit.text.clean(arena, e.dims) },
        .{ .text = e.encodings, .role = .muted },
    });
    try kit.table.render(out, ui, arena, 0, &.{ .{ .title = "TENSOR" }, .{ .title = "SHAPE" }, .{ .title = "ENCODING", .drop = 1 } }, rows);
}

pub fn renderMemory(m: memories.Memory, arena: std.mem.Allocator, out: *std.Io.Writer, ui: kit.Ui) !void {
    const v = kit.values;
    var fields: std.ArrayList(kit.blocks.Field) = .empty;
    try fields.append(arena, .{ .key = "Weights", .value = if (m.shards > 1)
        try std.fmt.allocPrint(arena, "{f} (sum of all {d} shards; family-agnostic)", .{ v.size(m.weights), m.shards })
    else
        try std.fmt.allocPrint(arena, "{f}", .{v.size(m.weights)}) });
    try fields.append(arena, .{ .key = "Cache", .value = if (m.cache_blocks == 0)
        "no block has its own K and V projections"
    else
        try std.fmt.allocPrint(arena, "{d} blocks with their own K and V · {f} values a token", .{ m.cache_blocks, v.grouped(m.values_per_token) }) });
    if (m.recurrent_blocks > 0) try fields.append(arena, .{ .key = "Recurrent", .value = try std.fmt.allocPrint(arena, "{d} blocks: constant state per sequence, not counted", .{m.recurrent_blocks}), .role = .muted });
    if (m.sliding_window) |w| try fields.append(arena, .{ .key = "Window", .value = try std.fmt.allocPrint(arena, "{f} tokens declared, not applied: the cache is an upper bound", .{v.grouped(w)}), .role = .muted });
    if (m.machine) |bytes| try fields.append(arena, .{ .key = "Machine", .value = try std.fmt.allocPrint(arena, "{f} of memory ({d} GiB)", .{ v.size(bytes), bytes >> 30 }) });
    try kit.blocks.detail(out, ui, &.{.{ .fields = fields.items }});
    try out.writeByte('\n');
    const rows = try arena.alloc([]const kit.table.Cell, m.rows.len);
    for (m.rows, rows) |r, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{v.grouped(r.context)}), .role = .id },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{v.size(r.cache_f16)}) },
        .{ .text = try total(arena, r.total_f16, m.machine) },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{v.size(r.cache_q8_0)}) },
        .{ .text = try total(arena, r.total_q8_0, m.machine) },
    });
    try kit.table.render(out, ui, arena, 0, &.{
        .{ .title = "CONTEXT", .alignment = .right },
        .{ .title = "CACHE F16", .alignment = .right },
        .{ .title = "TOTAL F16", .alignment = .right },
        .{ .title = "CACHE Q8_0", .alignment = .right, .drop = 1 },
        .{ .title = "TOTAL Q8_0", .alignment = .right, .drop = 1 },
    }, rows);
    if (m.shards > 1)
        try out.print("{s}estimate from the tensors: family-agnostic weight total sums all {d} shards' tensors (some families keep a shard off-GPU), plus K/V; activations and scratch buffers not included{s}\n", .{ ui.on(.muted), m.shards, ui.off(.muted) })
    else
        try out.print("{s}estimate from the tensors: weights plus K/V; activations and scratch buffers not included{s}\n", .{ ui.on(.muted), ui.off(.muted) });
}

fn total(arena: std.mem.Allocator, bytes: u64, machine: ?u64) ![]const u8 {
    const m = machine orelse return std.fmt.allocPrint(arena, "{f}", .{kit.values.size(bytes)});
    return std.fmt.allocPrint(arena, "{f} ({d}%)", .{ kit.values.size(bytes), bytes * 100 / @max(m, 1) });
}

/// A value as a table shows it: at most 48 characters, then its length.
fn short(arena: std.mem.Allocator, text: []const u8) ![]const u8 {
    const limit = 48;
    if (text.len <= limit) return kit.text.clean(arena, text);
    var end: usize = limit;
    while (end > 0 and (text[end] & 0xC0) == 0x80) end -= 1;
    return std.fmt.allocPrint(arena, "{s}… ({d} bytes)", .{ try kit.text.clean(arena, text[0..end]), text.len });
}

/// The kind, then each non-empty section as a table, `label` naming the
/// reference, at most `compare.shown_rows` rows each.
pub fn renderDiff(d: compare.Diff, arena: std.mem.Allocator, out: *std.Io.Writer, ui: kit.Ui, label: []const u8) !void {
    const arch = struct {
        fn text(a: ?[]const u8) []const u8 {
            return a orelse "none";
        }
    }.text;
    try kit.blocks.detail(out, ui, &.{.{ .fields = &.{
        .{ .key = "Against", .value = try kit.text.clean(arena, label), .role = .id },
        .{ .key = "Architecture", .value = try kit.text.clean(arena, try std.fmt.allocPrint(arena, "{s} here · {s} there", .{ arch(d.here), arch(d.there) })) },
        .{ .key = "Kind", .value = d.kind.sentence() },
    } }});
    try names(arena, out, ui, "KEY ONLY HERE", d.keys_here);
    try names(arena, out, ui, "KEY ONLY THERE", d.keys_there);
    try names(arena, out, ui, "TENSOR ONLY HERE", d.tensors_here);
    try names(arena, out, ui, "TENSOR ONLY THERE", d.tensors_there);
    if (d.values.len > 0) {
        const rows = try arena.alloc([]const kit.table.Cell, @min(d.values.len, compare.shown_rows));
        for (d.values[0..rows.len], rows) |v, *row| row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = try kit.text.clean(arena, v.key), .role = .id },
            .{ .text = try short(arena, v.here) },
            .{ .text = try short(arena, v.there) },
        });
        try out.writeByte('\n');
        try kit.table.render(out, ui, arena, 0, &.{ .{ .title = "VALUE" }, .{ .title = "HERE" }, .{ .title = "THERE" } }, rows);
        try more(out, ui, d.values.len);
    }
    try changes(arena, out, ui, "SHAPE OR BLOCKS", d.shapes);
    try changes(arena, out, ui, "ENCODING", d.encodings);
    if (d.general_differences > 0) try out.print("\n{s}{d} general.* and quantize.* keys differ (names, sources, quantization); not listed{s}\n", .{ ui.on(.muted), d.general_differences, ui.off(.muted) });
}

fn names(arena: std.mem.Allocator, out: *std.Io.Writer, ui: kit.Ui, title: []const u8, list: []const compare.Named) !void {
    if (list.len == 0) return;
    const rows = try arena.alloc([]const kit.table.Cell, @min(list.len, compare.shown_rows));
    for (list[0..rows.len], rows) |n, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try kit.text.clean(arena, n.name), .role = .id },
        .{ .text = if (n.blocks.len > 0) try std.fmt.allocPrint(arena, "blocks {s}", .{n.blocks}) else "" },
    });
    try out.writeByte('\n');
    try kit.table.render(out, ui, arena, 0, &.{ .{ .title = title }, .{ .title = "WHERE" } }, rows);
    try more(out, ui, list.len);
}

fn changes(arena: std.mem.Allocator, out: *std.Io.Writer, ui: kit.Ui, title: []const u8, list: []const compare.TensorChange) !void {
    if (list.len == 0) return;
    const rows = try arena.alloc([]const kit.table.Cell, @min(list.len, compare.shown_rows));
    for (list[0..rows.len], rows) |c, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try kit.text.clean(arena, c.name), .role = .id },
        .{ .text = if (c.blocks.len > 0) try std.fmt.allocPrint(arena, "blocks {s}", .{c.blocks}) else "" },
        .{ .text = c.here },
        .{ .text = c.there },
    });
    try out.writeByte('\n');
    try kit.table.render(out, ui, arena, 0, &.{ .{ .title = title }, .{ .title = "WHERE" }, .{ .title = "HERE" }, .{ .title = "THERE" } }, rows);
    try more(out, ui, list.len);
}

fn more(out: *std.Io.Writer, ui: kit.Ui, count: usize) !void {
    if (count > compare.shown_rows) try out.print("{s}… {d} more (--json lists every one){s}\n", .{ ui.on(.muted), count - compare.shown_rows, ui.off(.muted) });
}

const testing = std.testing;

fn fixture(arena: std.mem.Allocator, document: anytype) !compare.Inventory {
    var doc = try document(testing.allocator);
    defer doc.deinit();
    return compare.fromGguf(arena, doc);
}

test "a value is shortened past 48 bytes, its length named" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try testing.expectEqualStrings("abc", try short(a, "abc"));
    try testing.expect(std.mem.endsWith(u8, try short(a, &@as([100]u8, @splat('x'))), "(100 bytes)"));
}

test "the layout and the diff render from the fixtures" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const models = inference.chat.test_inventory;
    const qwen = try layouts.layout(a, try fixture(a, models.qwen4));
    var buffer: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buffer.deinit();
    try renderLayout(qwen, a, &buffer.writer, .plain);
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "outside blocks") != null);

    // The E4B against itself without its per-layer embeddings.
    const e4b = try fixture(a, models.gemma4_e4b);
    var tensors: std.ArrayList(compare.Tensor) = .empty;
    for (e4b.tensors) |t| if (!std.mem.eql(u8, t.name, "per_layer_token_embd.weight")) try tensors.append(a, t);
    try tensors.append(a, .{ .name = "blk.0.ffn_down_exps.weight", .shape = &.{ 8, 8, 2 }, .encoding = "F32" });
    const other: compare.Inventory = .{ .architecture = e4b.architecture, .keys = e4b.keys, .tensors = tensors.items };
    buffer.clearRetainingCapacity();
    try renderDiff(try compare.diff(a, e4b, other), a, &buffer.writer, .plain, "gemma-4-e4b-qat");
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "TENSOR ONLY THERE") != null);
}
