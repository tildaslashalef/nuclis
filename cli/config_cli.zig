//! `nuclis config show`: the effective configuration (`app.config`) as
//! aligned rows with each value's source, or as JSON carrying the file as
//! loaded, the effective view, and the sources.
const std = @import("std");
const kit = @import("term").ui;
const config = @import("app").config;

const Loaded = config.Loaded;
const Effective = config.Effective;
const Origin = config.Origin;
const Source = config.Source;
const Config = config.Config;
const ModelEntry = config.ModelEntry;
const Diagnostic = config.Diagnostic;
const leaf_count = config.leaf_count;
const leafIndex = config.leafIndex;
const walk = config.walk;
const formatLeaf = config.formatLeaf;
const pastSupported = config.pastSupported;
const fromText = config.fromText;

/// The color of a value is the layer it came from.
/// Prints the effective value of every key with its source, then each
/// registry entry's stated keys. The JSON form carries the file as loaded
/// (`config`, with the registry as a map), the effective view, and a flat
/// `sources` map keyed by dotted path.
pub fn show(arena: std.mem.Allocator, loaded: *const Loaded, out: *std.Io.Writer, json: bool, ui: kit.Ui) !void {
    const view = Effective.from(loaded);
    if (json) {
        var s: std.json.Stringify = .{ .writer = out, .options = .{ .whitespace = .indent_2 } };
        try s.beginObject();
        try s.objectField("path");
        try s.write(if (loaded.path.len == 0) null else loaded.path);
        try s.objectField("found");
        try s.write(loaded.found);
        try s.objectField("config");
        try s.write(loaded.config);
        try s.objectField("effective");
        try s.beginObject();
        try s.objectField("model_kind");
        try s.write(view.model_kind);
        try s.objectField("profile");
        try s.write(view.profile);
        try s.objectField("engine");
        try s.write(view.engine);
        try s.objectField("generation");
        try s.write(view.generation);
        try s.objectField("agent");
        try s.write(view.agent);
        try s.objectField("decide");
        try s.write(view.decide);
        try s.objectField("embed");
        try s.write(view.embed);
        try s.objectField("speech");
        try s.write(view.speech);
        try s.objectField("transcribe");
        try s.write(view.transcribe);
        try s.objectField("serve");
        try s.write(view.serve);
        try s.objectField("web");
        try s.write(view.web);
        try s.objectField("cache");
        try s.write(view.cache);
        try s.endObject();
        try s.objectField("sources");
        try s.beginObject();
        var visitor: struct {
            s: *std.json.Stringify,
            origin: *const Origin,
            pub fn leaf(self: *@This(), comptime path: []const u8, _: anytype) !void {
                try self.s.objectField(path);
                try self.s.write(self.origin[comptime leafIndex(Config, path)]);
            }
        } = .{ .s = &s, .origin = &view.origin };
        try walk(Config, loaded.config, "", &visitor);
        try s.endObject();
        try s.endObject();
        try out.writeByte('\n');
        return;
    }
    var notice_buf: [96]u8 = undefined;
    const context = try std.fmt.allocPrint(arena, "{s} ({s}, profile {s})", .{
        try kit.text.clean(arena, view.engine.model),
        switch (view.model_kind) {
            .registry => "registry entry",
            .catalogue => "catalogue name",
            .path => "path",
        },
        @tagName(view.profile),
    });
    if (loaded.path.len == 0)
        try kit.blocks.header(out, ui, "built-in defaults", "HOME and NUCLIS_HOME unset")
    else
        try kit.blocks.header(out, ui, try kit.text.clean(arena, loaded.path), if (loaded.found) context else try std.fmt.allocPrint(arena, "not found; built-in defaults · {s}", .{context}));
    if (pastSupported(&notice_buf, view.engine.ctx_size)) |notice| {
        try kit.blocks.result(out, ui, .warning, notice, "");
        try out.writeByte('\n');
    }
    var rows: ShowRows = .{ .arena = arena, .origin = &view.origin };
    try walk(@TypeOf(view.engine), view.engine, "engine.", &rows);
    try walk(@TypeOf(view.generation), view.generation, "generation.", &rows);
    try walk(@TypeOf(view.agent), view.agent, "agent.", &rows);
    try walk(@TypeOf(view.decide), view.decide, "decide.", &rows);
    try walk(@TypeOf(view.embed), view.embed, "embed.", &rows);
    try walk(@TypeOf(view.speech), view.speech, "speech.", &rows);
    try walk(@TypeOf(view.transcribe), view.transcribe, "transcribe.", &rows);
    try walk(@TypeOf(view.serve), view.serve, "serve.", &rows);
    try walk(@TypeOf(view.web), view.web, "web.", &rows);
    try walk(@TypeOf(view.cache), view.cache, "cache.", &rows);
    for (loaded.config.models.entries) |named| {
        var entry_rows: struct {
            rows: *ShowRows,
            section: []const u8,
            pub fn leaf(self: *@This(), comptime path: []const u8, value: anytype) !void {
                // Only what the entry states; a null inherits the global value.
                if (@typeInfo(@TypeOf(value)) == .optional and value == null) return;
                var buf: [64]u8 = undefined;
                try self.rows.add(self.section, path, formatLeaf(&buf, value), .file);
            }
        } = .{ .rows = &rows, .section = try std.fmt.allocPrint(arena, "models.{s}", .{try kit.text.clean(arena, named.name)}) };
        try walk(ModelEntry, named.entry, "", &entry_rows);
    }
    try rows.render(out, ui);
    try out.writeByte('\n');
    try kit.blocks.hint(out, ui, "values are effective (a sampling key left null takes the profile's); ", "nuclis config show --json", " has the file as written");
}

/// `config show`'s rows, grouped by section in the order added, and their
/// aligned rendering: one key column and one value column across all of
/// them, the source muted.
const ShowRows = struct {
    arena: std.mem.Allocator,
    origin: *const Origin,
    items: std.ArrayList(Row) = .empty,

    const Row = struct { section: []const u8, key: []const u8, value: []const u8, source: Source };
    const max_value_cells = 44;

    // `config.walk` calls it from the `app` package, so it is `pub`.
    pub fn leaf(self: *ShowRows, comptime path: []const u8, value: anytype) !void {
        const dot = comptime std.mem.indexOfScalar(u8, path, '.').?;
        var buf: [64]u8 = undefined;
        try self.add(path[0..dot], path[dot + 1 ..], formatLeaf(&buf, value), self.origin[comptime leafIndex(Config, path)]);
    }

    fn add(self: *ShowRows, section: []const u8, key: []const u8, value: []const u8, source: Source) !void {
        try self.items.append(self.arena, .{ .section = section, .key = key, .value = try kit.text.clean(self.arena, try self.arena.dupe(u8, value)), .source = source });
    }

    fn render(self: ShowRows, out: *std.Io.Writer, ui: kit.Ui) !void {
        var key_w: usize = 0;
        var value_w: usize = 0;
        for (self.items.items) |r| {
            key_w = @max(key_w, kit.text.width(r.key));
            value_w = @max(value_w, @min(kit.text.width(r.value), max_value_cells));
        }
        var section: []const u8 = "";
        for (self.items.items, 0..) |r, i| {
            if (i == 0 or !std.mem.eql(u8, r.section, section)) {
                if (i > 0) try out.writeByte('\n');
                section = r.section;
                try out.print("{s}{s}{s}\n", .{ ui.on(.title), section, ui.off(.title) });
            }
            const role: kit.style.Role = if (r.source == .default) .muted else .text;
            try out.writeAll("  ");
            try out.writeAll(ui.on(.muted));
            try kit.text.writeFit(out, r.key, key_w, .left, "", true);
            try out.print("{s}  {s}", .{ ui.off(.muted), ui.on(role) });
            const cells = kit.text.width(r.value);
            try out.writeAll(r.value);
            try out.writeAll(ui.off(role));
            try out.splatByteAll(' ', (value_w -| cells) + 2);
            try out.print("{s}{s}{s}\n", .{ ui.on(.muted), @tagName(r.source), ui.off(.muted) });
        }
    }
};

/// Finds the `show` row for `key` and checks its value and source columns.
/// The row of `config show` for the full key `key` (`engine.ctx_size`,
/// `models.mine.path`): its section's title line, then `  <rest>  <value>
/// <source>`.
fn expectRow(text: []const u8, key: []const u8, value: []const u8, source: []const u8) !void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    var section: []const u8 = "";
    while (lines.next()) |line| {
        if (line.len > 0 and line[0] != ' ') section = line;
        if (!std.mem.startsWith(u8, line, "  ")) continue;
        const rest = line[2..];
        const name_end = std.mem.indexOfScalar(u8, rest, ' ') orelse continue;
        if (section.len + 1 + name_end != key.len or !std.mem.startsWith(u8, key, section) or key[section.len] != '.' or !std.mem.eql(u8, key[section.len + 1 ..], rest[0..name_end])) continue;
        var columns = std.mem.tokenizeScalar(u8, rest[name_end..], ' ');
        try std.testing.expectEqualStrings(value, columns.next() orelse "");
        try std.testing.expectEqualStrings(source, columns.next() orelse "");
        try std.testing.expect(columns.next() == null);
        return;
    }
    std.debug.print("no row for {s} in:\n{s}", .{ key, text });
    return error.TestUnexpectedResult;
}

test "show without a file names default, profile, or catalogue for every value" {
    const alloc = std.testing.allocator;
    var loaded: Loaded = .{ .arena = .init(alloc), .path = "/r/nuclis.json" };
    defer loaded.deinit();
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try show(arena, &loaded, &out.writer, false, .plain);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "◆ /r/nuclis.json · not found; built-in defaults · inkling-2-mini (catalogue name, profile inkling2)\n"));
    try expectRow(out.written(), "engine.model", "inkling-2-mini", "default");
    try expectRow(out.written(), "engine.ctx_size", "65536", "default");
    try expectRow(out.written(), "generation.speculative", "true", "catalogue");
    try expectRow(out.written(), "agent.think", "medium", "catalogue");
    try expectRow(out.written(), "agent.thinking_budget", "2048", "catalogue");
    try expectRow(out.written(), "agent.max_steps", "32", "default");
    out.clearRetainingCapacity();
    try show(arena, &loaded, &out.writer, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(!parsed.value.object.get("found").?.bool);
    var sources = parsed.value.object.get("sources").?.object.iterator();
    var count: usize = 0;
    while (sources.next()) |kv| : (count += 1) {
        const source = std.meta.stringToEnum(Source, kv.value_ptr.string).?;
        try std.testing.expect(source == .default or source == .profile or source == .catalogue);
    }
    try std.testing.expectEqual(@as(usize, leaf_count), count);
    try std.testing.expectEqualStrings("profile", parsed.value.object.get("sources").?.object.get("generation.sampling.top_p").?.string);
}

test "show prints the effective value of every key with its source in both forms" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "ctx_size": 4096, "model": "qwen4-35b-a3b" }, "generation": { "sampling": { "top_k": 40 } },
        \\  "models": { "mine": { "path": "custom/m.gguf", "ctx_size": 2048, "generation": { "sampling": { "top_p": 0.5 } } } } }
    , "/r/nuclis.json", &diag);
    defer loaded.deinit();
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try show(arena, &loaded, &out.writer, false, .plain);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "◆ /r/nuclis.json · qwen4-35b-a3b (catalogue name, profile qwen4)\n\nengine\n  model "));
    try std.testing.expect(std.mem.endsWith(u8, out.written(), "\n\n→ values are effective (a sampling key left null takes the profile's); nuclis config show --json has the file as written\n"));
    try expectRow(out.written(), "engine.model", "qwen4-35b-a3b", "file");
    try expectRow(out.written(), "engine.ctx_size", "4096", "file");
    // The profile's instruct values fill the unset sampling keys.
    try expectRow(out.written(), "generation.sampling.temperature", "0.7", "profile");
    try expectRow(out.written(), "generation.sampling.top_k", "40", "file");
    try expectRow(out.written(), "generation.sampling.presence_penalty", "1.5", "profile");
    try expectRow(out.written(), "agent.think", "low", "default");
    try expectRow(out.written(), "agent.fold_thinking", "true", "default");
    // The entry's stated keys, and only those.
    try expectRow(out.written(), "models.mine.path", "custom/m.gguf", "file");
    try expectRow(out.written(), "models.mine.ctx_size", "2048", "file");
    try expectRow(out.written(), "models.mine.generation.sampling.top_p", "0.5", "file");
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "models.mine.repo") == null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "models.mine.generation.sampling.top_k") == null);
    out.clearRetainingCapacity();
    try show(arena, &loaded, &out.writer, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed.deinit();
    const object = parsed.value.object;
    try std.testing.expectEqualStrings("/r/nuclis.json", object.get("path").?.string);
    try std.testing.expect(object.get("found").?.bool);
    try std.testing.expectEqual(@as(i64, 4096), object.get("config").?.object.get("engine").?.object.get("ctx_size").?.integer);
    try std.testing.expect(object.get("config").?.object.get("generation").?.object.get("sampling").?.object.get("top_p").? == .null);
    try std.testing.expectEqualStrings("custom/m.gguf", object.get("config").?.object.get("models").?.object.get("mine").?.object.get("path").?.string);
    const effective = object.get("effective").?.object;
    try std.testing.expectEqualStrings("catalogue", effective.get("model_kind").?.string);
    try std.testing.expectEqualStrings("qwen4", effective.get("profile").?.string);
    try std.testing.expectEqual(@as(i64, 40), effective.get("generation").?.object.get("sampling").?.object.get("top_k").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), effective.get("generation").?.object.get("sampling").?.object.get("top_p").?.float, 1e-6);
    try std.testing.expectEqualStrings("file", object.get("sources").?.object.get("engine.ctx_size").?.string);
    try std.testing.expectEqualStrings("default", object.get("sources").?.object.get("generation.think").?.string);
    try std.testing.expectEqualStrings("profile", object.get("sources").?.object.get("generation.sampling.top_p").?.string);
    try std.testing.expectEqual(@as(usize, leaf_count), object.get("sources").?.object.count());
    // The `config` object of `show --json` is itself a loadable file.
    var written: std.Io.Writer.Allocating = .init(alloc);
    defer written.deinit();
    try std.json.Stringify.value(object.get("config").?, .{}, &written.writer);
    var again = try fromText(alloc, written.written(), "again.json", &diag);
    defer again.deinit();
    try std.testing.expectEqual(loaded.config.engine.ctx_size, again.config.engine.ctx_size);
    try std.testing.expectEqualStrings(loaded.config.engine.model, again.config.engine.model);
    try std.testing.expectEqual(@as(usize, 2048), again.config.models.find("mine").?.ctx_size.?);
    // With the entry active, the view says so and its keys read `model`.
    out.clearRetainingCapacity();
    var active = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "model": "mine" }, "models": { "mine": { "path": "custom/m.gguf", "ctx_size": 2048 } } }
    , "/r/nuclis.json", &diag);
    defer active.deinit();
    try show(arena, &active, &out.writer, false, .plain);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "◆ /r/nuclis.json · mine (registry entry, profile inkling2)\n"));
    try expectRow(out.written(), "engine.model", "mine", "file");
    try expectRow(out.written(), "engine.ctx_size", "2048", "model");
    // Styled: a default reads muted, the padding outside the span.
    out.clearRetainingCapacity();
    try show(arena, &active, &out.writer, false, .{ .paint = .{ .theme = .{ .kind = .truecolor }, .enabled = true } });
    const at = std.mem.indexOf(u8, out.written(), "ctx_size").?;
    const line = out.written()[at .. at + std.mem.indexOfScalar(u8, out.written()[at..], '\n').?];
    try std.testing.expect(std.mem.indexOf(u8, line, "\x1b[0m  2048 ") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "2048\x1b") == null);
}
