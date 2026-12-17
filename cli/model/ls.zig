//! `nuclis model ls` and `nuclis model rm`: what the models directory holds,
//! as `app.registry` lists it (text, `-l`, `--available`, `--json`), the
//! runnable chat models the agent's `/model` offers, and the removal of an
//! entry's files and sidecars, keeping any file another present entry uses.
//! `root.zig` re-exports the public surface.
const std = @import("std");
const hf = @import("huggingface");
const inference = @import("inference");
const app = @import("app");
const config = app.config;
const catalog = app.catalog;
const audio_catalog = app.audio.catalog;
const kit = @import("term").ui;
const Allocator = std.mem.Allocator;

const model_root = @import("root.zig");
const pull_cmd = @import("pull.zig");
const inspect_cmd = @import("inspect.zig");

const registry_mod = app.registry;
const version = registry_mod.version;
const Role = registry_mod.Role;
const sidecar_suffix = registry_mod.sidecar_suffix;
const max_depth_below_repo = registry_mod.max_depth_below_repo;
const sidecarPath = registry_mod.sidecarPath;
const readSidecar = registry_mod.readSidecar;
const writeSidecar = registry_mod.writeSidecar;
const modelsDir = registry_mod.modelsDir;
const InstalledFile = registry_mod.InstalledFile;
const RunDefaults = registry_mod.RunDefaults;
const Installed = registry_mod.Installed;
const Available = registry_mod.Available;
const LsOptions = registry_mod.LsOptions;
const Listing = registry_mod.Listing;
const list = registry_mod.list;
const fileTypeName = registry_mod.fileTypeName;

const PullOptions = model_root.PullOptions;
const audioFile = pull_cmd.audioFile;
const writeGgufString = inspect_cmd.writeGgufString;

// ---- ls --------------------------------------------------------------------

/// `model ls`'s text and JSON forms of a `Listing`.
const listing_view = struct {
    pub fn render(self: Listing, arena: Allocator, out: *std.Io.Writer, options: LsOptions, json: bool, ui: kit.Ui) !void {
        if (json) {
            try std.json.Stringify.value(self, .{ .whitespace = .indent_2 }, out);
            return out.writeByte('\n');
        }
        if (options.available) return renderIndex(self, arena, out, options, ui);
        const g = ui.glyphs;
        try kit.blocks.header(out, ui, null, try std.fmt.allocPrint(arena, "{s} {s} {f} {s} {f}", .{ self.models_dir, g.dot, kit.values.count(self.installed.len, "model"), g.dot, kit.values.size(self.total_bytes) }));
        if (self.installed.len == 0) {
            try kit.blocks.result(out, ui, .not_checked, "nothing installed", "");
            try kit.blocks.hint(out, ui, "the catalogue: ", "nuclis model ls --available", "");
            return;
        }
        if (options.long) {
            for (self.installed, 0..) |i, n| {
                if (n > 0) try out.writeByte('\n');
                try renderInstalledLong(arena, out, i, ui);
            }
        } else {
            const columns = [_]kit.table.Column{
                .{ .title = "NAME", .truncate = false },
                .{ .title = "KIND", .drop = 3 },
                .{ .title = "QUANT", .drop = 4 },
                .{ .title = "SIZE", .alignment = .right, .truncate = false },
                .{ .title = "COMPANIONS", .drop = 2 },
                .{ .title = "STATUS", .truncate = false },
                .{ .title = "NOTE", .drop = 1 },
            };
            const rows = try arena.alloc([]const kit.table.Cell, self.installed.len);
            for (self.installed, rows) |i, *row| {
                const st = installedStatus(i);
                row.* = try arena.dupe(kit.table.Cell, &.{
                    .{ .text = try kit.text.clean(arena, i.name), .role = .id },
                    .{ .text = if (i.kind) |k| catalog.groupName(k) else "other" },
                    .{ .text = try kit.text.clean(arena, i.quantization), .role = .muted },
                    .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(i.size)}) },
                    .{ .text = try companionList(arena, i.files), .role = .muted },
                    .{ .text = try kit.blocks.statusText(arena, ui, st.status, st.word), .role = st.status.role() },
                    .{ .text = try installedNote(arena, i), .role = if (i.configured) .emphasis else .muted },
                });
            }
            try kit.table.render(out, ui, arena, 0, &columns, rows);
        }
        var notes = false;
        for (self.installed) |i| for (i.warnings) |w| {
            if (!notes) try out.writeByte('\n');
            notes = true;
            try kit.blocks.result(out, ui, .warning, try kit.text.clean(arena, i.name), try kit.text.clean(arena, w));
        };
        if (self.missing.len > 0) {
            try out.print("\n{s}Registry entries without a file{s}\n", .{ ui.on(.title), ui.off(.title) });
            const rows = try arena.alloc([]const kit.table.Cell, self.missing.len);
            for (self.missing, rows) |m, *row| row.* = try arena.dupe(kit.table.Cell, &.{ .{ .text = try kit.text.clean(arena, m.name), .role = .id }, .{ .text = try kit.text.clean(arena, m.path), .role = .muted } });
            try kit.table.render(out, ui, arena, 2, &.{ .{ .title = "NAME", .truncate = false }, .{ .title = "PATH" } }, rows);
            try kit.blocks.hint(out, ui, "", "nuclis model pull <name>", " fetches one again, or remove its entry from nuclis.json");
        }
        if (self.without_sidecar.len > 0 or self.available > 0 or self.outside_layout > 0) try out.writeByte('\n');
        if (self.without_sidecar.len > 0) {
            try kit.blocks.result(out, ui, .warning, try std.fmt.allocPrint(arena, "{f} without a sidecar", .{kit.values.count(self.without_sidecar.len, "file")}), "");
            try kit.blocks.hint(out, ui, "", "nuclis model adopt <path>", " verifies one and writes it");
        }
        if (self.outside_layout > 0) try kit.blocks.result(out, ui, .warning, try std.fmt.allocPrint(arena, "{f} outside the <owner>/<repo>/ layout, not listed", .{kit.values.count(self.outside_layout, "model file")}), "");
        if (self.available > 0) try kit.blocks.hint(out, ui, try std.fmt.allocPrint(arena, "{d} more in the catalogue: ", .{self.available}), "nuclis model ls --available", "");
    }

    fn renderIndex(self: Listing, arena: Allocator, out: *std.Io.Writer, options: LsOptions, ui: kit.Ui) !void {
        try kit.blocks.header(out, ui, null, try std.fmt.allocPrint(arena, "the catalogue {s} {f}, pinned and verified by name", .{ ui.glyphs.dot, kit.values.countIrregular(self.index.len, "entry", "entries") }));
        if (options.long) {
            for (self.index, 0..) |a, n| {
                if (n > 0) try out.writeByte('\n');
                try renderAvailableLong(arena, out, a, ui);
            }
        } else {
            // SUPPORT only when a row is not verified.
            var support_shown = false;
            for (self.index) |a| support_shown = support_shown or a.support != .verified;
            const columns = [_]kit.table.Column{
                .{ .title = "NAME", .truncate = false },
                .{ .title = "KIND", .drop = 3 },
                .{ .title = "ROLE", .drop = 2 },
                .{ .title = "QUANT", .drop = 4 },
                .{ .title = "SIZE", .alignment = .right, .truncate = false },
                .{ .title = "STATUS", .truncate = false },
                .{ .title = "SUPPORT", .drop = 1 },
            };
            const rows = try arena.alloc([]const kit.table.Cell, self.index.len);
            for (self.index, rows) |a, *row| {
                const st: kit.style.Status = if (a.installed) .ok else .not_checked;
                row.* = try arena.dupe(kit.table.Cell, &.{
                    .{ .text = a.name, .role = .id },
                    .{ .text = catalog.groupName(a.kind) },
                    .{ .text = @tagName(a.role), .role = if (a.role == .default) .emphasis else .muted },
                    .{ .text = a.quantization, .role = .muted },
                    .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(a.size)}) },
                    .{ .text = try kit.blocks.statusText(arena, ui, st, if (a.installed) "installed" else "not pulled"), .role = st.role() },
                    .{ .text = if (a.support == .verified) "" else @tagName(a.support), .role = .muted },
                });
            }
            try kit.table.render(out, ui, arena, 0, columns[0..if (support_shown) columns.len else columns.len - 1], rows);
        }
        if (!options.all) {
            var archived: usize = 0;
            for (&catalog.artifacts) |a| archived += @intFromBool(a.support == .archived);
            if (archived > 0) {
                try out.writeByte('\n');
                try kit.blocks.hint(out, ui, try std.fmt.allocPrint(arena, "{f} hidden: ", .{kit.values.countIrregular(archived, "archived entry", "archived entries")}), "nuclis model ls --available --all", "");
            }
        }
        try kit.blocks.hint(out, ui, "", "nuclis model pull <name> --all", " fetches one with its companions");
    }
};

/// How an installed model reads in the STATUS column: the worst of its
/// files' states, or whether anything runs it.
fn installedStatus(i: Installed) struct { status: kit.style.Status, word: []const u8 } {
    var unverified = false;
    for (i.files) |f| switch (f.status) {
        .mismatch => return .{ .status = .failed, .word = "mismatch" },
        .unverified => unverified = true,
        .present, .absent => {},
    };
    if (i.artifact == null and !i.runnable) return .{ .status = .warning, .word = "not runnable" };
    if (unverified) return .{ .status = .warning, .word = "unverified" };
    return .{ .status = .ok, .word = "verified" };
}

/// The NOTE column: `engine.model` when it names the row, its registry name,
/// its support when not verified, outside the index.
fn installedNote(arena: Allocator, i: Installed) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    if (i.configured) try parts.append(arena, "engine.model");
    if (i.registered) |r| if (!std.mem.eql(u8, r.name, i.name)) try parts.append(arena, try std.fmt.allocPrint(arena, "registered as {s}", .{try kit.text.clean(arena, r.name)}));
    if (i.support) |s| if (s != .verified) try parts.append(arena, @tagName(s));
    if (i.artifact == null) try parts.append(arena, "not in the catalogue");
    return std.mem.join(arena, ", ", parts.items);
}

/// `mmproj, draft dspark, codec`: the companions beside the main file.
fn companionList(arena: Allocator, files: []const InstalledFile) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    const order = [_]Role{ .mmproj, .draft, .codec, .imatrix };
    for (order) |role| {
        var variants: std.ArrayList([]const u8) = .empty;
        var any = false;
        for (files) |f| if (f.role == role) {
            any = true;
            if (f.variant) |v| try variants.append(arena, v);
        };
        if (!any) continue;
        try parts.append(arena, if (variants.items.len == 0) @tagName(role) else try std.fmt.allocPrint(arena, "{s} {s}", .{ @tagName(role), try std.mem.join(arena, " ", variants.items) }));
    }
    return std.mem.join(arena, ", ", parts.items);
}

/// A role and its variant as one label: `draft dspark`.
pub fn roleLabel(arena: Allocator, role: Role, variant: ?[]const u8) ![]const u8 {
    return if (variant) |v| std.fmt.allocPrint(arena, "{s} {s}", .{ @tagName(role), v }) else @tagName(role);
}

pub fn short(hex: ?[]const u8) []const u8 {
    const h = hex orelse return "--";
    return h[0..@min(12, h.len)];
}

/// `model ls -l`: one model's line, its files as a table, and its defaults.
fn renderInstalledLong(arena: Allocator, out: *std.Io.Writer, i: Installed, ui: kit.Ui) !void {
    const st = installedStatus(i);
    try out.print("{s}{s}{s}", .{ ui.on(.title), try kit.text.clean(arena, i.name), ui.off(.title) });
    try out.print(" {s}{s} {s} {s} {s} {f}{s}  ", .{ ui.on(.muted), if (i.kind) |k| catalog.groupName(k) else "other", ui.glyphs.dot, try kit.text.clean(arena, i.quantization), ui.glyphs.dot, kit.values.size(i.size), ui.off(.muted) });
    try kit.blocks.status(out, ui, st.status, st.word);
    const note = try installedNote(arena, i);
    if (note.len > 0) try out.print("  {s}{s}{s}", .{ ui.on(if (i.configured) .emphasis else .muted), note, ui.off(if (i.configured) .emphasis else .muted) });
    try out.writeByte('\n');
    if (i.artifact) |name| if (catalog.find(name)) |a| try renderSummary(out, a.summary, a.base, ui);
    const rows = try arena.alloc([]const kit.table.Cell, i.files.len);
    for (i.files, rows) |f, *row| {
        const fs: kit.style.Status = switch (f.status) {
            .present => .ok,
            .mismatch => .failed,
            .unverified => .warning,
            .absent => .not_checked,
        };
        row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = try roleLabel(arena, f.role, f.variant) },
            .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(f.size)}) },
            .{ .text = short(f.revision), .role = .muted },
            .{ .text = short(f.sha256), .role = .muted },
            .{ .text = try kit.blocks.statusText(arena, ui, fs, if (f.status == .present) "verified" else @tagName(f.status)), .role = fs.role() },
            .{ .text = try kit.text.clean(arena, f.path), .role = .muted },
        });
    }
    try kit.table.render(out, ui, arena, 2, &.{
        .{ .title = "ROLE", .truncate = false },
        .{ .title = "SIZE", .alignment = .right, .truncate = false },
        .{ .title = "COMMIT", .drop = 2 },
        .{ .title = "SHA256", .drop = 3 },
        .{ .title = "STATUS", .truncate = false },
        .{ .title = "PATH", .drop = 1 },
    }, rows);
    if (i.defaults) |d| try renderDefaults(arena, out, d, ui);
}

/// `-l`'s line under a catalogue model's: what it is for, and the
/// repository a fine-tune derives from.
fn renderSummary(out: *std.Io.Writer, summary: []const u8, base: ?[]const u8, ui: kit.Ui) !void {
    try out.print("  {s}{s}", .{ ui.on(.muted), summary });
    if (base) |b| try out.print("; fine-tuned from {s}", .{b});
    try out.print("{s}\n", .{ui.off(.muted)});
}

/// `model ls --available -l`: one catalogue entry and the files it pins.
fn renderAvailableLong(arena: Allocator, out: *std.Io.Writer, a: Available, ui: kit.Ui) !void {
    try out.print("{s}{s}{s} {s}{s} {s} {s} {s} {f} {s} {s}@{s}{s}  ", .{ ui.on(.title), a.name, ui.off(.title), ui.on(.muted), catalog.groupName(a.kind), ui.glyphs.dot, a.quantization, ui.glyphs.dot, kit.values.size(a.size), ui.glyphs.dot, a.repo, a.revision[0..12], ui.off(.muted) });
    try kit.blocks.status(out, ui, if (a.installed) .ok else .not_checked, if (a.installed) "installed" else "not pulled");
    try out.print("  {s}{s}{s}", .{ ui.on(if (a.role == .default) .emphasis else .muted), @tagName(a.role), ui.off(if (a.role == .default) .emphasis else .muted) });
    if (a.support != .verified) try out.print(" {s}{s} {s}{s}", .{ ui.on(.muted), ui.glyphs.dot, @tagName(a.support), ui.off(.muted) });
    try out.writeByte('\n');
    try renderSummary(out, a.summary, a.base, ui);
    if (a.reason) |r| try out.print("  {s}{s}; promoted when {s}{s}\n", .{ ui.on(.muted), r, a.promote_when.?, ui.off(.muted) });
    const rows = try arena.alloc([]const kit.table.Cell, a.files.len);
    for (a.files, rows) |f, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try roleLabel(arena, f.role, f.variant) },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(f.size)}) },
        .{ .text = f.sha256[0..12], .role = .muted },
        .{ .text = if (f.used_for.len > 0) f.used_for else "--", .role = .muted },
        .{ .text = f.local, .role = .muted },
    });
    try kit.table.render(out, ui, arena, 2, &.{
        .{ .title = "ROLE", .truncate = false },
        .{ .title = "SIZE", .alignment = .right, .truncate = false },
        .{ .title = "SHA256", .drop = 3 },
        .{ .title = "FOR", .drop = 2 },
        .{ .title = "PATH", .drop = 1 },
    }, rows);
    if (a.defaults) |d| try renderDefaults(arena, out, d, ui);
}

/// `Runs with  speculative on (length 3), think medium, …`; the draft
/// variant is named when the artifact has several.
fn renderDefaults(arena: Allocator, out: *std.Io.Writer, d: RunDefaults, ui: kit.Ui) !void {
    var w: std.Io.Writer.Allocating = .init(arena);
    try w.writer.print("speculative {s}", .{if (d.speculative) "on" else "off"});
    if (d.draft) |v| try w.writer.print(" (draft {s}, length {d})", .{ v, d.draft_length }) else if (d.speculative) try w.writer.print(" (length {d})", .{d.draft_length});
    if (d.think) |t| try w.writer.print(", think {s}", .{@tagName(t)});
    if (d.thinking_budget) |b| try w.writer.print(", thinking budget {d}", .{b});
    if (d.profile) |p| try w.writer.print(", profile {s}", .{@tagName(p)});
    try out.print("  {s}Runs with{s}  {s}\n", .{ ui.on(.muted), ui.off(.muted), w.written() });
}

/// A model the agent can switch to (`/model`): a registry entry or an
/// index name, as `--model` would name it.
pub const Runnable = struct {
    name: []const u8,
    /// Architecture, quantization, and size for an index file or a file
    /// whose GGUF header names its architecture; the file's name otherwise.
    detail: []const u8,
};

/// The chat models whose files are present, as `listing` found them:
/// registry entries in the file's order, then index names no entry
/// shadows. Other kinds, absent files, and index files whose digest
/// disagrees with the index are left out.
pub fn runnableModels(arena: Allocator, listing: Listing, registry: config.Models) ![]const Runnable {
    var out: std.ArrayList(Runnable) = .empty;
    entries: for (registry.entries) |named| {
        if ((named.entry.kind orelse .generation) != .generation) continue;
        for (listing.missing) |m| if (std.mem.eql(u8, m.name, named.name)) continue :entries;
        const e = named.entry;
        // Overrides on a catalogue model: the catalogue row below lists it.
        const location = e.path orelse if (e.repo != null and e.file != null) try std.fs.path.join(arena, &.{ e.repo.?, e.file.? }) else continue; // checked: both non-null on this branch
        const detail = for (listing.installed) |row| {
            if ((row.artifact != null or row.architecture != null) and row.kind == .generation and std.mem.eql(u8, row.files[0].path, location)) break try installedDetail(arena, row);
        } else std.fs.path.basename(location);
        try out.append(arena, .{ .name = named.name, .detail = detail });
    }
    for (listing.installed) |row| {
        const name = row.artifact orelse continue;
        if (row.kind != .generation or registry.locator(name) != null) continue;
        if (row.files[0].role != .main or row.files[0].status == .mismatch) continue;
        try out.append(arena, .{ .name = name, .detail = try installedDetail(arena, row) });
    }
    return out.items;
}

fn installedDetail(arena: Allocator, row: Installed) ![]const u8 {
    return arena.print("{s} · {s} · {f}", .{ row.architecture orelse "?", row.quantization, kit.values.size(row.size) });
}

pub fn ls(gpa: Allocator, io: std.Io, root: []const u8, registry: config.Models, default_model: ?[]const u8, options: LsOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var listing = try list(arena_state.allocator(), io, root, registry, default_model);
    if (options.available) {
        var shown: std.ArrayList(Available) = .empty;
        for (listing.index) |a| if (options.all or a.support != .archived) try shown.append(arena_state.allocator(), a);
        listing.index = shown.items;
        if (json) {
            try std.json.Stringify.value(.{ .schema_version = 2, .models_dir = listing.models_dir, .artifacts = listing.index }, .{ .whitespace = .indent_2 }, out);
            return out.writeByte('\n');
        }
    } else listing.index = &.{};
    try listing_view.render(listing, arena_state.allocator(), out, options, json, ui);
}

// ---- rm --------------------------------------------------------------------

/// A file `rm` deleted (a model file or a sidecar) and the bytes it held.
pub const Removed = struct { path: []const u8, bytes: u64 };
/// A file `rm` left in place because another present entry uses it.
pub const Kept = struct { path: []const u8, used_by: []const u8 };

pub const RmReport = struct {
    schema_version: u32 = 1,
    name: []const u8,
    models_dir: []const u8,
    removed: []const Removed,
    kept: []const Kept,
    freed_bytes: u64,

    pub fn render(self: RmReport, arena: Allocator, out: *std.Io.Writer, json: bool, ui: kit.Ui) !void {
        if (json) {
            try std.json.Stringify.value(self, .{ .whitespace = .indent_2 }, out);
            return out.writeByte('\n');
        }
        try kit.blocks.header(out, ui, try kit.text.clean(arena, self.name), self.models_dir);
        const rows = try arena.alloc([]const kit.table.Cell, self.removed.len + self.kept.len);
        for (self.removed, rows[0..self.removed.len]) |r, *row| row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = try kit.text.clean(arena, self.relative(r.path)) },
            .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(r.bytes)}) },
            .{ .text = try kit.blocks.statusText(arena, ui, .ok, "removed"), .role = .ok },
            .{ .text = "" },
        });
        for (self.kept, rows[self.removed.len..]) |k, *row| row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = try kit.text.clean(arena, self.relative(k.path)) },
            .{ .text = "--" },
            .{ .text = try kit.blocks.statusText(arena, ui, .not_checked, "kept"), .role = .muted },
            .{ .text = try std.fmt.allocPrint(arena, "used by {s}", .{try kit.text.clean(arena, k.used_by)}), .role = .muted },
        });
        try kit.table.render(out, ui, arena, 0, &.{
            .{ .title = "FILE" },
            .{ .title = "SIZE", .alignment = .right, .truncate = false },
            .{ .title = "STATUS", .truncate = false },
            .{ .title = "NOTE", .drop = 1 },
        }, rows);
        try out.print("\n{f} freed\n", .{kit.values.size(self.freed_bytes)});
    }

    fn relative(self: RmReport, path: []const u8) []const u8 {
        return if (inside(self.models_dir, path)) path[self.models_dir.len + 1 ..] else path;
    }
};

/// Which companions a removal takes, as `pull` takes them.
const Selection = struct {
    with: std.EnumSet(Role) = .empty,
    all: bool = false,

    const every: Selection = .{ .all = true };

    fn takes(self: Selection, role: Role) bool {
        return self.all or self.with.contains(role);
    }
};

/// `model rm <name>`: deletes a catalogue or registry entry's files and
/// their sidecars from the models directory, keeping any file another
/// present entry uses, then the directories the removal emptied. The
/// registry is not edited. A same-named registry entry is the catalogue
/// entry's own overrides (or a twin restating its location), not a user.
pub fn rm(gpa: Allocator, io: std.Io, root: []const u8, registry: config.Models, options: PullOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const report = try remove(arena_state.allocator(), io, root, registry, options.repo, .{ .with = options.with, .all = options.all }, diag);
    try report.render(arena_state.allocator(), out, json, ui);
}

pub fn remove(arena: Allocator, io: std.Io, root: []const u8, registry: config.Models, name: []const u8, selection: Selection, diag: *config.Diagnostic) !RmReport {
    if (name.len == 0) return error.MissingRepository;
    const models = try modelsDir(arena, root);
    const registered = registry.find(name);
    const targets = (try catalogueFiles(arena, io, models, name, selection, diag)) orelse blk: {
        const entry = registered orelse {
            if (catalog.renamedAudio(name)) |now| {
                diag.set("{s} is now {s}: a speech model's name says CustomVoice or Base", .{ name, now });
                return error.UnknownModel;
            }
            diag.set("{s} is not an index name or an entry of the models registry", .{name});
            return error.UnknownModel;
        };
        break :blk try registryFiles(arena, io, models, name, entry, selection, diag);
    };
    for (targets) |path| if (!inside(models, path)) {
        diag.set("{s}: {s} is outside the models directory; remove it by hand", .{ name, path });
        return error.OutsideModelsDirectory;
    };
    if (!try anyPresent(arena, io, targets)) {
        const whole = (try catalogueFiles(arena, io, models, name, .every, diag)) orelse
            try registryFiles(arena, io, models, name, registered.?, .every, diag);
        if (!selection.all and try anyPresent(arena, io, whole)) {
            diag.set("{s}: only its companions are present; --all removes them", .{name});
        } else diag.set("{s} has nothing pulled in {s}", .{ name, models });
        return error.NotPulled;
    }
    // Every other entry whose main file is present, with all its files.
    var users: std.ArrayList(Kept) = .empty;
    for (try catalogueNames(arena)) |other| {
        if (std.mem.eql(u8, other, name)) continue;
        const files = (try catalogueFiles(arena, io, models, other, .every, diag)).?;
        if (!try exists(io, files[0])) continue;
        for (files) |f| try users.append(arena, .{ .path = f, .used_by = other });
    }
    for (registry.entries) |*named| {
        if (std.mem.eql(u8, named.name, name)) continue;
        const files = try registryFiles(arena, io, models, named.name, &named.entry, .every, diag);
        if (files.len == 0 or !try exists(io, files[0])) continue;
        for (files) |f| try users.append(arena, .{ .path = f, .used_by = named.name });
    }
    var removed: std.ArrayList(Removed) = .empty;
    var kept: std.ArrayList(Kept) = .empty;
    var freed: u64 = 0;
    targets: for (targets) |path| {
        for (users.items) |u| if (std.mem.eql(u8, u.path, path)) {
            if (try exists(io, path)) try kept.append(arena, .{ .path = path, .used_by = u.used_by });
            continue :targets;
        };
        for ([_][]const u8{ path, try sidecarPath(arena, path) }) |file| {
            const bytes = try deleteCounted(io, file) orelse continue;
            try removed.append(arena, .{ .path = file, .bytes = bytes });
            freed += bytes;
        }
    }
    for (removed.items) |r| try tidy(io, models, std.fs.path.dirname(r.path).?);
    return .{ .name = name, .models_dir = models, .removed = removed.items, .kept = kept.items, .freed_bytes = freed };
}

/// Whether `path` lies strictly below `dir` (both normalized and absolute).
pub fn inside(dir: []const u8, path: []const u8) bool {
    return path.len > dir.len + 1 and std.mem.startsWith(u8, path, dir) and path[dir.len] == '/';
}

pub fn exists(io: std.Io, path: []const u8) !bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}

fn anyPresent(arena: Allocator, io: std.Io, files: []const []const u8) !bool {
    for (files) |f| if (try exists(io, f) or try exists(io, try sidecarPath(arena, f))) return true;
    return false;
}

/// The file's size, after deleting it; null when it was not there.
fn deleteCounted(io: std.Io, path: []const u8) !?u64 {
    const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    try std.Io.Dir.cwd().deleteFile(io, path);
    return stat.size;
}

/// Removes `start` and each parent below `models` while it is empty (a
/// Finder `.DS_Store` alone counts as empty).
fn tidy(io: std.Io, models: []const u8, start: []const u8) !void {
    var dir = start;
    while (inside(models, dir)) : (dir = std.fs.path.dirname(dir).?) {
        if (std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true })) |opened| {
            var d = opened;
            defer d.close(io);
            var it = d.iterate();
            while (try it.next(io)) |entry| if (!std.mem.eql(u8, entry.name, ".DS_Store")) return;
            d.deleteFile(io, ".DS_Store") catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        } else |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        }
        std.Io.Dir.cwd().deleteDir(io, dir) catch |err| switch (err) {
            error.FileNotFound => {},
            error.DirNotEmpty => return,
            else => return err,
        };
    }
}

fn catalogueNames(arena: Allocator) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (&catalog.artifacts) |a| try names.append(arena, a.name);
    return names.items;
}

/// Appends `<models>/<parts...>` normalized (an absolute part wins), once.
fn addFile(arena: Allocator, files: *std.ArrayList([]const u8), models: []const u8, parts: []const []const u8) !void {
    const joined = try std.fs.path.join(arena, parts);
    const path = try std.fs.path.resolveAlloc(arena, &.{ models, joined });
    for (files.items) |f| if (std.mem.eql(u8, f, path)) return;
    try files.append(arena, path);
}

fn noSuchCompanion(name: []const u8, with: std.EnumSet(Role), has: std.EnumSet(Role), diag: *config.Diagnostic) !void {
    var wanted = with.iterator();
    while (wanted.next()) |role| if (!has.contains(role)) {
        diag.set("{s} has no {s} companion", .{ name, @tagName(role) });
        return error.NoSuchCompanion;
    };
}

/// An index artifact's files, main file first: its support files, codec,
/// and backbone always, its companions as `selection` takes them (every
/// draft variant when drafts are taken). Null for a name the index does
/// not hold.
fn catalogueFiles(arena: Allocator, io: std.Io, models: []const u8, name: []const u8, selection: Selection, diag: *config.Diagnostic) !?[]const []const u8 {
    const a = catalog.find(name) orelse return null;
    var has: std.EnumSet(Role) = .empty;
    for (a.files) |f| if (!catalog.pulledWith(f.role)) has.insert(f.role);
    try noSuchCompanion(name, selection.with, has, diag);
    var files: std.ArrayList([]const u8) = .empty;
    for (a.files) |*f| {
        if (!catalog.pulledWith(f.role) and !selection.takes(f.role)) continue;
        const first = files.items.len;
        try addFile(arena, &files, models, &.{ a.repo, f.path });
        for (f.support) |support| try addFile(arena, &files, models, &.{ a.repo, support });
        if (f.support.len > 0 or hf.format(f.path) == .safetensors) try discoverSupport(arena, io, models, files.items[first], a.origin(f), &files);
    }
    return files.items;
}

/// A registry entry's files, located as `model ls` locates them: the main
/// file, its support files when it is safetensors, and the `mmproj`/`draft`
/// it names (relative to the main file's directory) as `selection` takes
/// them. Empty for an entry that locates no file: overrides on a catalogue
/// model, whose files are the catalogue's.
fn registryFiles(arena: Allocator, io: std.Io, models: []const u8, name: []const u8, entry: *const config.ModelEntry, selection: Selection, diag: *config.Diagnostic) ![]const []const u8 {
    var has: std.EnumSet(Role) = .empty;
    if (entry.mmproj != null) has.insert(.mmproj);
    if (entry.draft != null) has.insert(.draft);
    try noSuchCompanion(name, selection.with, has, diag);
    var files: std.ArrayList([]const u8) = .empty;
    if (entry.path) |p| {
        try addFile(arena, &files, models, &.{p});
    } else if (entry.repo != null and entry.file != null) {
        try addFile(arena, &files, models, &.{ entry.repo.?, entry.file.? });
    } else return &.{};
    const main = files.items[0];
    if (inference.gguf.parseShardName(main)) |sn| if (sn.index == 1 and sn.total > 1 and sn.total <= (inference.gguf.Limits{}).shard_count) {
        for (2..@as(usize, sn.total) + 1) |k| {
            const sibling = try inference.gguf.shardPath(arena, sn, @intCast(k)); // checked: `k <= sn.total <= Limits.shard_count`
            try addFile(arena, &files, models, &.{sibling});
        }
    };
    if (hf.format(main) == .safetensors) {
        const recorded = readSidecar(arena, io, .cwd(), try sidecarPath(arena, main)) catch null;
        if (entry.repo orelse if (recorded) |r| r.repo else null) |repo| try discoverSupport(arena, io, models, main, repo, &files);
    }
    const dir = std.fs.path.dirname(main).?;
    for ([_]struct { role: Role, file: ?[]const u8 }{ .{ .role = .mmproj, .file = entry.mmproj }, .{ .role = .draft, .file = entry.draft } }) |c| {
        const file = c.file orelse continue;
        if (selection.takes(c.role)) try addFile(arena, &files, models, &.{ dir, file });
    }
    return files.items;
}

/// Support files pulled with safetensors weights: those beside the weights
/// and in subdirectories that are not another checkpoint's (the package's
/// `select` rule), found by a sidecar recording role `support` from `repo`.
fn discoverSupport(arena: Allocator, io: std.Io, models: []const u8, weights: []const u8, repo: []const u8, files: *std.ArrayList([]const u8)) !void {
    const path = std.fs.path.dirname(weights).?;
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return,
        else => return err,
    };
    defer dir.close(io);
    // The index's checkpoint directories, which may nest in this one.
    var foreign: std.ArrayList([]const u8) = .empty;
    for (&catalog.artifacts) |*a| for (a.files) |*f| if (hf.format(f.path) == .safetensors) {
        try addFile(arena, &foreign, models, &.{ a.repo, std.fs.path.dirnamePosix(f.path) orelse "" });
    };
    try walkSupport(arena, io, dir, path, 0, repo, foreign.items, files);
}

fn walkSupport(arena: Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, depth: u8, repo: []const u8, foreign: []const []const u8, files: *std.ArrayList([]const u8)) !void {
    if (depth > 0) {
        for (foreign) |f| if (std.mem.eql(u8, f, path)) return;
        // Weights, or the sidecar left of them, mark another checkpoint.
        var probe = dir.iterate();
        while (try probe.next(io)) |entry| {
            const stem = if (std.mem.endsWith(u8, entry.name, sidecar_suffix)) entry.name[0 .. entry.name.len - sidecar_suffix.len] else entry.name;
            if (hf.format(stem) != null) return;
        }
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| switch (entry.kind) {
        .directory => {
            if (depth >= max_depth_below_repo) continue;
            var child = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
            defer child.close(io);
            try walkSupport(arena, io, child, try std.fs.path.join(arena, &.{ path, entry.name }), depth + 1, repo, foreign, files);
        },
        .file => {
            if (!std.mem.endsWith(u8, entry.name, sidecar_suffix)) continue;
            const recorded = readSidecar(arena, io, dir, entry.name) catch |err| switch (err) {
                error.InvalidSidecar => continue,
                else => return err,
            } orelse continue;
            if (recorded.role != .support or !std.mem.eql(u8, recorded.repo, repo)) continue;
            const file = try std.fs.path.join(arena, &.{ path, entry.name[0 .. entry.name.len - sidecar_suffix.len] });
            for (files.items) |f| {
                if (std.mem.eql(u8, f, file)) break;
            } else try files.append(arena, file);
        },
        else => {},
    };
}

test "a registry entry outside the index shows its GGUF header's family and quantization" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // A header with no tensors: the architecture and `general.file_type` (2, Q4_0).
    var header: std.Io.Writer.Allocating = .init(arena);
    const w = &header.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 2, .little);
    try writeGgufString(w, "general.architecture");
    try w.writeInt(u32, 8, .little);
    try writeGgufString(w, "gemma4");
    try writeGgufString(w, "general.file_type");
    try w.writeInt(u32, 4, .little);
    try w.writeInt(u32, 2, .little);
    try w.splatByteAll(0, 64);
    const dir = "models/acme/Gemma-GGUF/";
    try tmp.dir.createDirPath(io, dir);
    // Its name says Q4_K_M; the header says Q4_0, and the header wins.
    try tmp.dir.writeFile(io, .{ .sub_path = dir ++ "Gemma-Custom-Q4_K_M.gguf", .data = header.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = dir ++ "Broken-Q8_0.gguf", .data = "GGUFxxxx" });
    const entries = [_]config.NamedModel{
        .{ .name = "custom", .entry = .{ .repo = "acme/Gemma-GGUF", .file = "Gemma-Custom-Q4_K_M.gguf" } },
        .{ .name = "broken", .entry = .{ .repo = "acme/Gemma-GGUF", .file = "Broken-Q8_0.gguf", .profile = .gemma4 } },
    };
    const listing = try list(arena, io, root, .{ .entries = &entries }, null);
    const offered = try runnableModels(arena, listing, .{ .entries = &entries });
    try std.testing.expectEqual(@as(usize, 2), offered.len);
    try std.testing.expectEqualStrings("custom", offered[0].name);
    const expected = try arena.print("gemma4 · Q4_0 · {f}", .{kit.values.size(header.written().len)});
    try std.testing.expectEqualStrings(expected, offered[0].detail);
    // A header that does not parse leaves the file's name.
    try std.testing.expectEqualStrings("broken", offered[1].name);
    try std.testing.expectEqualStrings("Broken-Q8_0.gguf", offered[1].detail);
    try std.testing.expectEqualStrings("Q4_0", fileTypeName(2).?);
    try std.testing.expect(fileTypeName(141) == null);
}

test "ls lists a Nemotron ASR checkpoint directory as not runnable" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const repo = "me/ears";
    const base = "models/" ++ repo ++ "/";
    try plant(arena, io, tmp.dir, base ++ "model.safetensors", repo, .main);
    try plant(arena, io, tmp.dir, base ++ "config.json", repo, .support);
    try tmp.dir.writeFile(io, .{ .sub_path = base ++ "config.json", .data = "{\"model_type\":\"nemotron3_5_asr\"}" });
    const listing = try list(arena, io, root, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), listing.installed.len);
    try std.testing.expect(listing.installed[0].kind == null and !listing.installed[0].runnable);
}

test "another parakeet file is listed as not runnable and not registered, its refused key named" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    try tmp.dir.createDirPath(io, "models/me/ears");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/me/ears/ears.gguf", .data = try audio_catalog.testHeader(arena, "parakeet", &.{}) });
    const row = (try list(arena, io, root, .{}, null)).installed[0];
    try std.testing.expect(row.kind == null and !row.runnable);
    const named = for (row.warnings) |w| {
        if (std.mem.indexOf(u8, w, "MissingMetadata at stt.") != null) break true;
    } else false;
    try std.testing.expect(named);

    var doc = try inference.transcription.stream.inventoryDocument(gpa);
    defer doc.deinit();
    var diag: config.Diagnostic = .{};
    try std.testing.expectEqual(catalog.ModelKind.transcription, (try audioFile(gpa, &doc, "ears.gguf", &diag)).?);
    for (@constCast(doc.metadata)) |*entry| if (std.mem.eql(u8, entry.key, "stt.parakeet.head_kind")) {
        entry.value = .{ .string = "tdt" };
    };
    try std.testing.expectError(error.NotRunnable, audioFile(gpa, &doc, "ears.gguf", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "stt.parakeet.head_kind") != null);
}

test "ls lists what is installed, grouped by kind, with the index one flag away" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // Absent directory: nothing installed, the whole index available, nothing created.
    const empty = try list(arena, io, root, .{}, null);
    try std.testing.expectEqual(@as(usize, 0), empty.installed.len);
    try std.testing.expectEqual(catalog.artifacts.len, empty.index.len);
    var listed: usize = 0;
    for (&catalog.artifacts) |*a| listed += @intFromBool(a.listed(false));
    try std.testing.expectEqual(listed, empty.available);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models", .{}));
    const inkling = catalog.find("inkling-2-mini").?;
    const i = "models/unsloth/Inkling-2-Mini-GGUF/";
    try tmp.dir.createDirPath(io, i);
    try tmp.dir.createDirPath(io, "models/unsloth/Repo-GGUF/MTP");
    try tmp.dir.createDirPath(io, "models/other/Loose-GGUF");
    try tmp.dir.createDirPath(io, "models/qwen");
    // The pinned main file with a matching sidecar, the projector with a
    // wrong one, the DSpark drafter placed by hand (no sidecar).
    try tmp.dir.writeFile(io, .{ .sub_path = i ++ "Inkling-2-Mini-UD-Q4_K_XL.gguf", .data = "GGUF" });
    try writeSidecar(arena, io, tmp.dir, i ++ "Inkling-2-Mini-UD-Q4_K_XL.gguf.nuclis.json", .{ .repo = inkling.repo, .file = inkling.main().path, .revision = inkling.revision, .sha256 = inkling.main().sha256, .size = inkling.main().size, .role = .main, .artifact = inkling.name, .downloaded_at = "2026-09-11T00:00:00Z", .nuclis_version = version });
    try tmp.dir.writeFile(io, .{ .sub_path = i ++ "mmproj-F16.gguf", .data = "GGUF" });
    try writeSidecar(arena, io, tmp.dir, i ++ "mmproj-F16.gguf.nuclis.json", .{ .repo = inkling.repo, .file = "mmproj-F16.gguf", .revision = inkling.revision, .sha256 = "0000000000000000000000000000000000000000000000000000000000000000", .size = 4, .role = .mmproj, .downloaded_at = "2026-09-11T00:00:00Z", .nuclis_version = version });
    try tmp.dir.writeFile(io, .{ .sub_path = i ++ "dspark-Inkling-2-Mini-Q8_0.gguf", .data = "GGUF" });
    // Outside the index: a main file with a sidecar and its drafter beside
    // it, a loose file, a safetensors set of no known layout, two above the layout.
    try tmp.dir.writeFile(io, .{ .sub_path = "models/unsloth/Repo-GGUF/Repo-Q4.gguf", .data = "GGUFxxxx" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/unsloth/Repo-GGUF/README.md", .data = "not listed" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/unsloth/Repo-GGUF/MTP/mtp-Repo.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/other/Loose-GGUF/Loose-Q8_0.gguf", .data = "GGUF" });
    try tmp.dir.createDirPath(io, "models/acme/encoder/tokenizer");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/acme/encoder/model.safetensors", .data = "\x02\x00\x00\x00\x00\x00\x00\x00{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/acme/encoder/tokenizer/tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/qwen/old-layout.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/stray.gguf", .data = "GGUF" });
    try writeSidecar(arena, io, tmp.dir, "models/unsloth/Repo-GGUF/Repo-Q4.gguf.nuclis.json", .{
        .repo = "unsloth/Repo-GGUF",
        .file = "Repo-Q4.gguf",
        .revision = "0123456789abcdef0123456789abcdef01234567",
        .sha256 = "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529",
        .size = 8,
        .role = .main,
        .downloaded_at = "2026-09-11T00:00:00Z",
        .nuclis_version = version,
    });
    // The registry: an entry naming the other repository's file with a
    // forced profile, the index's own name, a second name for the index
    // file, one whose file is absent, and a path.
    const entries = [_]config.NamedModel{
        .{ .name = "repo", .entry = .{ .repo = "unsloth/Repo-GGUF", .file = "Repo-Q4.gguf", .profile = .gemma4 } },
        .{ .name = "inkling-2-mini", .entry = .{ .repo = inkling.repo, .file = inkling.main().path } },
        .{ .name = "big", .entry = .{ .repo = inkling.repo, .file = inkling.main().path } },
        .{ .name = "gone", .entry = .{ .repo = "unsloth/Gone-GGUF", .file = "gone.gguf" } },
        .{ .name = "local", .entry = .{ .path = "other/Loose-GGUF/Loose-Q8_0.gguf" } },
    };
    const listing = try list(arena, io, root, .{ .entries = &entries }, "inkling-2-mini");
    // Chat first, in name order (the registry names the files outside the
    // index), then what nothing says runs.
    try std.testing.expectEqual(@as(usize, 4), listing.installed.len);
    const names = [_][]const u8{ "inkling-2-mini", "local", "repo", "acme/encoder" };
    for (names, listing.installed) |name, row| try std.testing.expectEqualStrings(name, row.name);
    const row = listing.find("inkling-2-mini").?;
    try std.testing.expect(row.configured and row.kind == .generation and row.artifact != null);
    try std.testing.expectEqualStrings("big", row.registered.?.name);
    try std.testing.expectEqual(@as(usize, 3), row.files.len);
    try std.testing.expectEqual(catalog.Status.present, row.files[0].status);
    try std.testing.expectEqual(Role.mmproj, row.files[1].role);
    try std.testing.expectEqual(catalog.Status.mismatch, row.files[1].status);
    try std.testing.expectEqualStrings("dspark", row.files[2].variant.?);
    try std.testing.expectEqualStrings("unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf", row.files[2].path);
    try std.testing.expectEqual(catalog.Status.unverified, row.files[2].status);
    try std.testing.expectEqual(@as(u64, 12), row.size);
    const repo = listing.find("repo").?;
    try std.testing.expect(repo.artifact == null and repo.kind == .generation);
    try std.testing.expectEqual(.gemma4, repo.registered.?.profile.?);
    // A drafter beside a main file outside the index is its companion.
    try std.testing.expectEqual(@as(usize, 2), repo.files.len);
    try std.testing.expectEqual(Role.draft, repo.files[1].role);
    try std.testing.expectEqualStrings("0123456789abcdef0123456789abcdef01234567", repo.files[0].revision.?);
    const other = listing.find("acme/encoder").?;
    try std.testing.expect(other.kind == null and !other.runnable);
    try std.testing.expectEqual(@as(usize, 1), listing.missing.len);
    try std.testing.expectEqualStrings("gone", listing.missing[0].name);
    try std.testing.expectEqualStrings("unsloth/Gone-GGUF/gone.gguf", listing.missing[0].path);
    try std.testing.expectEqual(@as(usize, 2), listing.outside_layout);
    // Every model file without a sidecar, the index's hand-placed drafter included.
    try std.testing.expectEqual(@as(usize, 4), listing.without_sidecar.len);
    try std.testing.expectEqual(listed - 1, listing.available);
    // What `/model` offers: the entries whose file is present, in the file's
    // order, then index names no entry shadows (none here: the one present
    // index model is registered under its own name too).
    const offered = try runnableModels(arena, listing, .{ .entries = &entries });
    try std.testing.expectEqual(@as(usize, 4), offered.len);
    try std.testing.expectEqualStrings("repo", offered[0].name);
    try std.testing.expectEqualStrings("Repo-Q4.gguf", offered[0].detail);
    try std.testing.expectEqualStrings("inkling-2-mini", offered[1].name);
    try std.testing.expectEqualStrings("inkling2_loop · UD-Q4_K_XL · 12 B", offered[1].detail);
    try std.testing.expectEqualStrings("big", offered[2].name);
    try std.testing.expectEqualStrings("local", offered[3].name);
    // Without the registry, the present index model is offered by name.
    const bare = try runnableModels(arena, try list(arena, io, root, .{}, null), .{});
    try std.testing.expectEqual(@as(usize, 1), bare.len);
    try std.testing.expectEqualStrings("inkling-2-mini", bare[0].name);
    // An embedding entry is never offered to the text engine.
    const embedding_only = [_]config.NamedModel{.{ .name = "vectors", .entry = .{ .kind = .embedding, .path = "unsloth/Repo-GGUF/Repo-Q4.gguf" } }};
    const without = try runnableModels(arena, try list(arena, io, root, .{ .entries = &embedding_only }, null), .{ .entries = &embedding_only });
    try std.testing.expectEqual(@as(usize, 1), without.len);
    try std.testing.expectEqualStrings("inkling-2-mini", without[0].name);

    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try listing_view.render(listing, arena, &out.writer, .{}, false, .plain);
    const text = out.written();
    try std.testing.expect(std.mem.startsWith(u8, text, "◆ "));
    try std.testing.expect(std.mem.indexOf(u8, text, "/models · 4 models · 38 B\n\nNAME            KIND   QUANT        SIZE  COMPANIONS            STATUS          NOTE\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\ninkling-2-mini  chat   UD-Q4_K_XL   12 B  mmproj, draft dspark  ✗ mismatch      engine.model, registered as big\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\nrepo            chat   Q4           12 B  draft                 ▲ not runnable  not in the catalogue\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\nacme/encoder    other  safetensors  10 B                        ▲ not runnable  not in the catalogue\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "mmproj-F16.gguf: its sidecar records other content than the index pins") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\nRegistry entries without a file\n  NAME  PATH\n  gone  unsloth/Gone-GGUF/gone.gguf\n→ nuclis model pull <name> fetches one again, or remove its entry from nuclis.json\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\n▲ 4 files without a sidecar\n→ nuclis model adopt <path> verifies one and writes it\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\n▲ 2 model files outside the <owner>/<repo>/ layout, not listed\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, text, "\n→ 8 more in the catalogue: nuclis model ls --available\n"));
    // No digest without -l; with it, 12 characters of each and the defaults.
    try std.testing.expect(std.mem.indexOf(u8, text, "e64276656f07") == null);
    out.clearRetainingCapacity();
    try listing_view.render(listing, arena, &out.writer, .{ .long = true }, false, .plain);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\ninkling-2-mini chat · UD-Q4_K_XL · 12 B  ✗ mismatch  engine.model, registered as big\n  the flagship: a looped mixture of experts, 24 blocks run as 48, with a DSpark drafter\n  ROLE          SIZE  COMMIT        SHA256        STATUS        PATH\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n  main           4 B  8078d149286e  e64276656f07  ✓ verified    unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n  draft dspark   4 B  --            --            ▲ unverified  unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n  Runs with  speculative on (length 3), think medium, thinking budget 2048, profile inkling2\n") != null);
    out.clearRetainingCapacity();
    try listing_view.render(listing, arena, &out.writer, .{}, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 8), parsed.value.object.get("schema_version").?.integer);
    const rows = parsed.value.object.get("installed").?.array.items;
    try std.testing.expectEqualStrings("inkling-2-mini", rows[0].object.get("name").?.string);
    try std.testing.expectEqualStrings("default", rows[0].object.get("role").?.string);
    try std.testing.expectEqualStrings("verified", rows[0].object.get("support").?.string);
    try std.testing.expect(rows[0].object.get("legacy") == null);
    // `configured` is engine.model naming it; `role` is the catalogue's.
    try std.testing.expect(rows[0].object.get("configured").?.bool and rows[0].object.get("default") == null);
    // The JSON keeps whole digests.
    try std.testing.expectEqualStrings(inkling.main().sha256, rows[0].object.get("files").?.array.items[0].object.get("sha256").?.string);
    try std.testing.expectEqualStrings("gone", parsed.value.object.get("missing").?.array.items[0].object.get("name").?.string);

    // The index view: grouped by kind, each kind's default first, installed
    // ones marked; SUPPORT shows only when a row is not verified.
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true }, false, &out.writer, .plain);
    const view = try arena.dupe(u8, out.written());
    try std.testing.expect(std.mem.startsWith(u8, view, "◆ the catalogue · 9 entries, pinned and verified by name\n\nNAME   "));
    try std.testing.expect(std.mem.indexOf(u8, view, "\ninkling-2-mini              chat           default  UD-Q4_K_XL  17.63 GB  ✓ installed\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, view, "\nlaya                        decision       default  F16         842.6 MB  – not pulled\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, view, "\ncohere-transcribe-2.0-nano  transcription  extra    Q8_0        527.8 MB  – not pulled\n") != null);
    const order = [_][]const u8{ "\ninkling-2-mini ", "\ngemma-4-e4b-qat ", "\nqwen4-35b-a3b ", "\nqwen3-tts-1.7b-customvoice ", "\nnemotron-asr-0.6b ", "\nlaya ", "\nembeddinggemma-2 " };
    for (order[0 .. order.len - 1], order[1..]) |before, after| try std.testing.expect(std.mem.indexOf(u8, view, before).? < std.mem.indexOf(u8, view, after).?);
    // Every entry is verified: nothing is hidden, and --all adds nothing.
    try std.testing.expect(std.mem.indexOf(u8, view, "archived") == null and std.mem.indexOf(u8, view, "SUPPORT") == null);
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true, .all = true }, false, &out.writer, .plain);
    try std.testing.expectEqualStrings(view, out.written());
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true, .long = true }, false, &out.writer, .plain);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "  ✓ installed  default\n  the flagship: a looped mixture of experts, 24 blocks run as 48, with a DSpark drafter\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "  – not pulled  extra\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "; fine-tuned from google/medgemma-2-E4B-it\n") != null);
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true }, true, &out.writer, .plain);
    const index = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer index.deinit();
    try std.testing.expectEqual(@as(i64, 2), index.value.object.get("schema_version").?.integer);
    const artifacts = index.value.object.get("artifacts").?.array.items;
    try std.testing.expectEqual(listed, artifacts.len);
    try std.testing.expectEqualStrings("default", artifacts[0].object.get("role").?.string);
    try std.testing.expectEqualStrings("verified", artifacts[0].object.get("support").?.string);
    try std.testing.expect(artifacts[0].object.get("status") == null);
}

/// A file and, unless `role` is null, its sidecar, for the `rm` tests.
pub fn plant(arena: Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, repo: []const u8, role: ?Role) !void {
    if (std.fs.path.dirname(sub_path)) |parent| try dir.createDirPath(io, parent);
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = "0123456789" });
    const r = role orelse return;
    try writeSidecar(arena, io, dir, try sidecarPath(arena, sub_path), .{ .repo = repo, .file = sub_path, .revision = "0123456789abcdef0123456789abcdef01234567", .sha256 = "84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882", .size = 10, .role = r, .downloaded_at = "2026-10-28T00:00:00Z", .nuclis_version = version });
}

test "rm removes an entry's files, sidecars, and support files, then the directories it emptied" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    const laya = catalog.findKind("laya", .decision).?;
    const base = "models/convaiinnovations/laya/";
    try plant(arena, io, tmp.dir, base ++ "model.safetensors", laya.repo, .main);
    for (laya.main().support) |s| try plant(arena, io, tmp.dir, try std.mem.concat(arena, u8, &.{ "models/", laya.repo, "/", s }), laya.repo, .support);
    // A support file the catalogue does not name, found by its sidecar.
    try plant(arena, io, tmp.dir, base ++ "eval/results.json", laya.repo, .support);
    // Another checkpoint nested in the repository, a registry entry of its
    // own, which the first removal leaves alone.
    try plant(arena, io, tmp.dir, base ++ "nested/model.safetensors", laya.repo, .main);
    try plant(arena, io, tmp.dir, base ++ "nested/rl_agent_config.json", laya.repo, .support);
    const entries = [_]config.NamedModel{.{ .name = "nested", .entry = .{ .kind = .decision, .repo = laya.repo, .file = "nested/model.safetensors" } }};
    const registry: config.Models = .{ .entries = &entries };
    try std.testing.expectError(error.NoSuchCompanion, remove(arena, io, root, registry, "laya", .{ .with = .initOne(.draft) }, &diag));

    const first = try remove(arena, io, root, registry, "laya", .{}, &diag);
    try std.testing.expectEqual(2 * (1 + laya.main().support.len + 1), first.removed.len);
    try std.testing.expectEqual(@as(usize, 0), first.kept.len);
    var freed: u64 = 0;
    for (first.removed) |r| freed += r.bytes;
    try std.testing.expectEqual(freed, first.freed_bytes);
    for ([_][]const u8{ "model.safetensors", "encoder", "tokenizer", "eval" }) |gone| try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, try std.mem.concat(arena, u8, &.{ base, gone }), .{}));
    try tmp.dir.access(io, base ++ "nested/rl_agent_config.json.nuclis.json", .{});

    const second = try remove(arena, io, root, registry, "nested", .{}, &diag);
    try std.testing.expectEqual(@as(usize, 4), second.removed.len);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models/convaiinnovations", .{}));
    try tmp.dir.access(io, "models", .{});
    // Nothing left: an error naming the entry.
    try std.testing.expectError(error.NotPulled, remove(arena, io, root, .{}, "laya", .{}, &diag));
    try std.testing.expect(std.mem.startsWith(u8, diag.message(), "laya has nothing pulled"));
    try std.testing.expectError(error.NotPulled, remove(arena, io, root, .{}, "qwen4-35b-a3b", .{}, &diag));
    try std.testing.expectError(error.UnknownModel, remove(arena, io, root, .{}, "nothing-by-this-name", .{}, &diag));
}

test "rm keeps a file another entry uses, takes companions only when asked, and is not blocked by its registry twin" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    const inkling = catalog.find("inkling-2-mini").?;
    const main = try std.mem.concat(arena, u8, &.{ "models/", inkling.repo, "/", inkling.main().path });
    const mmproj = try std.mem.concat(arena, u8, &.{ "models/", inkling.repo, "/", inkling.companion(.mmproj).?.path });
    const draft = try std.mem.concat(arena, u8, &.{ "models/", inkling.repo, "/", inkling.draft(null).?.path });
    try plant(arena, io, tmp.dir, main, inkling.repo, .main);
    try plant(arena, io, tmp.dir, mmproj, inkling.repo, .mmproj);
    try plant(arena, io, tmp.dir, draft, inkling.repo, .draft);
    const twin: config.NamedModel = .{ .name = "inkling-2-mini", .entry = .{
        .repo = inkling.repo,
        .file = inkling.main().path,
        .revision = inkling.revision,
        .mmproj = inkling.companion(.mmproj).?.path,
        .draft = inkling.draft(null).?.path,
    } };

    // Another name for the same file keeps it; the twin does not.
    const shared = [_]config.NamedModel{ twin, .{ .name = "big", .entry = .{ .repo = inkling.repo, .file = inkling.main().path } } };
    const blocked = try remove(arena, io, root, .{ .entries = &shared }, "inkling-2-mini", .{}, &diag);
    try std.testing.expectEqual(@as(usize, 0), blocked.removed.len);
    try std.testing.expectEqual(@as(usize, 1), blocked.kept.len);
    try std.testing.expectEqualStrings("big", blocked.kept[0].used_by);
    try tmp.dir.access(io, main, .{});

    // The default leaves the companions; --with takes the one named.
    const registry: config.Models = .{ .entries = &.{twin} };
    const bare = try remove(arena, io, root, registry, "inkling-2-mini", .{}, &diag);
    try std.testing.expectEqual(@as(usize, 2), bare.removed.len);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, main, .{}));
    try tmp.dir.access(io, mmproj, .{});
    try std.testing.expectError(error.NotPulled, remove(arena, io, root, registry, "inkling-2-mini", .{}, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--all") != null);
    const projector = try remove(arena, io, root, registry, "inkling-2-mini", .{ .with = .initOne(.mmproj) }, &diag);
    try std.testing.expectEqual(@as(usize, 2), projector.removed.len);
    try tmp.dir.access(io, draft, .{});
    _ = try remove(arena, io, root, registry, "inkling-2-mini", .{ .all = true }, &diag);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models/unsloth", .{}));
    try tmp.dir.access(io, "models", .{});
}

test "rm by registry name: its file and named companions, never outside the models directory" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    try plant(arena, io, tmp.dir, "models/acme/thing/x.gguf", "acme/thing", null);
    try plant(arena, io, tmp.dir, "models/acme/thing/mmproj.gguf", "acme/thing", .mmproj);
    try plant(arena, io, tmp.dir, "models/acme/thing/README.md", "acme/thing", null);
    const entries = [_]config.NamedModel{
        .{ .name = "local", .entry = .{ .path = "acme/thing/x.gguf", .mmproj = "mmproj.gguf" } },
        .{ .name = "away", .entry = .{ .path = "/elsewhere/x.gguf" } },
    };
    const registry: config.Models = .{ .entries = &entries };
    try std.testing.expectError(error.NoSuchCompanion, remove(arena, io, root, registry, "local", .{ .with = .initOne(.draft) }, &diag));
    const report = try remove(arena, io, root, registry, "local", .{ .with = .initOne(.mmproj) }, &diag);
    try std.testing.expectEqual(@as(usize, 3), report.removed.len);
    try std.testing.expectEqual(10 + 10 + report.removed[2].bytes, report.freed_bytes);
    // A file the removal did not name keeps the directory.
    try tmp.dir.access(io, "models/acme/thing/README.md", .{});
    try std.testing.expectError(error.OutsideModelsDirectory, remove(arena, io, root, registry, "away", .{}, &diag));
    // Both forms come from the same report.
    var text: std.Io.Writer.Allocating = .init(alloc);
    defer text.deinit();
    try report.render(arena, &text.writer, false, .plain);
    try std.testing.expect(std.mem.indexOf(u8, text.written(), "\nacme/thing/x.gguf                    10 B  ✓ removed\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, text.written(), try std.fmt.allocPrint(arena, "\n\n{f} freed\n", .{kit.values.size(report.freed_bytes)})));
    var json: std.Io.Writer.Allocating = .init(alloc);
    defer json.deinit();
    try report.render(arena, &json.writer, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, @intCast(report.freed_bytes)), parsed.value.object.get("freed_bytes").?.integer);
    try std.testing.expectEqual(@as(usize, 3), parsed.value.object.get("removed").?.array.items.len);
}
