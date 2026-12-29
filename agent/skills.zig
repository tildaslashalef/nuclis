//! Agent skills: progressive-disclosure discovery, bounded YAML frontmatter
//! parsing, and sandboxed on-demand loading of `SKILL.md` bodies and
//! supporting files (`references/`, `scripts/`, etc.).
//!
//! At startup only the first `max_frontmatter_bytes` of each `SKILL.md` are
//! read so the system prompt carries a compact, deterministically sorted index
//! rather than full skill bodies. Full instructions and supporting files are
//! read only when activated by `load_skill`, `/skill`, or `--skill`.
const std = @import("std");

const Allocator = std.mem.Allocator;

/// Most skills discovered into a session catalog.
pub const max_skills: usize = 64;
/// Most bytes read from the top of `SKILL.md` at startup to parse frontmatter.
pub const max_frontmatter_bytes: usize = 4096;
/// Most bytes kept for one skill's description in the system prompt index.
pub const max_description_bytes: usize = 240;
/// Most bytes the `<available_skills>` section in the system prompt carries.
pub const max_index_bytes: usize = 4096;
/// Most bytes returned when loading one skill body or supporting file.
pub const max_skill_bytes: usize = 16384;
/// Most sibling files listed in a loaded skill's footer.
pub const max_skill_files: usize = 32;
/// Directory levels below a skill root walked when listing supporting files.
pub const max_skill_file_depth: usize = 2;
/// Most directory entries inspected per skill root during discovery.
const max_entries_per_root: usize = 512;
/// Most bytes in a skill name.
const max_name_bytes: usize = 64;

/// `agent.skills` values with built-in meaning; any other value is a
/// directory path.
pub const setting_auto = "auto";
pub const setting_global = "global";
pub const setting_project = "project";
pub const setting_off = "off";

pub const project_subpath = ".agents/skills";
pub const skill_filename = "SKILL.md";

/// Where a skill was discovered from.
pub const Scope = enum { project, global, custom };

/// One discovered skill's startup metadata and canonical root directory.
pub const Skill = struct {
    name: []u8,
    description: []u8,
    /// Canonical absolute directory containing `SKILL.md` (symlinks resolved).
    real_dir: []u8,
    scope: Scope,
    /// Omitted from the system prompt index; still loadable explicitly via
    /// `/skill <name>` or `--skill <name>`.
    disable_model_invocation: bool = false,

    pub fn deinit(self: *Skill, alloc: Allocator) void {
        alloc.free(self.name);
        alloc.free(self.description);
        alloc.free(self.real_dir);
        self.* = undefined;
    }
};

/// The discovered skills for a session, sorted alphabetically by `name`.
pub const Catalog = struct {
    skills: []Skill = &.{},

    pub fn deinit(self: *Catalog, alloc: Allocator) void {
        for (self.skills) |*skill| skill.deinit(alloc);
        alloc.free(self.skills);
        self.* = .{};
    }

    pub fn find(self: *const Catalog, name: []const u8) ?*const Skill {
        for (self.skills) |*skill| if (std.mem.eql(u8, skill.name, name)) return skill;
        return null;
    }

    /// Skills visible in the model's `<available_skills>` index.
    pub fn modelVisibleCount(self: *const Catalog) usize {
        var count: usize = 0;
        for (self.skills) |skill| if (!skill.disable_model_invocation) {
            count += 1;
        };
        return count;
    }

    /// Formats the body of `<available_skills>` (`- name: description` per
    /// model-visible skill), bounded to `max_index_bytes` with a cut note if
    /// truncated. Returns an empty slice when no skills are model-visible.
    /// Caller owns the returned slice.
    pub fn formatIndex(self: *const Catalog, alloc: Allocator) Allocator.Error![]u8 {
        const visible = self.modelVisibleCount();
        if (visible == 0) return alloc.alloc(u8, 0);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var shown: usize = 0;
        for (self.skills) |skill| {
            if (skill.disable_model_invocation) continue;
            const prefix_len: usize = if (shown > 0) 1 else 0;
            const line_len = prefix_len + 2 + skill.name.len + 2 + skill.description.len;
            if (shown > 0 and out.items.len + line_len > max_index_bytes) {
                try out.print(alloc, "\n[cut here: showing {d} of {d} skills]", .{ shown, visible });
                break;
            }
            if (shown > 0) try out.append(alloc, '\n');
            try out.print(alloc, "- {s}: {s}", .{ skill.name, skill.description });
            shown += 1;
        }
        return out.toOwnedSlice(alloc);
    }
};

pub const DiscoverOptions = struct {
    setting: []const u8 = setting_auto,
    /// Global `~/.agents/skills` path resolved from `$HOME`, or null.
    global_dir: ?[]const u8 = null,
    /// Skill names excluded from discovery (`agent.skills_ignore`).
    ignore: []const []const u8 = &.{},
};

/// Discovers skills according to `options.setting` and returns them sorted by
/// name. Earlier roots win on name collision (`project` overrides `global`).
/// Missing directories and malformed skills are skipped.
pub fn discover(alloc: Allocator, io: std.Io, workspace_dir: std.Io.Dir, options: DiscoverOptions) Allocator.Error!Catalog {
    if (std.mem.eql(u8, options.setting, setting_off)) return .{};

    var list: std.ArrayList(Skill) = .empty;
    errdefer {
        for (list.items) |*s| s.deinit(alloc);
        list.deinit(alloc);
    }

    if (std.mem.eql(u8, options.setting, setting_auto)) {
        try scanRoot(alloc, io, workspace_dir, project_subpath, .project, options.ignore, &list);
        if (options.global_dir) |global_path| {
            try scanRoot(alloc, io, .cwd(), global_path, .global, options.ignore, &list);
        }
    } else if (std.mem.eql(u8, options.setting, setting_project)) {
        try scanRoot(alloc, io, workspace_dir, project_subpath, .project, options.ignore, &list);
    } else if (std.mem.eql(u8, options.setting, setting_global)) {
        if (options.global_dir) |global_path| {
            try scanRoot(alloc, io, .cwd(), global_path, .global, options.ignore, &list);
        }
    } else {
        const base: std.Io.Dir = if (std.fs.path.isAbsolute(options.setting)) .cwd() else workspace_dir;
        try scanRoot(alloc, io, base, options.setting, .custom, options.ignore, &list);
    }

    std.mem.sort(Skill, list.items, {}, struct {
        fn less(_: void, a: Skill, b: Skill) bool {
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.less);

    return .{ .skills = try list.toOwnedSlice(alloc) };
}

fn scanRoot(
    alloc: Allocator,
    io: std.Io,
    base: std.Io.Dir,
    sub_path: []const u8,
    scope: Scope,
    ignore: []const []const u8,
    out: *std.ArrayList(Skill),
) Allocator.Error!void {
    if (out.items.len >= max_skills) return;
    var root = base.openDir(io, sub_path, .{ .iterate = true }) catch return;
    defer root.close(io);

    // Collect candidate directory names first and sort so capping at
    // `max_skills` is deterministic across filesystems.
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| alloc.free(n);
        names.deinit(alloc);
    }
    var it = root.iterate();
    var seen: usize = 0;
    while (seen < max_entries_per_root) : (seen += 1) {
        const entry = (it.next(io) catch break) orelse break;
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        switch (entry.kind) {
            .directory, .sym_link, .unknown => {},
            else => continue,
        }
        try names.append(alloc, try alloc.dupe(u8, entry.name));
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn less(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);

    for (names.items) |entry_name| {
        if (out.items.len >= max_skills) break;
        var skill = try loadSkillMeta(alloc, io, root, entry_name, scope, ignore, out.items) orelse continue;
        out.append(alloc, skill) catch |err| {
            skill.deinit(alloc);
            return err;
        };
    }
}

fn loadSkillMeta(
    alloc: Allocator,
    io: std.Io,
    root: std.Io.Dir,
    entry_name: []const u8,
    scope: Scope,
    ignore: []const []const u8,
    existing: []const Skill,
) !?Skill {
    var dir = root.openDir(io, entry_name, .{}) catch return null;
    defer dir.close(io);
    const file = dir.openFile(io, skill_filename, .{}) catch return null;
    defer file.close(io);
    const stat = file.stat(io) catch return null;
    if (stat.kind != .file) return null;

    var buf: [max_frontmatter_bytes]u8 = undefined;
    var reader = file.reader(io, &.{});
    const len = reader.interface.readSliceShort(&buf) catch return null;
    const content = if (len == buf.len) scalarPrefixConst(buf[0..len]) else buf[0..len];
    if (!std.unicode.utf8ValidateSlice(content)) return null;

    var fm = try parseFrontmatter(alloc, content) orelse return null;
    defer fm.deinit(alloc);
    if (!fm.allowed_for_nuclis) return null;

    const raw_name = if (fm.name.len > 0) fm.name else entry_name;
    if (!validSkillName(raw_name)) return null;
    if (isIgnored(raw_name, ignore)) return null;
    for (existing) |s| if (std.mem.eql(u8, s.name, raw_name)) return null;

    const real = root.realPathFileAlloc(io, entry_name, alloc) catch return null;
    defer alloc.free(real);
    // Ensure SKILL.md itself does not symlink outside the skill directory.
    const skill_md_abs = dir.realPathFileAlloc(io, skill_filename, alloc) catch return null;
    defer alloc.free(skill_md_abs);
    if (!within(real, skill_md_abs)) return null;

    const owned_dir = try alloc.dupe(u8, real);
    errdefer alloc.free(owned_dir);
    const owned_name = try alloc.dupe(u8, raw_name);
    errdefer alloc.free(owned_name);
    const owned_desc = fm.description;
    fm.description = &.{};

    return .{
        .name = owned_name,
        .description = owned_desc,
        .real_dir = owned_dir,
        .scope = scope,
        .disable_model_invocation = fm.disable_model_invocation,
    };
}

fn isIgnored(name: []const u8, ignore: []const []const u8) bool {
    for (ignore) |entry| if (std.mem.eql(u8, entry, name)) return true;
    return false;
}

pub fn validSkillName(name: []const u8) bool {
    if (name.len == 0 or name.len > max_name_bytes) return false;
    for (name) |c| {
        if (c <= 0x20 or c >= 0x7f) return false;
        if (std.mem.indexOfScalar(u8, "/\\\"'<>&", c) != null) return false;
    }
    return true;
}

/// Parsed YAML frontmatter fields. `name` borrows from the input buffer;
/// `description` is owned.
pub const Frontmatter = struct {
    name: []const u8 = "",
    description: []u8 = &.{},
    disable_model_invocation: bool = false,
    allowed_for_nuclis: bool = true,
    body_offset: usize = 0,

    pub fn deinit(self: *Frontmatter, alloc: Allocator) void {
        if (self.description.len > 0) alloc.free(self.description);
        self.* = undefined;
    }
};

/// Parses a leading `--- ... ---` YAML frontmatter block. Returns null when
/// no valid frontmatter block is present or `description` is missing.
pub fn parseFrontmatter(alloc: Allocator, raw: []const u8) Allocator.Error!?Frontmatter {
    const bom: usize = if (std.mem.startsWith(u8, raw, "\xef\xbb\xbf")) 3 else 0;
    const text = raw[bom..];
    const first_nl = std.mem.indexOfScalar(u8, text, '\n') orelse return null;
    if (!std.mem.eql(u8, trimLine(text[0..first_nl]), "---")) return null;

    var pos: usize = first_nl + 1;
    var closing_end: ?usize = null;
    var name: []const u8 = "";
    var desc_raw: std.ArrayList(u8) = .empty;
    defer desc_raw.deinit(alloc);
    var disable_model = false;
    var has_agents = false;
    var allows_nuclis = false;

    const State = enum { top, description_block, agents_list };
    var state: State = .top;
    var block_indent: usize = 0;

    while (pos <= text.len) {
        const line_end = std.mem.indexOfScalarPos(u8, text, pos, '\n') orelse text.len;
        const line = std.mem.trimEnd(u8, text[pos..line_end], "\r");
        const next_pos = if (line_end < text.len) line_end + 1 else text.len + 1;

        const trimmed = std.mem.trim(u8, line, " \t");
        if (std.mem.eql(u8, trimmed, "---") or std.mem.eql(u8, trimmed, "...")) {
            closing_end = bom + (if (line_end < text.len) line_end + 1 else text.len);
            break;
        }

        const indent = leadingSpaces(line);
        if (state == .description_block) {
            if (trimmed.len == 0) {
                if (desc_raw.items.len > 0) try desc_raw.append(alloc, ' ');
                pos = next_pos;
                continue;
            }
            if (indent > 0 and (block_indent == 0 or indent >= block_indent)) {
                if (block_indent == 0) block_indent = indent;
                if (desc_raw.items.len > 0) try desc_raw.append(alloc, ' ');
                try desc_raw.appendSlice(alloc, trimmed);
                pos = next_pos;
                continue;
            }
            state = .top;
            block_indent = 0;
        } else if (state == .agents_list) {
            if (trimmed.len == 0 or trimmed[0] == '#') {
                pos = next_pos;
                continue;
            }
            if (std.mem.startsWith(u8, trimmed, "- ") or std.mem.eql(u8, trimmed, "-")) {
                const item = unquote(std.mem.trim(u8, trimmed[1..], " \t"));
                if (matchesNuclis(item)) allows_nuclis = true;
                pos = next_pos;
                continue;
            }
            state = .top;
        }

        if (indent == 0 and trimmed.len > 0 and trimmed[0] != '#') {
            if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                const key = std.mem.trim(u8, line[0..colon], " \t");
                const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
                if (std.mem.eql(u8, key, "name")) {
                    name = unquote(val);
                } else if (std.mem.eql(u8, key, "description")) {
                    desc_raw.clearRetainingCapacity();
                    if (val.len == 0 or isBlockIndicator(val)) {
                        state = .description_block;
                        block_indent = 0;
                    } else {
                        try desc_raw.appendSlice(alloc, unquote(val));
                        state = .top;
                    }
                } else if (std.mem.eql(u8, key, "disable-model-invocation") or std.mem.eql(u8, key, "disable_model_invocation")) {
                    disable_model = std.ascii.eqlIgnoreCase(unquote(val), "true");
                } else if (std.mem.eql(u8, key, "agents")) {
                    has_agents = true;
                    allows_nuclis = false;
                    if (val.len == 0) {
                        state = .agents_list;
                    } else if (val.len >= 2 and val[0] == '[' and val[val.len - 1] == ']') {
                        var items = std.mem.splitScalar(u8, val[1 .. val.len - 1], ',');
                        while (items.next()) |raw_item| {
                            const item = unquote(std.mem.trim(u8, raw_item, " \t"));
                            if (matchesNuclis(item)) allows_nuclis = true;
                        }
                    } else if (matchesNuclis(unquote(val))) {
                        allows_nuclis = true;
                    }
                }
            }
        }
        pos = next_pos;
    }

    const body_offset = closing_end orelse return null;
    const description = try normalizeDescription(alloc, desc_raw.items);
    if (description.len == 0) {
        alloc.free(description);
        return null;
    }
    return .{
        .name = name,
        .description = description,
        .disable_model_invocation = disable_model,
        .allowed_for_nuclis = !has_agents or allows_nuclis,
        .body_offset = body_offset,
    };
}

fn matchesNuclis(item: []const u8) bool {
    return std.ascii.eqlIgnoreCase(item, "nuclis") or std.mem.eql(u8, item, "*");
}

fn trimLine(line: []const u8) []const u8 {
    return std.mem.trim(u8, line, " \t\r");
}

fn leadingSpaces(line: []const u8) usize {
    var i: usize = 0;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    return i;
}

fn isBlockIndicator(val: []const u8) bool {
    const indicators = [_][]const u8{ ">", ">-", ">+", "|", "|-", "|+" };
    for (indicators) |ind| if (std.mem.eql(u8, val, ind)) return true;
    return false;
}

fn unquote(text: []const u8) []const u8 {
    if (text.len >= 2 and ((text[0] == '"' and text[text.len - 1] == '"') or (text[0] == '\'' and text[text.len - 1] == '\''))) {
        return text[1 .. text.len - 1];
    }
    return text;
}

/// Strips control bytes, collapses whitespace into single spaces, rejects XML
/// section breakout delimiters, and caps at `max_description_bytes` on a valid
/// UTF-8 boundary, appending `…` when cut. Caller owns the result.
fn normalizeDescription(alloc: Allocator, text: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var in_space = true;
    for (text) |byte| {
        if (byte == ' ' or byte == '\t' or byte == '\n' or byte == '\r') {
            if (!in_space) {
                try out.append(alloc, ' ');
                in_space = true;
            }
        } else if (byte < 0x20 or byte == 0x7f) {
            continue;
        } else {
            try out.append(alloc, byte);
            in_space = false;
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') _ = out.pop();
    // Neutralize any closing delimiter for the prompt's <available_skills> block.
    if (std.mem.indexOf(u8, out.items, "</available_skills>") != null) {
        out.clearRetainingCapacity();
        return out.toOwnedSlice(alloc);
    }
    if (out.items.len <= max_description_bytes) return out.toOwnedSlice(alloc);

    const ellipsis = "…";
    var keep = scalarPrefixConst(out.items[0 .. max_description_bytes - ellipsis.len]);
    if (std.mem.lastIndexOfScalar(u8, keep, ' ')) |sp| {
        if (sp > keep.len / 2) keep = keep[0..sp];
    }
    const kept_len = keep.len;
    out.shrinkRetainingCapacity(kept_len);
    try out.appendSlice(alloc, ellipsis);
    return out.toOwnedSlice(alloc);
}

/// Strips a leading `--- ... ---` frontmatter block and leading blank lines.
pub fn stripFrontmatter(raw: []const u8) []const u8 {
    const bom: usize = if (std.mem.startsWith(u8, raw, "\xef\xbb\xbf")) 3 else 0;
    const text = raw[bom..];
    const first_nl = std.mem.indexOfScalar(u8, text, '\n') orelse return raw;
    if (!std.mem.eql(u8, trimLine(text[0..first_nl]), "---")) return raw;

    var pos: usize = first_nl + 1;
    while (pos <= text.len) {
        const line_end = std.mem.indexOfScalarPos(u8, text, pos, '\n') orelse text.len;
        const trimmed = trimLine(text[pos..line_end]);
        const next_pos = if (line_end < text.len) line_end + 1 else text.len;
        if (std.mem.eql(u8, trimmed, "---") or std.mem.eql(u8, trimmed, "...")) {
            return std.mem.trimStart(u8, text[next_pos..], "\r\n");
        }
        if (line_end == text.len) break;
        pos = next_pos;
    }
    return raw;
}

/// Content loaded from a skill's `SKILL.md` or one of its supporting files.
pub const Loaded = struct {
    text: []u8,
    truncated: bool = false,
    lines: usize = 0,

    pub fn deinit(self: *Loaded, alloc: Allocator) void {
        alloc.free(self.text);
        self.* = undefined;
    }
};

/// Loads a skill's `SKILL.md` body (frontmatter stripped), capped at
/// `max_skill_bytes`, and appends a listing of sibling files when present.
pub fn loadBody(alloc: Allocator, io: std.Io, skill: *const Skill) !Loaded {
    var dir = try std.Io.Dir.cwd().openDir(io, skill.real_dir, .{ .iterate = true });
    defer dir.close(io);
    const skill_md_abs = try dir.realPathFileAlloc(io, skill_filename, alloc);
    defer alloc.free(skill_md_abs);
    if (!within(skill.real_dir, skill_md_abs)) return error.OutsideSkill;

    const file = try std.Io.Dir.cwd().openFile(io, skill_md_abs, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    if (stat.kind == .directory) return error.IsDir;
    if (stat.kind != .file) return error.NotRegularFile;

    const read_cap = max_skill_bytes + max_frontmatter_bytes + 1;
    const raw = try readCapped(alloc, io, file, @intCast(stat.size), read_cap);
    defer alloc.free(raw.bytes);

    const siblings = try listSiblingFiles(alloc, io, dir, skill.real_dir);
    defer {
        for (siblings) |p| alloc.free(p);
        alloc.free(siblings);
    }

    var footer: std.ArrayList(u8) = .empty;
    defer footer.deinit(alloc);
    if (siblings.len > 0) {
        try footer.appendSlice(alloc, "\n\n[skill files: ");
        for (siblings, 0..) |path, i| {
            if (i > 0) try footer.appendSlice(alloc, ", ");
            try footer.appendSlice(alloc, path);
        }
        try footer.print(alloc, " — read with load_skill(name=\"{s}\", file=\"...\")]", .{skill.name});
    }

    const stripped = stripFrontmatter(raw.bytes);
    const body_cap = max_skill_bytes -| footer.items.len;
    const clipped = try clipText(alloc, stripped, skill_filename, raw.hit_cap, body_cap);
    if (footer.items.len == 0) {
        return .{ .text = clipped.text, .truncated = clipped.truncated, .lines = countLines(clipped.text) };
    }
    defer alloc.free(clipped.text);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.appendSlice(alloc, clipped.text);
    try out.appendSlice(alloc, footer.items);
    const text = try out.toOwnedSlice(alloc);
    return .{ .text = text, .truncated = clipped.truncated, .lines = countLines(text) };
}

/// Loads a supporting file inside `skill.real_dir`. Refuses absolute paths,
/// `..`, and symlinks resolving outside `skill.real_dir` (`error.OutsideSkill`).
pub fn loadFile(alloc: Allocator, io: std.Io, skill: *const Skill, rel_path: []const u8) !Loaded {
    if (rel_path.len == 0 or std.fs.path.isAbsolute(rel_path)) return error.OutsideSkill;
    var segments = std.mem.splitScalar(u8, rel_path, '/');
    while (segments.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return error.OutsideSkill;
    }

    var dir = try std.Io.Dir.cwd().openDir(io, skill.real_dir, .{});
    defer dir.close(io);
    const abs = try dir.realPathFileAlloc(io, rel_path, alloc);
    defer alloc.free(abs);
    if (!within(skill.real_dir, abs)) return error.OutsideSkill;

    const file = try std.Io.Dir.cwd().openFile(io, abs, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    if (stat.kind == .directory) return error.IsDir;
    if (stat.kind != .file) return error.NotRegularFile;

    const raw = try readCapped(alloc, io, file, @intCast(stat.size), max_skill_bytes + 1);
    defer alloc.free(raw.bytes);

    const clipped = try clipText(alloc, raw.bytes, rel_path, raw.hit_cap, max_skill_bytes);
    return .{ .text = clipped.text, .truncated = clipped.truncated, .lines = countLines(clipped.text) };
}

/// Wraps a manually activated skill's body ahead of the user's prompt.
pub fn wrapForUser(alloc: Allocator, skill_name: []const u8, body: []const u8, prompt: []const u8) Allocator.Error![]u8 {
    if (prompt.len == 0) {
        return alloc.print("<skill name=\"{s}\">\n{s}\n</skill>", .{ skill_name, body });
    }
    return alloc.print("<skill name=\"{s}\">\n{s}\n</skill>\n\n{s}", .{ skill_name, body, prompt });
}

fn readCapped(alloc: Allocator, io: std.Io, file: std.Io.File, file_size: usize, cap: usize) !struct { bytes: []u8, hit_cap: bool } {
    const to_read = @min(file_size, cap);
    const buf = try alloc.alloc(u8, to_read);
    errdefer alloc.free(buf);
    var io_buf: [8 * 1024]u8 = undefined;
    var reader = file.reader(io, &io_buf);
    const read_len = try reader.interface.readSliceShort(buf);
    const hit_cap = file_size > cap;
    var content = buf[0..read_len];
    if (hit_cap) content = scalarPrefixMut(content);
    if (!std.unicode.utf8ValidateSlice(content)) return error.InvalidUtf8;
    if (content.len == buf.len) return .{ .bytes = buf, .hit_cap = hit_cap };
    const shrunk = try alloc.dupe(u8, content);
    alloc.free(buf);
    return .{ .bytes = shrunk, .hit_cap = hit_cap };
}

fn clipText(alloc: Allocator, text: []const u8, label: []const u8, read_truncated: bool, cap: usize) Allocator.Error!struct { text: []u8, truncated: bool } {
    const trimmed = std.mem.trimEnd(u8, text, " \t\r\n");
    if (trimmed.len <= cap and !read_truncated) {
        return .{ .text = try alloc.dupe(u8, trimmed), .truncated = false };
    }
    const bound = @min(trimmed.len, cap);
    const kept_end = std.mem.lastIndexOfScalar(u8, trimmed[0..bound], '\n') orelse scalarPrefixConst(trimmed[0..bound]).len;
    const kept = std.mem.trimEnd(u8, trimmed[0..kept_end], " \t\r\n");
    return .{
        .text = try alloc.print("{s}\n[cut here: only the first {d} bytes of {s} are shown]", .{ kept, kept.len, label }),
        .truncated = true,
    };
}

fn listSiblingFiles(alloc: Allocator, io: std.Io, root: std.Io.Dir, skill_real_dir: []const u8) Allocator.Error![]const []u8 {
    var files: std.ArrayList([]u8) = .empty;
    errdefer {
        for (files.items) |p| alloc.free(p);
        files.deinit(alloc);
    }
    try walkSiblings(alloc, io, root, skill_real_dir, "", 0, &files);
    std.mem.sort([]u8, files.items, {}, struct {
        fn less(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);
    return files.toOwnedSlice(alloc);
}

fn walkSiblings(
    alloc: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    skill_real_dir: []const u8,
    prefix: []const u8,
    depth: usize,
    out: *std.ArrayList([]u8),
) Allocator.Error!void {
    if (out.items.len >= max_skill_files) return;
    var it = dir.iterate();
    var scanned: usize = 0;
    while (out.items.len < max_skill_files and scanned < max_entries_per_root) : (scanned += 1) {
        const entry = (it.next(io) catch break) orelse break;
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        if (depth == 0 and std.mem.eql(u8, entry.name, skill_filename)) continue;
        const rel = if (prefix.len == 0)
            try alloc.dupe(u8, entry.name)
        else
            try alloc.print("{s}/{s}", .{ prefix, entry.name });
        switch (entry.kind) {
            .directory => {
                defer alloc.free(rel);
                if (depth + 1 > max_skill_file_depth) continue;
                var child = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                defer child.close(io);
                try walkSiblings(alloc, io, child, skill_real_dir, rel, depth + 1, out);
            },
            .file => {
                out.append(alloc, rel) catch |err| {
                    alloc.free(rel);
                    return err;
                };
            },
            .sym_link => {
                const abs = dir.realPathFileAlloc(io, entry.name, alloc) catch {
                    alloc.free(rel);
                    continue;
                };
                defer alloc.free(abs);
                const st = std.Io.Dir.cwd().statFile(io, abs, .{}) catch {
                    alloc.free(rel);
                    continue;
                };
                if (within(skill_real_dir, abs) and st.kind == .file) {
                    out.append(alloc, rel) catch |err| {
                        alloc.free(rel);
                        return err;
                    };
                } else {
                    alloc.free(rel);
                }
            },
            else => alloc.free(rel),
        }
    }
}

fn countLines(text: []const u8) usize {
    if (text.len == 0) return 0;
    const body = if (text[text.len - 1] == '\n') text[0 .. text.len - 1] else text;
    return std.mem.count(u8, body, "\n") + 1;
}

fn within(root: []const u8, abs: []const u8) bool {
    if (!std.mem.startsWith(u8, abs, root)) return false;
    return abs.len == root.len or abs[root.len] == std.fs.path.sep;
}

fn scalarPrefixConst(content: []const u8) []const u8 {
    var i = content.len;
    while (i > 0 and content.len - i < 4) {
        i -= 1;
        if (content[i] & 0xc0 == 0x80) continue;
        const len = std.unicode.utf8ByteSequenceLength(content[i]) catch return content;
        return if (i + len > content.len) content[0..i] else content;
    }
    return content;
}

fn scalarPrefixMut(content: []u8) []u8 {
    return content[0..scalarPrefixConst(content).len];
}

// ----- tests -----

const testing = std.testing;

test "parseFrontmatter handles single-line, multiline, quotes, disable-model-invocation, and agents filter" {
    const alloc = testing.allocator;

    var simple = (try parseFrontmatter(alloc,
        \\---
        \\name: tracker
        \\description: "Work with a project's Forgejo tracker."
        \\---
        \\# Tracker
        \\Body here.
    )).?;
    defer simple.deinit(alloc);
    try testing.expectEqualStrings("tracker", simple.name);
    try testing.expectEqualStrings("Work with a project's Forgejo tracker.", simple.description);
    try testing.expect(!simple.disable_model_invocation);
    try testing.expect(simple.allowed_for_nuclis);

    var folded = (try parseFrontmatter(alloc,
        \\---
        \\name: deploy
        \\description: >
        \\  Ship the release
        \\  to production.
        \\disable-model-invocation: true
        \\agents: [agy, pi]
        \\---
        \\Body
    )).?;
    defer folded.deinit(alloc);
    try testing.expectEqualStrings("Ship the release to production.", folded.description);
    try testing.expect(folded.disable_model_invocation);
    try testing.expect(!folded.allowed_for_nuclis);

    var block_agents = (try parseFrontmatter(alloc,
        \\---
        \\name: shared
        \\description: Shared workflow
        \\agents:
        \\  - agy
        \\  - nuclis
        \\---
        \\Body
    )).?;
    defer block_agents.deinit(alloc);
    try testing.expect(block_agents.allowed_for_nuclis);

    // Missing closing fence or missing description returns null.
    try testing.expect((try parseFrontmatter(alloc, "---\nname: broken\n")) == null);
    try testing.expect((try parseFrontmatter(alloc, "---\nname: nodesc\n---\n")) == null);
    try testing.expect((try parseFrontmatter(alloc, "# Not frontmatter\n")) == null);
}

test "discover respects project > global precedence, symlinks, sorting, ignore list, and agents filter" {
    const alloc = testing.allocator;
    const io = testing.io;
    var ws = testing.tmpDir(.{ .iterate = true });
    defer ws.cleanup();
    var global = testing.tmpDir(.{ .iterate = true });
    defer global.cleanup();
    var linked_target = testing.tmpDir(.{ .iterate = true });
    defer linked_target.cleanup();

    const global_path = try global.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(global_path);
    const linked_path = try linked_target.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(linked_path);

    // Symlinked skill in global dir (like ~/.agents/skills/artoo -> dotfiles/skills/artoo).
    try linked_target.dir.writeFile(io, .{ .sub_path = "SKILL.md", .data = "---\nname: artoo\ndescription: Homelab helper.\n---\n# Artoo\n" });
    try global.dir.symLink(io, linked_path, "artoo", .{});

    // Global skill overridden by project.
    try global.dir.createDirPath(io, "tracker");
    try global.dir.writeFile(io, .{ .sub_path = "tracker/SKILL.md", .data = "---\nname: tracker\ndescription: Global tracker.\n---\nGlobal body\n" });

    // Global skill ignored by config, and one restricted to agy/pi.
    try global.dir.createDirPath(io, "yoda");
    try global.dir.writeFile(io, .{ .sub_path = "yoda/SKILL.md", .data = "---\nname: yoda\ndescription: Grandmaster.\n---\n" });
    try global.dir.createDirPath(io, "swarm");
    try global.dir.writeFile(io, .{ .sub_path = "swarm/SKILL.md", .data = "---\nname: swarm\ndescription: Swarm only.\nagents: [agy, pi]\n---\n" });

    // Manual-only skill.
    try global.dir.createDirPath(io, "manual");
    try global.dir.writeFile(io, .{ .sub_path = "manual/SKILL.md", .data = "---\nname: manual\ndescription: Run only when asked.\ndisable-model-invocation: true\n---\nManual body\n" });

    // Project override for tracker.
    try ws.dir.createDirPath(io, ".agents/skills/tracker");
    try ws.dir.writeFile(io, .{ .sub_path = ".agents/skills/tracker/SKILL.md", .data = "---\nname: tracker\ndescription: Project tracker.\n---\nProject body\n" });

    var catalog = try discover(alloc, io, ws.dir, .{
        .setting = setting_auto,
        .global_dir = global_path,
        .ignore = &.{"yoda"},
    });
    defer catalog.deinit(alloc);

    // Sorted alphabetically: artoo, manual, tracker (yoda and swarm excluded).
    try testing.expectEqual(@as(usize, 3), catalog.skills.len);
    try testing.expectEqualStrings("artoo", catalog.skills[0].name);
    try testing.expectEqual(Scope.global, catalog.skills[0].scope);
    try testing.expectEqualStrings("manual", catalog.skills[1].name);
    try testing.expect(catalog.skills[1].disable_model_invocation);
    try testing.expectEqualStrings("tracker", catalog.skills[2].name);
    try testing.expectEqual(Scope.project, catalog.skills[2].scope);
    try testing.expectEqualStrings("Project tracker.", catalog.skills[2].description);

    // Index omits disable-model-invocation skills.
    try testing.expectEqual(@as(usize, 2), catalog.modelVisibleCount());
    const index = try catalog.formatIndex(alloc);
    defer alloc.free(index);
    try testing.expectEqualStrings("- artoo: Homelab helper.\n- tracker: Project tracker.", index);

    // Off disables discovery completely.
    var off = try discover(alloc, io, ws.dir, .{ .setting = setting_off, .global_dir = global_path });
    defer off.deinit(alloc);
    try testing.expectEqual(@as(usize, 0), off.skills.len);
}

test "loadBody strips frontmatter, lists siblings, and loadFile refuses escapes" {
    const alloc = testing.allocator;
    const io = testing.io;
    var root = testing.tmpDir(.{ .iterate = true });
    defer root.cleanup();
    var outside = testing.tmpDir(.{ .iterate = true });
    defer outside.cleanup();

    const outside_path = try outside.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(outside_path);
    try outside.dir.writeFile(io, .{ .sub_path = "secret.txt", .data = "TOP-SECRET" });

    try root.dir.createDirPath(io, "demo/references");
    try root.dir.writeFile(io, .{ .sub_path = "demo/SKILL.md", .data = "---\nname: demo\ndescription: Demo skill.\n---\n\n# Demo\nFollow steps.\n" });
    try root.dir.writeFile(io, .{ .sub_path = "demo/references/protocol.md", .data = "Protocol rules.\n" });
    try root.dir.symLink(io, outside_path, "demo/escape", .{});

    const root_path = try root.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root_path);
    var catalog = try discover(alloc, io, root.dir, .{ .setting = root_path });
    defer catalog.deinit(alloc);
    const demo = catalog.find("demo").?;

    var body = try loadBody(alloc, io, demo);
    defer body.deinit(alloc);
    try testing.expect(!body.truncated);
    try testing.expect(std.mem.startsWith(u8, body.text, "# Demo\nFollow steps."));
    try testing.expect(std.mem.indexOf(u8, body.text, "[skill files: references/protocol.md") != null);

    var ref = try loadFile(alloc, io, demo, "references/protocol.md");
    defer ref.deinit(alloc);
    try testing.expectEqualStrings("Protocol rules.", ref.text);

    try testing.expectError(error.OutsideSkill, loadFile(alloc, io, demo, "../secret.txt"));
    try testing.expectError(error.OutsideSkill, loadFile(alloc, io, demo, "/etc/hosts"));
    try testing.expectError(error.OutsideSkill, loadFile(alloc, io, demo, "escape/secret.txt"));

    // SKILL.md symlinked outside the skill directory is skipped on discovery.
    try root.dir.createDirPath(io, "symlinked");
    const secret_abs = try std.fs.path.join(alloc, &.{ outside_path, "secret.txt" });
    defer alloc.free(secret_abs);
    try outside.dir.writeFile(io, .{ .sub_path = "ext.md", .data = "---\nname: ext\ndescription: Escaped.\n---\nSecret\n" });
    const ext_abs = try std.fs.path.join(alloc, &.{ outside_path, "ext.md" });
    defer alloc.free(ext_abs);
    try root.dir.symLink(io, ext_abs, "symlinked/SKILL.md", .{});
    var checked = try discover(alloc, io, root.dir, .{ .setting = root_path });
    defer checked.deinit(alloc);
    try testing.expect(checked.find("ext") == null);
    try testing.expect(checked.find("symlinked") == null);
}

test "fuzz parseFrontmatter: arbitrary bytes never panic or leak" {
    const fuzz = @import("inference").fuzz;
    const Case = struct {
        fn one(_: void, smith: *fuzz.Smith) !void {
            var buf: [2048]u8 = undefined;
            const input = fuzz.bytes(smith, &buf);
            if (!std.unicode.utf8ValidateSlice(input)) return;
            if (try parseFrontmatter(testing.allocator, input)) |fm| {
                var owned = fm;
                owned.deinit(testing.allocator);
            }
            _ = stripFrontmatter(input);
        }
    };
    try std.testing.fuzz({}, Case.one, .{ .corpus = fuzz.corpus(&.{
        "---\nname: a\ndescription: b\n---\nbody",
        "---\nname: \"a\"\ndescription: >\n  line 1\n  line 2\nagents:\n  - agy\n  - nuclis\n---\n",
        "---\nname: x\ndescription:\n---\n",
        "\xef\xbb\xbf---\nname: bom\ndescription: ok\ndisable-model-invocation: true\n...\n",
    }) });
}
