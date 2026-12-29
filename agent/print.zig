//! `nuclis agent --print`: one turn, no terminal.
//!
//! The same engine, the same profile, the same events — written to a pipe
//! instead of painted into a region. It is the scripting entry point for the
//! agent and the harness its loop is tested through, because a stream of JSON
//! lines is something a test can assert on while a terminal is not.
//!
//! Two forms, both of them the turn's events:
//!
//! - **text** (the default) — the answer as the model wrote it, streamed as
//!   it arrives. Nothing else: this is what the terminal surface *showed*,
//!   whose thinking is folded away and whose markdown is the model's own.
//! - **`--json`** — one JSON object per line, every event including the
//!   reasoning text and the progress beats. A reader that wants the thinking,
//!   the rates, or the stop reason asks for this form.
//!
//! The turn runs through the agent loop (`loop.zig`), so a print turn may
//! execute tools: the model's call, each bounded result, and the final answer
//! all appear in the event stream. A session file is written only when
//! `--session <path>` names one, so a scripted turn leaves nothing behind
//! unless it was asked to (docs/spec.md § Print mode).
const std = @import("std");
const inference = @import("inference");
const engine = @import("app").engine;
const config = @import("app").config;
const interrupt = @import("app").interrupt;
const registry = @import("app").registry;
const paths = @import("app").paths;
const session_log = @import("session.zig");
const loop = @import("loop.zig");
const record_entry = @import("record.zig");
const tools = @import("tools/root.zig");
const web = @import("app").web;
const resume_mod = @import("resume.zig");
const text_mod = @import("text.zig");

const Event = @import("event.zig").Event;

/// What print mode writes to, and how.
const Printer = struct {
    out: *std.Io.Writer,
    json: bool,
    /// Set once the answer has started, so the text form can end the turn
    /// with a newline only when something was written.
    wrote: bool = false,

    pub fn send(self: *Printer, e: Event) !void {
        if (self.json) {
            // The row the terminal draws under an answer that rests on
            // partial reads, as the event a script reads.
            var note: [192]u8 = undefined;
            if (e == .turn_end) if (e.turn_end.stats.partialNote(&note)) |text| try (Event{ .notice = text }).writeJson(self.out);
            try e.writeJson(self.out);
            try self.out.flush();
            return;
        }
        switch (e) {
            .answer_delta => |text| {
                // Untrusted model text on a pipe: control bytes are stripped
                // here exactly as the terminal surface strips them.
                try text_mod.safe(self.out, text);
                self.wrote = true;
                try self.out.flush();
            },
            else => {},
        }
    }
};

/// Runs one turn and returns when it is done. Errors are the caller's to
/// report: `main` prints them with the diagnostic, as for every other command.
pub fn run(
    alloc: std.mem.Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    model_path: []const u8,
    settings: config.Resolved,
    options: Options,
    out: *std.Io.Writer,
    diag: *config.Diagnostic,
) !void {
    const prompt_raw = try engine.readPrompt(alloc, io, options.prompt, options.prompt_file);
    defer alloc.free(prompt_raw);
    const root = try paths.root(alloc, environ.get("NUCLIS_HOME"), environ.get("HOME"));
    defer if (root) |dir| alloc.free(dir);
    const needs_global = std.mem.eql(u8, settings.skills, loop.skills.setting_auto) or std.mem.eql(u8, settings.skills, loop.skills.setting_global);
    const global_skills = if (needs_global) try paths.globalSkillsPath(alloc, environ.get("HOME")) else null;
    defer if (global_skills) |dir| alloc.free(dir);
    var skill_catalog = try loop.skills.discover(alloc, io, .cwd(), .{
        .setting = settings.skills,
        .global_dir = global_skills,
        .ignore = settings.skills_ignore,
    });
    defer skill_catalog.deinit(alloc);
    const prompt: []u8 = if (options.skill) |skill_name| blk: {
        const skill = skill_catalog.find(skill_name) orelse {
            diag.set("no skill named \"{s}\" (check agent.skills and agent.skills_ignore)", .{skill_name});
            return error.SkillNotFound;
        };
        var loaded = loop.skills.loadBody(alloc, io, skill) catch |err| {
            diag.set("could not load skill \"{s}\": {s}", .{ skill_name, @errorName(err) });
            return err;
        };
        defer loaded.deinit(alloc);
        break :blk try loop.skills.wrapForUser(alloc, skill.name, loaded.text, prompt_raw);
    } else try alloc.dupe(u8, prompt_raw);
    defer alloc.free(prompt);
    const capacity = settings.ctx_size;
    const limit = settings.max_tokens;
    if (capacity == 0 or capacity > config.max_context or limit == 0 or limit > config.max_output_tokens) return error.InvalidGenerationBudget;
    var sampler = try inference.sampling.Sampler.init(options.seed orelse 0, settings.samplingOptions());
    // The drafter as the terminal agent loads it, so a scripted turn decodes
    // at the configured speculative setting.
    const draft_path = try settings.draftPath(alloc, model_path);
    defer if (draft_path) |path| alloc.free(path);
    const draft: inference.engine.DraftRequest = if (settings.speculative) .{ .preferred = draft_path } else .none;
    const kv_cache_dir: ?[]u8 = if (root) |dir| try paths.kvCachePath(alloc, dir) else null;
    defer if (kv_cache_dir) |dir| alloc.free(dir);
    var eng = try engine.Engine.openWithOptions(alloc, io, model_path, settings.backend, capacity, settings.kv_precision, settings.forced_profile, draft, .{ .loras = options.loras, .kv_paging = settings.kv_paging, .kv_cache_dir = kv_cache_dir });
    defer eng.deinit();
    const profile = eng.profile orelse return error.UnsupportedPromptTemplate;
    const sampling = profile.samplingOptions(settings.think, settings.sampling);
    try sampler.setOptions(sampling);
    interrupt.install();

    const logits = try alloc.alloc(f32, eng.vocab.tokens.len);
    defer alloc.free(logits);
    const candidates = try alloc.alloc(inference.sampling.Candidate, eng.vocab.tokens.len);
    defer alloc.free(candidates);
    const generated = try alloc.alloc(u32, @max(limit, config.max_output_tokens));
    defer alloc.free(generated);
    var history = try inference.sampling.History.init(alloc, eng.vocab.tokens.len);
    defer history.deinit();

    // The session is opened only when a path was given; `create` with a null
    // root and no override writes nothing at all. The working directory is the
    // tool workspace, canonicalized once.
    var stamp: [20]u8 = undefined;
    const now = registry.rfc3339(&stamp, std.Io.Timestamp.now(io, .real).toSeconds());
    var id: [32]u8 = undefined;
    const cwd = std.Io.Dir.cwd().realPathFileAlloc(io, ".", alloc) catch try alloc.dupeSentinel(u8, ".", 0);
    defer alloc.free(cwd);
    var log = try session_log.create(alloc, io, .cwd(), .{
        .root_dir = null,
        .override_path = options.session,
        .id = session_log.newId(io, &id),
        .time = now,
        .cwd = cwd,
        .model_path = model_path,
        .effort = @tagName(settings.think),
        .ctx_size = capacity,
        .run = .{
            .temperature = sampling.temperature,
            .top_k = sampling.top_k,
            .top_p = sampling.top_p,
            .min_p = sampling.min_p,
            .speculative = settings.speculative,
            .draft_length = settings.draft_length,
        },
    });
    defer log.deinit();

    var printer: Printer = .{ .out = out, .json = options.json };
    var turn: Turn = .{ .io = io, .printer = &printer, .log = &log, .started = std.Io.Clock.awake.now(io) };
    var trace: Watch = .{
        .io = io,
        .started = turn.started,
        .progress = if (options.json) &turn else null,
    };
    var completer: loop.Completer = .{
        .alloc = alloc,
        .eng = &eng,
        .effort = settings.think,
        .sampler = &sampler,
        .history = &history,
        .buffers = .{ .logits = logits, .candidates = candidates, .generated = generated, .effort = settings.think },
        .max_tokens = limit,
        .tool_grace = config.max_output_tokens -| limit,
        .thinking_budget = settings.thinking_budget,
        .observer = trace.observer(),
        .speculative = .{ .enabled = settings.speculative, .draft_length = settings.draft_length, .stop = settings.draft_stop, .max_position = settings.draft_max_depth },
        .cache = .{ .alloc = alloc, .budget = settings.cache.memory_bytes },
        .disk = loop.cache.openDisk(alloc, io, root, settings.cache.disk_bytes, model_path, if (eng.model.drafter() != null) draft_path else null, eng.loraDigest(), eng.indexOverlayDigest(), @tagName(settings.backend)),
        .save_turns = options.session != null,
        .reserve = .{ .step = config.answer_reserve },
    };
    defer completer.deinit();
    const scratch = try tools.scratchRoots(alloc, io, environ);
    defer tools.freeScratch(alloc, scratch);
    var workspace: tools.Workspace = .{ .io = io, .dir = .cwd(), .root = cwd, .environ = environ, .scratch = scratch, .skills = &skill_catalog, .bash_timeout = settings.bash_timeout, .sandbox = settings.sandbox };
    // The web tools exist only when the configuration opts in (`agent.web`).
    var web_service: ?web.Service = if (settings.web_url) |url| .init(alloc, io, url, web.user_agent) else null;
    defer if (web_service) |*service| service.deinit();
    if (web_service) |*service| {
        // Once, before the prompt is built: the tier is fixed for the session.
        try service.probe(alloc);
        workspace.web = service;
    }
    var instructions = try loop.system_prompt.load(alloc, io, .cwd(), settings.instructions);
    defer if (instructions) |*ins| ins.deinit(alloc);
    const override: ?[]u8 = if (options.system_prompt) |path| try engine.readPrompt(alloc, io, null, path) else null;
    defer if (override) |text| alloc.free(text);
    var agent = try loop.Agent.init(alloc, io, workspace, completer.model(), turn.events(), settings.max_steps, .{ .root = cwd, .date = now[0..10], .instructions = instructions, .override = override, .platform = loop.system_prompt.platform_rule });
    defer agent.deinit();
    _ = completer.prime(agent.system, agent.tool_defs) catch |err| {
        if (err == error.ContextFull) {
            const overflow = completer.overflow orelse loop.Overflow{ .needed = 0, .capacity = capacity };
            diag.set("context window too small for the system prompt and tools: {d} tokens (prefix plus output budget) of {d}; raise --ctx-size", .{ overflow.needed, overflow.capacity });
        }
        return err;
    };

    // `--resume <id>`: replay the saved conversation before this turn, so a
    // print run can continue a session. The fresh turn is recorded under
    // `--session`; the replay itself is not, unless that file was named.
    if (options.resume_id) |session_id| resumed: {
        // A path needs no root; an id is resolved through the user root.
        const resume_root = root orelse "";
        const path = (try resume_mod.find(alloc, io, resume_root, cwd, session_id)) orelse {
            if (!options.continuing) return error.SessionNotFound;
            std.log.info("no session to continue in this workspace; starting a new one", .{});
            break :resumed;
        };
        defer alloc.free(path);
        var diagnostic: session_log.Diagnostic = .{};
        const loaded = try session_log.load(alloc, io, .cwd(), path, &diagnostic);
        defer loaded.deinit();
        const missing = if (std.Io.Dir.cwd().access(io, resume_mod.lastConfig(loaded).model_path, .{})) false else |_| true;
        var note: [256]u8 = undefined;
        if (resume_mod.modelNotice(&note, resume_mod.lastConfig(loaded), model_path, null, missing)) |text|
            std.log.info("{s}", .{std.mem.trimStart(u8, text, " —")});
        const built = try resume_mod.conversation(alloc, loaded);
        defer built.deinit(alloc);
        completer.resumeFrom(resume_mod.lastBoundary(loaded));
        _ = try agent.adoptSystem(built.system);
        // Another file than the one resumed holds no system block yet.
        if (options.session) |dest| if (!std.mem.eql(u8, dest, path)) {
            agent.system_recorded = false;
        };
        try agent.restore(built.messages, &.{});
    }

    const stop = agent.turn(prompt, &.{}) catch |err| {
        if (err == error.ContextFull) {
            const overflow = completer.overflow orelse loop.Overflow{ .needed = 0, .capacity = capacity };
            diag.set("context window full: the step needed {d} tokens (prompt plus output budget) of {d}; raise --ctx-size or shorten the conversation", .{ overflow.needed, overflow.capacity });
        }
        return err;
    };
    if (!options.json and printer.wrote) try out.writeByte('\n');
    try out.flush();
    // A turn can end with no answer at all — the budget spent on reasoning,
    // a cancellation, a call that never resolved — and the text form would
    // then print nothing. Say why on stderr, where it cannot disturb what a
    // script is reading.
    if (!options.json and !printer.wrote) std.log.info("no answer text: stopped on {s}", .{@tagName(stop)});
}

/// What the command line gave print mode. The model, backend, context,
/// budget, effort, and sampling arrive resolved in `config.Resolved`, as for
/// every other command.
pub const Options = struct {
    prompt: ?[]const u8 = null,
    prompt_file: ?[]const u8 = null,
    json: bool = false,
    /// Where to record this turn; null writes no session file.
    session: ?[]const u8 = null,
    /// A saved session id to replay before this turn (`--resume`).
    resume_id: ?[]const u8 = null,
    /// `-c`: a workspace with no saved session starts a new one.
    continuing: bool = false,
    seed: ?u64 = null,
    /// `--system-prompt`: a file whose text replaces the built prompt sections.
    system_prompt: ?[]const u8 = null,
    /// `--skill`: preload a discovered skill ahead of the prompt.
    skill: ?[]const u8 = null,
    /// The LoRA adapters to open the model with, resolved to files; borrowed.
    loras: []const inference.lora.Spec = &.{},
};

/// The sink the loop drives: terminal events become what print mode writes,
/// and records become session entries.
const Turn = struct {
    io: std.Io,
    printer: *Printer,
    log: *session_log.Session,
    started: std.Io.Timestamp,

    fn events(self: *Turn) loop.Events {
        return .{ .context = self, .send = send, .record = record };
    }

    fn send(context: *anyopaque, e: Event) anyerror!void {
        const self: *Turn = @ptrCast(@alignCast(context));
        try self.printer.send(e);
    }

    fn record(context: *anyopaque, entry: loop.Record) anyerror!void {
        const self: *Turn = @ptrCast(@alignCast(context));
        var stamp: [20]u8 = undefined;
        const now = registry.rfc3339(&stamp, std.Io.Timestamp.now(self.io, .real).toSeconds());
        var scratch: record_entry.Scratch = .{};
        const mapped = record_entry.entry(&scratch, entry);
        try self.log.append(mapped, now);
    }

    fn onProgress(context: *anyopaque, value: inference.observer.Progress) anyerror!void {
        const self: *Turn = @ptrCast(@alignCast(context));
        try self.printer.send(.{ .status = .{
            .phase = switch (value.phase) {
                .prefill => .prefill,
                .decode => .decode,
            },
            .position = value.position,
            .target = value.target,
            .elapsed_ns = @intCast(self.started.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds),
        } });
    }
};

/// The layer observer a print turn runs under: Io and Ctrl-C cancellation and
/// the wall-clock bound at every layer boundary, and the progress beats the
/// JSON form reports. It writes no per-layer traces.
const Watch = struct {
    /// The longest one run may take before `check` stops it, as for
    /// `nuclis generate`.
    const time_limit_seconds = 3600;

    io: std.Io,
    started: std.Io.Timestamp,
    /// Where progress goes; null for the text form, which shows none.
    progress: ?*Turn = null,

    fn check(context: *anyopaque) !void {
        const self: *Watch = @ptrCast(@alignCast(context));
        try self.io.checkCancel();
        try interrupt.check();
        if (self.started.durationTo(std.Io.Clock.awake.now(self.io)).toSeconds() > time_limit_seconds) return error.TimeLimitExceeded;
    }

    fn forward(context: *anyopaque, value: inference.observer.Progress) !void {
        const self: *Watch = @ptrCast(@alignCast(context));
        try Turn.onProgress(self.progress.?, value);
    }

    fn observer(self: *Watch) inference.engine.Observer {
        return .{
            .context = self,
            .check = check,
            .layer = null,
            .progress = if (self.progress != null) forward else null,
            .experts = null,
        };
    }
};

// ----- tests -----

const testing = std.testing;

test "the text form is the answer, the JSON form is every event" {
    // The printer is the whole presentation layer of print mode, and it needs
    // no model: feeding it the events of a turn is the test.
    var buffer: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buffer.deinit();
    var text_form: Printer = .{ .out = &buffer.writer, .json = false };
    const events = [_]Event{
        .{ .user = "why?" },
        .{ .thinking_delta = "weighing it" },
        .{ .thinking_end = 1.25 },
        .{ .answer_delta = "Because\x07 42" },
        .{ .status = .{ .phase = .decode, .position = 3, .target = 64 } },
        .{ .turn_end = .{ .stop = .eos, .stats = .{ .generated = 3 } } },
    };
    for (events) |e| try text_form.send(e);
    // The answer alone, with the model's control bytes stripped.
    try testing.expectEqualStrings("Because 42", buffer.written());
    try testing.expect(text_form.wrote);

    buffer.clearRetainingCapacity();
    var json_form: Printer = .{ .out = &buffer.writer, .json = true };
    for (events) |e| try json_form.send(e);
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, buffer.written(), "\n"), '\n');
    var count: usize = 0;
    while (lines.next()) |line| : (count += 1) {
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, line, .{});
        defer parsed.deinit();
        try testing.expect(parsed.value.object.get("type") != null);
    }
    try testing.expectEqual(events.len, count);
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"type\":\"thinking_delta\"") != null);
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"stop\":\"eos\"") != null);
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "partial reads") == null);

    // A turn that rests on partial reads: a notice before the turn end,
    // and the three counts in its stats.
    buffer.clearRetainingCapacity();
    try json_form.send(.{ .turn_end = .{ .stop = .eos, .stats = .{ .results_cut = 5, .results_elided = 4 } } });
    try testing.expect(std.mem.startsWith(u8, buffer.written(), "{\"type\":\"notice\",\"text\":\"  — this answer used partial reads: 5 results cut, 4 elided"));
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"results_cut\":5,\"results_elided\":4,\"turns_dropped\":0") != null);
}
