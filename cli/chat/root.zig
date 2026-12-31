//! `nuclis agent`: the interactive surface of the inference engine. One
//! conversation streamed into the terminal's scrollback, folding thinking,
//! and a statistics bar with the same timing definitions as `bench`.
//!
//! `cli/chat/` is the composition layer: it owns the engine, the
//! conversation, the session log, and the tool loop, and drives the
//! engine-free terminal surface in `tui.zig`. The boundary is one-way —
//! `tui.zig` never imports `inference` — which lets the surface be tested
//! without a model and the engine without a terminal. The design is in
//! docs/spec.md § The agent.
//!
//! Rendering model: the agent does not own a full-screen cell grid. Startup
//! clears the visible screen (scrollback preserved), prints a header, and
//! anchors a small live region at the bottom; completed turns are written
//! once above it and left to scroll away. This file decides *what* each row
//! says; `tui.screen` owns how rows reach the terminal.
//!
//! Multi-turn without replay: `loop.Completer` owns the consumed text; the
//! next turn prefills only the remainder when the render extends it, and
//! resets and replays otherwise. Recurrent state is never rewound by hand.
const std = @import("std");
const inference = @import("inference");
const engine = @import("app").engine;
const generate = @import("../generate.zig");
const config = @import("app").config;
const catalog = @import("app").catalog;
const version = @import("build_options").version;
const paths = @import("app").paths;
const model = @import("../model/root.zig");
const lora_cli = @import("../lora.zig");
const interrupt = @import("app").interrupt;
const web = @import("app").web;
const tui = @import("tui.zig");
const agent_pkg = @import("agent");
const prompt_history = agent_pkg.history;
pub const session_log = agent_pkg.session;
const commands = @import("commands.zig");
const resume_replay = @import("resume_replay.zig");
pub const print_mode = agent_pkg.print;
pub const tools = agent_pkg.tools;
pub const loop = agent_pkg.loop;
const completer_mod = @import("app").completer;
const ahead_mod = agent_pkg.ahead;
const clip_mod = agent_pkg.clip;

/// The headless resume module with the terminal's listing and replay, under
/// the one name `cli/cli.zig` and this file use.
pub const resume_mod = struct {
    const headless = agent_pkg.resume_mod;
    pub const latest = headless.latest;
    pub const pick = headless.pick;
    pub const Summary = headless.Summary;
    pub const Listing = headless.Listing;
    pub const Match = headless.Match;
    pub const SessionConfig = headless.SessionConfig;
    pub const Conversation = headless.Conversation;
    pub const list = headless.list;
    pub const freeList = headless.freeList;
    pub const modelLabel = headless.modelLabel;
    pub const find = headless.find;
    pub const match = headless.match;
    pub const delete = headless.delete;
    pub const lastBoundary = headless.lastBoundary;
    pub const lastConfig = headless.lastConfig;
    pub const modelNotice = headless.modelNotice;
    pub const sessionsPath = headless.sessionsPath;
    pub const conversation = headless.conversation;
    pub const ls = resume_replay.ls;
    pub const replay = resume_replay.replay;
};
const Open = completer_mod.Open;
const terminal = tui.terminal;
const screen = tui.screen;
const editor = tui.editor;
const record_entry = agent_pkg.record;
const transcript = tui.transcript;
const status_bar = tui.status;
const view = tui.view;
const keys = tui.keys;
const theme = tui.theme;
const markdown = tui.markdown;
const choice = tui.choice;
const picker = tui.picker;
const Profile = inference.profiles;

/// Idle height of the highlighted input box, in rows.
const min_editor_rows = 3;

/// One paintable row. The type is the screen module's: the agent builds
/// rows, `tui.screen` decides how they reach the terminal.
const Row = screen.Row;
const peek = agent_pkg.peek;

/// Per-turn statistics with `bench`'s definitions: prefill covers this turn's
/// new prompt tokens; decode covers `generated - 1` steps after the first token.
const Stats = struct {
    prompt_tokens: usize = 0,
    generated: usize = 0,
    prefill_seconds: f64 = 0,
    decode_seconds: f64 = 0,
};

const Ui = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    /// The process environment, for the external editor (`$VISUAL`,
    /// `$EDITOR`) and the child it spawns.
    environ: *const std.process.Environ.Map,
    eng: *engine.Engine,
    term: *terminal.Terminal,
    /// The live region: every row the agent paints goes through it.
    scr: *screen.Screen,
    th: theme.Theme,
    /// The agent loop: owns the conversation history, the step budget, and the
    /// tool registry. The driver presents its events and feeds it input.
    agent: *loop.Agent,
    /// The loop's completion side, held so the main loop can point it at a
    /// re-opened engine and refresh the effort between turns.
    completer: *loop.Completer,
    /// The prompt editor: buffer, cursor, paste chips, prompt history.
    ed: *editor.Editor,
    /// The turn as blocks: what the events build and the screen shows.
    tr: *transcript.Transcript,
    /// The session file: append-only, one entry per turn boundary.
    log: *session_log.Session,
    /// The completion list, empty unless the word under the cursor asks for
    /// one (`/command`, `/skill <name>`, `@path`).
    comp: *choice.Choice,
    comp_kind: enum { none, command, skill, path } = .none,
    effort: Profile.Effort,
    /// Configured and flagged sampling overrides, applied over the effort's
    /// profile per turn.
    overrides: Profile.SamplingOverrides,
    /// The artifact's profile (the engine's, selected by template digest):
    /// the sampling defaults per effort.
    profile: Profile.Profile,
    /// Tokens the session has consumed, for the sampler's penalties.
    tokens_seen: *inference.sampling.History,
    /// The instrumented bar, fed by the turn's status events.
    bar: status_bar.Status = .{},
    /// The model's short name for the bar: the name it was reached through,
    /// else the artifact's own.
    model_label: []const u8 = "",
    /// The settings the bar states: the draft length behind the speculative
    /// switch and the cache precision's name.
    draft_length: usize = 0,
    kv_label: []const u8 = "",
    busy: bool = false,
    /// The session is being primed: the live region shows the warm-up row
    /// instead of a turn, and the bar carries no loop step.
    warming: bool = false,
    /// Work before a turn (the projector loading, an image encoding) is
    /// running: busy with this label in the live region, no loop step.
    preparing: ?[]const u8 = null,
    /// Bytes of the tool call the model is writing; 0 when none is open.
    call_bytes: usize = 0,
    /// The call's native text so far, copied from the last progress event:
    /// the live row peeks into it (`peek.zig`). Cleared with `call_bytes`.
    call_body: std.ArrayList(u8) = .empty,
    /// The last turn stopped at its step budget: Enter on an empty input
    /// continues it (`loop.Agent.proceed`) with `continue_steps` more.
    continuable: bool = false,
    /// What the step is doing now, for the live region's row and the bar's
    /// tool cell; each phase is timed from its own start, never the turn's.
    live_phase: LivePhase = .reading,
    phase_started: ?std.Io.Timestamp = null,
    /// The running call's display name, copied: the event's is borrowed.
    tool_name_buf: [32]u8 = undefined,
    tool_name_len: usize = 0,
    /// A `!` command is running: busy, but no loop step on the bar.
    shell: bool = false,
    /// What `!` commands left running in the background (`/jobs`);
    /// drained on every poll, stopped by `deinit`.
    jobs: tools.bash.Jobs,
    /// The project instructions file in the prompt, for the warm-up notice.
    instructions_name: ?[]const u8 = null,
    instructions_tokens: usize = 0,
    /// Discovered skills catalog for `/skill` and the warm-up notice; borrowed
    /// from `run`.
    skills: ?*const loop.skills.Catalog = null,
    skills_count: usize = 0,
    skills_tokens: usize = 0,
    /// Skill staged by standalone `/skill <name>` for the next user message.
    /// Owned.
    staged_skill: ?[]u8 = null,
    /// Replacement text shown in the transcript for the next `.user` event
    /// when a skill wrapper was prepended to the model-bound message.
    display_user: ?[]const u8 = null,
    /// The next user event is not shown: a `!` command's output goes to the
    /// model as the message, and the transcript already shows the command.
    quiet_user: bool = false,
    quit: bool = false,
    /// Whether the terminal has focus; a turn that ends unfocused notifies.
    focused: bool = true,
    /// Whether desktop notifications are enabled (`NUCLIS_NO_NOTIFY`).
    notify: bool = true,
    status: []const u8 = "ready",
    stats: Stats = .{},
    turn_started: std.Io.Timestamp,
    /// The completer's layer observer, whose time limit `startRun` restarts
    /// so it bounds one turn rather than the whole process.
    trace: ?*generate.Trace = null,
    first_token: ?std.Io.Timestamp = null,
    /// The step's prefill as the beats report it: when its first beat arrived
    /// and at what position, and the rate measured from there. The rate
    /// outlives the prefill so the bar shows it beside the decode rate.
    prefill_started: ?std.Io.Timestamp = null,
    prefill_base: usize = 0,
    prefill_rate: ?f64 = null,
    submit: bool = false,
    /// Spinner frame, advanced on every paint while a turn runs.
    frame: usize = 0,
    /// The rows of the last painted frame, one key per row (style, flags,
    /// prefix, text), so the next frame rewrites only from the first row
    /// that differs. Owned; emptied by a resize.
    last_frame: std.ArrayList([]u8) = .empty,
    /// Incomplete key sequence carried between reads.
    pending: [16]u8 = undefined,
    pending_len: usize = 0,
    /// Set after a Ctrl-C cancel so a second press during the same turn quits.
    cancel_pending: bool = false,
    /// The conversation's rendered size after a cancelled turn, which resets
    /// the session until the next step replays it: the bar's `ctx` until
    /// the engine's next beat, a new session, or another model.
    context_hold: ?usize = null,
    /// Context size requested with Ctrl-W or `/model`; the main loop
    /// re-opens the engine.
    ctx_request: ?usize = null,
    /// Ctrl-S asked for speculative decoding with no drafter loaded: the
    /// main loop re-opens the model with one, as for `ctx_request`.
    draft_request: bool = false,
    /// A model chosen with `/model`; the main loop switches to it.
    model_request: ?ModelRequest = null,
    /// The configuration `/model` resolves an entry's settings from.
    switching: Switching,
    /// Set the first time a session write failed, so the notice is printed
    /// once rather than after every turn.
    log_failed: bool = false,
    /// Set while a `/resume` reopens the engine for the chosen session, so
    /// the switch is not recorded in the session being left.
    quiet_record: bool = false,
    /// The startup picker (`--resume --model <m>`) keeps the named model.
    keep_model: bool = false,
    /// Ctrl-N asks the main loop for a fresh session file.
    new_session: bool = false,
    /// A message typed while a turn was running, to be sent as the next one
    /// (steering). Owned.
    queued: std.ArrayList(u8) = .empty,
    /// The open chooser (`/resume`, `/model`, `/skill`); it owns the keyboard
    /// while open.
    pick: *picker.Picker,
    pick_kind: enum { none, resume_session, model, skill } = .none,
    /// What each picker item names, parallel to its items: a session file's
    /// path or a model's name. Owned.
    pick_keys: std.ArrayList([]u8) = .empty,
    /// The `/model` item that is the running model, and the values its
    /// option rows stand for (efforts are the profile's static list).
    pick_current: ?usize = null,
    pick_efforts: []const Profile.Effort = &.{},
    pick_contexts: [context_sizes.len + 1]usize = undefined,
    pick_contexts_len: usize = 0,
    /// The user root and the workspace, for the session commands; borrowed
    /// from `run`.
    root_dir: ?[]const u8 = null,
    cwd: []const u8 = "",
    /// The LoRA adapters the open model runs with: borrowed from `run` for
    /// the starting model, else owned by `lora_store` (the switched-to
    /// entry's `loras`, resolved without the network).
    loras: []const inference.lora.Spec = &.{},
    lora_store: ?lora_cli.Resolved = null,
    /// A session path to replay on the next main-loop pass, set by the picker
    /// and consumed there because the loop owns the session file. Owned.
    resume_request: ?[]u8 = null,
    /// An idle effort change requested a system-block re-prime on the next
    /// main-loop pass (after `ahead.settle()` and outside `poll()`).
    reprime_request: bool = false,
    /// The images and clips of the turn being sent, shown under its prompt
    /// when the loop's `user` event arrives (`send`). Borrowed from the
    /// agent's history for the turn.
    attachments_pending: []const loop.Image = &.{},
    /// The terminal draws inline images (kitty graphics), by environment.
    preview: bool = false,
    /// The model's projector file, loaded on the first attachment; null when
    /// the model has none, which is the refusal at attach time. Owned.
    projector: ?[]u8 = null,
    /// The image token cap the projector loads with (null: its maximum).
    image_max_tokens: ?usize = null,
    model_path: []const u8 = "",
    /// Attachments encoded while the prompt is composed; `settle` before
    /// anything else uses the engine.
    ahead: *ahead_mod.Ahead,
    /// The driver's thread: the only one that reads keys and draws.
    thread: std.Thread.Id,
    /// Inside the GPU wait's tick: the engine is mid-command, so a drop
    /// read there must not load an encoder.
    ticking: bool = false,

    /// The next tool view, named in the bar so the cycle is legible. With
    /// `rewrite`, the finished turn on screen is rewritten in it; a turn
    /// that no longer fits on the screen keeps its rows, and the bar says
    /// the view starts with the next turn.
    fn cycleTools(self: *Ui, rewrite: bool) !void {
        self.tr.tools = self.tr.tools.next();
        const applied = !rewrite or try self.rewriteTurn();
        self.status = toolsStatus(self.tr.tools, applied);
    }

    fn reportEndedJobs(self: *Ui) !void {
        while (self.jobs.takeEnded()) |job| {
            defer self.jobs.release(job);
            var how_buf: [48]u8 = undefined;
            const how: []const u8 = switch (job.status) {
                .running => unreachable, // takeEnded returns ended jobs only
                .ended => |term| if (term) |t| switch (t) {
                    .exited => |code| std.fmt.bufPrint(&how_buf, " (exit {d})", .{code}) catch "",
                    .signal => |sig| std.fmt.bufPrint(&how_buf, " (killed by signal {d})", .{sig}) catch "",
                    else => "",
                } else "",
            };
            var note: [320]u8 = undefined;
            try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — background job {d} ended{s}: {s}", .{ job.id, how, job.command }) catch "  — a background job ended" });
        }
    }

    fn deinit(self: *Ui) void {
        self.jobs.deinit();
        self.forgetFrame();
        self.last_frame.deinit(self.alloc);
        self.queued.deinit(self.alloc);
        self.call_body.deinit(self.alloc);
        self.freeKeys();
        self.pick_keys.deinit(self.alloc);
        if (self.resume_request) |path| self.alloc.free(path);
        if (self.model_request) |request| self.alloc.free(request.name);
        if (self.model_label.len != 0) self.alloc.free(self.model_label);
        if (self.projector) |path| self.alloc.free(path);
        if (self.staged_skill) |name| self.alloc.free(name);
    }
    fn newSession(self: *Ui) void {
        // The log is replaced by the main loop, which owns its storage.
        self.new_session = true;
        self.continuable = false;
        if (self.staged_skill) |name| {
            self.alloc.free(name);
            self.staged_skill = null;
        }
        self.tr.reset();
        self.bar = .{};
        self.agent.resetConversation();
        self.completer.reset(null);
        self.eng.model.reset();
        self.tokens_seen.reset();
        self.context_hold = null;
        self.stats = .{};
        self.status = "new session";
    }

    // ----- drawing -----

    /// Drops rows from the top so the live region never exceeds the screen.
    fn clampTop(rows: *std.ArrayList(Row), max: usize) void {
        if (rows.items.len <= max) return;
        const drop = rows.items.len - max;
        std.mem.copyForwards(Row, rows.items[0..max], rows.items[drop..]);
        rows.shrinkRetainingCapacity(max);
    }

    fn frameStyle(effort: Profile.Effort) theme.Style {
        return switch (effort) {
            .off => .frame_off,
            .low => .frame_low,
            .medium => .frame_medium,
            .high => .frame_high,
            .xhigh => .frame_xhigh,
        };
    }

    /// The bar's value for this frame: the measured state the events left in
    /// `bar`, plus the settings only the agent knows (the context window, the
    /// effort, the word on the left). `tui.status` owns the layout.
    fn statusLine(self: *Ui, a: std.mem.Allocator, columns: usize) ![]const u8 {
        const session = self.eng.model.session();
        var bar = self.bar;
        bar.busy = self.busy;
        bar.message = self.status;
        bar.context_used = self.context_hold orelse session.position;
        // The window as configured; the share is marked as the prompt nears
        // where compaction starts.
        const window = self.completer.window();
        bar.context_capacity = window.capacity;
        bar.context_ceiling = window.ceiling();
        bar.effort = @tagName(self.effort);
        bar.model = self.model_label;
        bar.speculative = self.eng.model.drafter() != null and self.completer.speculative.enabled;
        bar.draft_length = self.draft_length;
        if (self.busy and !self.warming and !self.shell and self.preparing == null) {
            bar.prompt_tokens = self.stats.prompt_tokens;
            bar.generated = self.stats.generated;
            bar.replay = null;
            bar.step = @min(self.agent.steps_done + 1, self.agent.turn_budget);
            bar.steering = self.agent.pendingSteering();
            bar.budget = self.agent.turn_budget;
            if (self.live_phase == .running) bar.running = .{ .name = self.tool_name_buf[0..self.tool_name_len], .seconds = self.phaseSeconds() };
            if (self.live_phase == .compacting) bar.running = .{ .name = "Compact", .seconds = self.phaseSeconds() };
            if (self.live_phase == .writing) {
                const p = try peek.peek(a, self.call_body.items);
                bar.writing = .{ .name = if (tools.find(p.name)) |t| t.display else p.name, .bytes = self.call_bytes };
            }
            bar.live = switch (self.live_phase) {
                .reading => .reading,
                .thinking => .thinking,
                .answering => .answering,
                .writing, .running, .compacting => .none,
            };
        }
        return bar.paint(a, .{
            .width = columns,
            .th = self.th,
            .elapsed_seconds = seconds(self.turn_started, std.Io.Clock.awake.now(self.io)),
            .phase_seconds = self.phaseSeconds(),
        });
    }

    fn draw(self: *Ui) !void {
        const size = self.term.size();
        // A resize invalidates the width every printed row was wrapped at.
        // Completed turns are immutable (docs/spec.md § The agent, Surface): only
        // the last one is replayed at the new width, older ones are left as
        // the terminal reflowed them, and the region is rebuilt under it,
        // from where the terminal says the cursor landed.
        const changed = size.rows != self.scr.size.rows or size.columns != self.scr.size.columns;
        const cursor: ?usize = if (changed and self.scr.region_rows > 0) blk: {
            const report = self.term.cursorPosition(&self.pending, &self.pending_len, 300) catch null;
            break :blk if (report) |r| r.row else null;
        } else null;
        const resized = try self.scr.resized(size, cursor);
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const a = arena.allocator();
        // A turn too tall to rewrite is left as the terminal reflowed it.
        if (resized) _ = try self.replayTurn(a);
        // Whatever closed since the last frame belongs above the region, not
        // in it: a long answer moves into the scrollback line by line while
        // it is written. Taken before the live rows are built, written after
        // they are painted, so the rows it moves out of the region fill the
        // rows the region gives up.
        const closed = try self.closedRows(a);
        var rows: std.ArrayList(Row) = .empty;
        const columns = self.columnsFor();
        const editor_cap = @min(@as(usize, 6), size.rows -| 5);
        // The completion list sits between the turn and the input box, inside
        // the region like every other overlay: nuclis has no alternate screen.
        const list = if (self.pick.isOpen()) try self.pick.layout(a, .{
            .width = columns -| 3,
            .max_rows = @min(@as(usize, 10), size.rows / 3),
            .th = self.th,
        }) else try self.comp.layout(a, .{
            .width = columns -| 3,
            .max_rows = @min(@as(usize, 6), size.rows / 4),
            .th = self.th,
        });
        // The streaming block gets the screen minus editor rows, the list,
        // the spacer, the frame's two edges, the bar, and one spare line. Saturated
        // twice rather than `rows -| (cap + 5)`: the combined form hit a
        // spurious integer-overflow panic in Zig 0.16.0 (aarch64) on plain
        // values; this form is semantically identical.
        const max_live = ((size.rows -| editor_cap) -| list.len) -| 5;
        if (self.busy and self.warming) {
            try rows.append(a, .{ .text = try self.warmingLabel(a), .style = .thinking_header });
        } else if (self.busy and self.preparing != null) {
            try rows.append(a, .{ .text = try self.preparingLabel(a), .style = .thinking_header });
        } else if (self.busy) {
            const live = try self.tr.liveRows(a, .{
                .width = columns,
                .th = self.th,
                .budget = @max(max_live, 1),
                .thinking_label = try thinkingLabel(a, self.th.glyphs(), self.spinnerFrame(), self.tr.expanded, self.phaseSeconds()),
                .spinner = self.spinnerFrame(),
                // Five frames a phase: about half a second at the tick's cadence.
                .pulse = (self.frame / 5) % 2 == 0,
                .call_seconds = if (self.live_phase == .running) self.phaseSeconds() else 0,
            });
            try rows.appendSlice(a, live);
            if (self.live_phase == .compacting) {
                try rows.append(a, try self.compactingRow(a));
            }
            if (self.live_phase == .reading) {
                // The beat's counts are this step's only once its prefill
                // has started; before that the row states the time alone.
                const counted = self.prefill_started != null and self.bar.phase == .prefill;
                try rows.append(a, .{ .text = try readingLabel(a, self.th.glyphs(), self.spinnerFrame(), .{
                    .first_step = self.agent.steps_done == 0,
                    .replay = if (self.completer.replaying) |r| @tagName(r.cause) else "",
                    .position = if (counted) self.bar.position else 0,
                    .target = if (counted) self.bar.target else 0,
                    .seconds = self.phaseSeconds(),
                }), .style = .thinking_header });
            }
            if (self.call_bytes > 0) try self.writingRows(a, &rows, columns, max_live -| rows.items.len);
            clampTop(&rows, max_live);
        }
        try rows.appendSlice(a, list);
        // One blank row always separates the turn from the input box, so
        // output is never crammed against what is being typed. A finished
        // turn and a sent prompt end with their own, so with nothing over
        // the box this one is left out rather than show two.
        const ends_blank = if (closed.len > 0) closed[closed.len - 1].isBlank() else self.scr.above_blank;
        if (rows.items.len > 0 or !ends_blank) try rows.append(a, .{ .text = "" });
        const editor_base = rows.items.len;
        const layout = try self.ed.layout(a, .{
            .width = columns -| editor.frame_cells,
            .min_rows = min_editor_rows,
            .max_rows = editor_cap,
            .theme = self.th,
        });
        // The frame says what the next turn thinks with: the effort's colour,
        // or the shell's while the input is a `!` command the user runs.
        // A running turn animates in the chat body only. An empty box holds
        // the keys that matter now; the full list is one `/help` away.
        try rows.appendSlice(a, try editor.frame(a, layout, .{
            .width = columns,
            .theme = self.th,
            .style = if (commands.isShell(self.ed.text())) .frame_shell else frameStyle(self.effort),
            .placeholder = if (self.ed.isEmpty()) self.placeholder() else "",
        }));
        try rows.append(a, .{ .text = try self.statusLine(a, columns), .bar = true, .raw = true });
        if (self.busy) self.frame += 1;
        // The cursor is parked after the editor's insertion point (two cells
        // of prompt plus one for the 1-based column) whether or not a turn is
        // running: the editor stays live while the model works, so hiding
        // the cursor would hide where the next message is being typed.
        const unchanged = if (resized) 0 else self.unchangedPrefix(rows.items);
        try self.rememberFrame(rows.items);
        try self.scr.paintWith(closed, rows.items, .{
            .row = editor_base + 1 + layout.cursor_row,
            .column = editor.frame_lead + 1 + layout.cursor_col,
        }, unchanged);
    }

    /// The empty input box's text: what Enter does now, and where the rest
    /// of the keys are.
    fn placeholder(self: *Ui) []const u8 {
        const ascii = self.th.glyph_set == .ascii;
        if (self.busy) return if (ascii)
            "type to steer the turn | Esc cancels | Ctrl-S drafting | /help"
        else
            "type to steer the turn · Esc cancels · Ctrl-S drafting · /help";
        if (self.continuable and self.agent.canProceed()) return if (ascii)
            std.fmt.comptimePrint("Enter continues the turn (+{d} steps) | type to steer it | /steps sets the budget", .{continue_steps})
        else
            std.fmt.comptimePrint("Enter continues the turn (+{d} steps) · type to steer it · /steps sets the budget", .{continue_steps});
        return if (ascii)
            "Ask anything | Shift-Enter newline | @ attaches a file | /help for keys"
        else
            "Ask anything · Shift-Enter newline · @ attaches a file · /help for keys";
    }

    /// The call the model is composing, in the finished call's own form
    /// (`Write(src/app.ts) · composing`), how much of it there is and for
    /// how long, and the last lines of the argument still streaming, so a
    /// long call is watched rather than waited on. Nothing has run yet.
    /// `room` is the rows it may take.
    fn writingRows(self: *Ui, a: std.mem.Allocator, rows: *std.ArrayList(Row), columns: usize, room: usize) !void {
        const gl = self.th.glyphs();
        const sep: []const u8 = if (self.th.glyph_set == .ascii) "-" else "·";
        const p = try peek.peek(a, self.call_body.items);
        const tool = tools.find(p.name);
        const display = if (tool) |t| t.display else if (p.name.len > 0) p.name else "a tool call";
        var head: std.Io.Writer.Allocating = .init(a);
        try head.writer.print("{s} {s}", .{ self.spinnerFrame(), display });
        // The subject once it is whole, `(…)` until then: a path the model
        // writes after the content (Inkling sorts its keys) shows when it
        // arrives.
        var named = false;
        if (tool) |t| if (p.get(t.subject)) |subject| {
            const open = if (p.open) |i| std.mem.eql(u8, p.fields[i].key, t.subject) else false;
            // A script is named by its first line once that line is whole.
            const nl = std.mem.indexOfScalar(u8, subject.value, '\n');
            if (!subject.clipped and (!open or nl != null)) {
                var clean: std.Io.Writer.Allocating = .init(a);
                try view.safe(&clean.writer, subject.value[0 .. nl orelse subject.value.len]);
                const shown = try view.fit(a, clean.written(), 60);
                try head.writer.print("({s}{s})", .{ shown, if (nl != null or shown.len < clean.written().len) gl.ellipsis else "" });
                named = true;
            }
        };
        if (tool != null and !named) try head.writer.print("({s})", .{gl.ellipsis});
        try head.writer.print(" {s} composing", .{sep});
        const bytes: f64 = @floatFromInt(self.call_bytes);
        if (self.call_bytes < 1024) try head.writer.print(" {s} {d} B", .{ sep, self.call_bytes }) else try head.writer.print(" {s} {d:.1} KB", .{ sep, bytes / 1024.0 });
        // The argument being streamed, else the longest one: its lines.
        var shown: ?peek.Field = if (p.open) |i| p.fields[i] else null;
        if (shown == null) for (p.fields) |f| {
            if (f.lines > 0 and (shown == null or f.value.len > shown.?.value.len)) shown = f;
        };
        if (shown) |f| if (f.lines > 0) try head.writer.print(" {s} {d} lines", .{ sep, f.lines + 1 });
        try head.writer.print(" {s} {d:.0}s", .{ sep, @floor(self.phaseSeconds()) });
        try rows.append(a, .{ .text = try view.fit(a, head.written(), columns -| 1), .style = .thinking_header });
        const f = shown orelse return;
        const want = @min(@as(usize, 4), room -| 1);
        if (want == 0) return;
        var it = std.mem.splitScalar(u8, peek.tailLines(f.value, want), '\n');
        while (it.next()) |line| {
            var clean: std.Io.Writer.Allocating = .init(a);
            for (line) |c| if (c == '\t') try clean.writer.writeAll("    ") else try clean.writer.writeByte(c);
            var safe_line: std.Io.Writer.Allocating = .init(a);
            try view.safe(&safe_line.writer, clean.written());
            const text = try std.mem.concat(a, u8, &.{ "  ", gl.box_v, " ", safe_line.written() });
            try rows.append(a, .{ .text = try view.fit(a, text, columns -| 1), .style = .dim });
        }
    }

    /// One comparable key per row: every field the screen paints from.
    fn rowKey(a: std.mem.Allocator, row: Row) ![]u8 {
        const style: u8 = if (row.style) |s| @backingInt(s) + 1 else 0;
        const flags: u8 = (@as(u8, @intFromBool(row.raw)) << 0) | (@as(u8, @intFromBool(row.bar)) << 1) | (@as(u8, @intFromBool(row.editor)) << 2);
        return std.mem.concat(a, u8, &.{ &.{ style, flags }, row.prefix, "\x00", row.text });
    }

    /// How many leading rows equal the last frame's.
    fn unchangedPrefix(self: *Ui, rows: []const Row) usize {
        var n: usize = 0;
        var key_buffer: [4096]u8 = undefined;
        while (n < rows.len and n < self.last_frame.items.len) : (n += 1) {
            var fixed = std.heap.FixedBufferAllocator.init(&key_buffer);
            const key = rowKey(fixed.allocator(), rows[n]) catch break;
            if (!std.mem.eql(u8, key, self.last_frame.items[n])) break;
        }
        return n;
    }

    fn rememberFrame(self: *Ui, rows: []const Row) !void {
        self.forgetFrame();
        try self.last_frame.ensureTotalCapacity(self.alloc, rows.len);
        for (rows) |row| self.last_frame.appendAssumeCapacity(try rowKey(self.alloc, row));
    }

    fn forgetFrame(self: *Ui) void {
        for (self.last_frame.items) |key| self.alloc.free(key);
        self.last_frame.clearRetainingCapacity();
    }

    /// Writes the blocks that closed since the last frame above the live
    /// region. The transcript decides what is closed and hands over each row
    /// exactly once; this function only carries them to the screen.
    fn commit(self: *Ui, a: std.mem.Allocator) !void {
        const rows = try self.closedRows(a);
        if (rows.len > 0) try self.scr.insertAbove(rows);
    }

    /// The rows that closed since they were last taken; the transcript
    /// hands each over once, so the caller must write them.
    fn closedRows(self: *Ui, a: std.mem.Allocator) ![]const Row {
        if (!self.tr.pending()) return &.{};
        return self.tr.takeClosed(a, .{ .width = self.columnsFor(), .th = self.th });
    }

    /// Rewrites the current turn's rows in place: the only transcript
    /// rewriting the agent does (a resize, a fold toggle). Older turns keep
    /// the width and the fold state they were printed with.
    ///
    /// A rewrite can only reach rows that are still on the screen, so a turn
    /// taller than the space above the region is left alone rather than
    /// half-rewritten — the fold state still applies to whatever is printed
    /// next. Clamping the walk at the top row would land the rewrite on the
    /// wrong lines. Returns whether the turn on screen now matches the
    /// current state: false when it was left alone.
    fn replayTurn(self: *Ui, a: std.mem.Allocator) !bool {
        const replacing = self.tr.rows;
        if (replacing == 0) return true;
        if (!self.scr.canReplace(replacing)) return false;
        const rows = try self.tr.replayRows(a, .{ .width = self.columnsFor(), .th = self.th });
        try self.scr.replaceAbove(rows, replacing);
        return true;
    }

    /// Build width for every row, live or transcript: the screen's width
    /// with one cell of margin kept clear, so a full row never wraps and
    /// breaks the cursor arithmetic. The screen owns the size, refreshed by
    /// `draw`, so a row built here and a row painted there agree.
    fn columnsFor(self: *Ui) usize {
        return @max(self.scr.size.columns -| 1, 10);
    }

    /// Applies an event and writes out whatever it closed, at once. Used
    /// where a row must be on the screen before the next thing can fail —
    /// the committed prompt, a notice under it — rather than at the next
    /// frame.
    fn emit(self: *Ui, e: tui.event.Event) !void {
        try self.tr.apply(e);
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        try self.commit(arena.allocator());
    }

    /// Appends one entry to the session file. A log write never costs a turn:
    /// the conversation continues and the reason is said once, dimly, the
    /// first time it happens (retention and storage are the user's, so a full
    /// disk is not a reason to lose what the model just wrote).
    fn record(self: *Ui, entry: session_log.Entry) void {
        if (self.quiet_record) return;
        var stamp: [20]u8 = undefined;
        const now = model.rfc3339(&stamp, std.Io.Timestamp.now(self.io, .real).toSeconds());
        self.log.append(entry, now) catch |err| {
            if (self.log_failed) return;
            self.log_failed = true;
            var note: [160]u8 = undefined;
            const text = if (err == error.SessionFileFull)
                std.fmt.bufPrint(&note, "  — session file reached {d} MiB, the most a resume reads: nothing more is recorded", .{session_log.max_file_bytes >> 20}) catch "  — session file full"
            else
                std.fmt.bufPrint(&note, "  — session not recorded: {s}", .{@errorName(err)}) catch "  — session not recorded";
            self.emit(.{ .notice = text }) catch {};
            return;
        };
        if (self.log.takeNearFull()) {
            var note: [160]u8 = undefined;
            self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — session file is past {d} MiB; at {d} MiB recording stops (/clear starts another)", .{ session_log.warn_bytes >> 20, session_log.max_file_bytes >> 20 }) catch "  — session file nearly full" }) catch {};
        }
    }

    /// The sink the loop drives.
    fn events(self: *Ui) loop.Events {
        return .{ .context = self, .send = eventSend, .record = eventRecord };
    }

    /// The loop's display sink: every event lands in the transcript, and the
    /// turn boundary also settles the bar. The high-frequency progress beats
    /// arrive through `onProgress` instead, because they repaint.
    pub fn send(self: *Ui, e: tui.event.Event) !void {
        if (e == .user and self.quiet_user) {
            self.quiet_user = false;
            return;
        }
        if (e == .user and self.display_user != null) {
            const shown = self.display_user.?;
            self.display_user = null;
            try self.tr.apply(.{ .user = shown });
            try self.showAttachments();
            return;
        }
        if (e == .notice and std.mem.eql(u8, e.notice, loop.Agent.handoff_start_notice)) {
            self.live_phase = .compacting;
            self.phase_started = std.Io.Clock.awake.now(self.io);
            self.status = "compacting";
            self.bar.phase = .prefill;
            self.bar.position = 0;
            self.bar.target = 0;
            return;
        }
        if (e == .notice and self.live_phase == .compacting) {
            self.live_phase = .reading;
            self.phase_started = std.Io.Clock.awake.now(self.io);
        }
        try self.tr.apply(e);
        if (e == .user) try self.showAttachments();
        switch (e) {
            .status, .turn_end => self.bar.apply(e),
            else => {},
        }
        switch (e) {
            .call_progress => |p| {
                self.call_bytes = p.bytes;
                self.call_body.clearRetainingCapacity();
                // A copy the row can keep; a failed one only loses the peek.
                self.call_body.appendSlice(self.alloc, p.body) catch {};
            },
            .tool_call, .turn_end => {
                self.call_bytes = 0;
                self.call_body.clearRetainingCapacity();
            },
            else => {},
        }
        switch (e) {
            .thinking_delta => self.enterPhase(.thinking),
            .answer_delta => self.enterPhase(.answering),
            .call_progress => |p| if (p.bytes > 0) self.enterPhase(.writing),
            .tool_call => |call| {
                const name = if (tools.find(call.name)) |tool| tool.display else call.name;
                self.tool_name_len = @min(name.len, self.tool_name_buf.len);
                @memcpy(self.tool_name_buf[0..self.tool_name_len], name[0..self.tool_name_len]);
                self.live_phase = .running;
                self.phase_started = std.Io.Clock.awake.now(self.io);
            },
            // The next step reads the result from here: building and
            // tokenizing its prompt is part of the reading.
            // The bar drops the last step's decode count with it, rather than
            // read "generating" until the first prefill beat arrives.
            .tool_result => {
                self.live_phase = .reading;
                self.phase_started = std.Io.Clock.awake.now(self.io);
                self.status = "prefill";
                self.bar.phase = .prefill;
                self.bar.position = 0;
                self.bar.target = 0;
            },
            else => {},
        }
    }

    /// The detail row per image and clip of the turn just sent, with an
    /// image's inline preview where the terminal draws one. A preview that
    /// cannot be built (an unreadable file, a decode error) just leaves the
    /// row alone.
    fn showAttachments(self: *Ui) !void {
        const media = self.attachments_pending;
        self.attachments_pending = &.{};
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var counts: [2]usize = @splat(0);
        for (media) |item| {
            counts[@backingInt(item.kind)] += 1;
            const n = counts[@backingInt(item.kind)];
            const p = item.prepared;
            switch (item.kind) {
                .image => {
                    const label = try a.print("image #{d}: {s} ({d}×{d} → {d}×{d} tokens)", .{ n, item.path, p.width, p.height, p.width_tokens, p.height_tokens });
                    const preview: ?tui.event.Preview = if (self.preview) self.buildPreview(a, item.path) catch null else null;
                    try self.tr.apply(.{ .attachment = .{ .label = label, .preview = preview } });
                },
                .audio => {
                    const label = try a.print("audio #{d}: {s} ({d:.1} s → {d} tokens)", .{ n, item.path, clip_mod.seconds(p.width), p.width_tokens });
                    try self.tr.apply(.{ .attachment = .{ .label = label } });
                },
            }
        }
    }

    fn buildPreview(self: *Ui, a: std.mem.Allocator, path: []const u8) !tui.event.Preview {
        const bytes = try engine.readImage(a, self.io, path);
        var decoded = try inference.media.image.decode(a, bytes);
        defer decoded.deinit(a);
        var small = try tui.graphics.scaleDown(a, .{ .width = decoded.width, .height = decoded.height, .pixels = decoded.pixels });
        defer small.deinit(a);
        // The picture must fit on the screen above the region, which an
        // insertion pushes down to the last row before anything scrolls.
        const above = if (self.scr.region_rows > 0) (self.scr.size.rows -| self.scr.region_rows) -| 1 else self.scr.size.rows / 3;
        const b = tui.graphics.box(small.width, small.height, self.columnsFor() -| 4, @max(above, 1));
        return .{ .sequence = try tui.graphics.sequence(a, small, b), .rows = b.rows };
    }

    /// The editor's file-system side of a drop: an existing regular file
    /// that is an image (when the model can take one), an audio clip within
    /// the bound (when the model hears), or UTF-8 text within the input
    /// limit. Anything else leaves the paste as typed; a refused image or
    /// clip says why in a notice.
    fn dropProbe(context: *anyopaque, alloc: std.mem.Allocator, path: []const u8) ?editor.Dropped {
        const self: *Ui = @ptrCast(@alignCast(context));
        return self.probe(alloc, path) catch null;
    }

    fn probe(self: *Ui, alloc: std.mem.Allocator, path: []const u8) !?editor.Dropped {
        const resolved = try expandHome(alloc, self.environ, path);
        defer alloc.free(resolved);
        const stat = std.Io.Dir.cwd().statFile(self.io, resolved, .{}) catch return null;
        if (stat.kind != .file) return null;
        if (editor.looksLikeImage(resolved)) {
            if (!self.visionAvailable()) return null;
            return .image;
        }
        if (editor.looksLikeAudio(resolved)) return self.probeClip(alloc, resolved, stat.size);
        if (stat.size > editor.max_input) return null;
        const content = std.Io.Dir.cwd().readFileAlloc(self.io, resolved, alloc, .limited(editor.max_input)) catch return null;
        errdefer alloc.free(content);
        if (!std.unicode.utf8ValidateSlice(content)) {
            alloc.free(content);
            return null;
        }
        return .{ .text = content };
    }

    /// A dropped clip, refused with a notice by a model that does not hear,
    /// over the length bound (measured from the header, never cut), or not
    /// decodable; the encode runs once the chip exists (`syncAhead`).
    fn probeClip(self: *Ui, alloc: std.mem.Allocator, resolved: []const u8, size: u64) ?editor.Dropped {
        if (!self.audioAvailable()) return null;
        var sentence: [clip_mod.sentence_bytes]u8 = undefined;
        if (size > inference.media.audio.max_bytes) {
            self.emit(.{ .notice = clip_mod.tooLarge(&sentence, resolved) }) catch {};
            return null;
        }
        const bytes = std.Io.Dir.cwd().readFileAlloc(self.io, resolved, alloc, .limited(inference.media.audio.max_bytes)) catch return null;
        defer alloc.free(bytes);
        switch (clip_mod.measure(bytes)) {
            .fits => return .audio,
            .too_long => |samples| self.emit(.{ .notice = clip_mod.tooLong(&sentence, resolved, samples) }) catch {},
            .unreadable => self.emit(.{ .notice = clip_mod.unreadable(&sentence, resolved) }) catch {},
        }
        return null;
    }

    /// Loads the audio encoder from the entry's projector on first use.
    /// False, with the refusal as a notice naming the model that hears, when
    /// this one does not: the chip is refused, never silently dropped.
    fn audioAvailable(self: *Ui) bool {
        if (self.eng.audio != null) return true;
        var sentence: [clip_mod.sentence_bytes]u8 = undefined;
        const path = (if (self.eng.audioPadId() == null) null else self.projector) orelse {
            self.emit(.{ .notice = clip_mod.deaf(&sentence, self.model_label) }) catch {};
            return false;
        };
        if (self.ticking) {
            self.emit(.{ .notice = "  — the audio encoder loads between steps: drop the clip again when the turn ends" }) catch {};
            return false;
        }
        // A background encode uses the backend the encoder is bound on.
        self.ahead.settle();
        const was_busy = self.busy;
        const was_preparing = self.preparing;
        self.beginPreparing("loading the audio encoder");
        defer {
            self.endPreparing();
            self.busy = was_busy;
            self.preparing = was_preparing;
        }
        self.eng.loadAudio(path) catch |err| {
            const notice = switch (err) {
                error.AudioUnsupported, error.VisionSourceMismatch, error.UnsupportedProjector, error.FileNotFound => clip_mod.deaf(&sentence, self.model_label),
                else => std.fmt.bufPrint(&sentence, "  — {s} could not load its audio encoder: {s}", .{ self.model_label, @errorName(err) }) catch "  — the audio encoder did not load",
            };
            self.emit(.{ .notice = notice }) catch {};
            return false;
        };
        return true;
    }

    /// Loads the model's projector on first use. False, with the reason as
    /// a notice, when the model has none, it is not pulled, or it cannot be
    /// bound: the chip is refused, never silently dropped. Inside a GPU
    /// wait's tick a projector on disk is enough: the chip is taken, and the
    /// turn that sends it loads the projector.
    fn visionAvailable(self: *Ui) bool {
        if (self.eng.vision != null) return true;
        var note: [256]u8 = undefined;
        const path = self.projector orelse {
            self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} cannot read images: it has no projector", .{self.model_label}) catch "  — this model cannot read images" }) catch {};
            return false;
        };
        std.Io.Dir.cwd().access(self.io, path, .{}) catch {
            self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} reads images through its projector: nuclis model pull {s} --with mmproj", .{ self.model_label, self.model_label }) catch "  — the model's projector is not pulled" }) catch {};
            return false;
        };
        if (self.ticking) return true;
        const was_busy = self.busy;
        const was_preparing = self.preparing;
        // A background encode uses the backend the projector is bound on.
        self.ahead.settle();
        self.beginPreparing("loading the image projector");
        defer {
            self.endPreparing();
            self.busy = was_busy;
            self.preparing = was_preparing;
        }
        self.eng.loadVision(path, self.image_max_tokens) catch |err| {
            self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} cannot read images: {s} loading its projector", .{ self.model_label, @errorName(err) }) catch "  — the model's projector did not load" }) catch {};
            return false;
        };
        return true;
    }

    fn eventSend(context: *anyopaque, e: tui.event.Event) anyerror!void {
        const self: *Ui = @ptrCast(@alignCast(context));
        try self.send(e);
    }

    /// The loop's session sink: one `Record` becomes one append-only entry.
    fn eventRecord(context: *anyopaque, entry: loop.Record) anyerror!void {
        const self: *Ui = @ptrCast(@alignCast(context));
        var scratch: record_entry.Scratch = .{};
        self.record(record_entry.entry(&scratch, entry));
    }

    // ----- input -----

    /// Reads pending keys. While a turn runs only cancellation and folding
    /// are honoured; editing keys are ignored rather than queued. Bytes that
    /// end mid-sequence (split escape or UTF-8) wait in `pending` for the
    /// next read.
    fn poll(self: *Ui, timeout: i32) !void {
        // Every beat drains the background jobs, so none blocks on a full
        // pipe; one that ended is reported between turns.
        self.jobs.poll();
        if (!self.busy) try self.reportEndedJobs();
        // Large enough that a paste of a few KB takes a handful of reads,
        // each followed by one repaint, rather than dozens.
        var bytes: [4096]u8 = undefined;
        const held = self.pending_len;
        @memcpy(bytes[0..held], self.pending[0..held]);
        const n = held + (self.term.read(bytes[held..], timeout) catch |err| switch (err) {
            error.EndOfStream => {
                self.quit = true;
                return;
            },
            else => return err,
        });
        // An ESC byte still alone after a read that brought nothing more is
        // the key itself: a sequence's bytes arrive together.
        if (n == held and keys.loneEscape(bytes[0..n])) {
            self.pending_len = 0;
            return self.handle(.escape);
        }
        var i: usize = 0;
        while (i < n) {
            const decoded = keys.next(bytes[i..n]) orelse break;
            const raw = bytes[i .. i + decoded.consumed];
            i += decoded.consumed;
            // A pressed Ctrl-C ends a paste whose end marker never came; a
            // pasted 0x03 stays text.
            if (self.ed.pasting and keys.reportedInterrupt(decoded, raw)) {
                self.ed.abandonPaste();
                try self.emit(.{ .notice = "  — paste abandoned: its end never arrived" });
                continue;
            }
            try self.handle(decoded.key);
        }
        // Keep one incomplete sequence for the next read; anything longer
        // than a sequence can be is garbage.
        const rest = bytes[i..n];
        self.pending_len = if (rest.len <= self.pending.len) rest.len else 0;
        if (self.pending_len > 0) @memcpy(self.pending[0..rest.len], rest);
    }
    /// Routes one key. The editor owns editing, history recall, and the
    /// paste protocol (`tui.editor`); this function owns only the keys that
    /// mean something to a *session* — cancel, quit, effort, context, fold —
    /// which is the same split as the module boundary.
    fn handle(self: *Ui, key: keys.Key) !void {
        // Focus reports arrive whatever the state, and go to no one else.
        switch (key) {
            .focus_in => {
                self.focused = true;
                return;
            },
            .focus_out => {
                self.focused = false;
                return;
            },
            else => {},
        }
        if (self.pick.isOpen()) {
            // An open picker owns the keyboard: typing filters it, nothing
            // reaches the editor beneath it.
            switch (try self.pick.handle(key)) {
                .none, .declined => {},
                .close => self.closePicker(),
                .choose => switch (self.pick_kind) {
                    .resume_session => try self.acceptResume(),
                    .model => try self.acceptModel(),
                    .skill => try self.acceptSkill(),
                    .none => self.closePicker(),
                },
                .moved => if (self.pick_kind == .model) try self.modelOptions(),
                .adjusted => if (self.pick_kind == .model) try self.modelNote(),
                .delete => try self.askDelete(),
                .confirmed => try self.performDelete(),
            }
            return;
        }
        if (self.busy) {
            // Steering: the editor stays live while the model
            // works, so the next message can be composed — and sent — without
            // waiting. Only cancellation is the agent's while a turn runs;
            // everything else is editing, including a paste.
            if (!self.ed.pasting) {
                switch (key) {
                    // Esc only ever cancels: pressed twice it does not quit.
                    .escape => {
                        interrupt.request();
                        self.agent.userCancelled();
                        return;
                    },
                    .ctrl => |c| switch (c) {
                        'c' => {
                            // First press cancels the turn; a second quits.
                            interrupt.request();
                            self.agent.userCancelled();
                            if (self.cancel_pending) self.quit = true else self.cancel_pending = true;
                            return;
                        },
                        'd' => {
                            interrupt.request();
                            self.agent.userCancelled();
                            self.quit = true;
                            return;
                        },
                        else => {},
                    },
                    else => {},
                }
            }
            // Alt-Enter queues for after the turn; Enter steers: the text
            // reaches the model before its next step, after the tool calls
            // in flight.
            if (key == .alt_enter) {
                try self.queue();
                return;
            }
            const acted = try self.ed.handleKey(key);
            try self.notePasteRefused();
            switch (acted) {
                .submit => try self.steer(),
                .none => {},
                // The folds apply to what is rendered next; the rows already
                // written are rewritten when the turn is over.
                .ignored => switch (key) {
                    .tab => self.tr.expanded = !self.tr.expanded,
                    .ctrl => |c| if (c == 'o') try self.cycleTools(false),
                    else => {},
                },
            }
            try self.refreshCompletion();
            return;
        }
        // A completion list takes the keys that drive it, and only those.
        if (!self.comp.isEmpty()) {
            switch (key) {
                .up => return self.comp.move(.previous),
                .down => return self.comp.move(.next),
                .tab => return self.accept(),
                // Enter on an open command list runs the highlighted command:
                // a half-typed `/` is never sent to the model.
                .enter => if (self.comp_kind == .command or self.comp_kind == .skill) return self.acceptCommand(),
                .escape => return self.comp.set(&.{}),
                else => {},
            }
        }
        const acted = try self.ed.handleKey(key);
        try self.notePasteRefused();
        switch (acted) {
            .none => return self.refreshCompletion(),
            .submit => {
                self.submit = true;
                try self.comp.set(&.{});
                return;
            },
            .ignored => {},
        }
        switch (key) {
            .ctrl => |c| switch (c) {
                'd' => self.quit = true,
                'c' => {
                    self.quit = true;
                    var farewell: [16]u8 = undefined;
                    try self.scr.insertAbove(&.{.{ .text = std.fmt.bufPrint(&farewell, "bye {s}", .{self.th.glyphs().effort}) catch "bye", .style = .dim }});
                },
                't' => {
                    // Only the levels this profile renders differently.
                    const levels = self.profile.efforts();
                    const at = std.mem.indexOfScalar(Profile.Effort, levels, self.profile.nearestEffort(self.effort)).?;
                    self.effort = levels[(at + 1) % levels.len];
                    self.record(.{ .effort = .{ .effort = @tagName(self.effort) } });
                    if (self.completer.isIdle()) self.reprime_request = true;
                },
                'n' => self.newSession(),
                's' => try self.toggleSpeculative(),
                'o' => try self.cycleTools(true),
                'x' => try self.copyLastAnswer(),
                'g' => try self.editExternally(),
                'w' => {
                    // Cycle the context window; the main loop re-opens the
                    // engine because KV capacity is allocated at open time.
                    const current = self.eng.model.session().capacity;
                    self.ctx_request = for (context_sizes) |s| {
                        if (s > current) break s;
                    } else context_sizes[0];
                },
                else => {},
            },
            .tab => {
                self.tr.expanded = !self.tr.expanded;
                _ = try self.rewriteTurn();
            },
            else => {},
        }
    }

    fn notePasteRefused(self: *Ui) !void {
        if (!self.ed.takeRefusedPaste()) return;
        var note: [96]u8 = undefined;
        try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — paste refused: the input holds at most {d} KiB", .{editor.max_input >> 10}) catch "  — paste refused" });
    }

    /// Ctrl-S: speculative decoding off, or on again while the drafter is
    /// loaded, from the next step; on without one re-opens the model with
    /// its drafter between turns (`draft_request`).
    fn toggleSpeculative(self: *Ui) !void {
        const c = self.completer;
        if (self.eng.model.drafter() != null) {
            c.speculative.enabled = !c.speculative.enabled;
            self.record(.{ .drafting = .{ .speculative = c.speculative.enabled, .draft_length = self.draft_length } });
            return self.emit(.{ .notice = if (c.speculative.enabled) "  — speculative decoding on" else "  — speculative decoding off" });
        }
        if (self.busy) return self.emit(.{ .notice = "  — speculative decoding turns on between turns: it loads the drafter" });
        self.draft_request = true;
    }

    /// Ctrl-X: the last answer, as the model wrote it, onto the clipboard.
    fn copyLastAnswer(self: *Ui) !void {
        const answer = self.agent.lastAnswer() orelse {
            try self.emit(.{ .notice = "  — nothing to copy yet" });
            return;
        };
        if (answer.len > terminal.max_clipboard) {
            var note: [96]u8 = undefined;
            try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — the last answer is {d} KB, above the {d} KB clipboard limit", .{ answer.len / 1024, terminal.max_clipboard / 1024 }) catch "  — the last answer is too long to copy" });
            return;
        }
        try self.term.copy(self.alloc, answer);
        self.status = "copied";
    }

    /// Ctrl-G: the input in `$VISUAL` or `$EDITOR`. The lease is released
    /// around the child and the whole region repainted after it, since the
    /// editor owned the screen meanwhile.
    fn editExternally(self: *Ui) !void {
        const command = self.environ.get("VISUAL") orelse self.environ.get("EDITOR") orelse {
            try self.emit(.{ .notice = "  — set $VISUAL or $EDITOR to edit the input externally" });
            return;
        };
        if (command.len == 0) {
            try self.emit(.{ .notice = "  — set $VISUAL or $EDITOR to edit the input externally" });
            return;
        }
        try self.term.release();
        const edited = terminal.editExternally(self.alloc, self.io, self.environ, command, self.ed.text());
        try self.term.acquire();
        self.forgetFrame();
        if (edited) |text| {
            defer self.alloc.free(text);
            self.ed.clear();
            try self.ed.insert(text);
            try self.refreshCompletion();
        } else |err| {
            var note: [96]u8 = undefined;
            try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s}: the input is unchanged", .{@errorName(err)}) catch "  — the editor failed: the input is unchanged" });
        }
    }

    /// The last turn rewritten with the current fold state, so a fold works
    /// after the answer is already on screen; turns that scrolled away keep
    /// what they were printed with.
    fn rewriteTurn(self: *Ui) !bool {
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        return self.replayTurn(arena.allocator());
    }

    /// Keeps a message typed during a turn for the next one. The prompt is
    /// shown in the transcript only when it is actually sent, so a queued
    /// message can still be edited — it goes back into the editor untouched
    /// if the user quits before the turn ends.
    fn queue(self: *Ui) !void {
        if (self.ed.isEmpty()) return;
        // The queue holds text; attachments stay in the editor with theirs.
        if (self.ed.attachmentList().len > 0) {
            return self.emit(.{ .notice = "  — attachments go with the next turn: press Enter once this one ends" });
        }
        self.queued.clearRetainingCapacity();
        try self.queued.appendSlice(self.alloc, self.ed.text());
        self.ed.clear();
        try self.comp.set(&.{});
        self.status = "queued";
    }

    /// Hands the editor's text to the turn in progress for its next step.
    /// A full steering queue keeps the text in the editor and says so. A
    /// command is for the agent, not the model: it waits for the turn's end.
    fn steer(self: *Ui) !void {
        if (self.ed.isEmpty()) return;
        if (commands.parse(self.ed.text()) != null) return self.queue();
        // Steering carries text only: a message with an image or a clip
        // stays in the editor, whole, for the turn that can take it.
        _ = self.ed.attachTypedMedia() catch 0;
        if (self.ed.attachmentList().len > 0) {
            return self.emit(.{ .notice = "  — attachments go with the next turn: press Enter once this one ends" });
        }
        self.agent.steer(self.ed.text()) catch |err| switch (err) {
            error.TooManySteered => {
                self.status = "steering queue full";
                return;
            },
            else => return err,
        };
        self.ed.clear();
        try self.comp.set(&.{});
    }

    // ----- choosers -----

    /// `/resume [id]`: an id or id prefix naming one session resumes it;
    /// otherwise the picker opens on this workspace's sessions, the argument
    /// (words of a first prompt, say) typed into its search box.
    fn resumeCommand(self: *Ui, a: std.mem.Allocator, query: ?[]const u8) !void {
        const root = self.root_dir orelse {
            try self.emit(.{ .notice = "  — no user root: no saved sessions" });
            return;
        };
        if (query) |q| {
            const found = resume_mod.match(self.alloc, self.io, root, self.cwd, q) catch |err| {
                try self.emit(.{ .notice = try a.print("  — {s} listing sessions", .{@errorName(err)}) });
                return;
            };
            defer found.deinit(self.alloc);
            if (found == .one) {
                if (std.mem.eql(u8, found.one.id, self.log.header.id)) {
                    try self.emit(.{ .notice = "  — that is this session" });
                    return;
                }
                self.resume_request = try self.alloc.dupe(u8, found.one.path);
                return;
            }
        }
        try self.openSessions(query orelse "");
    }

    /// Fills the picker with the workspace's sessions, newest first, this
    /// one marked. A dead end (no root, no session) is a notice saying why.
    fn openSessions(self: *Ui, query: []const u8) !void {
        const summaries = resume_mod.list(self.alloc, self.io, self.root_dir.?, self.cwd) catch |err| {
            var note: [96]u8 = undefined;
            try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} listing sessions", .{@errorName(err)}) catch "  — cannot list sessions" });
            return;
        };
        defer resume_mod.freeList(self.alloc, summaries);
        self.closePicker();
        if (summaries.len == 0) {
            const dir = try resume_mod.sessionsPath(self.alloc, self.root_dir.?, self.cwd);
            defer self.alloc.free(dir);
            const note = try std.fmt.allocPrint(self.alloc, "  — no saved sessions for this workspace in {s}", .{dir});
            defer self.alloc.free(note);
            try self.emit(.{ .notice = note });
            return;
        }
        errdefer self.closePicker();
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var items: std.ArrayList(picker.Item) = .empty;
        for (summaries) |summary| {
            try self.pick_keys.append(self.alloc, try self.alloc.dupe(u8, summary.path));
            const short = if (summary.id.len > 8) summary.id[0..8] else summary.id;
            const about = if (summary.first_prompt.len > 0) summary.first_prompt else std.fs.path.basename(summary.cwd);
            var size: [16]u8 = undefined;
            try items.append(a, .{
                .label = try a.print("{s}  {s}", .{ short, summary.time }),
                .detail = try a.print("{s} · {s} · ctx {d} · {s} · {s}", .{ summary.model, summary.effort, summary.ctx_size, loop.cache.byteLabel(&size, summary.bytes), about }),
                .search = try a.print("{s} {s}", .{ summary.id, about }),
                .current = std.mem.eql(u8, summary.id, self.log.header.id),
            });
        }
        try self.pick.open("Resume a session", items.items, query);
        self.pick.deletable = true;
        self.pick_kind = .resume_session;
        self.status = "resume";
    }

    fn acceptResume(self: *Ui) !void {
        const index = self.pick.chosen() orelse return;
        if (std.mem.eql(u8, sessionId(self.pick_keys.items[index]), self.log.header.id)) {
            self.closePicker();
            try self.emit(.{ .notice = "  — that is this session" });
            return;
        }
        self.resume_request = try self.alloc.dupe(u8, self.pick_keys.items[index]);
        self.closePicker();
    }

    /// Ctrl-D in `/resume`: asks inside the picker. The session in use is
    /// refused, since its file is still being written.
    fn askDelete(self: *Ui) !void {
        const index = self.pick.chosen() orelse return;
        const id = sessionId(self.pick_keys.items[index]);
        const short = if (id.len > 8) id[0..8] else id;
        if (std.mem.eql(u8, id, self.log.header.id)) {
            try self.pick.setNote("this session is in use: /clear first to delete it");
            return;
        }
        var question: [96]u8 = undefined;
        try self.pick.confirm(std.fmt.bufPrint(&question, "delete {s} and its cached states?", .{short}) catch "delete it?");
    }

    /// Deletes the chosen session and shows the list again without it.
    fn performDelete(self: *Ui) !void {
        const index = self.pick.chosen() orelse return;
        const path = try self.alloc.dupe(u8, self.pick_keys.items[index]);
        defer self.alloc.free(path);
        const query = try self.alloc.dupe(u8, self.pick.query.items);
        defer self.alloc.free(query);
        const id = sessionId(path);
        const short = if (id.len > 8) id[0..8] else id;
        var note: [160]u8 = undefined;
        const removed = resume_mod.delete(self.alloc, self.io, self.root_dir.?, path) catch |err| {
            try self.pick.setNote(std.fmt.bufPrint(&note, "{s} deleting {s}", .{ @errorName(err), short }) catch "delete failed");
            return;
        };
        try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — deleted {s} and {d} cached state{s}", .{ short, removed, if (removed == 1) "" else "s" }) catch "  — deleted" });
        try self.openSessions(query);
    }

    /// `/model [name]`: a name (or a query only one model matches) switches
    /// with the defaults the picker would show; otherwise the picker opens
    /// on the runnable models, the running one marked.
    fn modelCommand(self: *Ui, a: std.mem.Allocator, query: ?[]const u8) !void {
        const root = self.root_dir orelse {
            try self.emit(.{ .notice = "  — no user root: no models directory to choose from" });
            return;
        };
        const registry = self.switching.loaded.config.models;
        const listing = model.list(a, self.io, root, registry, self.switching.loaded.config.engine.model) catch |err| {
            try self.emit(.{ .notice = try a.print("  — {s} listing models", .{@errorName(err)}) });
            return;
        };
        const offered = try model.runnableModels(a, listing, registry);
        if (offered.len == 0) {
            try self.emit(.{ .notice = "  — no runnable model is present (`nuclis model ls`, `nuclis model pull <name>`)" });
            return;
        }
        self.closePicker();
        errdefer self.closePicker();
        var items: std.ArrayList(picker.Item) = .empty;
        var exact: ?usize = null;
        for (offered, 0..) |r, i| {
            const path = paths.modelPath(a, r.name, "", root, registry) catch "";
            const current = std.mem.eql(u8, path, self.model_path);
            if (current) self.pick_current = i;
            try self.pick_keys.append(self.alloc, try self.alloc.dupe(u8, r.name));
            try items.append(a, .{ .label = r.name, .detail = r.detail, .current = current });
            if (query) |q| if (std.ascii.eqlIgnoreCase(q, r.name)) {
                exact = i;
            };
        }
        try self.pick.open("Model", items.items, if (exact != null) "" else query orelse "");
        self.pick_kind = .model;
        self.status = "model";
        if (exact) |i| _ = self.pick.select(i);
        try self.modelOptions();
        if (query != null and (exact != null or self.pick.matches().len == 1)) return self.acceptModel();
    }

    /// The option rows for the selected model: the efforts its profile
    /// renders and the context windows, at the running values for the
    /// running model and at the entry's (the effort carried over) for
    /// another.
    fn modelOptions(self: *Ui) !void {
        const index = self.pick.chosen() orelse return;
        const current = self.pick_current == index;
        const target = self.resolveModel(self.pick_keys.items[index]);
        const profile = if (current) self.profile else target.forced_profile orelse target.profile;
        self.pick_efforts = profile.efforts();
        const effort = if (current) self.effort else profile.nearestEffort(self.effort);
        const ctx = if (current) self.eng.model.session().capacity else target.ctx_size;
        // The usual sizes, plus the entry's own when it is not one of them.
        self.pick_contexts_len = 0;
        var inserted = false;
        for (context_sizes) |size| {
            if (!inserted and ctx < size) {
                self.pick_contexts[self.pick_contexts_len] = ctx;
                self.pick_contexts_len += 1;
                inserted = true;
            }
            if (size == ctx) inserted = true;
            self.pick_contexts[self.pick_contexts_len] = size;
            self.pick_contexts_len += 1;
        }
        if (!inserted) {
            self.pick_contexts[self.pick_contexts_len] = ctx;
            self.pick_contexts_len += 1;
        }
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const a = arena.allocator();
        const effort_names = try a.alloc([]const u8, self.pick_efforts.len);
        for (self.pick_efforts, effort_names) |e, *name| name.* = @tagName(e);
        const ctx_names = try a.alloc([]const u8, self.pick_contexts_len);
        var ctx_index: usize = 0;
        for (self.pick_contexts[0..self.pick_contexts_len], ctx_names, 0..) |size, *name, i| {
            name.* = if (size % 1024 == 0) try a.print("{d}K", .{size / 1024}) else try a.print("{d}", .{size});
            if (size == ctx) ctx_index = i;
        }
        try self.pick.setOptions(&.{
            .{ .name = "effort", .values = effort_names, .index = std.mem.indexOfScalar(Profile.Effort, self.pick_efforts, effort) orelse 0 },
            .{ .name = "context", .values = ctx_names, .index = ctx_index },
        });
        try self.modelNote();
    }

    /// What Enter will cost, said before it is pressed.
    fn modelNote(self: *Ui) !void {
        const index = self.pick.chosen() orelse return;
        const choice_now = self.modelChoice();
        var note: [192]u8 = undefined;
        const capacity = self.eng.model.session().capacity;
        const conversation = self.agent.history.items.len > 0;
        const text = if (self.pick_current != index)
            std.fmt.bufPrint(&note, "Enter unloads {s} and loads {s}{s}", .{ self.model_label, self.pick_keys.items[index], if (conversation) "; the conversation is prefilled again through its profile" else "" }) catch "Enter switches the model"
        else if (choice_now.ctx_size != capacity)
            if (conversation) "a new context window re-opens the engine; the conversation is prefilled again" else "a new context window re-opens the engine"
        else if (choice_now.effort != self.effort)
            "a new effort primes the system block again"
        else blk: {
            const window = self.completer.window();
            break :blk std.fmt.bufPrint(&note, "the model in use: a window of {d}, {d} for the prompt and {d} kept for a step's output", .{ window.capacity, window.ceiling(), window.reserve }) catch "the model in use";
        };
        try self.pick.setNote(text);
    }

    const Chosen = struct { effort: Profile.Effort, ctx_size: usize };

    fn modelChoice(self: *Ui) Chosen {
        return .{
            .effort = self.pick_efforts[self.pick.optionIndex(0)],
            .ctx_size = self.pick_contexts[self.pick.optionIndex(1)],
        };
    }

    /// Enter in `/model`: another model is switched to by the main loop;
    /// the running one only takes the new effort and window.
    fn acceptModel(self: *Ui) !void {
        const index = self.pick.chosen() orelse return;
        const chosen = self.modelChoice();
        const current = self.pick_current == index;
        const name = try self.alloc.dupe(u8, self.pick_keys.items[index]);
        self.closePicker();
        if (!current) {
            if (self.model_request) |old| self.alloc.free(old.name);
            self.model_request = .{ .name = name, .effort = chosen.effort, .ctx_size = chosen.ctx_size };
            return;
        }
        defer self.alloc.free(name);
        const effort_changed = chosen.effort != self.effort;
        const ctx_changed = chosen.ctx_size != self.eng.model.session().capacity;
        if (effort_changed) {
            self.effort = chosen.effort;
            self.record(.{ .effort = .{ .effort = @tagName(chosen.effort) } });
        }
        if (ctx_changed) {
            // The re-open primes, with the new effort.
            self.ctx_request = chosen.ctx_size;
        } else if (effort_changed) {
            var note: [64]u8 = undefined;
            try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — effort {s}", .{@tagName(chosen.effort)}) catch "  — effort changed" });
            // The effort is part of the system block: prime it on the main loop
            // after `ahead.settle()`.
            self.reprime_request = true;
        } else {
            var note: [96]u8 = undefined;
            try self.emit(.{ .notice = std.fmt.bufPrint(&note, "  — already on {s}", .{name}) catch "  — already on it" });
        }
    }

    /// Opens the fuzzy chooser over discovered skills.
    fn openSkills(self: *Ui, query: []const u8) !void {
        const available = self.skills orelse {
            try self.emit(.{ .notice = "  — no skills found (check .agents/skills, ~/.agents/skills, and agent.skills)" });
            return;
        };
        if (available.skills.len == 0) {
            try self.emit(.{ .notice = "  — no skills found (check .agents/skills, ~/.agents/skills, and agent.skills)" });
            return;
        }
        self.closePicker();
        errdefer self.closePicker();
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var items: std.ArrayList(picker.Item) = .empty;
        for (available.skills) |skill| {
            try self.pick_keys.append(self.alloc, try self.alloc.dupe(u8, skill.name));
            const tag = @tagName(skill.scope);
            const detail = if (skill.disable_model_invocation)
                try a.print("{s} · manual · {s}", .{ tag, skill.description })
            else
                try a.print("{s} · {s}", .{ tag, skill.description });
            const staged = if (self.staged_skill) |name| std.mem.eql(u8, name, skill.name) else false;
            try items.append(a, .{
                .label = skill.name,
                .detail = detail,
                .search = try a.print("{s} {s}", .{ skill.name, skill.description }),
                .current = staged,
            });
        }
        try self.pick.open("Skill", items.items, query);
        self.pick_kind = .skill;
        self.status = "skill";
    }

    /// Enter in `/skill`: pre-fills `/skill <name> ` into the editor so the
    /// user can type a prompt for a single turn, or press Enter to stage it.
    fn acceptSkill(self: *Ui) !void {
        const index = self.pick.chosen() orelse return;
        const name = try self.alloc.dupe(u8, self.pick_keys.items[index]);
        defer self.alloc.free(name);
        self.closePicker();
        self.ed.clear();
        var prefix: [96]u8 = undefined;
        try self.ed.insert(std.fmt.bufPrint(&prefix, "/skill {s} ", .{name}) catch "/skill ");
        try self.refreshCompletion();
    }

    /// The settings `name` opens with: its entry over the file's globals,
    /// the command-line flags that are not per-model on top.
    fn resolveModel(self: *Ui, name: []const u8) config.Resolved {
        return config.resolve(self.switching.loaded, name, self.switching.carried(), .agent);
    }

    fn freeKeys(self: *Ui) void {
        for (self.pick_keys.items) |key| self.alloc.free(key);
        self.pick_keys.clearRetainingCapacity();
    }

    /// Dismisses the chooser and what it offered. A choice is applied by
    /// the main loop, which owns the session file and the engine.
    fn closePicker(self: *Ui) void {
        // The picker's prompt in the bar goes with it.
        if (self.pick_kind != .none and !self.busy) self.status = "ready";
        self.pick.clear();
        self.pick_kind = .none;
        self.pick_current = null;
        self.freeKeys();
    }

    /// Rebuilds the completion list from the word under the cursor: the
    /// commands when it is a `/word` at the start of the input, the workspace
    /// entries when it is an `@path`, and nothing otherwise. Rebuilt on every
    /// key rather than opened and closed, so the list can never disagree with
    /// what is typed.
    fn refreshCompletion(self: *Ui) !void {
        var word = self.ed.wordBefore();
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const a = arena.allocator();
        var items: std.ArrayList(choice.Item) = .empty;
        if (word.len >= 1 and word[0] == '/' and self.ed.atFirstWord()) {
            self.comp_kind = .command;
            var buffer: [commands.table.len]commands.Spec = undefined;
            for (commands.matching(word[1..], &buffer)) |spec| {
                const label = if (spec.argument.len > 0)
                    try a.print("/{s} {s}", .{ spec.name, spec.argument })
                else
                    try a.print("/{s}", .{spec.name});
                try items.append(a, .{ .label = label, .detail = spec.summary });
            }
        } else if (skillCompletionQuery(self.ed.text(), word)) |prefix| {
            self.comp_kind = .skill;
            if (self.skills) |available| {
                for (available.skills) |skill| {
                    if (!std.ascii.startsWithIgnoreCase(skill.name, prefix)) continue;
                    try items.append(a, .{ .label = skill.name, .detail = skill.description });
                }
            }
        } else if (word.len >= 1 and word[0] == '@') {
            self.comp_kind = .path;
            // The workspace is the process's working directory, always.
            const query = try editor.atPath(a, word);
            word = try a.print("@{s}", .{query});
            for (try commands.completePaths(a, self.io, .cwd(), query)) |path| {
                try items.append(a, .{ .label = try a.print("@{s}", .{path}) });
            }
        } else {
            self.comp_kind = .none;
        }
        if (completionSettled(self.comp_kind, word, items.items)) items.clearRetainingCapacity();
        try self.comp.set(items.items);
    }

    /// Takes the highlighted completion into the editor. A command keeps only
    /// its name (the argument sketch is a hint, not text), and gains a space
    /// so the argument can be typed straight away; a directory keeps its
    /// separator, so the next Tab walks into it; an image or a clip the
    /// model takes becomes its chip.
    fn accept(self: *Ui) !void {
        const item = self.comp.current() orelse return;
        if (self.comp_kind == .path) return self.acceptPath(item.label[1..]);
        const label = item.label[0 .. std.mem.indexOfScalar(u8, item.label, ' ') orelse item.label.len];
        try self.ed.replaceWord(label);
        try self.ed.insert(" ");
        try self.refreshCompletion();
    }

    fn acceptPath(self: *Ui, offered: []const u8) !void {
        // The list that owns `offered` is rebuilt below.
        const path = try self.alloc.dupe(u8, offered);
        defer self.alloc.free(path);
        const word = try editor.atWord(self.alloc, path);
        defer self.alloc.free(word);
        try self.ed.replaceWord(word);
        if (std.mem.endsWith(u8, path, "/")) return self.refreshCompletion();
        // A file is a choice made: the list closes even when the accepted
        // name still fuzzily matches others. The next edit rebuilds it.
        try self.comp.set(&.{});
        const image = editor.looksLikeImage(path);
        if (!image and !editor.looksLikeAudio(path)) return;
        if (if (image) self.ed.imageCount() >= editor.max_images else self.ed.clipCount() >= editor.max_clips) return;
        if (try self.probe(self.alloc, path) == null) return;
        if (!try self.ed.dropBefore(word)) return;
        if (image) try self.ed.attachImage(path) else try self.ed.attachAudio(path);
    }

    /// Takes the highlighted command's name into the editor and submits it.
    fn acceptCommand(self: *Ui) !void {
        const item = self.comp.current() orelse return;
        try self.ed.replaceWord(item.label[0 .. std.mem.indexOfScalar(u8, item.label, ' ') orelse item.label.len]);
        self.submit = true;
        try self.comp.set(&.{});
    }

    /// The spinner frame for this repaint, from the theme's glyph set. The
    /// same frame drives the thinking label and a running tool call.
    fn spinnerFrame(self: *Ui) []const u8 {
        const frames = self.th.glyphs().spinner;
        return frames[self.frame % frames.len];
    }

    /// Moves the step to `phase`, timing it from now; staying in the phase
    /// keeps its clock.
    fn enterPhase(self: *Ui, phase: LivePhase) void {
        if (self.live_phase == phase and self.phase_started != null) return;
        self.live_phase = phase;
        self.phase_started = std.Io.Clock.awake.now(self.io);
    }

    /// Seconds since the current phase began.
    fn phaseSeconds(self: *Ui) f64 {
        return seconds(self.phase_started orelse self.turn_started, std.Io.Clock.awake.now(self.io));
    }

    /// The warm-up's row in the region: what is being prefilled, how far,
    /// and the bar's own estimate of what is left.
    fn preparingLabel(self: *Ui, a: std.mem.Allocator) ![]const u8 {
        const gl = self.th.glyphs();
        const spin = gl.spinner[self.frame % gl.spinner.len];
        const elapsed = seconds(self.turn_started, std.Io.Clock.awake.now(self.io));
        return a.print("{s} {s}{s} {d:.1}s", .{ spin, self.preparing.?, gl.ellipsis, elapsed });
    }

    /// Starts the clock of a run that reaches the model (a turn, the
    /// priming, a hand-off): the elapsed display and the observer's limit.
    fn startRun(self: *Ui) void {
        self.turn_started = std.Io.Clock.awake.now(self.io);
        if (self.trace) |trace| trace.started = self.turn_started;
    }

    /// Enters the busy "preparing" state for work that happens before a
    /// turn; the GPU wait's tick animates it. `endPreparing` leaves it.
    fn beginPreparing(self: *Ui, label: []const u8) void {
        self.preparing = label;
        self.busy = true;
        self.status = label;
        self.turn_started = std.Io.Clock.awake.now(self.io);
        self.draw() catch {};
    }
    fn endPreparing(self: *Ui) void {
        self.preparing = null;
        self.busy = false;
        self.status = "ready";
    }

    fn warmingLabel(self: *Ui, a: std.mem.Allocator) ![]const u8 {
        var w: std.Io.Writer.Allocating = .init(a);
        const gl = self.th.glyphs();
        const spin = gl.spinner[self.frame % gl.spinner.len];
        const elapsed = seconds(self.turn_started, std.Io.Clock.awake.now(self.io));
        try w.writer.print("{s} warming up{s} system prompt and tools", .{ spin, gl.ellipsis });
        if (self.bar.target > 0) try w.writer.print(" {d}/{d}", .{ @min(self.bar.position, self.bar.target), self.bar.target });
        if (self.bar.eta(elapsed)) |left| try w.writer.print(" ~{d:.0}s", .{left});
        return w.written();
    }

    /// Live tool-call-style pulsing row while `Agent.handoff` writes the
    /// session summary (`● Compact(writing hand-off summary) · ...`).
    fn compactingRow(self: *Ui, a: std.mem.Allocator) !transcript.Row {
        const pulse = (self.frame / 5) % 2 == 0;
        const dot: theme.Style = if (pulse) .op_running else .dim;
        var w: std.Io.Writer.Allocating = .init(a);
        try w.writer.print("{s}{s}{s} {s}Compact(writing hand-off summary){s}", .{
            self.th.paint(dot),
            self.th.glyphs().dot,
            theme.reset,
            self.th.paint(.tool_call),
            theme.reset,
        });
        const elapsed = self.phaseSeconds();
        if (self.bar.phase == .prefill and self.bar.target > 0) {
            try w.writer.print(" {s}· reading {d}/{d}", .{ self.th.paint(.dim), @min(self.bar.position, self.bar.target), self.bar.target });
            if (elapsed >= 1) try w.writer.print(" · {d:.0}s", .{@floor(elapsed)});
            try w.writer.writeAll(theme.reset);
        } else if (self.bar.phase == .decode and self.bar.generated > 0) {
            try w.writer.print(" {s}· {d} tok", .{ self.th.paint(.dim), self.bar.generated });
            if (elapsed >= 1) try w.writer.print(" · {d:.0}s", .{@floor(elapsed)});
            try w.writer.writeAll(theme.reset);
        } else if (elapsed >= 1) {
            try w.writer.print(" {s}· {d:.0}s{s}", .{ self.th.paint(.dim), @floor(elapsed), theme.reset });
        }
        return .{ .text = w.written(), .raw = true };
    }

    // ----- generation hooks -----

    /// The engine's turn beat: after every prefill chunk and every generated
    /// token, so the spinner moves through a long chunked prefill. The
    /// position here is measured, not counted.
    fn onProgress(context: *anyopaque, value: inference.observer.Progress) !void {
        const self: *Ui = @ptrCast(@alignCast(context));
        const now = std.Io.Clock.awake.now(self.io);
        self.context_hold = null;
        if (value.phase == .decode) {
            // A token that is neither reasoning nor answer still ends the
            // reading: the step is generating.
            if (self.live_phase == .reading) self.enterPhase(.answering);
            if (self.first_token == null) self.first_token = now;
            self.prefill_started = null;
            if (self.live_phase != .compacting) self.status = "generating";
            self.stats.generated = value.position;
            self.bar.generated = value.position;
        } else {
            // A step's prefill target is the prompt it is consuming; the bar
            // counts down from it until the first token arrives. The rate is
            // measured from the step's first beat, not the turn's start, so a
            // later step's prefill is not diluted by the decode before it.
            self.stats.prompt_tokens = value.target;
            if (self.prefill_started) |started| {
                const elapsed = seconds(started, now);
                if (value.position > self.prefill_base and elapsed > 0) self.prefill_rate = @as(f64, @floatFromInt(value.position - self.prefill_base)) / elapsed;
            } else {
                // A new step: its decode rate starts from its own first
                // token, and the word on the left says what is happening.
                self.prefill_started = now;
                self.prefill_base = value.position;
                self.first_token = null;
                if (self.live_phase != .compacting) {
                    self.status = "prefill";
                    self.enterPhase(.reading);
                }
            }
        }
        self.bar.apply(.{ .status = .{
            .phase = switch (value.phase) {
                .prefill => .prefill,
                .decode => .decode,
            },
            .position = value.position,
            .target = value.target,
            .rates = self.liveRates(),
            .elapsed_ns = @intCast(self.turn_started.durationTo(std.Io.Clock.awake.now(self.io)).nanoseconds),
        } });
        try self.poll(0);
        try self.draw();
    }

    /// What the turn has measured so far: an elapsed-time estimate while it
    /// runs, and nothing at all before there is something to divide by. The
    /// measured values replace these when the turn ends (`turn_end`).
    fn liveRates(self: *Ui) tui.event.Rates {
        const now = std.Io.Clock.awake.now(self.io);
        var rates: tui.event.Rates = .{ .prefill = self.prefill_rate };
        if (self.first_token) |first| {
            const elapsed = seconds(first, now);
            if (self.stats.generated > 1 and elapsed > 0) rates.decode = @as(f64, @floatFromInt(self.stats.generated - 1)) / elapsed;
        }
        return rates;
    }
};

/// Prefills the system block and tools so the first turn pays only its own
/// message, shown as a warm-up in the bar (Enter queues meanwhile). A cancel
/// or a window too small leaves the session unprimed with a notice; the
/// turn itself then reports what does not fit.
fn primeSession(ui: *Ui) void {
    if (ui.completer.isIdle() and ui.completer.seen.items.len > 0 and ui.completer.seen_effort == ui.effort) {
        ui.completer.effort = ui.effort;
        return;
    }
    ui.cancel_pending = false;
    ui.busy = true;
    ui.warming = true;
    ui.status = "warming up";
    ui.startRun();
    ui.first_token = null;
    ui.prefill_started = null;
    ui.prefill_rate = null;
    ui.bar = .{ .phase = .prefill };
    ui.draw() catch {};
    defer {
        ui.busy = false;
        ui.warming = false;
        ui.status = "ready";
        ui.bar = .{};
        ui.stats = .{};
        interrupt.clear();
    }
    const primed_opt: ?completer_mod.Completer.Primed = (blk: {
        if (ui.completer.isIdle()) break :blk ui.completer.reprimeIfIdle(ui.effort, ui.agent.system, ui.agent.tool_defs);
        ui.completer.effort = ui.effort;
        break :blk if (ui.completer.prime(ui.agent.system, ui.agent.tool_defs)) |p|
            @as(?completer_mod.Completer.Primed, p)
        else |err|
            err;
    }) catch |err| {
        var note: [192]u8 = undefined;
        const text = if (err == error.ContextFull) blk: {
            const overflow = ui.completer.overflow orelse loop.Overflow{ .needed = 0, .capacity = ui.eng.model.session().capacity };
            break :blk std.fmt.bufPrint(&note, "  — context window too small for the system prompt and tools: {d} tokens (prefix plus output budget) of {d}; raise it with /model or Ctrl-W", .{ overflow.needed, overflow.capacity }) catch "  — context window too small for the system prompt and tools";
        } else std.fmt.bufPrint(&note, "  — warm-up skipped: {s}", .{@errorName(err)}) catch "  — warm-up skipped";
        ui.emit(.{ .notice = text }) catch {};
        return;
    };
    const primed = primed_opt orelse return;
    if (primed.tokens > 0) {
        var note: [192]u8 = undefined;
        const elapsed = seconds(ui.turn_started, std.Io.Clock.awake.now(ui.io));
        const how = switch (primed.from) {
            .prefill => "",
            .memory => ", restored from memory",
            .disk => ", restored from disk",
        };
        const text = if (ui.instructions_name) |name| blk: {
            if (ui.skills_count > 0) {
                break :blk std.fmt.bufPrint(&note, "  — warmed up in {d:.1}s · {d} tokens ({d} from {s}, {d} skill{s} · {d} tokens){s}", .{ elapsed, primed.tokens, ui.instructions_tokens, name, ui.skills_count, if (ui.skills_count == 1) "" else "s", ui.skills_tokens, how }) catch "  — warmed up";
            }
            break :blk std.fmt.bufPrint(&note, "  — warmed up in {d:.1}s · {d} tokens ({d} from {s}){s}", .{ elapsed, primed.tokens, ui.instructions_tokens, name, how }) catch "  — warmed up";
        } else if (ui.skills_count > 0)
            std.fmt.bufPrint(&note, "  — warmed up in {d:.1}s · {d} tokens ({d} skill{s} · {d} tokens){s}", .{ elapsed, primed.tokens, ui.skills_count, if (ui.skills_count == 1) "" else "s", ui.skills_tokens, how }) catch "  — warmed up"
        else
            std.fmt.bufPrint(&note, "  — warmed up in {d:.1}s · {d} tokens{s}", .{ elapsed, primed.tokens, how }) catch "  — warmed up";
        ui.emit(.{ .notice = text }) catch {};
    }
    var past: [96]u8 = undefined;
    var line: [104]u8 = undefined;
    if (config.pastSupported(&past, ui.eng.model.session().capacity)) |notice|
        ui.emit(.{ .notice = std.fmt.bufPrint(&line, "  — {s}", .{notice}) catch notice }) catch {};
}

fn seconds(from: std.Io.Timestamp, to: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).nanoseconds)) / std.time.ns_per_s;
}

/// The phase a step is in, as the live region names it: its prompt being
/// read, reasoning, a tool call being written, an answer, or a tool running.
const LivePhase = enum { reading, thinking, writing, answering, running, compacting };

/// The bar's word for a tool view: `applied` false says the turn on screen
/// keeps the view it was printed with and the new one starts with the next.
fn toolsStatus(shown: tui.transcript.ToolView, applied: bool) []const u8 {
    return switch (shown) {
        inline else => |t| if (applied) "tools: " ++ @tagName(t) else "tools: " ++ @tagName(t) ++ " · from the next turn",
    };
}

/// The label of a thinking block that has not closed yet: an animated dot and
/// the seconds since the step's first reasoning token, which is what the fold
/// label measures once it closes. It is the agent's because it reads a clock
/// and a spinner frame, which the transcript has neither of.
fn thinkingLabel(a: std.mem.Allocator, gl: tui.theme.Glyphs, spin: []const u8, expanded: bool, elapsed: f64) ![]const u8 {
    const hint = if (expanded) "Tab to fold" else "Tab to unfold";
    return a.print("{s} thinking{s} {d:.0}s ({s})", .{ spin, gl.ellipsis, @floor(elapsed), hint });
}

const Reading = struct {
    /// The turn's first step reads the user's prompt; every later one the
    /// results of the step before.
    first_step: bool,
    /// Why the step re-reads the conversation instead (`Replay.Cause`, by
    /// name), or empty.
    replay: []const u8 = "",
    /// The step's prefill beat; `target == 0` before the first one.
    position: usize = 0,
    target: usize = 0,
    seconds: f64,
};

/// The live row while a step's new tokens are prefilled:
/// `⠙ reading results… 1.2k/2.3k · 18s`, or, when the step re-reads the
/// conversation, `⠙ re-reading the conversation (an earlier message
/// changed)… 1.2k/2.3k · 18s`. The counts are the session's position.
fn readingLabel(a: std.mem.Allocator, gl: tui.theme.Glyphs, spin: []const u8, r: Reading) ![]const u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    if (r.replay.len > 0)
        try w.writer.print("{s} re-reading the conversation ({s}){s} ", .{ spin, tui.status.causePhrase(r.replay), gl.ellipsis })
    else
        try w.writer.print("{s} reading {s}{s} ", .{ spin, if (r.first_step) "the prompt" else "results", gl.ellipsis });
    if (r.target > 0) {
        try writeCount(&w.writer, @min(r.position, r.target));
        try w.writer.writeByte('/');
        try writeCount(&w.writer, r.target);
        try w.writer.writeAll(" · ");
    }
    try w.writer.print("{d:.0}s", .{@floor(r.seconds)});
    return w.written();
}

const writeCount = tui.status.writeCount;

/// The tool-tick seam: a tool that already polls (`bash`) calls this so
/// the driver reads the keyboard and repaints while the command holds the
/// loop. A Ctrl-C read here sets the interrupt the tool consults, which closes
/// the cancel gap a blocking command otherwise leaves open. Errors are
/// swallowed by design: a frame that cannot be drawn is not a reason to fail
/// a tool.
fn toolTick(context: *anyopaque) void {
    const self: *Ui = @ptrCast(@alignCast(context));
    // A background encode's GPU wait ticks on its own thread: not the
    // driver's, whose keys and frame it must not touch.
    if (std.Thread.getCurrentId() != self.thread) return;
    self.ticking = true;
    defer self.ticking = false;
    self.poll(0) catch {};
    self.draw() catch {};
}

/// The GPU wait reaches back into the driver the same way a polling tool
/// does, so a prefill chunk or a slow step repaints at the tick's cadence
/// instead of once per chunk. Re-installed whenever the engine is re-opened;
/// the CPU executor has no wait to interrupt and gets nothing.
fn installTick(ui: *Ui) void {
    if (ui.eng.model.gpu()) |gpu| gpu.tick = .{ .context = ui, .call = toolTick };
}

/// Runs one user turn through the loop: prepares the display state, hands the
/// prompt to the agent, and notifies once it is done if the window was
/// elsewhere. The loop owns everything the model saw and produced.
/// `wanted` are the prompt's images and clips in attachment order: each is
/// read and run through its encoder before the turn (or taken encoded from
/// `Ahead`); one that fails is a notice and the turn is not sent.
fn runTurn(ui: *Ui, sampler: *inference.sampling.Sampler, user: []const u8, wanted: []const Wanted) !void {
    // The notification's clock starts at Enter, before attachments encode.
    const entered = std.Io.Clock.awake.now(ui.io);
    const images = loadMedia(ui, wanted) catch |err| switch (err) {
        error.MediaUnreadable => return,
        else => return err,
    };
    // The effort may have changed since the last turn (Ctrl-T): rebuild the
    // sampling options from its profile, keeping the RNG's state.
    ui.completer.effort = ui.effort;
    try sampler.setOptions(ui.profile.samplingOptions(ui.effort, ui.overrides));
    // A new turn starts a new set of blocks; the previous turn's rows stay in
    // the terminal's scrollback, where they belong.
    ui.tr.reset();
    ui.busy = true;
    ui.cancel_pending = false;
    ui.first_token = null;
    ui.prefill_started = null;
    ui.prefill_rate = null;
    ui.startRun();
    ui.live_phase = .reading;
    ui.phase_started = ui.turn_started;
    ui.stats = .{};
    ui.bar = .{ .phase = .prefill };
    ui.status = "prefill";
    interrupt.clear();
    defer ui.busy = false;
    // Steered text the turn ended without delivering goes out as the next
    // message, whatever ended the turn.
    defer reclaimSteering(ui) catch {};
    ui.attachments_pending = images;
    defer ui.attachments_pending = &.{};
    ui.continuable = false;
    const stop = ui.agent.turn(user, images) catch |err| {
        // The caller reports the failure; a long one still calls the user back.
        notifyTurnEnd(ui, entered, true, .{ .stopped = if (err == error.ContextFull) "context full" else @errorName(err) }) catch {};
        return err;
    };
    try finishTurn(ui, entered, stop);
}

/// Continues the turn the step budget stopped, `continue_steps` more, as
/// the same turn: no message is added, and the transcript says so.
fn continueTurn(ui: *Ui, sampler: *inference.sampling.Sampler) !void {
    const entered = std.Io.Clock.awake.now(ui.io);
    ui.continuable = false;
    ui.completer.effort = ui.effort;
    try sampler.setOptions(ui.profile.samplingOptions(ui.effort, ui.overrides));
    ui.tr.reset();
    ui.busy = true;
    ui.cancel_pending = false;
    ui.first_token = null;
    ui.prefill_started = null;
    ui.prefill_rate = null;
    ui.startRun();
    ui.live_phase = .reading;
    ui.phase_started = ui.turn_started;
    ui.stats = .{};
    ui.bar = .{ .phase = .prefill };
    ui.status = "prefill";
    interrupt.clear();
    defer ui.busy = false;
    defer reclaimSteering(ui) catch {};
    var note: [96]u8 = undefined;
    try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — continuing the turn: steps {d} to {d}", .{ ui.agent.steps_done + 1, ui.agent.steps_done + continue_steps }) catch "  — continuing the turn" });
    const stop = ui.agent.proceed(continue_steps) catch |err| {
        notifyTurnEnd(ui, entered, true, .{ .stopped = if (err == error.ContextFull) "context full" else @errorName(err) }) catch {};
        return err;
    };
    try finishTurn(ui, entered, stop);
}

/// Steps Enter adds to a turn the budget stopped.
const continue_steps: usize = 16;

fn finishTurn(ui: *Ui, entered: std.Io.Timestamp, stop: loop.Stop) !void {
    ui.continuable = stop == .budget and ui.agent.canProceed();
    if (stop == .cancelled and ui.agent.rendered_tokens > 0) ui.context_hold = ui.agent.rendered_tokens;
    ui.status = switch (stop) {
        .done => "ready",
        .budget => "step budget",
        .cancelled => "cancelled",
    };
    try notifyTurnEnd(ui, entered, stop != .cancelled, switch (stop) {
        .budget => .{ .stopped = "step budget" },
        .done, .cancelled => .{ .answer = ui.agent.turnAnswer() orelse "" },
    });
}

/// `/compact [focus]`: the conversation becomes one hand-off message
/// (`loop.Agent.handoff`), its summary written by one model step shown as
/// a turn's live rows; the notices say what happened.
fn compactCommand(ui: *Ui, focus: []const u8) !void {
    if (ui.agent.history.items.len == 0) return ui.emit(.{ .notice = "  — nothing to compact yet" });
    ui.completer.effort = ui.effort;
    ui.busy = true;
    defer ui.busy = false;
    ui.first_token = null;
    ui.prefill_started = null;
    ui.prefill_rate = null;
    ui.startRun();
    ui.live_phase = .compacting;
    ui.phase_started = ui.turn_started;
    ui.stats = .{};
    ui.bar = .{ .phase = .prefill };
    ui.status = "compacting";
    interrupt.clear();
    defer ui.status = "ready";
    // A hand-off that could not run says so itself and changes nothing.
    _ = ui.agent.handoff(focus) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return ui.emit(.{ .notice = "  — the hand-off failed; the conversation is unchanged" }),
    };
}

/// Sends the turn-end notification when `terminal.shouldNotify` says so: the
/// window elsewhere, the turn not cancelled, and long enough since Enter.
fn notifyTurnEnd(ui: *Ui, entered: std.Io.Timestamp, completed: bool, end: terminal.TurnEnd) !void {
    const elapsed: u64 = @intFromFloat(@max(0, @floor(seconds(entered, std.Io.Clock.awake.now(ui.io)))));
    if (!terminal.shouldNotify(ui.focused, ui.notify, completed, elapsed)) return;
    const message = try terminal.notification(ui.alloc, elapsed, end);
    defer ui.alloc.free(message);
    try ui.term.notify(message);
}

/// One attachment of the prompt being sent: an image or a clip, by the path
/// the editor holds.
const Wanted = struct { kind: completer_mod.Media.Kind, path: []const u8 };

/// Reads and encodes each attached image and clip through the loaded
/// encoders. Owned by the caller (the agent takes them). `MediaUnreadable`
/// after a notice naming the attachment that failed.
fn loadMedia(ui: *Ui, wanted: []const Wanted) ![]loop.Image {
    if (wanted.len == 0) return &.{};
    var media: std.ArrayList(loop.Image) = .empty;
    errdefer loop.freeImages(ui.alloc, media.toOwnedSlice(ui.alloc) catch &.{});
    defer ui.endPreparing();
    var totals: [2]usize = @splat(0);
    for (wanted) |w| totals[@backingInt(w.kind)] += 1;
    var label: [48]u8 = undefined;
    // An encode still running for the prompt's attachments finishes first.
    if (ui.ahead.busy()) {
        ui.beginPreparing(encodingLabel(&label, wanted[0].kind, 1, 1));
        ui.ahead.settle();
    }
    var counts: [2]usize = @splat(0);
    for (wanted) |w| {
        counts[@backingInt(w.kind)] += 1;
        const n = counts[@backingInt(w.kind)];
        ui.beginPreparing(encodingLabel(&label, w.kind, n, totals[@backingInt(w.kind)]));
        const item = (switch (w.kind) {
            .image => loadImage(ui, w.path),
            .audio => loadClip(ui, w.path),
        }) catch |err| {
            var note: [256]u8 = undefined;
            try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — could not read {s} #{d}: {s}: {s}", .{ @tagName(w.kind), n, w.path, @errorName(err) }) catch "  — could not read an attachment" });
            return error.MediaUnreadable;
        };
        try media.append(ui.alloc, item);
    }
    return media.toOwnedSlice(ui.alloc);
}

/// `encoding image #1`, or `encoding audio #2 of 3` among several.
fn encodingLabel(buffer: *[48]u8, kind: completer_mod.Media.Kind, n: usize, of: usize) []const u8 {
    return (if (of <= 1)
        std.fmt.bufPrint(buffer, "encoding {s} #{d}", .{ @tagName(kind), n })
    else
        std.fmt.bufPrint(buffer, "encoding {s} #{d} of {d}", .{ @tagName(kind), n, of })) catch "encoding";
}

fn loadClip(ui: *Ui, path: []const u8) !loop.Image {
    if (!ui.audioAvailable()) return error.NoAudio;
    const resolved = try expandHome(ui.alloc, ui.environ, path);
    errdefer ui.alloc.free(resolved);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(ui.io, resolved, ui.alloc, .limited(inference.media.audio.max_bytes));
    defer ui.alloc.free(bytes);
    const digest = completer_mod.digestOf(bytes);
    // Encoded while the prompt was typed, when the file is still the same.
    const prepared = ui.ahead.take(.audio, digest) orelse blk: {
        const m = ui.completer.model();
        break :blk try m.encode_audio(m.context, ui.alloc, bytes);
    };
    return .{ .kind = .audio, .path = resolved, .bytes = bytes.len, .digest = digest, .prepared = prepared };
}

fn loadImage(ui: *Ui, path: []const u8) !loop.Image {
    if (!ui.visionAvailable()) return error.NoVision;
    const resolved = try expandHome(ui.alloc, ui.environ, path);
    errdefer ui.alloc.free(resolved);
    const bytes = try engine.readImage(ui.alloc, ui.io, resolved);
    defer ui.alloc.free(bytes);
    const digest = completer_mod.digestOf(bytes);
    // Encoded while the prompt was typed, when the file is still the same.
    const prepared = ui.ahead.take(.image, digest) orelse blk: {
        const m = ui.completer.model();
        break :blk try m.encode_image(m.context, ui.alloc, bytes);
    };
    return .{ .path = resolved, .bytes = bytes.len, .digest = digest, .prepared = prepared };
}

/// Keeps the encode-ahead entries in step with the editor's image and
/// audio chips: a new chip queues its file, a removed one drops its entry,
/// each chip's note shows its state, and the next queued file starts when
/// none runs. Called from the idle loop only (never inside a turn).
fn syncAhead(ui: *Ui) void {
    const ahead = ui.ahead;
    // Without a loaded encoder there is nothing to encode with (the probe
    // refuses the chip then); such entries are swept.
    const loaded = [2]bool{ ui.eng.vision != null, ui.eng.audio != null };
    ahead.beginSweep();
    for (ui.ed.attachmentList()) |att| {
        const kind = mediaKind(att.kind) orelse continue;
        if (!loaded[@backingInt(kind)]) continue;
        if (ahead.find(att.path)) |entry| {
            entry.kept = true;
            continue;
        }
        const resolved = expandHome(ui.alloc, ui.environ, att.path) catch continue;
        defer ui.alloc.free(resolved);
        _ = ahead.want(kind, att.path, resolved) catch continue;
    }
    ahead.endSweep();
    if (!loaded[0] and !loaded[1]) return;
    ahead.pump(ui.completer.model());
    for (ui.ed.attachmentList(), 0..) |att, i| {
        if (mediaKind(att.kind) == null) continue;
        const entry = ahead.find(att.path) orelse continue;
        var note: [ahead_mod.note_bytes]u8 = undefined;
        ui.ed.setNote(i, ahead_mod.note(entry, &note));
    }
}

/// The media kind behind an editor attachment; null for a text file.
fn mediaKind(kind: editor.Attachment.Kind) ?completer_mod.Media.Kind {
    return switch (kind) {
        .image => .image,
        .audio => .audio,
        .file => null,
    };
}

/// A leading `~` as the home directory; anything else copied as is.
fn expandHome(alloc: std.mem.Allocator, environ: *const std.process.Environ.Map, path: []const u8) ![]u8 {
    if (path.len > 0 and path[0] == '~' and (path.len == 1 or path[1] == '/')) {
        if (environ.get("HOME")) |home| return alloc.print("{s}{s}", .{ home, path[1..] });
    }
    return alloc.dupe(u8, path);
}

/// Moves the steered messages a turn left undelivered into the queue, joined
/// by blank lines, so they go out as the next message.
fn reclaimSteering(ui: *Ui) !void {
    const left = try ui.agent.takeSteering();
    defer {
        for (left) |text| ui.alloc.free(text);
        ui.alloc.free(left);
    }
    for (left) |text| {
        if (ui.queued.items.len > 0) try ui.queued.appendSlice(ui.alloc, "\n\n");
        try ui.queued.appendSlice(ui.alloc, text);
    }
    if (left.len > 0) ui.status = "queued";
}

/// Executes a slash command. Every outcome is a dim notice in the
/// transcript (or a picker), so the conversation records what was asked of
/// the agent as well as of the model.
fn runCommand(ui: *Ui, sampler: *inference.sampling.Sampler, parsed: commands.Result) !void {
    ui.ahead.settle();
    var arena = std.heap.ArenaAllocator.init(ui.alloc);
    defer arena.deinit();
    const a = arena.allocator();
    switch (parsed) {
        .unknown => |word| {
            var names: std.ArrayList(u8) = .empty;
            for (commands.table, 0..) |spec, i| {
                if (i > 0) try names.appendSlice(a, ", ");
                try names.append(a, '/');
                try names.appendSlice(a, spec.name);
            }
            try ui.emit(.{ .notice = if (word.len == 0)
                try a.print("  — a command name follows the slash: {s}", .{names.items})
            else
                try a.print("  — /{s} is not a command; known: {s}", .{ word, names.items }) });
        },
        .retired => |r| try ui.emit(.{ .notice = try a.print("  — /{s} is gone: {s}", .{ r.name, r.instead }) }),
        .usage => |spec| try ui.emit(.{ .notice = if (spec.kind == .shell)
            try a.print("  — usage: !{s} — {s}", .{ spec.argument, spec.summary })
        else
            try a.print("  — /{s} takes no argument — {s}", .{ spec.name, spec.summary }) }),
        .command => |command| switch (command) {
            .help => {
                const rows = try commands.help(a, ui.th.glyph_set == .ascii, continue_steps);
                try ui.emit(.{ .info = try std.mem.join(a, "\n", rows) });
            },
            .clear => {
                ui.newSession();
                try ui.emit(.{ .notice = "  — cleared; the previous session stays in /resume" });
            },
            .compact => |focus| try compactCommand(ui, focus orelse ""),
            .resume_session => |query| try ui.resumeCommand(a, query),
            .model => |query| try ui.modelCommand(a, query),
            .skill => |arg| try skillCommand(ui, sampler, a, arg),
            .steps => |value| try stepsCommand(ui, a, value),
            .jobs => |value| try jobsCommand(ui, a, value),
            .shell => |shell| try runShell(ui, sampler, shell),
        },
    }
}

/// `/skill [name] [prompt]`: opens the picker with no argument, stages a
/// skill for the next prompt when named alone, or runs one turn immediately
/// with the skill prepended when a prompt follows the name.
fn skillCommand(ui: *Ui, sampler: *inference.sampling.Sampler, a: std.mem.Allocator, argument: ?[]const u8) !void {
    const available = ui.skills orelse {
        return ui.emit(.{ .notice = "  — no skills found (check .agents/skills, ~/.agents/skills, and agent.skills)" });
    };
    if (available.skills.len == 0) {
        return ui.emit(.{ .notice = "  — no skills found (check .agents/skills, ~/.agents/skills, and agent.skills)" });
    }
    const arg = argument orelse return ui.openSkills("");
    const sep = std.mem.indexOfAny(u8, arg, " \t\r\n");
    const name = if (sep) |at| arg[0..at] else arg;
    const prompt_raw = if (sep) |at| std.mem.trim(u8, arg[at + 1 ..], " \t\r\n") else "";
    const skill = available.find(name) orelse {
        if (prompt_raw.len == 0) return ui.openSkills(name);
        return ui.emit(.{ .notice = try a.print("  — no skill named {s}; /skill lists them", .{name}) });
    };

    var loaded = loop.skills.loadBody(ui.alloc, ui.io, skill) catch |err| {
        return ui.emit(.{ .notice = try a.print("  — could not load skill {s}: {s}", .{ skill.name, @errorName(err) }) });
    };
    defer loaded.deinit(ui.alloc);

    if (prompt_raw.len == 0) {
        const owned = try ui.alloc.dupe(u8, skill.name);
        if (ui.staged_skill) |old| ui.alloc.free(old);
        ui.staged_skill = owned;
        const m = ui.completer.model();
        const tokens = m.count(m.context, loaded.text) catch 0;
        return ui.emit(.{ .notice = if (tokens > 0)
            try a.print("  — staged skill {s} ({d} lines · {d} tokens) for the next message", .{ skill.name, loaded.lines, tokens })
        else
            try a.print("  — staged skill {s} ({d} lines) for the next message", .{ skill.name, loaded.lines }) });
    }

    const wrapped = try loop.skills.wrapForUser(ui.alloc, skill.name, loaded.text, prompt_raw);
    defer ui.alloc.free(wrapped);
    try ui.emit(.{ .notice = try a.print("  — loaded skill {s} ({d} lines)", .{ skill.name, loaded.lines }) });
    ui.display_user = prompt_raw;
    defer ui.display_user = null;
    try runTurn(ui, sampler, wrapped, &.{});
}

/// Runs a normal user turn, prepending any skill staged via standalone `/skill <name>`.
fn runPromptWithStagedSkill(ui: *Ui, sampler: *inference.sampling.Sampler, user: []const u8, wanted: []const Wanted) !void {
    const staged_name = ui.staged_skill orelse return runTurn(ui, sampler, user, wanted);
    ui.staged_skill = null;
    defer ui.alloc.free(staged_name);
    const available = ui.skills orelse return runTurn(ui, sampler, user, wanted);
    const skill = available.find(staged_name) orelse return runTurn(ui, sampler, user, wanted);
    var loaded = loop.skills.loadBody(ui.alloc, ui.io, skill) catch |err| {
        var note: [160]u8 = undefined;
        try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — could not load staged skill {s}: {s}", .{ skill.name, @errorName(err) }) catch "  — could not load staged skill" });
        return runTurn(ui, sampler, user, wanted);
    };
    defer loaded.deinit(ui.alloc);
    const wrapped = try loop.skills.wrapForUser(ui.alloc, skill.name, loaded.text, user);
    defer ui.alloc.free(wrapped);
    var note: [160]u8 = undefined;
    try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — using skill {s} ({d} lines)", .{ skill.name, loaded.lines }) catch "  — using staged skill" });
    ui.display_user = user;
    defer ui.display_user = null;
    try runTurn(ui, sampler, wrapped, wanted);
}

/// `/steps [n]`: the step budget of the turns that follow, for this
/// process; `agent.max_steps` is the setting a new process starts from.
fn stepsCommand(ui: *Ui, a: std.mem.Allocator, value: ?[]const u8) !void {
    const text = value orelse return ui.emit(.{ .notice = try a.print("  — a turn may take {d} steps; /steps <1..{d}> changes it, agent.max_steps sets the default", .{ ui.agent.budget, config.max_steps }) });
    const n = std.fmt.parseInt(usize, text, 10) catch 0;
    if (n == 0 or n > config.max_steps) return ui.emit(.{ .notice = try a.print("  — /steps takes a number of steps, 1..{d}", .{config.max_steps}) });
    ui.agent.budget = n;
    try ui.emit(.{ .notice = try a.print("  — a turn may now take {d} steps", .{n}) });
}

/// `/jobs [stop [n]]`: what `!` commands left running in the background,
/// each with its address and newest output, or stop one or all of them.
fn jobsCommand(ui: *Ui, a: std.mem.Allocator, value: ?[]const u8) !void {
    ui.jobs.poll();
    try ui.reportEndedJobs();
    const usage = "  — /jobs lists the background jobs; /jobs stop ends them all, /jobs stop <n> one";
    if (value) |text| {
        var words = std.mem.tokenizeAny(u8, text, " \t");
        if (!std.mem.eql(u8, words.next() orelse "", "stop")) return ui.emit(.{ .notice = usage });
        if (words.next()) |number| {
            if (words.next() != null) return ui.emit(.{ .notice = usage });
            const id = std.fmt.parseInt(usize, number, 10) catch return ui.emit(.{ .notice = usage });
            const job = ui.jobs.take(id) orelse return ui.emit(.{ .notice = try a.print("  — no background job {d}; /jobs lists them", .{id}) });
            const command = try a.dupe(u8, job.command);
            ui.jobs.release(job);
            return ui.emit(.{ .notice = try a.print("  — stopped job {d}: {s}", .{ id, command }) });
        }
        const count = ui.jobs.list.items.len;
        if (count == 0) return ui.emit(.{ .notice = "  — no job runs in the background" });
        while (ui.jobs.list.items.len > 0) ui.jobs.release(ui.jobs.list.orderedRemove(0));
        return ui.emit(.{ .notice = try a.print("  — stopped {d} background job{s}", .{ count, if (count == 1) "" else "s" }) });
    }
    if (ui.jobs.list.items.len == 0) return ui.emit(.{ .notice = "  — no job runs in the background; a server a ! command starts stays running here" });
    var rows: std.ArrayList(u8) = .empty;
    try rows.appendSlice(a, "\n  background jobs\n");
    const now = std.Io.Clock.awake.now(ui.io);
    for (ui.jobs.list.items) |job| {
        var buf: [96]u8 = undefined;
        const up: u64 = @intCast(@max(0, @divFloor(job.started.durationTo(now).nanoseconds, std.time.ns_per_s)));
        try rows.print(a, "\n    {d}  {s}\n       pid {d} · up {s}", .{ job.id, job.command, job.child.id.?, try uptime(a, up) }); // checked: a job's shell was spawned
        if (job.ports.len > 0) try rows.print(a, " · listening on {s}", .{job.ports.buf[0..job.ports.len]});
        if (job.url(&buf)) |u| try rows.print(a, " · {s}", .{u});
        try rows.append(a, '\n');
        var tail: [jobs_tail_rows][]const u8 = undefined;
        for (lastLines(job.output(), &tail)) |line| try rows.print(a, "       {s}\n", .{line});
    }
    try rows.appendSlice(a, "\n  /jobs stop [n] ends one or all; they stop when the agent exits");
    try ui.emit(.{ .info = rows.items });
}

/// Rows of a job's newest output `/jobs` shows.
const jobs_tail_rows: usize = 3;

/// The last `out.len` non-blank lines of `text`, oldest first, borrowed
/// from `text` into the end of `out`.
fn lastLines(text: []const u8, out: [][]const u8) []const []const u8 {
    const n = out.len;
    var count: usize = 0;
    var end = text.len;
    while (count < n and end > 0) {
        const start = if (std.mem.lastIndexOfScalar(u8, text[0..end], '\n')) |i| i + 1 else 0;
        const line = std.mem.trimEnd(u8, text[start..end], " \t\r");
        if (line.len > 0) {
            count += 1;
            out[n - count] = line;
        }
        end = if (start == 0) 0 else start - 1;
    }
    return out[n - count ..];
}

test "lastLines keeps the newest non-blank lines, oldest first" {
    var out: [3][]const u8 = undefined;
    const got = lastLines("a\nb\n\nc\r\nd\n\n", &out);
    try std.testing.expectEqual(@as(usize, 3), got.len);
    try std.testing.expectEqualStrings("b", got[0]);
    try std.testing.expectEqualStrings("c", got[1]);
    try std.testing.expectEqualStrings("d", got[2]);
    try std.testing.expectEqual(@as(usize, 1), lastLines("only", &out).len);
    try std.testing.expectEqual(@as(usize, 0), lastLines("\n\n", &out).len);
}

fn uptime(a: std.mem.Allocator, s: u64) ![]const u8 {
    if (s < 60) return a.print("{d}s", .{s});
    if (s < 3600) return a.print("{d}m {d:0>2}s", .{ s / 60, s % 60 });
    return a.print("{d}h {d:0>2}m", .{ s / 3600, s % 3600 / 60 });
}

/// Rows of a `!` command's output shown in the transcript; the rest is
/// still the model's when the output is sent.
const max_shell_rows: usize = 40;

/// `!cmd` and `!!cmd`: the command runs through the `bash` tool (same
/// bounds, same workspace, the tick for the keyboard and a Ctrl-C), shows as
/// a `Bash(cmd)` block with its output under it, and with `!` its output
/// goes to the model as the next message, `$ cmd` first.
fn runShell(ui: *Ui, sampler: *inference.sampling.Sampler, shell: commands.Shell) !void {
    var arena = std.heap.ArenaAllocator.init(ui.alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var args: std.Io.Writer.Allocating = .init(a);
    try std.json.Stringify.value(.{ .command = shell.command }, .{}, &args.writer);
    var described = try tools.describe(a, "bash", args.written());
    defer described.deinit(a);
    const id = ui.agent.next_id;
    ui.agent.next_id += 1;

    // The block is this "turn's": the running dot pulses in the region until
    // the result settles it into the scrollback.
    ui.tr.reset();
    ui.busy = true;
    ui.shell = true;
    ui.cancel_pending = false;
    ui.turn_started = std.Io.Clock.awake.now(ui.io);
    ui.status = "running command";
    interrupt.clear();
    try ui.emit(.{ .tool_call = .{ .id = id, .name = "bash", .summary = described.summary, .detail = described.detail } });
    try ui.draw();
    const jobs_before = ui.jobs.next_id;
    var result = try tools.bash.runTyped(ui.agent.workspace, &ui.jobs, shell.command);
    defer result.deinit(ui.alloc);
    const kept = ui.jobs.next_id != jobs_before;
    ui.busy = false;
    ui.shell = false;
    // As in the loop: a command that failed because Ctrl-C stopped it was cancelled.
    const cancelled = result.is_error and interrupt.requested();
    interrupt.clear();
    ui.status = if (cancelled) "cancelled" else if (result.is_error) "command failed" else "ready";
    // A failed call's rows are its text; here the summary says it once
    // (`exit 1 · 0 lines`) and the output follows in full below, so the row
    // carries neither the text nor an `exit_code` line of its own. A failure
    // with no summary (the command never ran) is its message.
    const summary = result.summary orelse "";
    try ui.emit(.{ .tool_result = .{ .id = id, .text = if (result.is_error and summary.len > 0) "" else result.text, .truncated = result.truncated, .is_error = result.is_error, .cancelled = cancelled, .summary = summary, .seconds = if (cancelled) seconds(ui.turn_started, std.Io.Clock.awake.now(ui.io)) else 0 } });
    // The user ran it, so the user sees it: the output's head, and the count
    // of what was left out. The trailing `[bash: …]` marker is the model's;
    // the summary row already said it. A run of `!` commands is not a run
    // of tool calls the model made, so it is never summed up as one.
    ui.tr.ops = .{};
    var output = std.mem.trimEnd(u8, result.text, "\n");
    if (std.mem.lastIndexOfScalar(u8, output, '\n')) |cut| {
        if (std.mem.startsWith(u8, output[cut + 1 ..], "[bash: ")) output = std.mem.trimEnd(u8, output[0..cut], "\n");
    } else if (std.mem.startsWith(u8, output, "[bash: ")) output = "";
    if (output.len > 0) {
        var shown: std.ArrayList(u8) = .empty;
        var lines = std.mem.splitScalar(u8, output, '\n');
        var count: usize = 0;
        var hidden: usize = 0;
        while (lines.next()) |line| : (count += 1) {
            if (count < max_shell_rows) {
                if (count > 0) try shown.append(a, '\n');
                try shown.appendSlice(a, line);
            } else hidden += 1;
        }
        if (hidden > 0) try shown.print(a, "\n{s} {d} more line{s}", .{ ui.th.glyphs().ellipsis, hidden, if (hidden == 1) "" else "s" });
        try ui.emit(.{ .info = shown.items });
    } else try ui.emit(.{ .turn_end = .{ .stop = .eos } });
    if (kept) try ui.emit(.{ .notice = try a.print("  — job {d} runs on in the background: /jobs shows its output, /jobs stop {d} ends it; it stops when you quit", .{ ui.jobs.next_id - 1, ui.jobs.next_id - 1 }) });
    if (!shell.send) return;

    const message = try ui.alloc.print("$ {s}\n{s}", .{ shell.command, result.text });
    defer ui.alloc.free(message);
    ui.quiet_user = true;
    defer ui.quiet_user = false;
    try runTurn(ui, sampler, message, &.{});
}

/// `/resume` and `--resume`: replay a saved conversation into a fresh session
/// and continue it. The engine is reset first — a resume is a replay through
/// the profile, never a state restore — and the fresh session file is seeded
/// with the saved entries, so the resumed conversation is complete on disk and
/// can itself be resumed.
fn performResume(ui: *Ui, alloc: std.mem.Allocator, io: std.Io, path: []const u8, root_dir: ?[]const u8, cwd: []const u8, model_path: []const u8, digest: ?[]const u8, log: *session_log.Session) !void {
    ui.continuable = false;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var diagnostic: session_log.Diagnostic = .{};
    const loaded = session_log.load(a, io, .cwd(), path, &diagnostic) catch |err| {
        const reason = if (diagnostic.line > 0)
            try a.print("  — {s} (line {d}) loading {s}", .{ @errorName(err), diagnostic.line, path })
        else
            try a.print("  — {s} loading {s}", .{ @errorName(err), path });
        try ui.emit(.{ .notice = reason });
        return;
    };
    const last = resume_mod.lastConfig(loaded);
    const effort = sessionEffort(ui, last);
    var fresh = newSessionLog(alloc, io, root_dir, cwd, model_path, digest, effort, ui.eng.model.session().capacity, runOf(ui.profile.samplingOptions(effort, ui.overrides), ui.eng.model.drafter() != null and ui.completer.speculative.enabled, ui.draft_length)) catch |err| {
        var note: [96]u8 = undefined;
        try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} opening a session for the replay", .{@errorName(err)}) catch "  — could not open a session" });
        return;
    };
    // A seed that fails leaves the new file short: say so once, as `record` does, and log no more.
    var seed_failed: ?anyerror = null;
    for (loaded.records) |record| {
        fresh.append(record.entry, if (record.time.len > 0) record.time else loaded.header.time) catch |err| {
            seed_failed = err;
            break;
        };
    }
    log.deinit();
    log.* = fresh;
    ui.log_failed = seed_failed != null;
    if (seed_failed) |err| {
        var note: [128]u8 = undefined;
        try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — session not recorded: {s}", .{@errorName(err)}) catch "  — session not recorded" });
    } else recordDifferences(ui, last, model_path, digest, effort);
    {
        const missing = if (std.Io.Dir.cwd().access(io, last.model_path, .{})) false else |_| true;
        var note: [256]u8 = undefined;
        if (resume_mod.modelNotice(&note, last, model_path, digest, missing)) |text| try ui.emit(.{ .notice = text });
    }
    // Forget the running session: the resumed conversation is rendered from
    // the stored entries and prefilled on the next turn.
    ui.eng.model.reset();
    ui.tokens_seen.reset();
    ui.context_hold = null;
    ui.completer.resumeFrom(resume_mod.lastBoundary(loaded));
    ui.agent.resetConversation();
    ui.effort = effort;
    const built = try resume_mod.conversation(a, loaded);
    const images = try resumeMedia(ui, loaded, built.records);
    defer ui.alloc.free(images);
    const own_system = try ui.agent.adoptSystem(built.system);
    try ui.agent.restore(built.messages, images);
    ui.tr.reset();
    const rows = try resume_mod.replay(a, ui.tr, loaded, .{ .width = ui.columnsFor(), .th = ui.th });
    if (rows.len > 0) try ui.scr.insertAbove(rows);
    if (own_system) {
        try ui.emit(.{ .notice = "  — kept the session's own system prompt; /new reads the date and skills again" });
    } else if (built.system) |recorded| if (!std.mem.eql(u8, recorded, ui.agent.fresh_system)) {
        try ui.emit(.{ .notice = "  — reloaded system prompt (instructions or tools changed)" });
    };
    ui.bar = .{};
    ui.status = "resumed";
}

/// Before a `/resume` replay: reopens the engine with the chosen session's
/// model, context size and drafting (`resume.lastConfig`) where they differ
/// from what runs, each unless a flag named its own; the startup picker
/// under `--model` keeps that model. The switch is not recorded in the
/// session being left. A session that does not load changes nothing here:
/// `performResume` reports it.
fn adoptSession(ui: *Ui, open: *Open, sampler: *inference.sampling.Sampler, path: []const u8, root_dir: ?[]const u8) !void {
    const keep_model = ui.keep_model;
    ui.keep_model = false;
    var arena = std.heap.ArenaAllocator.init(ui.alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const stored = session_log.load(a, ui.io, .cwd(), path, null) catch return;
    const last = resume_mod.lastConfig(stored);
    const flags = ui.switching.flags;
    const present = if (std.Io.Dir.cwd().access(ui.io, last.model_path, .{})) true else |_| false;
    const target = if (present and !keep_model) last.model_path else open.model_path;
    const same_file = std.mem.eql(u8, target, open.model_path);
    const registry = ui.switching.loaded.config.models;
    const name = if (same_file) open.settings.model else try paths.modelArgFor(a, target, last.model_name, root_dir, registry);
    var chosen = if (same_file) open.settings else ui.resolveModel(lastingName(registry, name) orelse name);
    chosen.ctx_size = flags.ctx_size orelse last.ctx_size;
    // A file reached by its path alone has no entry to name its drafter:
    // drafting on is adopted only through a name.
    const named = same_file or lastingName(registry, name) != null;
    if (std.mem.eql(u8, target, last.model_path)) {
        if (flags.speculative == null) if (last.speculative) |on| if (named or !on) {
            chosen.speculative = on;
        };
        if (flags.draft_length == null and named) if (last.draft_length) |n| {
            chosen.draft_length = n;
        };
    }
    const effort = ui.switching.flags.think orelse std.meta.stringToEnum(Profile.Effort, last.effort) orelse ui.effort;
    chosen.think = effort;
    if (same_file and chosen.ctx_size == open.settings.ctx_size and chosen.speculative == open.settings.speculative and chosen.draft_length == open.settings.draft_length) return;
    ui.quiet_record = true;
    defer ui.quiet_record = false;
    try switchModel(ui, open, sampler, target, chosen, effort);
    // A path borrowed from the arena: the open file's own copy outlives it.
    if (lastingName(registry, chosen.model) == null) open.settings.model = open.model_path;
}

/// `name` as the registry or the index keeps it, for the life of the run;
/// null for a path.
fn lastingName(registry: config.Models, name: []const u8) ?[]const u8 {
    for (registry.entries) |named| if (std.mem.eql(u8, named.name, name)) return named.name;
    if (catalog.find(name)) |artifact| return artifact.name;
    return null;
}

/// The effort a resume continues with: `--think` when given, else the
/// session's last, as near as the running profile supports.
fn sessionEffort(ui: *Ui, last: resume_mod.SessionConfig) Profile.Effort {
    const wanted = ui.switching.flags.think orelse std.meta.stringToEnum(Profile.Effort, last.effort) orelse return ui.effort;
    return ui.profile.nearestEffort(wanted);
}

/// After the stored entries are copied into the new file: records what the
/// resumed conversation runs with where it differs from what they end on
/// (`resume.lastConfig`), so a later resume of this file continues with what
/// actually ran.
fn recordDifferences(ui: *Ui, last: resume_mod.SessionConfig, model_path: []const u8, digest: ?[]const u8, effort: Profile.Effort) void {
    const ctx_size = ui.eng.model.session().capacity;
    const drafting = ui.eng.model.drafter() != null and ui.completer.speculative.enabled;
    if (!std.mem.eql(u8, last.model_path, model_path)) {
        ui.record(.{ .model = .{ .name = ui.model_label, .path = model_path, .sha256 = digest, .ctx_size = ctx_size, .effort = @tagName(effort) } });
        ui.record(.{ .drafting = .{ .speculative = drafting, .draft_length = ui.draft_length } });
        return;
    }
    if (last.ctx_size != ctx_size) ui.record(.{ .context = .{ .ctx_size = ctx_size } });
    if (!std.mem.eql(u8, last.effort, @tagName(effort))) ui.record(.{ .effort = .{ .effort = @tagName(effort) } });
    const same_drafting = if (last.speculative) |was| was == drafting and (!drafting or last.draft_length == ui.draft_length) else false;
    if (!same_drafting) ui.record(.{ .drafting = .{ .speculative = drafting, .draft_length = ui.draft_length } });
}

/// The id in a session file's name, `<stamp>_<id>.jsonl`.
fn sessionId(path: []const u8) []const u8 {
    const name = std.fs.path.basename(path);
    const stem = if (std.mem.endsWith(u8, name, ".jsonl")) name[0 .. name.len - ".jsonl".len] else name;
    return if (std.mem.lastIndexOfScalar(u8, stem, '_')) |i| stem[i + 1 ..] else stem;
}

/// The attachments of each conversation entry of a stored session, parallel
/// to `resume.conversation`'s messages (`records` names each one's entry),
/// decoded and encoded again from their paths: the file holds no pixels or
/// samples. One that cannot be read (gone, or a model that does not hear)
/// is a notice and is left out of the model's view (the text keeps its
/// marker); a clip whose file changed since is read as
/// it is now, with a notice. Owned by the caller.
fn resumeMedia(ui: *Ui, loaded: session_log.Loaded, records: []const usize) ![]const []loop.Image {
    var out: std.ArrayList([]loop.Image) = .empty;
    errdefer {
        for (out.items) |images| loop.freeImages(ui.alloc, images);
        out.deinit(ui.alloc);
    }
    // Turns are numbered over the whole file, dropped ones included, as the
    // transcript shows them.
    var turn: usize = 0;
    var counted: usize = 0;
    for (records) |index| {
        for (loaded.records[counted..index]) |r| if (r.entry == .user) {
            turn += 1;
        };
        counted = index + 1;
        switch (loaded.records[index].entry) {
            .user => |u| {
                turn += 1;
                var images: std.ArrayList(loop.Image) = .empty;
                errdefer {
                    for (images.items) |*image| image.deinit(ui.alloc);
                    images.deinit(ui.alloc);
                }
                for (u.images, 1..) |entry, n| {
                    const image = loadImage(ui, entry.path) catch |err| {
                        var note: [256]u8 = undefined;
                        try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — image #{d} of turn {d} left out: {s}: {s}", .{ n, turn, entry.path, @errorName(err) }) catch "  — a resumed image was left out" });
                        continue;
                    };
                    try images.append(ui.alloc, image);
                }
                for (u.audio, 1..) |entry, n| {
                    var note: [256]u8 = undefined;
                    const item = loadClip(ui, entry.path) catch |err| {
                        try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — audio #{d} of turn {d} left out: {s}: {s}", .{ n, turn, entry.path, @errorName(err) }) catch "  — a resumed clip was left out" });
                        continue;
                    };
                    try images.append(ui.alloc, item);
                    const now = std.fmt.bytesToHex(item.digest, .lower);
                    if (entry.sha256.len > 0 and !std.mem.eql(u8, entry.sha256, &now))
                        try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — audio #{d} of turn {d} changed since it was sent: {s}", .{ n, turn, entry.path }) catch "  — a resumed clip changed since" });
                }
                try out.append(ui.alloc, try images.toOwnedSlice(ui.alloc));
            },
            else => try out.append(ui.alloc, &.{}),
        }
    }
    return out.toOwnedSlice(ui.alloc);
}

/// The editor's image and audio attachments, in attachment order, their
/// paths copied so the editor can be cleared before the turn runs.
fn wantedMedia(alloc: std.mem.Allocator, ed: *const editor.Editor) ![]const Wanted {
    var out: std.ArrayList(Wanted) = .empty;
    errdefer freeWanted(alloc, out.items);
    for (ed.attachmentList()) |att| {
        const kind = mediaKind(att.kind) orelse continue;
        const path = try alloc.dupe(u8, att.path);
        errdefer alloc.free(path);
        try out.append(alloc, .{ .kind = kind, .path = path });
    }
    return out.toOwnedSlice(alloc);
}

fn freeWanted(alloc: std.mem.Allocator, list: []const Wanted) void {
    for (list) |w| alloc.free(w.path);
    alloc.free(list);
}

/// Names a new session file for this working directory. A session without a
/// user root (no `HOME`, no `NUCLIS_HOME`) still runs; it just records
/// nothing, which is also what print mode will want.
fn newSessionLog(alloc: std.mem.Allocator, io: std.Io, root_dir: ?[]const u8, cwd: []const u8, model_path: []const u8, digest: ?[]const u8, effort: Profile.Effort, ctx_size: usize, settings_run: session_log.Header.Run) !session_log.Session {
    var id: [32]u8 = undefined;
    var stamp: [20]u8 = undefined;
    return session_log.create(alloc, io, .cwd(), .{
        .root_dir = root_dir,
        .id = session_log.newId(io, &id),
        .time = model.rfc3339(&stamp, std.Io.Timestamp.now(io, .real).toSeconds()),
        .cwd = cwd,
        .model_path = model_path,
        .model_sha256 = digest,
        .effort = @tagName(effort),
        .ctx_size = ctx_size,
        .run = settings_run,
    });
}

/// The header's record of how the session samples and drafts.
fn runOf(sampling: inference.sampling.Options, speculative: bool, draft_length: usize) session_log.Header.Run {
    return .{ .temperature = sampling.temperature, .top_k = sampling.top_k, .top_p = sampling.top_p, .min_p = sampling.min_p, .speculative = speculative, .draft_length = draft_length };
}

/// The context windows Ctrl-W cycles and `/model` offers, up to the build's ceiling.
const context_sizes = blk: {
    const all = [_]usize{ 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288 };
    var n: usize = 0;
    for (all) |size| n += @intFromBool(size <= inference.max_capacity);
    break :blk all[0..n].*;
};

/// What `/model` needs to open another entry the way `--model` would: the
/// loaded configuration and the command line's flags. Borrowed for the run.
pub const Switching = struct {
    loaded: *const config.Loaded,
    flags: config.Flags = .{},
    /// `--model` was on the command line: a resume keeps that model.
    model_given: bool = false,

    /// The flags that hold across a switch: where and how the engine runs,
    /// the output ceiling, the image cap. The per-model ones (context,
    /// effort, speculation, draft length, profile, thinking budget,
    /// sampling) come from the chosen entry; the picker sets context and
    /// effort itself.
    fn carried(self: Switching) config.Flags {
        return .{ .backend = self.flags.backend, .kv = self.flags.kv, .max_tokens = self.flags.max_tokens, .image_max_tokens = self.flags.image_max_tokens };
    }
};

/// A `/model` choice waiting for the main loop. `name` is owned.
const ModelRequest = struct { name: []u8, effort: Profile.Effort, ctx_size: usize };

/// Points the driver and the completer at `open` (just opened or replaced):
/// the profile, the effort it supports nearest `effort`, the sampling, the
/// buffers, the draft settings, and the disk tier keyed by its files. The
/// memory tier is emptied: its states belong to the engine that made them.
fn bind(ui: *Ui, open: *Open, sampler: *inference.sampling.Sampler, label: []const u8, effort: Profile.Effort) !void {
    const settings = open.settings;
    ui.eng = &open.eng;
    installTick(ui);
    ui.profile = open.profile();
    ui.effort = ui.profile.nearestEffort(effort);
    ui.overrides = settings.sampling;
    const projector = try settings.projectorPath(ui.alloc, open.model_path);
    if (ui.projector) |path| ui.alloc.free(path);
    ui.projector = projector;
    ui.image_max_tokens = settings.image_max_tokens.count();
    ui.model_path = open.model_path;
    ui.draft_length = settings.draft_length;
    ui.kv_label = @tagName(settings.kv_precision);
    ui.tokens_seen = &open.history;
    const owned = try ui.alloc.dupe(u8, label);
    if (ui.model_label.len != 0) ui.alloc.free(ui.model_label);
    ui.model_label = owned;
    const c = ui.completer;
    c.eng = &open.eng;
    c.history = &open.history;
    c.effort = ui.effort;
    c.buffers = .{ .logits = open.logits, .candidates = open.candidates, .generated = open.generated, .effort = ui.effort };
    c.max_tokens = settings.max_tokens;
    c.tool_grace = config.max_output_tokens -| settings.max_tokens;
    c.thinking_budget = settings.thinking_budget;
    c.speculative = .{ .enabled = settings.speculative, .draft_length = settings.draft_length, .stop = settings.draft_stop, .max_position = settings.draft_max_depth };
    c.dropCache();
    if (c.disk) |*d| d.close();
    c.disk = loop.cache.openDisk(ui.alloc, ui.io, ui.root_dir, settings.cache.disk_bytes, open.model_path, if (open.eng.model.drafter() != null) open.draft_path else null, open.eng.loraDigest(), open.eng.indexOverlayDigest(), @tagName(settings.backend));
    try sampler.setOptions(ui.profile.samplingOptions(ui.effort, ui.overrides));
}

/// The name a model is shown by: the one it was reached through when that
/// is a registry or catalogue name, else the file's own.
fn modelLabel(settings: config.Resolved, eng: *const engine.Engine) []const u8 {
    const named = settings.entry != null or catalog.find(settings.model) != null;
    return if (named) settings.model else eng.name;
}

/// Replaces the running model with `path` opened with `settings`, carrying
/// the conversation: the engine is unloaded first (two models need not fit
/// at once), the new one bound and primed, the conversation's images and
/// clips encoded again by its encoders. Same file means a context change. On
/// failure the previous model is opened again and the error returned; when
/// that fails too, `open` is left unloaded (`alive` false) and the caller
/// must end the session. The same file keeps its adapters; another opens
/// with its entry's `loras`, resolved before anything is unloaded.
fn switchModel(ui: *Ui, open: *Open, sampler: *inference.sampling.Sampler, path: []const u8, settings: config.Resolved, effort: Profile.Effort) !void {
    const alloc = ui.alloc;
    const same_file = std.mem.eql(u8, path, open.model_path);
    var lora_diag: config.Diagnostic = .{};
    var next_store: ?lora_cli.Resolved = null;
    if (!same_file) next_store = lora_cli.resolveCached(alloc, ui.io, settings.loras, ui.root_dir, path, &lora_diag) catch |err| {
        var note: [288]u8 = undefined;
        ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s}", .{lora_diag.message()}) catch "  — a LoRA adapter of that model did not resolve" }) catch {};
        return err;
    };
    errdefer if (next_store) |*s| s.deinit();
    const next_loras = if (next_store) |s| s.specs else ui.loras;
    const previous_path = try alloc.dupe(u8, open.model_path);
    defer alloc.free(previous_path);
    const previous_settings = open.settings;
    const previous_effort = ui.effort;
    const previous_label = try alloc.dupe(u8, ui.model_label);
    defer alloc.free(previous_label);
    ui.status = if (same_file) "resizing context…" else "loading model…";
    ui.context_hold = null;
    try ui.draw();
    // Encoded attachments belong to the projector being unloaded.
    ui.ahead.reset();
    const kv_cache_dir: ?[]u8 = if (ui.root_dir) |r| try paths.kvCachePath(alloc, r) else null;
    defer if (kv_cache_dir) |d| alloc.free(d);
    open.deinit(alloc);
    open.* = Open.initWithOptions(alloc, ui.io, path, settings, next_loras, kv_cache_dir) catch |err| {
        // Fall back rather than lose the session over a failed open.
        open.* = Open.initWithOptions(alloc, ui.io, previous_path, previous_settings, ui.loras, kv_cache_dir) catch |again| {
            ui.quit = true;
            return again;
        };
        try bind(ui, open, sampler, previous_label, previous_effort);
        ui.completer.reset(.context);
        primeSession(ui);
        return err;
    };
    // The new model's adapters are in use: the previous set's files go.
    if (next_store) |store| {
        if (ui.lora_store) |*old| old.deinit();
        ui.lora_store = store;
        ui.loras = store.specs;
        next_store = null;
    }
    try bind(ui, open, sampler, if (same_file) previous_label else modelLabel(settings, &open.eng), effort);
    ui.completer.reset(if (same_file) .context else .model);
    if (same_file) {
        ui.record(.{ .context = .{ .ctx_size = settings.ctx_size } });
    } else {
        ui.record(.{ .model = .{ .name = ui.model_label, .path = open.model_path, .sha256 = open.digest, .ctx_size = settings.ctx_size, .effort = @tagName(ui.effort) } });
        // The new model's encoders load before the conversation's media are
        // encoded again; one it lacks says why.
        if (ui.agent.holds(.image)) _ = ui.visionAvailable();
        if (ui.agent.holds(.audio)) _ = ui.audioAvailable();
        const dropped = try ui.agent.reencodeMedia();
        var note: [128]u8 = undefined;
        if (dropped.images > 0) {
            try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {d} image{s} of the conversation left out: {s} cannot read {s}", .{ dropped.images, if (dropped.images == 1) "" else "s", ui.model_label, if (dropped.images == 1) "it" else "them" }) catch "  — images left out" });
        }
        if (dropped.clips > 0) {
            try ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {d} clip{s} of the conversation left out: {s} cannot hear {s}", .{ dropped.clips, if (dropped.clips == 1) "" else "s", ui.model_label, if (dropped.clips == 1) "it" else "them" }) catch "  — clips left out" });
        }
    }
    primeSession(ui);
    var note: [160]u8 = undefined;
    try ui.emit(.{ .notice = if (same_file)
        std.fmt.bufPrint(&note, "  — context {d}", .{settings.ctx_size}) catch "  — context resized"
    else
        std.fmt.bufPrint(&note, "  — {s} · {s} · ctx {d} · effort {s}", .{ ui.model_label, @tagName(ui.profile), settings.ctx_size, @tagName(ui.effort) }) catch "  — model switched" });
    ui.status = if (same_file) "ctx resized" else "model switched";
}

/// `settings` is the configuration resolved for the agent (defaults < file
/// < flags): the context window, the per-turn output ceiling (a stop token
/// almost always ends the turn earlier; the 2,048 default keeps long code
/// answers whole), the backend, the starting effort, the sampling
/// overrides, and the initial thinking fold. `switching` lets `/model`
/// resolve another entry the same way. `loras` are the starting model's
/// adapters as files (`lora.zig`), borrowed for the run.
pub fn run(alloc: std.mem.Allocator, io: std.Io, environ: *const std.process.Environ.Map, model_path: []const u8, root_dir: ?[]const u8, settings: config.Resolved, switching: Switching, loras: []const inference.lora.Spec, seed: ?u64, resume_id: ?[]const u8, system_prompt_file: ?[]const u8, yolo: bool, out: *std.Io.Writer) !void {
    // Validates the overrides against the starting effort's profile before
    // the model loads; later efforts are rebuilt per turn (see `runTurn`).
    var sampler = try inference.sampling.Sampler.init(seed orelse 0, settings.samplingOptions());
    try out.writeAll("Loading model…\n");
    try out.flush();
    const kv_cache_dir: ?[]u8 = if (root_dir) |r| try paths.kvCachePath(alloc, r) else null;
    defer if (kv_cache_dir) |d| alloc.free(d);
    var open = try Open.initWithOptions(alloc, io, model_path, settings, loras, kv_cache_dir);
    defer open.deinit(alloc);

    // The prompt editor, seeded from `~/.nuclis/agent/history.jsonl` when
    // there is a user root. A missing or unreadable file is an empty
    // history, never a startup failure.
    var ed: editor.Editor = .{ .alloc = alloc };
    defer ed.deinit();
    const history_path: ?[]u8 = if (root_dir) |dir| try paths.agentPath(alloc, dir, paths.history_file) else null;
    defer if (history_path) |path| alloc.free(path);
    if (history_path) |path| {
        if (prompt_history.load(alloc, io, std.Io.Dir.cwd(), path)) |loaded| {
            defer loaded.deinit();
            try ed.seedHistory(loaded.items);
        } else |_| {}
    }

    // The session file: named now, written at the first turn. Its header
    // records what the conversation ran against — the working directory, the
    // model and the digest its sidecar verified, the context window, the
    // effort — so a file read a year later says what produced it.
    // `realPathFileAlloc` returns a sentinel-terminated slice; the fallback
    // must too, or the coerced `[]u8` frees one byte short of the allocation.
    const cwd = std.Io.Dir.cwd().realPathFileAlloc(io, ".", alloc) catch try alloc.dupeSentinel(u8, ".", 0);
    defer alloc.free(cwd);
    const start_effort = open.profile().nearestEffort(settings.think);
    var log = try newSessionLog(alloc, io, root_dir, cwd, open.model_path, open.digest, start_effort, settings.ctx_size, runOf(open.profile().samplingOptions(start_effort, settings.sampling), settings.speculative, settings.draft_length));
    defer log.deinit();

    var term = try terminal.Terminal.init(io, out);
    // Every failure from here on restores the terminal; the inner `defer`
    // below orders the normal restore after the live region is erased.
    defer term.deinit();
    terminal.restoreOnTermination();
    // The configuration names a theme; the palette is the terminal's, matched by tag.
    const th = theme.Theme.detectNamed(environ, switch (settings.theme) {
        inline else => |theme_tag| @field(theme.Name, @tagName(theme_tag)),
    });
    var scr: screen.Screen = .{ .out = out, .th = th, .caps = screen.Caps.detect(environ), .size = term.size() };
    var tr: transcript.Transcript = .{ .alloc = alloc, .expanded = !settings.fold_thinking };
    defer tr.deinit();
    var comp: choice.Choice = .{ .alloc = alloc };
    defer comp.deinit();
    var pick: picker.Picker = .{ .alloc = alloc };
    defer pick.deinit();
    // The loop and its completion side. The agent owns the conversation; the
    // completer owns the session's consumed-text bookkeeping and points at
    // the model `bind` gives it. The driver only presents and feeds input.
    var completer: loop.Completer = .{
        .alloc = alloc,
        .eng = &open.eng,
        .effort = start_effort,
        .sampler = &sampler,
        .history = &open.history,
        .buffers = undefined,
        .cache = .{ .alloc = alloc, .budget = settings.cache.memory_bytes },
        // Session files are written under the root: a turn saved there can
        // be resumed.
        .save_turns = root_dir != null,
        .reserve = .{ .step = config.answer_reserve },
    };
    defer completer.deinit();
    // Declared after the engine and the completer, so its in-flight encode
    // is awaited before either is torn down.
    var ahead: ahead_mod.Ahead = .init(alloc, io);
    defer ahead.deinit();
    const scratch = try tools.scratchRoots(alloc, io, environ);
    defer tools.freeScratch(alloc, scratch);
    const needs_global = std.mem.eql(u8, settings.skills, loop.skills.setting_auto) or std.mem.eql(u8, settings.skills, loop.skills.setting_global);
    const global_skills = if (needs_global) try paths.globalSkillsPath(alloc, environ.get("HOME")) else null;
    defer if (global_skills) |dir| alloc.free(dir);
    var skill_catalog = try loop.skills.discover(alloc, io, .cwd(), .{
        .setting = settings.skills,
        .global_dir = global_skills,
        .ignore = settings.skills_ignore,
    });
    defer skill_catalog.deinit(alloc);
    var workspace: tools.Workspace = .{ .io = io, .dir = .cwd(), .root = cwd, .environ = environ, .scratch = scratch, .skills = &skill_catalog, .bash_timeout = settings.bash_timeout, .sandbox = settings.sandbox, .yolo = yolo };
    // The web tools exist only when the configuration opts in (`agent.web`).
    var web_service: ?web.Service = if (settings.web_url) |url| .init(alloc, io, url, web.user_agent) else null;
    defer if (web_service) |*service| service.deinit();
    if (web_service) |*service| {
        // Once, before the prompt is built: the tier is fixed for the session.
        try service.probe(alloc);
        workspace.web = service;
    }
    var agent: loop.Agent = undefined;
    var ui: Ui = .{ .alloc = alloc, .io = io, .environ = environ, .eng = &open.eng, .term = &term, .scr = &scr, .ed = &ed, .tr = &tr, .log = &log, .comp = &comp, .pick = &pick, .switching = switching, .th = th, .agent = &agent, .completer = &completer, .effort = start_effort, .overrides = settings.sampling, .profile = open.profile(), .tokens_seen = &open.history, .turn_started = std.Io.Clock.awake.now(io), .notify = terminal.notificationsEnabled(environ), .preview = tui.graphics.enabled(environ), .root_dir = root_dir, .cwd = cwd, .ahead = &ahead, .thread = std.Thread.getCurrentId(), .loras = loras, .jobs = .init(alloc, io) };
    defer ui.deinit();
    defer if (ui.lora_store) |*store| store.deinit();
    ed.probe = .{ .context = &ui, .call = Ui.dropProbe };
    // A polling tool reaches back into the driver while it runs, so keys are
    // read and the running call's spinner advances during a long `bash`.
    workspace.tick = .{ .context = &ui, .call = toolTick };
    // The observer carries both cancellation (`interrupt.check`, `Ctrl-C`) and
    // the progress beats the bar animates from.
    var trace: generate.Trace = .{
        .io = io,
        .directory = null,
        .started = std.Io.Clock.awake.now(io),
        .progress = .{ .context = &ui, .call = Ui.onProgress },
    };
    completer.observer = trace.observer();
    ui.trace = &trace;
    // The project's instructions file and the date are read once: the
    // prompt is primed into every session this process opens.
    var instructions = try loop.system_prompt.load(alloc, io, .cwd(), settings.instructions);
    defer if (instructions) |*ins| ins.deinit(alloc);
    const override: ?[]u8 = if (system_prompt_file) |path| try engine.readPrompt(alloc, io, null, path) else null;
    defer if (override) |text| alloc.free(text);
    var date: [20]u8 = undefined;
    agent = try loop.Agent.init(alloc, io, workspace, completer.model(), ui.events(), settings.max_steps, .{
        .root = cwd,
        .date = model.rfc3339(&date, std.Io.Timestamp.now(io, .real).toSeconds())[0..10],
        .instructions = instructions,
        .override = override,
        .platform = loop.system_prompt.platform_rule,
    });
    defer agent.deinit();
    agent.continue_hint = std.fmt.comptimePrint(" · Enter continues with {d} more, or type to steer", .{continue_steps});
    try bind(&ui, &open, &sampler, modelLabel(settings, &open.eng), settings.think);
    ui.skills = &skill_catalog;
    if (instructions) |ins| {
        const m = completer.model();
        ui.instructions_name = ins.name;
        ui.instructions_tokens = m.count(m.context, ins.text) catch 0;
    }
    if (skill_catalog.modelVisibleCount() > 0) {
        if (skill_catalog.formatIndex(alloc)) |index| {
            defer alloc.free(index);
            const m = completer.model();
            ui.skills_count = skill_catalog.modelVisibleCount();
            ui.skills_tokens = m.count(m.context, index) catch 0;
        } else |_| {}
    }
    {
        defer term.deinit();
        // Exit leaves the transcript and nothing else: the live region is
        // erased before the lease restores the terminal (defers run in
        // reverse, so this happens first).
        defer scr.finish() catch {};
        // Clear the visible screen (scrollback is kept) and put the header at
        // the top; the live region follows it and moves down as the
        // transcript grows, until it reaches the bottom.
        try scr.clear();
        {
            // The welcome: the wordmark when it fits, and what this session
            // runs with. Transcript, like everything above the region.
            var arena = std.heap.ArenaAllocator.init(alloc);
            defer arena.deinit();
            const a = arena.allocator();
            const named = settings.entry != null or catalog.find(settings.model) != null;
            const welcome = try tui.banner.rows(a, .{
                .version = version,
                .name = if (named) settings.model else null,
                .model = open.eng.name,
                .backend = @tagName(open.eng.backend),
                .kv = ui.kv_label,
                .profile = @tagName(open.profile()),
                .forced = open.eng.profile_forced,
                .ctx_size = settings.ctx_size,
                .effort = @tagName(ui.effort),
                .workspace = try tui.banner.shortened(a, cwd, environ.get("HOME")),
            }, term.size().columns, th);
            try scr.insertAbove(welcome);
        }
        primeSession(&ui);
        if (yolo) {
            ui.emit(.{ .notice = "  — YOLO mode active: OS sandbox, destructive-command guard, git discard guard, workspace jail, and env filter are OFF" }) catch {};
        }
        // A forced profile renders the pinned protocol onto a file whose own
        // template says something else: worth one line, every time.
        if (open.eng.profile_forced) {
            var note: [160]u8 = undefined;
            ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — prompt profile {s} forced: the file's chat template is not the pinned one", .{@tagName(open.profile())}) catch "  — prompt profile forced" }) catch {};
        }
        // `--resume <id>`: locate the session and replay it before the first
        // prompt. A missing id is a notice, not a startup failure. A bare
        // `--resume` opens the picker, as `/resume` does.
        if (resume_id) |id| {
            if (std.mem.eql(u8, id, resume_mod.pick)) {
                ui.keep_model = switching.model_given;
                ui.resumeCommand(alloc, null) catch |err| {
                    ui.status = @errorName(err);
                };
            } else {
                // A path needs no root; an id is resolved through the user root.
                const found = resume_mod.find(alloc, io, root_dir orelse "", cwd, id) catch null;
                if (found) |path| {
                    defer alloc.free(path);
                    performResume(&ui, alloc, io, path, root_dir, cwd, open.model_path, open.digest, &log) catch |err| {
                        ui.status = @errorName(err);
                    };
                } else if (std.mem.eql(u8, id, resume_mod.latest)) {
                    ui.emit(.{ .notice = "  — no session to continue in this workspace; starting a new one" }) catch {};
                } else {
                    var note: [128]u8 = undefined;
                    ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — no session {s} for this workspace", .{id}) catch "  — no such session" }) catch {};
                }
            }
        }
        while (!ui.quit) {
            syncAhead(&ui);
            try ui.draw();
            try ui.poll(100);
            // Everything below uses the engine, except a plain submit, whose
            // turn settles the encode with its own label (`loadMedia`).
            if (ui.ctx_request != null or ui.draft_request or ui.model_request != null or ui.new_session or ui.resume_request != null or ui.reprime_request or ui.quit) ahead.settle();
            if (ui.quit) break;
            if (ui.reprime_request) {
                ui.reprime_request = false;
                primeSession(&ui);
                continue;
            }
            if (ui.draft_request) {
                ui.draft_request = false;
                var drafted = open.settings;
                drafted.speculative = true;
                const path = try alloc.dupe(u8, open.model_path);
                defer alloc.free(path);
                switchModel(&ui, &open, &sampler, path, drafted, ui.effort) catch |err| {
                    if (!open.alive) return err;
                    ui.status = @errorName(err);
                    var note: [128]u8 = undefined;
                    ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — speculative decoding stays off: {s} (this model may have no drafter)", .{@errorName(err)}) catch "  — speculative decoding stays off" }) catch {};
                    continue;
                };
                ui.record(.{ .drafting = .{ .speculative = true, .draft_length = ui.draft_length } });
                ui.emit(.{ .notice = "  — speculative decoding on" }) catch {};
                continue;
            }
            if (ui.ctx_request) |newcap| {
                ui.ctx_request = null;
                // KV capacity is allocated at open time: the same file again.
                var resized = open.settings;
                resized.ctx_size = newcap;
                const path = try alloc.dupe(u8, open.model_path);
                defer alloc.free(path);
                switchModel(&ui, &open, &sampler, path, resized, ui.effort) catch |err| {
                    if (!open.alive) return err;
                    ui.status = @errorName(err);
                    var note: [128]u8 = undefined;
                    ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} opening a context of {d}; kept {d}", .{ @errorName(err), newcap, open.settings.ctx_size }) catch "  — context unchanged" }) catch {};
                };
                continue;
            }
            if (ui.model_request) |request| {
                ui.model_request = null;
                defer alloc.free(request.name);
                var chosen = ui.resolveModel(request.name);
                chosen.ctx_size = request.ctx_size;
                chosen.think = request.effort;
                const path = paths.modelPath(alloc, request.name, "", root_dir, switching.loaded.config.models) catch |err| {
                    ui.emit(.{ .notice = "  — cannot locate that model" }) catch {};
                    ui.status = @errorName(err);
                    continue;
                };
                defer alloc.free(path);
                switchModel(&ui, &open, &sampler, path, chosen, request.effort) catch |err| {
                    if (!open.alive) return err;
                    ui.status = @errorName(err);
                    var note: [160]u8 = undefined;
                    ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} opening {s}; back on {s}", .{ @errorName(err), request.name, ui.model_label }) catch "  — the model did not open" }) catch {};
                };
                continue;
            }
            if (ui.new_session) {
                ui.new_session = false;
                var fresh = newSessionLog(alloc, io, root_dir, cwd, open.model_path, open.digest, ui.effort, open.eng.model.session().capacity, runOf(ui.profile.samplingOptions(ui.effort, ui.overrides), ui.eng.model.drafter() != null and ui.completer.speculative.enabled, ui.draft_length)) catch null;
                if (fresh) |*value| {
                    log.deinit();
                    log = value.*;
                    ui.log = &log;
                    ui.log_failed = false;
                }
                continue;
            }
            // A `/resume` choice: replay the chosen session now that the
            // picker has named a path, then carry on in it.
            if (ui.resume_request) |path| {
                ui.resume_request = null;
                defer alloc.free(path);
                adoptSession(&ui, &open, &sampler, path, root_dir) catch |err| {
                    if (!open.alive) return err;
                    ui.status = @errorName(err);
                    var note: [160]u8 = undefined;
                    ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} opening the session's model; staying on {s}", .{ @errorName(err), ui.model_label }) catch "  — the session's model did not open" }) catch {};
                };
                performResume(&ui, alloc, io, path, root_dir, cwd, open.model_path, open.digest, &log) catch |err| {
                    ui.status = @errorName(err);
                    var note: [96]u8 = undefined;
                    ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s} resuming session", .{@errorName(err)}) catch "  — resume failed" }) catch {};
                };
                continue;
            }
            // A message typed while the last turn ran goes out first, without
            // a keystroke: that is what queuing it meant.
            if (ui.queued.items.len > 0 and !ui.submit) {
                try ed.insert(ui.queued.items);
                ui.queued.clearRetainingCapacity();
                ui.submit = true;
            }
            if (!ui.submit) continue;
            ui.submit = false;
            if (ed.isEmpty()) {
                if (ui.continuable and ui.agent.canProceed()) continueTurn(&ui, &sampler) catch |err| {
                    ui.agent.abortTurn();
                    ui.eng.model.reset();
                    ui.tokens_seen.reset();
                    ui.context_hold = null;
                    ui.completer.reset(.failure);
                    interrupt.clear();
                    ui.status = @errorName(err);
                    var note: [96]u8 = undefined;
                    ui.emit(.{ .notice = std.fmt.bufPrint(&note, "  — {s}", .{@errorName(err)}) catch "  — failed" }) catch {};
                    ui.emit(.{ .turn_end = .{ .stop = .failure } }) catch {};
                };
                continue;
            }
            ui.continuable = false;
            if (!std.unicode.utf8ValidateSlice(ed.text())) {
                ui.status = "invalid UTF-8 input";
                continue;
            }
            // A typed image or clip path (a drop on a terminal that does not
            // bracket pastes) is attached now, so the recorded prompt shows
            // the chip; a command's argument is the command's to read.
            if (commands.parse(ed.text()) == null) _ = ed.attachTypedMedia() catch 0;
            // The prompt outlives the editor's buffer: recall rewrites it.
            const user = try alloc.dupe(u8, ed.text());
            defer alloc.free(user);
            const wanted = try wantedMedia(alloc, &ed);
            defer freeWanted(alloc, wanted);
            ed.clear();
            try ed.remember(user);
            // A slash command is an instruction to the agent, not a turn: it
            // never reaches the model, and the loop starts over. A `!` line
            // is worth recalling like a prompt; a `/command` is not.
            const parsed = commands.parse(user);
            const shell = parsed != null and parsed.? == .command and parsed.?.command == .shell;
            if (history_path != null and (parsed == null or shell)) {
                var stamp: [20]u8 = undefined;
                const now = model.rfc3339(&stamp, std.Io.Timestamp.now(io, .real).toSeconds());
                // A history write is a convenience, never a reason to lose a turn.
                prompt_history.append(io, std.Io.Dir.cwd(), history_path.?, user, now) catch {};
            }
            const outcome = if (parsed) |command| runCommand(&ui, &sampler, command) else runPromptWithStagedSkill(&ui, &sampler, user, wanted);
            outcome catch |err| {
                ui.agent.abortTurn();
                ui.eng.model.reset();
                ui.tokens_seen.reset();
                ui.context_hold = null;
                ui.completer.reset(.failure);
                interrupt.clear();
                // The prompt is already in the transcript; say why nothing
                // followed it, and close the turn so the next one starts on
                // its own line. A full window says how full, and what to do.
                var note: [192]u8 = undefined;
                const text = if (err == error.ContextFull) blk: {
                    ui.status = "context full";
                    const overflow = ui.completer.overflow orelse loop.Overflow{ .needed = 0, .capacity = ui.eng.model.session().capacity };
                    break :blk std.fmt.bufPrint(&note, "  — context window full: the step needed {d} tokens (prompt plus output budget) of {d}; raise it with /model or Ctrl-W (or --ctx-size), or start over with /clear", .{ overflow.needed, overflow.capacity }) catch "  — context window full";
                } else blk: {
                    ui.status = @errorName(err);
                    break :blk std.fmt.bufPrint(&note, "  — {s}", .{@errorName(err)}) catch "  — failed";
                };
                ui.emit(.{ .notice = text }) catch {};
                ui.emit(.{ .turn_end = .{ .stop = .failure } }) catch {};
            };
        }
    }
}

/// The prefix being typed as the skill name in `/skill <prefix>`, or null
/// when the input is not completing `/skill`'s first argument.
fn skillCompletionQuery(text: []const u8, word: []const u8) ?[]const u8 {
    const trimmed = std.mem.trimStart(u8, text, " \t");
    if (!std.mem.startsWith(u8, trimmed, "/skill ")) return null;
    const after = std.mem.trimStart(u8, trimmed["/skill ".len..], " \t");
    // Only complete the skill name itself, not words of a prompt after it.
    if (std.mem.indexOfAny(u8, after, " \t\n") != null) return null;
    return if (after.len == 0) "" else word;
}

/// Whether an `@path` list has nothing left to offer: its one candidate is a
/// file and the word already names it. A directory stays open to walk into,
/// and a command list stays open to show its summary.
fn completionSettled(kind: @FieldType(Ui, "comp_kind"), word: []const u8, items: []const choice.Item) bool {
    if (kind != .path or items.len != 1) return false;
    const label = items[0].label;
    return !std.mem.endsWith(u8, label, "/") and std.mem.eql(u8, label, word);
}

test "skillCompletionQuery completes only the skill name after /skill" {
    try std.testing.expectEqualStrings("", skillCompletionQuery("/skill ", "").?);
    try std.testing.expectEqualStrings("tr", skillCompletionQuery("/skill tr", "tr").?);
    try std.testing.expect(skillCompletionQuery("/skill tracker check", "check") == null);
    try std.testing.expect(skillCompletionQuery("/model qwen", "qwen") == null);
}

test "an @path list closes on its one file, and stays open for a directory" {
    const file = [_]choice.Item{.{ .label = "@notes.md" }};
    try std.testing.expect(completionSettled(.path, "@notes.md", &file));
    // Still being typed: the candidate is offered.
    try std.testing.expect(!completionSettled(.path, "@no", &file));
    const dir = [_]choice.Item{.{ .label = "@src/" }};
    try std.testing.expect(!completionSettled(.path, "@src/", &dir));
    const two = [_]choice.Item{ .{ .label = "@notes.md" }, .{ .label = "@notes/notes.md" } };
    try std.testing.expect(!completionSettled(.path, "@notes.md", &two));
    const cmd = [_]choice.Item{.{ .label = "/help", .detail = "list the commands" }};
    try std.testing.expect(!completionSettled(.command, "/help", &cmd));
}

test "Ctrl-O names the view, and says when it starts with the next turn" {
    try std.testing.expectEqualStrings("tools: folded", toolsStatus(.folded, true));
    try std.testing.expectEqualStrings("tools: folded · from the next turn", toolsStatus(.folded, false));
    try std.testing.expectEqualStrings("tools: output · from the next turn", toolsStatus(.output, false));
    try std.testing.expectEqualStrings("tools: summary", toolsStatus(.summary, true));
}

test "increment is the unseen suffix, or null when the conversation must replay" {
    try std.testing.expectEqualStrings("<|im_end|>\n<|im_start|>user\nmore", loop.increment("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nanswer", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nanswer<|im_end|>\n<|im_start|>user\nmore").?);
    try std.testing.expectEqualStrings("whole", loop.increment("", "whole").?);
    try std.testing.expect(loop.increment("system A", "system B") == null);
}

test "the live row names the step's phase, each timed from its own start" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gl = (tui.theme.Theme{ .kind = .plain }).glyphs();
    // Prefill: the prompt on the first step, results on every later one,
    // with the step's own counts once its first beat arrived.
    try std.testing.expectEqualStrings("⠙ reading the prompt… 3s", try readingLabel(a, gl, "⠙", .{ .first_step = true, .seconds = 3.9 }));
    try std.testing.expectEqualStrings("⠙ reading results… 1.2k/2.3k · 18s", try readingLabel(a, gl, "⠙", .{ .first_step = false, .position = 1234, .target = 2310, .seconds = 18.2 }));
    try std.testing.expectEqualStrings("⠙ reading results… 256/2.3k · 0s", try readingLabel(a, gl, "⠙", .{ .first_step = false, .position = 256, .target = 2310, .seconds = 0.4 }));
    try std.testing.expectEqualStrings("⠙ reading results… 512/512 · 1s", try readingLabel(a, gl, "⠙", .{ .first_step = false, .position = 600, .target = 512, .seconds = 1 }));
    const replayed = try readingLabel(a, gl, "⠙", .{ .first_step = false, .replay = "rewrite", .position = 1500, .target = 4000, .seconds = 9 });
    try std.testing.expect(std.mem.startsWith(u8, replayed, "⠙ re-reading the conversation ("));
    try std.testing.expect(std.mem.endsWith(u8, replayed, "1.5k/4.0k · 9s"));
    // Reasoning: the seconds since its first token, the fold hint after.
    try std.testing.expectEqualStrings("⠙ thinking… 6s (Tab to unfold)", try thinkingLabel(a, gl, "⠙", false, 6.7));
    try std.testing.expectEqualStrings("⠙ thinking… 0s (Tab to fold)", try thinkingLabel(a, gl, "⠙", true, 0.2));
}

// The `agent` package runs its own tests; only the files still here are listed.
test {
    _ = tui;
    _ = commands;
    _ = resume_replay;
}

test "the editor holds the loop's attachment bounds" {
    try std.testing.expectEqual(loop.max_images, editor.max_images);
    try std.testing.expectEqual(loop.max_clips, editor.max_clips);
}

test "the configuration's theme names are the terminal's" {
    const app_names = @typeInfo(@import("app").theme.Name).@"enum".field_names;
    const term_names = @typeInfo(theme.Name).@"enum".field_names;
    try std.testing.expectEqual(app_names.len, term_names.len);
    inline for (app_names) |n| _ = @field(theme.Name, n);
    try std.testing.expectEqual(@import("app").theme.default_name, switch (theme.default_name) {
        inline else => |t| @field(@import("app").theme.Name, @tagName(t)),
    });
}
