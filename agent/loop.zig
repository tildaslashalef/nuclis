//! The agent loop: a turn is a sequence of steps, and a step is one completion
//! request followed by the sequential execution of every tool call in the
//! response (docs/spec.md § The loop).
//!
//! ```
//! user message ──▶ render + complete ──▶ decoded calls
//!                        ▲                    │
//!                        └── tool results ◀───┘  (until no calls, budget, or cancel)
//! ```
//!
//! The loop owns the application's side of the conversation: the system
//! instructions, the message history, the step budget, and the correlation ids
//! that match a result back to its call. It owns no model syntax — the profile
//! renders the tool definitions and native history and decodes generated calls
//! into typed `events.ToolCall`s — no terminal (the `Events` sink does), and no
//! I/O beyond what the injected `Model` performs. Each call the profile
//! decodes becomes a host id, an assistant history message carrying the
//! `tool_calls`, and one `.tool` result message per call.
//!
//! Two seams make this testable without a model or a terminal:
//!
//! - `Model` is the completion side. `Completer` (`../completer.zig`) implements it over
//!   `inference.engine.complete`, keeping the incremental-prefill bookkeeping;
//!   a test supplies a stub that answers from a script.
//! - `Events` is the presentation/session side. The loop sends terminal events
//!   for display and `Record`s for the session file.
const std = @import("std");
const inference = @import("inference");
const engine = @import("app").engine;
const event_mod = @import("event.zig");
const tools = @import("tools/root.zig");
const handoff_mod = @import("handoff.zig");
const peek_mod = @import("peek.zig");
const values = @import("text.zig");
const web = @import("app").web;
const interrupt = @import("app").interrupt;
const config = @import("app").config;
const completer = @import("app").completer;
pub const cache = completer.cache;
pub const Completer = completer.Completer;
pub const Model = completer.Model;
pub const Reply = completer.Reply;
pub const Replay = completer.Replay;
pub const Image = completer.Media;
/// Images one user turn may attach; the prompt editor holds the same bound.
pub const max_images = 8;
/// Audio clips one user turn may attach; the prompt editor holds the same bound.
pub const max_clips = 8;
pub const freeImages = completer.freeImages;
pub const Overflow = completer.Overflow;
pub const Window = completer.Window;
pub const increment = completer.increment;
pub const skills = @import("skills.zig");
pub const system_prompt = @import("system_prompt.zig");

const Allocator = std.mem.Allocator;
const Profile = inference.profiles;
const Event = event_mod.Event;

/// Model completions allowed in one turn before the loop stops, unless the
/// driver passes its own (`agent.max_steps`, `--max-steps`). A host bound,
/// never model-supplied (docs/spec.md § The loop).
pub const budget_default: usize = 16;
/// Consecutive steps of only dropped calls that end the turn: the model was
/// told once why its call failed and wrote another that failed too.
const max_cut_streak = 2;
/// Consecutive steps whose every call repeated an earlier failing call: the
/// model was nudged on the second failure and repeated it a third time.
const max_repeat_fail_streak = 2;

/// User turns kept in one conversation, mirroring the surface's own limit.
pub const max_turns: usize = 256;

/// Where a finished turn stopped.
pub const Stop = enum { done, budget, cancelled };

/// One terminal-event and session-record sink. `send` is the transcript;
/// `record` is the append-only session file, kept separate because an entry is
/// not an event (one turn records one assistant entry and many deltas).
pub const Events = struct {
    context: *anyopaque,
    send: *const fn (*anyopaque, Event) anyerror!void,
    record: *const fn (*anyopaque, Record) anyerror!void,
};

/// One session entry, in the shape the drivers map onto `session.Entry`.
pub const Record = union(enum) {
    user: UserRecord,
    assistant: Step,
    tool_result: Result,
    /// The model's view of the conversation shrank to fit the window.
    compaction: Compaction,
    /// A call the profile dropped, answered by the substitute call `call`.
    cut: CutRecord,
    /// The conversation was replaced by one hand-off message, `text`.
    handoff: struct { text: []const u8 },
    /// The system block the conversation is rendered under, before its
    /// first user message: a resume renders the same one.
    system: struct { text: []const u8 },
};

/// Compaction reasons beyond the turn and result cuts, which a resume
/// replays: every step before `first_kept` lost its reasoning, or had its
/// write and edit arguments shortened (`handoff.argumentStub`).
pub const reasoning_dropped = "reasoning_dropped";
pub const arguments_stubbed = "arguments_stubbed";

/// What the session keeps of a dropped call, to diagnose it later. Borrows.
pub const CutRecord = struct {
    call: u32,
    name: []const u8,
    reason: []const u8,
    at: usize,
    bytes: usize,
    head: []const u8,
    tail: []const u8,
};

/// A user message and the images and clips attached to it (images first),
/// for the session file.
pub const UserRecord = struct { text: []const u8, images: []const Image = &.{} };

pub const Compaction = struct {
    /// History index of the first item kept as it was.
    first_kept: usize,
    /// `context_full` for a dropped earlier turn (`[0, first_kept)` goes),
    /// `results_elided` for tool results of the turn in progress before
    /// `first_kept` replaced by stubs, `turn_aborted` for a failed turn
    /// (`[first_kept, end)` goes). `resume.conversation` replays them.
    reason: []const u8,
};

/// One completed assistant step. All slices borrow only for the call.
pub const Step = struct {
    thinking: []const u8,
    answer: []const u8,
    /// The calls the profile decoded, with their host correlation ids. Empty
    /// on a cancelled step: recording calls without the results that answer
    /// them would produce a session that cannot be loaded again.
    calls: []const Profile.ToolCall = &.{},
    stop: engine.StopReason,
    prompt_tokens: usize = 0,
    generated: usize = 0,
    prefill_seconds: f64 = 0,
    decode_seconds: f64 = 0,
    /// From the step's start to the end of its reasoning; 0 when it had none.
    thinking_seconds: f64 = 0,
    /// Set when the step could not continue the session where it stood.
    replay: ?Replay = null,
    /// The engine closed the reasoning at the budget.
    reasoning_cut: bool = false,
    reasoning_tokens: usize = 0,
    /// Set on a turn's last step when its state was saved for a resume.
    boundary: ?cache.Boundary = null,
    /// Prompt tokens the session already held, the reason it kept no more,
    /// and the tokens it held but could not keep (`completer.Reply`).
    reused_tokens: usize = 0,
    reuse: completer.Reuse = .first,
    lost_tokens: usize = 0,
    /// The step's wall time from building its messages to the reply,
    /// compaction retries included; prefill and decode are inside it.
    run_seconds: f64 = 0,
    /// From the first prompt step to the first sampled token.
    first_token_seconds: f64 = 0,
    /// Speculative verify batches, drafts proposed and accepted.
    verify_batches: usize = 0,
    drafted: usize = 0,
    accepted: usize = 0,
};

/// One executed tool call and its typed result.
pub const Result = struct {
    call: u32,
    name: []const u8,
    text: []const u8,
    truncated: bool = false,
    is_error: bool = false,
    /// Stopped or kept from running by the user's cancel; also `is_error`.
    cancelled: bool = false,
    /// The transcript's detail row, kept so a resumed session shows it.
    summary: []const u8 = "",
    /// The tool's own wall time.
    seconds: f64 = 0,
    /// A command's exit status, for the transcript's output view.
    exit_code: ?u8 = null,
};

/// Tokens one tool result may occupy: a share of the prompt ceiling
/// (`Window.ceiling`, the window less the step's reserve), never below
/// `min_result_budget`. The tools' own byte and line limits stay as absolute
/// ceilings; this is the bound that scales with the room a prompt has.
pub fn resultBudget(ceiling: usize) usize {
    return @max(ceiling / 6, min_result_budget);
}
pub const min_result_budget: usize = 256;

/// Where compaction stops, as a percentage of the prompt ceiling: low enough
/// that the steps after it do not compact and replay again at once; 50
/// replayed less than 75, and 30 or 25 gained nothing on the task list
/// (docs/app/agent-surface.md § The loop).
pub const low_water_percent: usize = 50;

/// Largest post-cut prompt (tokens) worth re-prefilling verbatim after cheap
/// cuts mutate Turn 1. On 32k–64k windows `target <= max_replay_tokens`, so
/// cheap cuts still run first; on 128k–256k windows where surviving tokens
/// after `dropReasoning` + `stubArguments` still exceed `max_replay_tokens`,
/// `compact` goes straight to `handoff()` instead of forcing a multi-minute
/// full KV re-prefill.
pub const max_replay_tokens: usize = 32_768;

/// One history message, owned by the loop. `reasoning` is empty except on an
/// assistant step. `tool_calls` are the calls the assistant requested (with
/// host ids assigned), and `tool_call_id` marks a `.tool` result.
/// Body bytes past which a dropped call's result also suggests writing in
/// parts: one call that size is many chances for the syntax to break.
const large_call_bytes = 4096;

/// A call the profile dropped this step. Owned strings.
const CutCall = struct {
    /// Its substitute's place in the step's calls.
    index: usize = 0,
    name: []u8 = &.{},
    hint: []u8 = &.{},
    message: []u8 = &.{},
    reason: inference.events.CutReason,
    at: usize,
    bytes: usize,
    head: []u8 = &.{},
    tail: []u8 = &.{},

    fn deinit(self: CutCall, alloc: Allocator) void {
        alloc.free(self.name);
        alloc.free(self.hint);
        alloc.free(self.message);
        alloc.free(self.head);
        alloc.free(self.tail);
    }
};

const Item = struct {
    role: Profile.Role,
    content: []u8,
    reasoning: []u8,
    tool_calls: []Profile.ToolCall = &.{},
    tool_call_id: ?u32 = null,
    /// Attached images then clips (user messages only), owned, with the
    /// images' grids and the clips' rows as the profile renders them.
    images: []Image = &.{},
    refs: []Profile.ImageRef = &.{},
    clips: []Profile.AudioRef = &.{},
};

/// The profile's view of a message's media, which are sorted images first:
/// the images' grids and the clips' rows. Caller owns both.
fn mediaRefs(alloc: Allocator, media: []const Image) !struct { []Profile.ImageRef, []Profile.AudioRef } {
    var images: usize = 0;
    for (media) |m| images += @intFromBool(m.kind == .image);
    const refs = try alloc.alloc(Profile.ImageRef, images);
    errdefer alloc.free(refs);
    const clips = try alloc.alloc(Profile.AudioRef, media.len - images);
    for (media[0..images], refs) |m, *r| r.* = m.ref();
    for (media[images..], clips) |m, *r| r.* = m.audioRef();
    return .{ refs, clips };
}

/// Images before clips, each kind in attachment order: the order a profile
/// renders a message's spans in, which the completer pairs media with.
fn imagesFirst(_: void, a: Image, b: Image) bool {
    return a.kind == .image and b.kind == .audio;
}

pub const Agent = struct {
    alloc: Allocator,
    io: std.Io,
    workspace: tools.Workspace,
    model: Model,
    events: Events,
    /// The leading system message: `fresh_system`, or a resumed session's
    /// own (`adoptSystem`), so a resume renders what the session was cached
    /// under. The profile renders the tool definitions into this block; the
    /// loop never spells the wire format.
    system: []const u8,
    /// `system_prompt.build`'s text, built once at init; owned.
    fresh_system: []u8,
    /// A resumed session's recorded system block, when it differs; owned.
    adopted_system: ?[]u8 = null,
    /// Whether the session file already holds the system block in use.
    system_recorded: bool = false,
    /// The definitions handed to the profile, in registry order. Built once;
    /// the names, descriptions, and schemas borrow the static registry.
    tool_defs: []Profile.ToolDefinition,
    history: std.ArrayList(Item) = .empty,
    budget: usize,
    /// Tokens one tool result may occupy before the loop cuts it
    /// (`resultBudget`), set from the model's window at every step.
    result_budget: usize = resultBudget(8192),
    next_id: u32 = 1,
    /// Model completions completed in the turn in progress; the status bar
    /// shows it against `turn_budget`. Reset at the start of every turn.
    steps_done: usize = 0,
    /// The turn in progress's budget: `budget`, raised by `proceed`.
    turn_budget: usize = 0,
    /// `steps_done` when the current run began: 0 for a turn, the steps
    /// already taken for a continuation, whose summary counts its own.
    run_from: usize = 0,
    /// The notice a budget stop shows after "step budget reached": the
    /// driver's way to continue (the TUI's Enter), empty for none.
    continue_hint: []const u8 = "",
    max_turns: usize = max_turns,
    /// Where the turn in progress begins in `history`; only earlier items may
    /// be dropped by compaction.
    turn_start: usize = 0,
    /// Set from the start of a turn until it returns: only then has
    /// `abortTurn` a turn to drop.
    in_turn: bool = false,
    /// The turn's line-addressed reads, so a repeat of an unchanged range is
    /// answered with a pointer to the result still in the context. Cleared
    /// with every turn.
    reads: std.ArrayList(Read) = .empty,
    /// What the turn in progress lost to the window, for the row under its
    /// answer: results cut to `result_budget`, and what compaction cut.
    turn_clipped: usize = 0,
    turn_cuts: Cuts = .{},

    thinking: std.Io.Writer.Allocating,
    /// The answer content of the step, calls excluded: what the user read and
    /// what the model consumed next time (the calls are rendered separately).
    answer: std.Io.Writer.Allocating,
    /// Calls the profile decoded during this step, in emission order. Owned;
    /// cleared at the start of each step.
    calls: std.ArrayList(Profile.ToolCall) = .empty,
    /// Calls the profile dropped this step, each answered by a substitute
    /// call whose error result says why. Owned; cleared with `calls`.
    cut_calls: std.ArrayList(CutCall) = .empty,
    /// Consecutive steps whose only output was dropped calls.
    cut_streak: usize = 0,
    /// Fingerprints (`callFingerprint`) of failed calls in the turn in progress,
    /// cleared when a file mutation succeeds or a new turn begins.
    failed_calls: std.ArrayList(u64) = .empty,
    /// Consecutive steps where every call repeated an earlier failed call.
    repeat_fail_streak: usize = 0,
    thinking_open: bool = false,
    thinking_ended: bool = false,
    /// Seconds the step's reasoning took, once it ended.
    thinking_seconds: f64 = 0,
    turn_started: std.Io.Timestamp,
    /// The step's first reasoning token: its reasoning is timed from here,
    /// so neither the tool runs before the step nor its prefill count.
    thinking_started: std.Io.Timestamp,

    agg_prompt_tokens: usize = 0,
    agg_generated: usize = 0,
    agg_prefill_seconds: f64 = 0,
    agg_decode_seconds: f64 = 0,
    agg_tool_seconds: f64 = 0,
    agg_speculative_steps: usize = 0,
    agg_accepted_drafts: usize = 0,
    /// The turn's first replay, and the prompt tokens its steps prefilled.
    agg_replay: ?Replay = null,
    agg_replay_prefilled: usize = 0,
    /// The rendered conversation's tokens at the last step's start, cancelled
    /// steps included: what the context holds once a cancel has reset the
    /// session, until the next step replays it. 0 before any step.
    rendered_tokens: usize = 0,
    /// The last completed step's stop, so a turn that ended because its
    /// step ran out of output budget says so.
    last_stop: inference.engine.StopReason = .eos,
    /// True after a successful file mutation until a passing `bash` command
    /// runs in the same turn.
    dirty_since_check: bool = false,
    /// Compaction or hand-off passes announced during the current turn.
    turn_compactions: usize = 0,

    /// Reusable `Profile.Message` scratch for one step.
    messages: std.ArrayList(Profile.Message) = .empty,
    /// The rendered messages' images in order, borrowed from the history,
    /// rebuilt with `messages`.
    image_scratch: std.ArrayList(Image) = .empty,
    /// Messages typed during the turn, delivered as user messages before
    /// the next model step (`deliverSteering`). Owned; what the turn did
    /// not deliver is the driver's to take back (`takeSteering`).
    steering: std.ArrayList([]u8) = .empty,
    /// Set when the step in progress was interrupted to deliver steering
    /// (reasoning only, no answer or call yet); the driver clears it when
    /// the user cancels, so a real Ctrl-C still ends the turn.
    steer_break: bool = false,
    /// Set when a streaming `bash` call is detected writing a workspace file
    /// mid-generation (`authoredWrite`) and interrupted early so the model
    /// does not spend minutes emitting a heredoc that will be refused.
    bash_write_abort: ?BashWriteAbort = null,

    /// What the hand-off ledger reads (`handoff.Ledger`), kept across cuts
    /// and hand-offs: every request, the answer the user last replied to,
    /// the files written, and the last failing command's end. Owned.
    asks: std.ArrayList([]u8) = .empty,
    agreed: []u8 = &.{},
    /// The turn's own request, kept apart from the history, which a
    /// hand-off replaces: a second hand-off repeats this, not the first's text.
    request: []u8 = &.{},
    touched: std.ArrayList(Touched) = .empty,
    failing: []u8 = &.{},
    /// Whether a full window hands off before it drops turns; off in the
    /// tests that drive the fallback order.
    handoff_enabled: bool = true,

    /// Steered messages a turn holds at once; a host constant.
    pub const max_steering: usize = 4;

    pub fn init(alloc: Allocator, io: std.Io, workspace: tools.Workspace, model: Model, events: Events, budget: usize, prompt: system_prompt.Options) !Agent {
        var agent: Agent = .{
            .alloc = alloc,
            .io = io,
            .workspace = workspace,
            .model = model,
            .events = events,
            .system = undefined,
            .fresh_system = undefined,
            .tool_defs = undefined,
            .budget = budget,
            .thinking = .init(alloc),
            .answer = .init(alloc),
            .turn_started = std.Io.Clock.awake.now(io),
            .thinking_started = std.Io.Clock.awake.now(io),
        };
        errdefer agent.thinking.deinit();
        errdefer agent.answer.deinit();
        // The workspace decides whether the optional web and skill tools exist;
        // the prompt's guidelines and the definitions follow it, so they cannot
        // disagree.
        var options = prompt;
        options.web = workspace.webTier();
        options.skills = workspace.skills;
        agent.fresh_system = try system_prompt.build(alloc, options);
        agent.system = agent.fresh_system;
        errdefer alloc.free(agent.fresh_system);
        agent.tool_defs = try toolDefs(alloc, workspace.offeredTools());
        return agent;
    }

    pub fn deinit(self: *Agent) void {
        self.alloc.free(self.fresh_system);
        if (self.adopted_system) |text| self.alloc.free(text);
        self.alloc.free(self.tool_defs);
        self.clearHistory();
        self.history.deinit(self.alloc);
        self.messages.deinit(self.alloc);
        self.image_scratch.deinit(self.alloc);
        self.clearCalls();
        self.calls.deinit(self.alloc);
        self.cut_calls.deinit(self.alloc);
        self.clearReads();
        self.reads.deinit(self.alloc);
        self.failed_calls.deinit(self.alloc);
        self.clearLedger();
        self.asks.deinit(self.alloc);
        self.touched.deinit(self.alloc);
        for (self.steering.items) |text| self.alloc.free(text);
        self.steering.deinit(self.alloc);
        if (self.bash_write_abort) |*abort| abort.deinit(self.alloc);
        self.thinking.deinit();
        self.answer.deinit();
        self.* = undefined;
    }

    /// Keeps `text` for delivery before the next model step of the turn in
    /// progress. `TooManySteered` past `max_steering`.
    pub fn steer(self: *Agent, text: []const u8) !void {
        if (self.steering.items.len >= max_steering) return error.TooManySteered;
        const owned = try self.alloc.dupe(u8, text);
        errdefer self.alloc.free(owned);
        try self.steering.append(self.alloc, owned);
    }

    /// The driver's Ctrl-C: a steering break in flight becomes a real
    /// cancellation, so the turn ends instead of restarting its step.
    pub fn userCancelled(self: *Agent) void {
        self.steer_break = false;
    }

    pub fn pendingSteering(self: *const Agent) usize {
        return self.steering.items.len;
    }

    /// The steered messages the turn ended without delivering, in order;
    /// the caller owns the slice and its strings.
    pub fn takeSteering(self: *Agent) Allocator.Error![][]u8 {
        return self.steering.toOwnedSlice(self.alloc);
    }

    /// Appends every pending steered message as a user message, shown and
    /// recorded where the model sees it: after the step's tool results.
    fn deliverSteering(self: *Agent) !void {
        for (self.steering.items) |text| {
            try self.appendItem(.user, text, "", &.{}, null, &.{});
            try self.events.send(self.events.context, .{ .user = text });
            try self.events.record(self.events.context, .{ .user = .{ .text = text } });
        }
        for (self.steering.items) |text| self.alloc.free(text);
        self.steering.clearRetainingCapacity();
    }

    /// Forgets the conversation but keeps the engine usable as it is: the next
    /// turn replays from the fresh session the model already reset.
    pub fn resetConversation(self: *Agent) void {
        _ = self.adoptSystem(null) catch unreachable;
        self.clearHistory();
        self.clearLedger();
        self.turn_start = 0;
        self.in_turn = false;
        self.rendered_tokens = 0;
        self.clearCalls();
        self.clearReads();
    }

    /// Renders a resumed session under its recorded system block `text`, the
    /// one its cached turns were saved under, when it differs from the fresh
    /// one only in its date or skills index (`system_prompt.sameBut`): the
    /// tools, workspace, project instructions, and prompt are this process's.
    /// Null (none recorded, or a new conversation), or a block that differs in
    /// more (including new or edited instructions), renders the fresh one,
    /// recorded at the next turn. Whether `text` was kept over a different
    /// fresh block.
    pub fn adoptSystem(self: *Agent, text: ?[]const u8) Allocator.Error!bool {
        const same = if (text) |t| std.mem.eql(u8, t, self.fresh_system) else false;
        const keep = if (text) |t| !same and system_prompt.sameBut(t, self.fresh_system) else false;
        const kept: ?[]u8 = if (keep) try self.alloc.dupe(u8, text.?) else null;
        if (self.adopted_system) |old| self.alloc.free(old);
        self.adopted_system = kept;
        self.system = kept orelse self.fresh_system;
        self.system_recorded = same or keep;
        return keep;
    }

    /// Rebuilds the conversation from a stored one (`/resume`, `--resume`), so
    /// a resumed session continues instead of starting over. Messages are
    /// appended in order and the host correlation ids continue past the
    /// highest restored one. The caller has already reset the engine session:
    /// this is a replay, never a state restore.
    /// `images[i]`, when present, are the attachments of `messages[i]` (owned
    /// from here on, even on failure); the messages' own refs are ignored.
    /// Takes every slice of `images`, whatever happens; the outer slice stays the caller's.
    pub fn restore(self: *Agent, messages: []const Profile.Message, images: []const []Image) !void {
        var highest: u32 = 0;
        for (messages, 0..) |message, i| {
            // `appendItem` frees its own on failure; the later ones are freed here.
            errdefer for (images[@min(i + 1, images.len)..]) |rest| freeImages(self.alloc, rest);
            try self.appendItem(message.role, message.content, message.reasoning_content, message.tool_calls, message.tool_call_id, if (i < images.len) images[i] else &.{});
            for (message.tool_calls) |call| highest = @max(highest, call.id);
            if (message.tool_call_id) |id| highest = @max(highest, id);
        }
        self.next_id = @max(self.next_id, highest + 1);
        self.turn_start = self.history.items.len;
        self.clearReads();
    }

    /// Images and clips a re-encode left out of the model's view.
    pub const Dropped = struct { images: usize = 0, clips: usize = 0 };

    /// Encodes every attached image and clip again through `model`'s
    /// encoders: after a model switch the old rows mean nothing to the new
    /// model. One that fails (no projector, a model that does not hear, a
    /// moved file) leaves the model's view, its marker text staying.
    pub fn reencodeMedia(self: *Agent) Allocator.Error!Dropped {
        var dropped: Dropped = .{};
        for (self.history.items) |*item| {
            if (item.images.len == 0) continue;
            // Encode first, commit after: a failed allocation leaves the
            // item as it was.
            const fresh = try self.alloc.alloc(?Encoded, item.images.len);
            defer self.alloc.free(fresh);
            var kept: usize = 0;
            for (item.images, fresh) |image, *f| {
                f.* = self.encodeAgain(image.kind, image.path) catch null;
                if (f.* != null) kept += 1;
            }
            const images = self.alloc.alloc(Image, kept) catch |err| return discard(self.alloc, fresh, err);
            var at: usize = 0;
            for (item.images, fresh) |image, f| {
                const encoded = f orelse continue;
                images[at] = .{ .kind = image.kind, .path = image.path, .bytes = image.bytes, .digest = encoded.digest, .prepared = encoded.prepared };
                at += 1;
            }
            const refs, const clips = mediaRefs(self.alloc, images) catch |err| {
                self.alloc.free(images);
                return discard(self.alloc, fresh, err);
            };
            for (item.images, fresh) |*image, f| {
                if (f != null) {
                    self.alloc.free(image.prepared.features);
                } else {
                    switch (image.kind) {
                        .image => dropped.images += 1,
                        .audio => dropped.clips += 1,
                    }
                    image.deinit(self.alloc);
                }
            }
            self.alloc.free(item.images);
            self.alloc.free(item.refs);
            self.alloc.free(item.clips);
            item.images = images;
            item.refs = refs;
            item.clips = clips;
        }
        return dropped;
    }

    fn discard(alloc: Allocator, fresh: []const ?Encoded, err: Allocator.Error) Allocator.Error {
        for (fresh) |f| if (f) |encoded| alloc.free(encoded.prepared.features);
        return err;
    }

    const Encoded = struct { prepared: inference.engine.PreparedImage, digest: [32]u8 };

    fn encodeAgain(self: *Agent, kind: Image.Kind, path: []const u8) !Encoded {
        const bytes = switch (kind) {
            .image => try engine.readImage(self.alloc, self.io, path),
            .audio => try std.Io.Dir.cwd().readFileAlloc(self.io, path, self.alloc, .limited(inference.media.audio.max_bytes)),
        };
        defer self.alloc.free(bytes);
        const prepared = switch (kind) {
            .image => try self.model.encode_image(self.model.context, self.alloc, bytes),
            .audio => try self.model.encode_audio(self.model.context, self.alloc, bytes),
        };
        return .{ .prepared = prepared, .digest = completer.digestOf(bytes) };
    }

    /// Whether any message carries an attachment of `kind`.
    pub fn holds(self: *const Agent, kind: Image.Kind) bool {
        for (self.history.items) |item| for (item.images) |image| if (image.kind == kind) return true;
        return false;
    }

    /// The last assistant message with any answer text, for the clipboard;
    /// null before the first answer.
    pub fn lastAnswer(self: *const Agent) ?[]const u8 {
        var i = self.history.items.len;
        while (i > 0) : (i -= 1) {
            const item = self.history.items[i - 1];
            if (item.role == .assistant and item.content.len > 0) return item.content;
        }
        return null;
    }

    /// The answer text the last turn ended on: its final message when that is
    /// the model's and has text, else null (a turn stopped on a tool call).
    pub fn turnAnswer(self: *const Agent) ?[]const u8 {
        if (self.history.items.len <= self.turn_start) return null;
        const last = self.history.items[self.history.items.len - 1];
        if (last.role != .assistant or last.content.len == 0) return null;
        return last.content;
    }

    /// Drops the turn in progress after a failure, leaving the earlier
    /// conversation intact. The driver has already shown the prompt; the model
    /// never saw a completed answer, so nothing of it is kept, and the session
    /// records the cut so a resume leaves it out too. Does nothing when no
    /// turn is in progress (a failed command).
    pub fn abortTurn(self: *Agent) void {
        if (!self.in_turn) return;
        self.in_turn = false;
        for (self.history.items[self.turn_start..]) |item| self.freeItem(item);
        self.history.shrinkRetainingCapacity(self.turn_start);
        // The driver's recorder reports its own failure; an abort has none of its own.
        self.events.record(self.events.context, .{ .compaction = .{ .first_kept = self.turn_start, .reason = "turn_aborted" } }) catch {};
    }

    /// Runs one user turn to a stop. Emits the user event and every step's
    /// events; the caller only has to present them and handle the stop.
    /// `images` are the message's attachments, owned by the agent from here
    /// on, even when the turn fails.
    pub fn turn(self: *Agent, user: []const u8, images: []Image) !Stop {
        self.turn_start = self.history.items.len;
        self.clearReads();
        // The metered searches are allowed per turn.
        if (self.workspace.web) |service| service.beginTurn();
        if (self.turnCount() >= self.max_turns) {
            freeImages(self.alloc, images);
            return error.ConversationLimit;
        }
        self.noteAsk(user) catch |err| {
            freeImages(self.alloc, images);
            return err;
        };
        try self.appendItem(.user, user, "", &.{}, null, images);
        try self.events.send(self.events.context, .{ .user = user });
        if (!self.system_recorded) {
            try self.events.record(self.events.context, .{ .system = .{ .text = self.system } });
            self.system_recorded = true;
        }
        try self.events.record(self.events.context, .{ .user = .{ .text = user, .images = images } });

        self.turn_started = std.Io.Clock.awake.now(self.io);
        self.steps_done = 0;
        self.agg_prompt_tokens = 0;
        self.agg_generated = 0;
        self.agg_prefill_seconds = 0;
        self.agg_decode_seconds = 0;
        self.agg_tool_seconds = 0;
        self.agg_speculative_steps = 0;
        self.agg_accepted_drafts = 0;
        self.agg_replay = null;
        self.agg_replay_prefilled = 0;
        self.turn_clipped = 0;
        self.turn_cuts = .{};
        self.dirty_since_check = false;
        self.turn_compactions = 0;

        self.turn_budget = self.budget;
        self.run_from = 0;
        self.in_turn = true;
        try self.handOffIfNearFull();
        const stop = try self.steps();
        try self.emitTurnEnd(stop);
        self.in_turn = false;
        return stop;
    }

    /// Continues the turn that stopped at its step budget with `extra` more
    /// steps, adding no message: its last tool results are the next step's
    /// input. The turn's aggregates carry on, so its end row covers both
    /// parts. `error.NothingToContinue` when the conversation does not end
    /// in tool results (a new turn, a resume, or a cleared session).
    pub fn proceed(self: *Agent, extra: usize) !Stop {
        if (!self.canProceed()) return error.NothingToContinue;
        // The last results may say the budget is nearly spent; say it grew.
        const last = &self.history.items[self.history.items.len - 1];
        const grown = try std.fmt.allocPrint(self.alloc, "{s}\n[host: the user gave this turn {d} more steps: carry on with the work in progress]", .{ last.content, extra });
        self.alloc.free(last.content);
        last.content = grown;
        self.clearReads();
        if (self.workspace.web) |service| service.beginTurn();
        self.turn_budget = self.steps_done + extra;
        self.run_from = self.steps_done;
        self.turn_started = std.Io.Clock.awake.now(self.io);
        self.in_turn = true;
        try self.handOffIfNearFull();
        const stop = try self.steps();
        try self.emitTurnEnd(stop);
        self.in_turn = false;
        return stop;
    }

    /// Whether `proceed` has a turn to continue: the history ends in tool
    /// results no model step has answered yet.
    pub fn canProceed(self: *const Agent) bool {
        const items = self.history.items;
        return !self.in_turn and items.len > 0 and items[items.len - 1].role == .tool;
    }

    /// The host note a step's last result carries when the turn's budget is
    /// nearly spent, so the model ends with a summary rather than at a wall.
    /// `left` is the steps the turn still allows after this one.
    pub fn budgetNote(left: usize) ?[]const u8 {
        return switch (left) {
            1 => "\n[host: one step left in this turn: answer now, without tool calls: what is done, what was checked, and what remains]",
            2 => "\n[host: two steps left in this turn: finish or verify the change in progress, then summarize what is done and what remains]",
            else => null,
        };
    }

    fn steps(self: *Agent) !Stop {
        var completed: usize = self.steps_done;
        while (true) {
            if (completed >= self.turn_budget) {
                var note: [256]u8 = undefined;
                try self.events.send(self.events.context, .{ .notice = std.fmt.bufPrint(&note, "  — step budget reached ({d} steps){s}", .{ completed, self.continue_hint }) catch "  — step budget reached" });
                return .budget;
            }
            const step_started = std.Io.Clock.awake.now(self.io);
            const reply = try self.runStep();
            const run_seconds = seconds(step_started.durationTo(std.Io.Clock.awake.now(self.io)));
            completed += 1;
            self.steps_done = completed;
            self.rendered_tokens = reply.prompt_tokens;
            self.agg_prompt_tokens += reply.outcome.timing.prompt_tokens;
            self.agg_generated += reply.outcome.timing.generated_tokens;
            self.agg_prefill_seconds += seconds(reply.outcome.timing.prefill);
            self.agg_decode_seconds += seconds(reply.outcome.timing.decode);
            self.agg_speculative_steps += reply.outcome.timing.speculative_steps;
            self.agg_accepted_drafts += reply.outcome.timing.accepted_drafts;
            if (reply.replay) |r| {
                if (self.agg_replay == null) self.agg_replay = r;
                self.agg_replay_prefilled += reply.outcome.timing.prompt_tokens;
            }
            self.last_stop = reply.outcome.stop;

            // A cancelled step is display-only: the model never saw its end,
            // so it is left out of what the next step renders — and its calls
            // are not recorded, because a session cannot load an assistant
            // tool call whose result never followed.
            var cancelled = reply.outcome.stop == .cancelled;
            if (self.steer_break) {
                self.steer_break = false;
                interrupt.clear();
                // Reasoning is interruptible, output is not: the partial
                // step is dropped (the transcript already showed it) and the
                // steering goes in before the step runs again, which
                // counts against the budget like any other.
                if (cancelled) {
                    if (self.thinking_open and !self.thinking_ended) try self.endThinking();
                    try self.events.send(self.events.context, .{ .notice = "  — steering: reasoning restarted" });
                    try self.deliverSteering();
                    continue;
                }
            }
            var aborted_bash_write = false;
            if (self.bash_write_abort) |abort| {
                self.bash_write_abort = null;
                defer abort.deinit(self.alloc);
                interrupt.clear();
                if (cancelled) {
                    cancelled = false;
                    aborted_bash_write = true;
                    if (self.thinking_open and !self.thinking_ended) try self.endThinking();
                    self.clearCalls();
                    const msg = try formatShellWriteRefusal(self.alloc, abort.target, true);
                    errdefer self.alloc.free(msg);
                    const call_name = try self.alloc.dupe(u8, "bash");
                    errdefer self.alloc.free(call_name);
                    const call_args = std.json.Stringify.valueAlloc(self.alloc, .{ .command = abort.preview }, .{}) catch return error.OutOfMemory;
                    errdefer self.alloc.free(call_args);
                    const cut_name = try self.alloc.dupe(u8, "bash");
                    errdefer self.alloc.free(cut_name);
                    const empty_head = try self.alloc.dupe(u8, "");
                    errdefer self.alloc.free(empty_head);
                    const empty_tail = try self.alloc.dupe(u8, "");
                    errdefer self.alloc.free(empty_tail);
                    try self.calls.append(self.alloc, .{ .id = 0, .name = call_name, .arguments = call_args });
                    try self.cut_calls.append(self.alloc, .{
                        .index = 0,
                        .name = cut_name,
                        .reason = .unclosed,
                        .at = 0,
                        .bytes = 0,
                        .head = empty_head,
                        .tail = empty_tail,
                        .message = msg,
                    });
                }
            }
            // A step that ends in calls, or stops without an answer, closes
            // its reasoning here; a cancelled one keeps the bare label.
            if (!cancelled and self.thinking_open and !self.thinking_ended) try self.endThinking();
            if (reply.outcome.reasoning_cut) try self.events.send(self.events.context, .{ .notice = "  — reasoning cut at its budget (agent.thinking_budget)" });
            // A dropped call is answered like any failed one, so the model
            // learns why; a run of steps that only drop calls ends the turn.
            const decoded = self.calls.items.len;
            if (!cancelled and !aborted_bash_write) {
                try self.substituteCuts(reply.outcome.stop);
                const only_cuts = decoded == 0 and self.cut_calls.items.len > 0 and self.answer.written().len == 0;
                self.cut_streak = if (only_cuts) self.cut_streak + 1 else 0;
            } else if (aborted_bash_write) {
                self.cut_streak = 0;
            }
            // The assistant turn is the answer content plus the calls the
            // profile decoded; assign their host ids first, so the session
            // records the same correlation ids the history carries.
            const calls = self.calls.items;
            if (!cancelled) for (calls) |*call| {
                call.id = self.next_id;
                self.next_id += 1;
            };
            // A step that ends the turn (an answer, or the last the step
            // budget allows) leaves the state the next render starts from,
            // recorded with the entry so a resume finds it.
            const ends_turn = calls.len == 0 or self.steps_done >= self.turn_budget;
            const kept: completer.Checkpoint = if (!cancelled and ends_turn) self.model.checkpoint(self.model.context) else .none;
            const boundary = kept.boundary();
            if (kept == .failed) {
                var note: [160]u8 = undefined;
                try self.events.send(self.events.context, .{ .notice = std.fmt.bufPrint(&note, "  — the turn's state was not saved ({s}): a resume reads the conversation again", .{@errorName(kept.failed)}) catch "  — the turn's state was not saved" });
            }
            try self.events.record(self.events.context, .{ .assistant = .{
                .thinking = self.thinking.written(),
                .answer = self.answer.written(),
                .calls = if (cancelled) &.{} else calls,
                .stop = reply.outcome.stop,
                .prompt_tokens = reply.outcome.timing.prompt_tokens,
                .generated = reply.outcome.timing.generated_tokens,
                .prefill_seconds = seconds(reply.outcome.timing.prefill),
                .decode_seconds = seconds(reply.outcome.timing.decode),
                .thinking_seconds = self.thinking_seconds,
                .replay = reply.replay,
                .reasoning_cut = reply.outcome.reasoning_cut,
                .reasoning_tokens = reply.outcome.reasoning_tokens,
                .boundary = boundary,
                .reused_tokens = reply.reused_tokens,
                .reuse = reply.reuse,
                .lost_tokens = reply.lost_tokens,
                .run_seconds = run_seconds,
                .first_token_seconds = seconds(reply.outcome.timing.first_token),
                .verify_batches = reply.outcome.timing.speculative_steps,
                .drafted = reply.outcome.timing.proposed_drafts,
                .accepted = reply.outcome.timing.accepted_drafts,
            } });
            if (cancelled) return .cancelled;
            for (self.cut_calls.items) |cut| try self.events.record(self.events.context, .{ .cut = .{
                .call = calls[cut.index].id,
                .name = cut.name,
                .reason = @tagName(cut.reason),
                .at = cut.at,
                .bytes = cut.bytes,
                .head = cut.head,
                .tail = cut.tail,
            } });
            try self.appendItem(.assistant, self.answer.written(), self.thinking.written(), calls, null, &.{});
            if (calls.len == 0) return .done;
            try self.execute(calls, budgetNote(self.turn_budget -| completed));
            // A cancel during tool execution already stopped the tool and answered
            // remaining calls; end the turn here instead of invoking another model
            // step while interrupted (which would reset the live session state).
            if (interrupt.requested()) return .cancelled;
            try self.deliverSteering();
            if (self.cut_streak >= max_cut_streak) {
                try self.events.send(self.events.context, .{ .notice = "  — two steps in a row wrote only tool calls that did not parse; the turn stops" });
                return .done;
            }
            if (self.repeat_fail_streak >= max_repeat_fail_streak) {
                try self.events.send(self.events.context, .{ .notice = "  — the same failing tool call repeated three times; the turn stops" });
                return .done;
            }
        }
    }

    /// One completion step. When the conversation no longer fits, or the
    /// step ran into the window's end, the loop compacts once (`compact`) and
    /// runs the step again; the completion checks the fit before it feeds
    /// anything, so a refused step costs a render, not a prefill. A step
    /// that reaches the window's end a second time, or a compaction with
    /// nothing left to give, is the caller's `ContextFull`. Whatever the
    /// retries cut is announced once, before the run that follows or the
    /// failure.
    fn runStep(self: *Agent) !Reply {
        var cuts: Cuts = .{};
        const reply = self.attemptStep(&cuts);
        try self.announce(&cuts);
        return reply;
    }

    fn attemptStep(self: *Agent, cuts: *Cuts) !Reply {
        var ran_out = false;
        while (true) {
            self.beginStep();
            self.result_budget = resultBudget(self.model.window(self.model.context).ceiling());
            self.workspace.web_page_chars = web.tools.pageChars(self.result_budget);
            const messages = try self.buildMessages();
            try self.announce(cuts);
            var sink = self.engineSink();
            const reply = self.model.run(self.model.context, messages, self.tool_defs, self.image_scratch.items, &sink) catch |err| switch (err) {
                error.ContextFull => {
                    if (!try self.compact(cuts)) return err;
                    continue;
                },
                else => return err,
            };
            if (!reply.window_end) return reply;
            // The step is dropped unrecorded, as a cancelled one is; the
            // transcript already showed what it streamed.
            if (self.thinking_open and !self.thinking_ended) try self.endThinking();
            if (ran_out or !try self.compact(cuts)) return error.ContextFull;
            ran_out = true;
            try self.events.send(self.events.context, .{ .notice = "  — the step reached the end of the context; running it again" });
        }
    }

    /// Sends one consolidated banner notice for the cuts tallied in `cuts`,
    /// including before → after token counts when known, then clears `cuts`.
    fn announce(self: *Agent, cuts: *Cuts) !void {
        if (cuts.turns + cuts.results + cuts.reasoning + cuts.arguments == 0) {
            cuts.* = .{};
            return;
        }
        var note: [256]u8 = undefined;
        try self.events.send(self.events.context, .{ .notice = formatCompactionNotice(&note, cuts.*) });
        self.turn_compactions += 1;
        self.turn_cuts.turns += cuts.turns;
        self.turn_cuts.results += cuts.results;
        cuts.* = .{};
    }

    /// Tool results of the turn in progress kept verbatim when the rest are
    /// elided: the freshest are what the next step reads.
    const keep_results: usize = 2;

    /// One compaction decision: drops earlier turns, oldest first, then stubs
    /// the turn's own results, oldest first, until the render is at or below
    /// `low_water_percent` of the prompt ceiling, so the steps after it have
    /// room before the next. Earlier turns go first: the turn's results are
    /// what the model is working on. Adds what it cut to `cuts`; returns
    /// false when nothing could go.
    fn compact(self: *Agent, cuts: *Cuts) !bool {
        const target = self.model.window(self.model.context).ceiling() * low_water_percent / 100;
        var tokens = try self.measured();
        const before = tokens;
        // On large windows (128k–256k, where `target > max_replay_tokens`),
        // mutating Turn 1 via cheap cuts invalidates the KV prefix and forces
        // a full re-prefill of all surviving tokens. When surviving tokens
        // after cheap cuts would still exceed `max_replay_tokens`, hand off
        // directly (~3k–5k tokens) instead of paying a multi-minute replay;
        // fall back to cheap cuts and turn dropping if hand-off cannot run.
        var handoff_tried = false;
        if (self.handoff_enabled and target > max_replay_tokens and tokens > target) {
            if (try self.estimateAfterCheapCuts() > max_replay_tokens) {
                handoff_tried = true;
                if (try self.handoff("")) return true;
            }
        }
        // The cheap cuts first: what the model wrote earlier and no longer
        // needs verbatim. Then a hand-off, which keeps every request; turns
        // and results are dropped only when it cannot run.
        var cheap = false;
        // A cut counts only when the render shrank: a profile that never
        // renders earlier reasoning gains nothing from dropping it.
        if (tokens > target) {
            const n = try self.dropReasoning();
            const after = if (n > 0) try self.measured() else tokens;
            if (after < tokens) cuts.reasoning += n;
            cheap = cheap or after < tokens;
            tokens = after;
        }
        if (tokens > target) {
            const n = try self.stubArguments();
            const after = if (n > 0) try self.measured() else tokens;
            if (after < tokens) cuts.arguments += n;
            cheap = cheap or after < tokens;
            tokens = after;
        }
        if (cheap) {
            if (cuts.before == 0) cuts.before = before;
            cuts.after = tokens;
        }
        if (tokens <= target) return cheap;
        if (self.handoff_enabled and !handoff_tried) {
            try self.announce(cuts);
            if (try self.handoff("")) return true;
        }
        var dropped: usize = 0;
        while (tokens > target and try self.dropOldestTurn()) {
            dropped += 1;
            tokens = try self.measured();
        }
        const elided = if (tokens > target) try self.elideResults(tokens - target) else 0;
        if (elided > 0) tokens = try self.measured();
        cuts.turns += dropped;
        cuts.results += elided;
        if (dropped + elided > 0) {
            if (cuts.before == 0) cuts.before = before;
            cuts.after = tokens;
        }
        return cheap or dropped + elided > 0;
    }

    /// Where the kept steps begin: the history index of the `keep_steps`-th
    /// assistant message from the end, or 0 when there are fewer.
    fn keptFrom(self: *const Agent) usize {
        var seen: usize = 0;
        var i = self.history.items.len;
        while (i > 0) {
            i -= 1;
            if (self.history.items[i].role != .assistant) continue;
            seen += 1;
            if (seen == keep_steps) return i;
        }
        return 0;
    }

    /// Estimates the rendered token count after `dropReasoning` and
    /// `stubArguments` without mutating `self.history`, so large-context
    /// compaction can choose `handoff()` before paying a Turn 1 KV rewrite.
    fn estimateAfterCheapCuts(self: *Agent) !usize {
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        const a = arena.allocator();
        const end = self.keptFrom();
        var msgs = try std.ArrayList(Profile.Message).initCapacity(a, self.history.items.len + 1);
        msgs.appendAssumeCapacity(.{ .role = .system, .content = self.system });
        for (self.history.items, 0..) |item, i| {
            var calls = item.tool_calls;
            if (i < end and item.role == .assistant and item.tool_calls.len > 0) {
                const copy = try a.dupe(Profile.ToolCall, item.tool_calls);
                for (copy) |*call| {
                    if (try handoff_mod.argumentStub(a, call.name, call.arguments)) |stub| {
                        call.arguments = stub;
                    }
                }
                calls = copy;
            }
            msgs.appendAssumeCapacity(.{
                .role = item.role,
                .content = item.content,
                .images = item.refs,
                .audio = item.clips,
                .reasoning_content = if (i < end and item.role == .assistant) "" else item.reasoning,
                .tool_calls = calls,
                .tool_call_id = item.tool_call_id,
            });
        }
        return self.model.measure(self.model.context, msgs.items, self.tool_defs);
    }

    /// Empties the reasoning of every step before the kept ones; recorded
    /// so a resume does the same. Returns how many steps it emptied.
    fn dropReasoning(self: *Agent) !usize {
        const end = self.keptFrom();
        var n: usize = 0;
        for (self.history.items[0..end]) |*item| {
            if (item.role != .assistant or item.reasoning.len == 0) continue;
            self.alloc.free(item.reasoning);
            item.reasoning = &.{};
            n += 1;
        }
        if (n > 0) try self.events.record(self.events.context, .{ .compaction = .{ .first_kept = end, .reason = reasoning_dropped } });
        return n;
    }

    /// Shortens the write and edit calls before the kept steps to their
    /// path and a stub (`handoff.argumentStub`); recorded so a resume does
    /// the same. Returns how many it shortened.
    fn stubArguments(self: *Agent) !usize {
        const end = self.keptFrom();
        var n: usize = 0;
        for (self.history.items[0..end]) |item| {
            if (item.role != .assistant) continue;
            for (item.tool_calls) |*call| {
                const stub = try handoff_mod.argumentStub(self.alloc, call.name, call.arguments) orelse continue;
                self.alloc.free(call.arguments);
                call.arguments = stub;
                n += 1;
            }
        }
        if (n > 0) try self.events.record(self.events.context, .{ .compaction = .{ .first_kept = end, .reason = arguments_stubbed } });
        return n;
    }

    /// At a turn's start, a conversation past `near_full_percent` of the
    /// ceiling is compacted before the first step rather than at the edge.
    fn handOffIfNearFull(self: *Agent) !void {
        if (!self.handoff_enabled) return;
        const ceiling = self.model.window(self.model.context).ceiling();
        if (ceiling == 0 or try self.measured() * 100 <= ceiling * near_full_percent) return;
        var cuts: Cuts = .{};
        _ = try self.compact(&cuts);
        try self.announce(&cuts);
    }

    /// Notice emitted when a hand-off summary begins; interactive TUI turns
    /// this into an animated live row rather than leaving a static line above
    /// the finished hand-off banner.
    pub const handoff_start_notice = "  — writing a hand-off of the session so far, to continue from it";

    /// Replaces the conversation with one hand-off message: the host's
    /// ledger, a summary the model writes over a condensed render (one
    /// step, no tools; `focus` is added to its instruction), and, inside a
    /// turn, the request in progress. Returns false, changing nothing, when
    /// the step cannot run (the window, a cancel, an empty answer).
    pub fn handoff(self: *Agent, focus: []const u8) !bool {
        // The conversation's size before and after, for the row that says
        // what the hand-off saved.
        const before = self.conversationTokens();
        const condensed_text = try self.condensed();
        defer self.alloc.free(condensed_text);
        const prompt = try std.fmt.allocPrint(self.alloc, "The session so far, condensed:\n\n{s}\n\n{s}{s}{s}", .{
            condensed_text,
            handoff_mod.instruction,
            if (focus.len > 0) "\nFocus on: " else "",
            focus,
        });
        defer self.alloc.free(prompt);
        const messages = [_]Profile.Message{
            .{ .role = .system, .content = handoff_mod.system },
            .{ .role = .user, .content = prompt },
        };
        try self.events.send(self.events.context, .{ .notice = handoff_start_notice });
        var collector: Collector = .{ .answer = .init(self.alloc) };
        defer collector.answer.deinit();
        var sink: completer.Sink = .{ .context = &collector, .call = Collector.event };
        const reply = self.model.run(self.model.context, &messages, &.{}, &.{}, &sink) catch |err| switch (err) {
            error.ContextFull => {
                try self.events.send(self.events.context, .{ .notice = "  — the hand-off did not fit the context either" });
                return false;
            },
            else => return err,
        };
        const summary = std.mem.trim(u8, collector.answer.written(), " \t\r\n");
        if (reply.window_end or reply.outcome.stop == .cancelled or summary.len == 0) {
            try self.events.send(self.events.context, .{ .notice = "  — the hand-off was not written; nothing changed" });
            return false;
        }
        const request = if (self.in_turn) self.request else "";
        const touched = try self.alloc.alloc(handoff_mod.Touched, self.touched.items.len);
        @memset(touched, .{ .path = "", .summary = "" });
        defer {
            for (touched) |t| if (t.on_disk.len > 0) self.alloc.free(t.on_disk);
            self.alloc.free(touched);
        }
        var disk_budget: usize = handoff_mod.max_disk_bytes;
        for (self.touched.items, touched) |t, *out| {
            var on_disk: []const u8 = "";
            if (disk_budget > 0) {
                if (try tools.read_file.summaryForHandoff(self.alloc, self.workspace, t.path, 12)) |info| {
                    if (info.len <= disk_budget) {
                        on_disk = info;
                        disk_budget -= info.len;
                    } else {
                        self.alloc.free(info);
                    }
                }
            }
            out.* = .{ .path = t.path, .summary = t.summary, .on_disk = on_disk };
        }
        const git_status = try tools.bash.gitStatusShort(self.alloc, self.workspace);
        defer if (git_status) |gs| self.alloc.free(gs);
        const asks = try self.alloc.alloc([]const u8, self.asks.items.len);
        defer self.alloc.free(asks);
        for (self.asks.items, asks) |a, *out| out.* = a;
        const text = try handoff_mod.write(self.alloc, .{
            .asks = asks,
            .agreed = self.agreed,
            .touched = touched,
            .git_status = git_status orelse "",
            .failing = self.failing,
        }, summary, request);
        defer self.alloc.free(text);

        self.clearHistory();
        self.turn_start = 0;
        self.clearReads();
        try self.appendItem(.user, text, "", &.{}, null, &.{});
        try self.events.record(self.events.context, .{ .handoff = .{ .text = text } });
        self.turn_compactions += 1;
        var note: [128]u8 = undefined;
        const after = self.measured() catch 0;
        const row = if (before > 0 and after > 0)
            std.fmt.bufPrint(&note, "── session handed off · {f} → {f} tokens", .{ values.grouped(before), values.grouped(after) })
        else
            std.fmt.bufPrint(&note, "── session handed off · summary of {f} tokens", .{values.grouped(self.model.count(self.model.context, text) catch 0)});
        try self.events.send(self.events.context, .{ .notice = row catch "── session handed off" });
        return true;
    }

    /// The conversation as the summary step reads it: requests, answers,
    /// each call as one line and each result as its first line, the last
    /// `condensed_full_results` results whole; the oldest lines after the
    /// first request go first past the token bound. Caller owns the text.
    fn condensed(self: *Agent) ![]u8 {
        var lines: std.ArrayList([]u8) = .empty;
        defer {
            for (lines.items) |line| self.alloc.free(line);
            lines.deinit(self.alloc);
        }
        var results: usize = 0;
        for (self.history.items) |item| results += @intFromBool(item.role == .tool);
        var result_index: usize = 0;
        for (self.history.items) |item| {
            const line: []u8 = switch (item.role) {
                .user => try std.fmt.allocPrint(self.alloc, "User: {s}", .{handoff_mod.cut(item.content, handoff_mod.ask_bytes)}),
                .assistant => blk: {
                    var w: std.Io.Writer.Allocating = .init(self.alloc);
                    defer w.deinit();
                    const answer = std.mem.trim(u8, item.content, " \t\r\n");
                    if (answer.len > 0) try w.writer.print("Assistant: {s}", .{handoff_mod.cut(answer, handoff_mod.condensed_answer_bytes)});
                    for (item.tool_calls) |call| {
                        var described = try tools.describe(self.alloc, call.name, call.arguments);
                        defer described.deinit(self.alloc);
                        if (w.written().len > 0) try w.writer.writeByte('\n');
                        try w.writer.print("Call: {s}", .{handoff_mod.cut(described.summary, handoff_mod.condensed_result_bytes)});
                    }
                    break :blk try w.toOwnedSlice();
                },
                .tool => blk: {
                    result_index += 1;
                    const whole = results - result_index < handoff_mod.condensed_full_results;
                    const body = if (whole) handoff_mod.cut(item.content, handoff_mod.condensed_full_bytes) else handoff_mod.cut(firstLine(item.content), handoff_mod.condensed_result_bytes);
                    break :blk try std.fmt.allocPrint(self.alloc, "Result: {s}", .{body});
                },
                else => continue,
            };
            errdefer self.alloc.free(line);
            if (line.len == 0) {
                self.alloc.free(line);
                continue;
            }
            try lines.append(self.alloc, line);
        }
        const bound = @min(handoff_mod.condensed_tokens, self.model.window(self.model.context).ceiling() / 2);
        var total: usize = 0;
        for (lines.items) |line| total += try self.model.count(self.model.context, line) + 1;
        var omitted: usize = 0;
        while (total > bound and lines.items.len > 2) {
            const line = lines.orderedRemove(1);
            total -|= (try self.model.count(self.model.context, line)) + 1;
            self.alloc.free(line);
            omitted += 1;
        }
        var out: std.Io.Writer.Allocating = .init(self.alloc);
        defer out.deinit();
        for (lines.items, 0..) |line, i| {
            if (i == 1 and omitted > 0) try out.writer.print("[{d} earlier lines omitted]\n", .{omitted});
            try out.writer.print("{s}\n", .{line});
        }
        return try out.toOwnedSlice();
    }

    fn clearLedger(self: *Agent) void {
        for (self.asks.items) |a| self.alloc.free(a);
        self.asks.clearRetainingCapacity();
        for (self.touched.items) |t| {
            self.alloc.free(t.path);
            self.alloc.free(t.summary);
        }
        self.touched.clearRetainingCapacity();
        self.alloc.free(self.agreed);
        self.agreed = &.{};
        self.alloc.free(self.failing);
        self.failing = &.{};
        self.alloc.free(self.request);
        self.request = &.{};
    }

    /// A turn's request for the ledger, and the answer it replies to.
    fn noteAsk(self: *Agent, user: []const u8) !void {
        try handoff_mod.pushAsk(self.alloc, &self.asks, user);
        const request = try self.alloc.dupe(u8, user);
        self.alloc.free(self.request);
        self.request = request;
        var i = self.history.items.len;
        while (i > 0) {
            i -= 1;
            const item = self.history.items[i];
            if (item.role == .user) break;
            if (item.role != .assistant) continue;
            const answer = std.mem.trim(u8, item.content, " \t\r\n");
            if (answer.len == 0) continue;
            const kept = try self.alloc.dupe(u8, handoff_mod.cut(answer, handoff_mod.agreed_bytes));
            self.alloc.free(self.agreed);
            self.agreed = kept;
            break;
        }
    }

    /// A settled call for the ledger: a file it changed, and a command's
    /// failure (cleared by the next command that succeeds).
    fn noteResult(self: *Agent, call: Profile.ToolCall, result: tools.Result) !void {
        if (std.mem.eql(u8, call.name, "bash")) {
            const kept: []u8 = if (result.is_error) try self.alloc.dupe(u8, handoff_mod.tailLines(result.text, handoff_mod.failing_lines)) else &.{};
            self.alloc.free(self.failing);
            self.failing = kept;
        }
        const change = result.change orelse return;
        if (result.is_error) return;
        const summary = try self.alloc.dupe(u8, result.summary orelse "");
        errdefer self.alloc.free(summary);
        for (self.touched.items) |*t| if (std.mem.eql(u8, t.path, change.path)) {
            self.alloc.free(t.summary);
            t.summary = summary;
            return;
        };
        const path = try self.alloc.dupe(u8, change.path);
        errdefer self.alloc.free(path);
        if (self.touched.items.len == handoff_mod.max_touched) {
            const old = self.touched.orderedRemove(0);
            self.alloc.free(old.path);
            self.alloc.free(old.summary);
        }
        try self.touched.append(self.alloc, .{ .path = path, .summary = summary });
    }

    /// The conversation's tokens as the history stands: the next step's
    /// render, or, after a finished turn (a render cannot end in the
    /// answer), the last step's prompt and the answer it wrote. 0 when
    /// neither can be told.
    fn conversationTokens(self: *Agent) usize {
        if (self.measured()) |tokens| return tokens else |_| {}
        const last = self.history.getLastOrNull() orelse return 0;
        if (last.role != .assistant or self.rendered_tokens == 0) return 0;
        const answer = self.model.count(self.model.context, last.content) catch return 0;
        const reasoning = self.model.count(self.model.context, last.reasoning) catch return 0;
        return self.rendered_tokens + answer + reasoning;
    }

    /// The tokens the next step's render costs as the history stands.
    fn measured(self: *Agent) !usize {
        const messages = try self.buildMessages();
        return self.model.measure(self.model.context, messages, self.tool_defs);
    }

    /// Replaces the turn's verbatim tool results with one-line stubs naming
    /// the call and its size, oldest first, until `excess` tokens are freed
    /// or only the last `keep_results` remain. Everything stubbed precedes
    /// the first result kept, so the cut is one point the session file
    /// records and a resume replays. Returns how many it stubbed.
    fn elideResults(self: *Agent, excess: usize) !usize {
        var verbatim: usize = 0;
        for (self.history.items[self.turn_start..]) |item| {
            if (item.role == .tool and !std.mem.startsWith(u8, item.content, elided_prefix)) verbatim += 1;
        }
        var freed: usize = 0;
        var elided: usize = 0;
        var first_kept: usize = self.turn_start;
        for (self.history.items[self.turn_start..], self.turn_start..) |*item, index| {
            if (freed >= excess or verbatim - elided <= keep_results) break;
            if (item.role != .tool or std.mem.startsWith(u8, item.content, elided_prefix)) continue;
            const stub = try elisionStub(self.alloc, callName(self.history.items, item.tool_call_id), item.content);
            errdefer self.alloc.free(stub);
            freed += (try self.model.count(self.model.context, item.content)) -| (try self.model.count(self.model.context, stub));
            self.alloc.free(item.content);
            item.content = stub;
            elided += 1;
            first_kept = index + 1;
        }
        if (elided > 0) try self.events.record(self.events.context, .{ .compaction = .{ .first_kept = first_kept, .reason = "results_elided" } });
        return elided;
    }

    fn beginStep(self: *Agent) void {
        self.clearCalls();
        if (self.bash_write_abort) |abort| {
            abort.deinit(self.alloc);
            self.bash_write_abort = null;
        }
        self.thinking.clearRetainingCapacity();
        self.answer.clearRetainingCapacity();
        self.thinking_open = false;
        self.thinking_ended = false;
        self.thinking_seconds = 0;
    }

    /// Closes the step's reasoning block once, with its own duration.
    fn endThinking(self: *Agent) !void {
        self.thinking_ended = true;
        self.thinking_seconds = seconds(self.thinking_started.durationTo(std.Io.Clock.awake.now(self.io)));
        try self.events.send(self.events.context, .{ .thinking_end = self.thinking_seconds });
    }

    fn buildMessages(self: *Agent) ![]const Profile.Message {
        self.messages.clearRetainingCapacity();
        self.image_scratch.clearRetainingCapacity();
        try self.messages.append(self.alloc, .{ .role = .system, .content = self.system });
        for (self.history.items) |item| {
            try self.messages.append(self.alloc, .{
                .role = item.role,
                .content = item.content,
                .images = item.refs,
                .audio = item.clips,
                .reasoning_content = item.reasoning,
                .tool_calls = item.tool_calls,
                .tool_call_id = item.tool_call_id,
            });
            try self.image_scratch.appendSlice(self.alloc, item.images);
        }
        return self.messages.items;
    }

    /// Runs every call of one response in order, forwards each as a
    /// `tool_call`/`tool_result` pair (with a `diff` in between for a
    /// mutation), records it, and appends each result as a `.tool` history
    /// message. The results the model and the session read carry the unified
    /// diff for a mutation, so both see exactly what changed.
    /// Runs the step's calls in order. `note`, when set, is appended to the
    /// last result the model reads (the budget's warning); the transcript
    /// shows the result without it.
    fn execute(self: *Agent, calls: []const Profile.ToolCall, note: ?[]const u8) !void {
        var step_repeats: usize = 0;
        var step_ran: usize = 0;
        for (calls, 0..) |call, index| {
            const id = call.id;
            // A cancel between calls answers the rest without running them:
            // every call still has its result, so the session stays loadable.
            if (index > 0 and interrupt.requested()) {
                try self.answerUnrun(call);
                continue;
            }
            step_ran += 1;
            // The model names the tools; the transcript shows a humanized row.
            var described = try tools.describe(self.alloc, call.name, call.arguments);
            defer described.deinit(self.alloc);
            try self.events.send(self.events.context, .{ .tool_call = .{ .id = id, .name = call.name, .summary = described.summary, .detail = described.detail } });

            const started = std.Io.Clock.awake.now(self.io);
            var result = if (self.cutMessage(index)) |message|
                try tools.fail(self.alloc, "{s}", .{message})
            else if (try self.shellWriteRefusal(call)) |refusal|
                refusal
            else if (try self.shellDiscardRefusal(call)) |refusal|
                refusal
            else if (try self.staleWriteRefusal(call)) |refusal|
                refusal
            else
                try self.runTool(call);
            defer result.deinit(self.alloc);
            // A failed edit means the model's picture of the file is wrong:
            // its next read must be the text, not a pointer to an earlier one.
            if (result.is_error and std.mem.eql(u8, call.name, "edit_file")) try self.forgetReads(call);
            if (!result.is_error and (std.mem.eql(u8, call.name, "write_file") or std.mem.eql(u8, call.name, "edit_file"))) {
                // Workspace changed: re-running a previously failing check is fresh,
                // and earlier read digests of this path no longer match disk.
                try self.forgetReads(call);
                self.failed_calls.clearRetainingCapacity();
                self.repeat_fail_streak = 0;
            }
            try self.noteResult(call, result);
            const ran = seconds(started.durationTo(std.Io.Clock.awake.now(self.io)));
            // A tool that honours the interrupt (bash, the web tools) fails
            // when it stops; that failure is the user's cancel, not the tool's.
            const cancelled = result.is_error and interrupt.requested();
            const repeated_fail = if (result.is_error and !cancelled and self.cutMessage(index) == null)
                try self.noteFailure(call)
            else
                false;
            if (repeated_fail) step_repeats += 1;
            var model_text: []const u8 = result.text;
            var joined: ?[]u8 = null;
            defer if (joined) |bytes| self.alloc.free(bytes);
            if (result.change) |*change| {
                self.dirty_since_check = true;
                try self.events.send(self.events.context, .{ .diff = .{ .path = change.path, .rows = change.diff.rows } });
                if (change.echo) {
                    joined = try self.alloc.print("{s}\n{s}", .{ result.text, change.diff.unified });
                    model_text = joined.?;
                }
            }
            if (!result.is_error and std.mem.eql(u8, call.name, "bash") and result.exit_code == 0) {
                self.dirty_since_check = false;
            }

            // The tool's own bounds are host ceilings; this cut is the one
            // that scales with the window, so one result cannot fill it.
            var fitted = try self.fit(call, model_text, result.lines, result.page);
            defer if (fitted) |*f| f.deinit(self.alloc);
            var truncated = result.truncated;
            var summary: []const u8 = result.summary orelse "";
            var cut_summary: ?[]u8 = null;
            defer if (cut_summary) |s| self.alloc.free(s);
            if (fitted) |f| {
                model_text = f.text;
                truncated = true;
                // The row states what the model actually saw, and the same
                // continuation the note inside the text gives it.
                cut_summary = if (f.middle_cut > 0)
                    (if (summary.len > 0)
                        try self.alloc.print("{s} · {d} line{s} cut from the middle for the context", .{ summary, f.middle_cut, if (f.middle_cut == 1) "" else "s" })
                    else
                        try self.alloc.print("{d} of {d} lines cut from the middle for the context", .{ f.middle_cut, f.total_lines }))
                else if (result.lines) |range|
                    try self.alloc.print("lines {d} to {d} of {d} · cut to fit the context, continue with offset={d}", .{ range.first, range.first + f.kept_lines - 1, range.total, range.first + f.kept_lines })
                else if (f.chars) |c|
                    try self.alloc.print("characters {d} to {d} of {d} · cut to fit the context, continue with offset={d}", .{ c.from, c.to, c.total, c.to })
                else if (summary.len > 0)
                    try self.alloc.print("{s} · cut to {d} lines for the context", .{ summary, f.kept_lines })
                else
                    try self.alloc.print("cut to {d} of {d} lines for the context", .{ f.kept_lines, f.total_lines });
                summary = cut_summary.?;
            }

            var repeat_text: ?[]u8 = null;
            defer if (repeat_text) |t| self.alloc.free(t);
            if (result.lines) |range| if (!result.is_error) {
                const kept = if (fitted) |f| f.kept_lines else range.count;
                if (try self.noteRead(call, range, kept)) |earlier| {
                    repeat_text = try self.alloc.print("[unchanged since step {d}: lines {d} to {d} of this file are in that result above]", .{ earlier.step, range.first, range.first + range.count - 1 });
                    model_text = repeat_text.?;
                    if (cut_summary) |old| self.alloc.free(old);
                    cut_summary = try self.alloc.print("unchanged since step {d}", .{earlier.step});
                    summary = cut_summary.?;
                    truncated = false;
                }
            };
            // A pointer to an earlier read replaced the cut text: the model
            // was not shown less than it asked for.
            if (fitted != null and repeat_text == null) self.turn_clipped += 1;

            try self.events.send(self.events.context, .{ .tool_result = .{
                .id = id,
                .text = model_text,
                .truncated = truncated,
                .is_error = result.is_error,
                .cancelled = cancelled,
                .summary = summary,
                .seconds = ran,
                .exit_code = result.exit_code,
            } });
            self.agg_tool_seconds += ran;
            var noted: ?[]u8 = null;
            defer if (noted) |bytes| self.alloc.free(bytes);
            const repeat_nudge: []const u8 = if (repeated_fail) "\n[host: this exact call already failed earlier in this turn; inspect the error or try a different approach]" else "";
            const step_note: []const u8 = if (note != null and index + 1 == calls.len) note.? else "";
            if (repeat_nudge.len > 0 or step_note.len > 0) {
                noted = try std.mem.concat(self.alloc, u8, &.{ model_text, repeat_nudge, step_note });
                model_text = noted.?;
            }
            try self.events.record(self.events.context, .{ .tool_result = .{
                .call = id,
                .name = call.name,
                .text = model_text,
                .truncated = truncated,
                .is_error = result.is_error,
                .cancelled = cancelled,
                .summary = summary,
                .seconds = ran,
                .exit_code = result.exit_code,
            } });
            try self.appendItem(.tool, model_text, "", &.{}, id, &.{});
        }
        self.repeat_fail_streak = if (step_ran > 0 and step_repeats == step_ran) self.repeat_fail_streak + 1 else 0;
    }

    /// The answer to a `bash` call that would author a workspace file's
    /// content through the shell (a heredoc, `echo` into a file, `sed -i`, a
    /// script opening a file to write): nothing runs, and the result names
    /// the file tools, which check the path and show the user the change.
    /// Null for any other call, a program's output saved to a file, and a
    /// write under a scratch directory.
    fn shellWriteRefusal(self: *Agent, call: Profile.ToolCall) !?tools.Result {
        if (!std.mem.eql(u8, call.name, "bash")) return null;
        const parsed = std.json.parseFromSlice(struct { command: []const u8 }, self.alloc, call.arguments, .{ .ignore_unknown_fields = true }) catch return null;
        defer parsed.deinit();
        const target = tools.bash.authoredWrite(parsed.value.command, self.workspace.root) orelse return null;
        const text = try formatShellWriteRefusal(self.alloc, target, false);
        return .{ .text = text, .is_error = true };
    }

    fn formatShellWriteRefusal(alloc: Allocator, target: []const u8, stopped_early: bool) Allocator.Error![]u8 {
        const named = if (target.len == 0) "a workspace file" else target;
        const lead = if (stopped_early) "bash: stopped early and not run" else "bash: not run";
        return alloc.print("{s}: this command writes {s} through the shell. Use edit_file to change a file (old_string copied from it, new_string; several changes as edits), write_file to create one, or write_file with append: true to add to an existing file: they check the path and show the user the change. A scratch file under /tmp may still be written with bash.", .{ lead, named });
    }

    /// The answer to a `bash` call that would discard the user's work (a
    /// checkout of paths, `git reset --hard`, a forced `git clean`, a stash
    /// dropped) while git says there is work to lose: nothing runs
    /// (`bash.discardRefusal`). Null for any other call.
    fn shellDiscardRefusal(self: *Agent, call: Profile.ToolCall) !?tools.Result {
        if (self.workspace.yolo) return null;
        if (!std.mem.eql(u8, call.name, "bash")) return null;
        const parsed = std.json.parseFromSlice(struct { command: []const u8 }, self.alloc, call.arguments, .{ .ignore_unknown_fields = true }) catch return null;
        defer parsed.deinit();
        return tools.bash.discardRefusal(self.alloc, self.workspace, parsed.value.command);
    }

    /// Refuses a full-file `write_file` replacement when the target file was
    /// read earlier in this turn and its on-disk content changed externally
    /// since then (for example by a shell command or the user).
    fn staleWriteRefusal(self: *Agent, call: Profile.ToolCall) !?tools.Result {
        if (!std.mem.eql(u8, call.name, "write_file")) return null;
        const Args = struct { path: []const u8, append: bool = false };
        const parsed = std.json.parseFromSlice(Args, self.alloc, call.arguments, .{ .ignore_unknown_fields = true }) catch return null;
        defer parsed.deinit();
        if (parsed.value.append or parsed.value.path.len == 0) return null;
        const abs = self.workspace.resolve(self.alloc, parsed.value.path) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer self.alloc.free(abs);
        var recorded: ?u64 = null;
        for (self.reads.items) |read| {
            if (std.mem.eql(u8, read.path, abs)) recorded = read.digest;
        }
        const expected = recorded orelse return null;
        const current_bytes = self.workspace.dir.readFileAlloc(self.workspace.io, abs, self.alloc, .limited(1024 * 1024 + 1)) catch return null;
        defer self.alloc.free(current_bytes);
        if (current_bytes.len > 1024 * 1024) return null;
        const actual = std.hash.Wyhash.hash(0, current_bytes);
        if (actual == expected) return null;
        try self.forgetReads(call);
        return try tools.fail(self.alloc, "write_file: {s} changed on disk since you last read it; read it again before replacing it", .{parsed.value.path});
    }

    /// The typed result of a call the user cancelled before it ran.
    fn answerUnrun(self: *Agent, call: Profile.ToolCall) !void {
        const text = "[not run: the user cancelled the turn]";
        var described = try tools.describe(self.alloc, call.name, call.arguments);
        defer described.deinit(self.alloc);
        try self.events.send(self.events.context, .{ .tool_call = .{ .id = call.id, .name = call.name, .summary = described.summary, .detail = described.detail } });
        try self.events.send(self.events.context, .{ .tool_result = .{ .id = call.id, .text = text, .truncated = false, .is_error = true, .cancelled = true } });
        try self.events.record(self.events.context, .{ .tool_result = .{ .call = call.id, .name = call.name, .text = text, .truncated = false, .is_error = true, .cancelled = true } });
        try self.appendItem(.tool, text, "", &.{}, call.id, &.{});
    }

    /// One line-addressed read of the turn in progress.
    const Read = struct {
        /// Canonical, owned (sentinel-terminated, as `resolve` allocates it).
        path: [:0]u8,
        first: usize,
        count: usize,
        digest: u64,
        step: usize,
        /// Its result's place counted from `turn_start`, which stays valid
        /// when earlier turns are dropped.
        item: usize,
    };

    fn clearReads(self: *Agent) void {
        for (self.reads.items) |read| self.alloc.free(read.path);
        self.reads.clearRetainingCapacity();
        self.failed_calls.clearRetainingCapacity();
        self.repeat_fail_streak = 0;
    }

    fn callFingerprint(call: Profile.ToolCall) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(call.name);
        h.update("\x00");
        h.update(call.arguments);
        return h.final();
    }

    /// Records a failed call's fingerprint; returns true when the exact same
    /// call already failed earlier in this turn without an intervening write.
    fn noteFailure(self: *Agent, call: Profile.ToolCall) !bool {
        const fp = callFingerprint(call);
        for (self.failed_calls.items) |seen| if (seen == fp) return true;
        try self.failed_calls.append(self.alloc, fp);
        return false;
    }

    /// The earlier read of this turn whose result, still verbatim in the
    /// history, holds every line `range` returned from the same content;
    /// null otherwise, after recording this read (its first `kept` lines,
    /// what the model will see) for the next call to find.
    fn noteRead(self: *Agent, call: Profile.ToolCall, range: tools.LineRange, kept: usize) !?Read {
        if (range.count == 0) return null;
        const Args = struct { path: []const u8 };
        const parsed = std.json.parseFromSlice(Args, self.alloc, call.arguments, .{ .ignore_unknown_fields = true }) catch return null;
        defer parsed.deinit();
        const abs = self.workspace.resolve(self.alloc, parsed.value.path) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        var owned = true;
        defer if (owned) self.alloc.free(abs);
        const last = range.first + range.count - 1;
        for (self.reads.items) |read| {
            if (read.digest != range.digest or !std.mem.eql(u8, read.path, abs)) continue;
            if (range.first < read.first or last >= read.first + read.count) continue;
            const at = self.turn_start + read.item;
            if (at >= self.history.items.len or std.mem.startsWith(u8, self.history.items[at].content, elided_prefix)) continue;
            return read;
        }
        if (kept == 0) return null;
        try self.reads.append(self.alloc, .{
            .path = abs,
            .first = range.first,
            .count = kept,
            .digest = range.digest,
            .step = self.steps_done,
            .item = self.history.items.len - self.turn_start,
        });
        owned = false;
        return null;
    }

    /// Drops this turn's reads of the call's `path`.
    fn forgetReads(self: *Agent, call: Profile.ToolCall) !void {
        const Args = struct { path: []const u8 };
        const parsed = std.json.parseFromSlice(Args, self.alloc, call.arguments, .{ .ignore_unknown_fields = true }) catch return;
        defer parsed.deinit();
        const abs = self.workspace.resolve(self.alloc, parsed.value.path) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return,
        };
        defer self.alloc.free(abs);
        var i: usize = 0;
        while (i < self.reads.items.len) {
            if (std.mem.eql(u8, self.reads.items[i].path, abs)) {
                self.alloc.free(self.reads.swapRemove(i).path);
            } else i += 1;
        }
    }

    /// A result cut to the budget: the kept prefix plus a note that says what
    /// was left out and how to ask for it.
    const Fitted = struct {
        text: []u8,
        kept_lines: usize,
        total_lines: usize,
        /// Lines left out of the middle; zero for a prefix cut.
        middle_cut: usize = 0,
        /// A paged web fetch's characters kept, `to` being the offset that continues it.
        chars: ?struct { from: u64, to: u64, total: u64 } = null,

        fn deinit(self: *Fitted, alloc: Allocator) void {
            alloc.free(self.text);
            self.* = undefined;
        }
    };

    /// Null when `text` fits `result_budget`; otherwise, for `bash`, the
    /// middle cut (`fitMiddle`), and for any other tool the longest prefix at
    /// a line boundary that fits, found by scaling the byte cut with the
    /// measured token density and recounting, plus the continuation note.
    /// `lines` is a read's range: its count, not the text's note, is the total;
    /// `page` is a paged fetch's, whose kept characters give the next offset.
    fn fit(self: *Agent, call: Profile.ToolCall, text: []const u8, lines: ?tools.LineRange, page: ?web.tools.Page) !?Fitted {
        var tokens = try self.model.count(self.model.context, text);
        if (tokens <= self.result_budget) return null;
        if (std.mem.eql(u8, call.name, "bash")) if (try self.fitMiddle(text)) |fitted| return fitted;
        const total_lines = if (lines) |range| range.count else countLines(text);
        var keep = text.len;
        var rounds: usize = 0;
        while (tokens > self.result_budget and keep > 0) : (rounds += 1) {
            const density = @as(f64, @floatFromInt(keep)) / @as(f64, @floatFromInt(tokens));
            var target: usize = @intFromFloat(@as(f64, @floatFromInt(self.result_budget)) * density * 0.9);
            if (target >= keep) target = keep - 1;
            // Back up to a line boundary, or, when the first line alone is too
            // long (or the estimate keeps missing), to a UTF-8 boundary.
            const newline = std.mem.lastIndexOfScalar(u8, text[0..target], '\n');
            keep = if (newline != null and newline.? > 0 and rounds < 8) newline.? else utf8Boundary(text, target);
            tokens = try self.model.count(self.model.context, text[0..keep]);
        }
        const kept_lines = countLines(text[0..keep]);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.alloc);
        try out.appendSlice(self.alloc, text[0..keep]);
        if (page) |p| {
            const body = text[@min(p.start, keep)..@min(p.end, keep)];
            const to = p.offset + (std.unicode.utf8CountCodepoints(body) catch body.len);
            try out.print(self.alloc, "\n[truncated to fit the context: characters {d} to {d} of {d} shown; continue with web_fetch offset={d}, or ask the page a question]", .{ p.offset, to, p.chars, to });
            return .{ .text = try out.toOwnedSlice(self.alloc), .kept_lines = kept_lines, .total_lines = total_lines, .chars = .{ .from = p.offset, .to = to, .total = p.chars } };
        }
        try out.print(self.alloc, "\n[truncated to fit the context: {d} of {d} lines shown", .{ kept_lines, total_lines });
        if (std.mem.eql(u8, call.name, "read_file")) {
            try out.print(self.alloc, "; continue with read_file offset={d}, or answer a question about the whole file with one bash command (grep, sort, awk, wc) instead of paging", .{readOffset(self.alloc, call.arguments) + kept_lines});
        } else {
            try out.appendSlice(self.alloc, "; narrow the request for the rest");
        }
        try out.appendSlice(self.alloc, "]");
        return .{ .text = try out.toOwnedSlice(self.alloc), .kept_lines = kept_lines, .total_lines = total_lines };
    }

    /// A command's output cut in the middle, since its failure reports at
    /// the end: a third of the room for the head and two thirds for the tail
    /// (`bash`'s own proportion), at line boundaries, and the trailing
    /// `[bash: …]` notes (the exit status) always kept. Null when those notes
    /// alone leave no room, for the prefix cut to handle.
    fn fitMiddle(self: *Agent, text: []const u8) !?Fitted {
        const body_end = trailerStart(text);
        const body = text[0..body_end];
        const trailer = text[body_end..];
        const note_room = 16; // the cut note's tokens, with margin
        const fixed = try self.model.count(self.model.context, trailer) + note_room;
        if (body.len == 0 or fixed >= self.result_budget) return null;
        const room = self.result_budget - fixed;
        const body_tokens = @max(try self.model.count(self.model.context, body), 1);
        const density = @as(f64, @floatFromInt(body.len)) / @as(f64, @floatFromInt(body_tokens));
        const share = tools.bash.head_lines + tools.bash.tail_lines;

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.alloc);
        var scale: f64 = 0.9;
        var rounds: usize = 0;
        while (true) : (rounds += 1) {
            // After a dozen misses keep nothing of the body: the notes fit.
            if (rounds == 12) scale = 0;
            const bytes = @as(f64, @floatFromInt(room)) * density * scale;
            const head_target = @min(@as(usize, @intFromFloat(bytes * @as(f64, @floatFromInt(tools.bash.head_lines)) / @as(f64, @floatFromInt(share)))), body.len);
            const tail_target = @min(@as(usize, @intFromFloat(bytes * @as(f64, @floatFromInt(tools.bash.tail_lines)) / @as(f64, @floatFromInt(share)))), body.len - head_target);
            // The head ends after a newline and the tail starts after one;
            // a line longer than its share is cut at a code point instead.
            const head_end = if (std.mem.lastIndexOfScalar(u8, body[0..head_target], '\n')) |nl| nl + 1 else utf8Boundary(body, head_target);
            const from = body.len - tail_target;
            var tail_start = if (from == 0 or body[from - 1] == '\n') from else if (std.mem.indexOfScalarPos(u8, body, from, '\n')) |nl| nl + 1 else body.len;
            if (tail_start == body.len and tail_target > 0) tail_start = utf8Forward(body, from);
            tail_start = @max(tail_start, head_end);
            const cut = body[head_end..tail_start];
            // A swallowed elision marker stands for the lines it counts.
            const cut_lines = countLines(cut) + omittedIn(cut);

            out.clearRetainingCapacity();
            try out.appendSlice(self.alloc, body[0..head_end]);
            if (head_end > 0 and body[head_end - 1] != '\n') try out.append(self.alloc, '\n');
            try out.print(self.alloc, "[… {d} line{s} cut to fit the context …]", .{ cut_lines, if (cut_lines == 1) "" else "s" });
            if (tail_start < body.len) try out.append(self.alloc, '\n');
            try out.appendSlice(self.alloc, body[tail_start..]);
            try out.appendSlice(self.alloc, trailer);
            if (scale == 0 or try self.model.count(self.model.context, out.items) <= self.result_budget) {
                const total_lines = countLines(text) + omittedIn(cut);
                return .{
                    .text = try out.toOwnedSlice(self.alloc),
                    .kept_lines = total_lines - cut_lines,
                    .total_lines = total_lines,
                    .middle_cut = cut_lines,
                };
            }
            scale *= 0.8;
        }
    }

    /// Looks up a registered tool and runs it. An unknown name is a typed
    /// error result, not a failure (docs/spec.md § The loop).
    fn runTool(self: *Agent, call: Profile.ToolCall) Allocator.Error!tools.Result {
        const tool = tools.findOffered(self.workspace.offeredTools(), call.name) orelse
            return tools.fail(self.alloc, "{s} is not a tool I have", .{call.name});
        if (try tools.checkArguments(self.alloc, tool, call.arguments)) |problem| return problem;
        return tool.run(self.workspace, self.alloc, call.arguments);
    }

    /// Drops the oldest prior turn from the model's view. Returns false when
    /// only the turn in progress remains. A turn boundary is the next user
    /// message, so a turn's calls and results are dropped together and the
    /// history stays valid.
    fn dropOldestTurn(self: *Agent) !bool {
        if (self.turn_start == 0) return false;
        var end = self.turn_start;
        var i: usize = 1;
        while (i < self.turn_start) : (i += 1) {
            if (self.history.items[i].role == .user) {
                end = i;
                break;
            }
        }
        for (self.history.items[0..end]) |item| self.freeItem(item);
        const remaining = self.history.items.len - end;
        std.mem.copyForwards(Item, self.history.items[0..remaining], self.history.items[end..]);
        self.history.shrinkRetainingCapacity(remaining);
        self.turn_start -= end;
        try self.events.record(self.events.context, .{ .compaction = .{ .first_kept = end, .reason = "context_full" } });
        return true;
    }

    /// Takes ownership of `images` (images and clips, sorted here images
    /// first) whatever happens.
    fn appendItem(self: *Agent, role: Profile.Role, content: []const u8, reasoning: []const u8, tool_calls: []const Profile.ToolCall, tool_call_id: ?u32, images: []Image) !void {
        errdefer freeImages(self.alloc, images);
        std.sort.insertion(Image, images, {}, imagesFirst);
        const refs, const clips = try mediaRefs(self.alloc, images);
        errdefer {
            self.alloc.free(refs);
            self.alloc.free(clips);
        }
        const owned_content = try self.alloc.dupe(u8, content);
        errdefer self.alloc.free(owned_content);
        const owned_reasoning = try self.alloc.dupe(u8, reasoning);
        errdefer self.alloc.free(owned_reasoning);
        const calls = try self.alloc.alloc(Profile.ToolCall, tool_calls.len);
        var done: usize = 0;
        errdefer {
            for (calls[0..done]) |call| {
                self.alloc.free(call.name);
                self.alloc.free(call.arguments);
            }
            self.alloc.free(calls);
        }
        for (tool_calls, 0..) |call, i| {
            const name = try self.alloc.dupe(u8, call.name);
            errdefer self.alloc.free(name);
            const arguments = try self.alloc.dupe(u8, call.arguments);
            calls[i] = .{ .id = call.id, .name = name, .arguments = arguments, .repaired = call.repaired };
            done = i + 1;
        }
        try self.history.append(self.alloc, .{
            .role = role,
            .content = owned_content,
            .reasoning = owned_reasoning,
            .tool_calls = calls,
            .tool_call_id = tool_call_id,
            .images = images,
            .refs = refs,
            .clips = clips,
        });
    }

    fn clearHistory(self: *Agent) void {
        for (self.history.items) |item| self.freeItem(item);
        self.history.clearRetainingCapacity();
    }

    fn clearCalls(self: *Agent) void {
        for (self.calls.items) |call| {
            self.alloc.free(call.name);
            self.alloc.free(call.arguments);
        }
        self.calls.clearRetainingCapacity();
        for (self.cut_calls.items) |cut| cut.deinit(self.alloc);
        self.cut_calls.clearRetainingCapacity();
    }

    /// Keeps a dropped call for `substituteCuts`, which formats the result
    /// text once the step's stop reason is known.
    fn keepCut(self: *Agent, cut: inference.events.ToolCut) !void {
        var kept: CutCall = .{ .reason = cut.reason, .at = cut.at, .bytes = cut.bytes };
        errdefer kept.deinit(self.alloc);
        kept.name = try self.alloc.dupe(u8, cut.name);
        kept.hint = try self.alloc.dupe(u8, cut.hint);
        kept.head = try self.alloc.dupe(u8, cut.head);
        kept.tail = try self.alloc.dupe(u8, cut.tail);
        try self.cut_calls.append(self.alloc, kept);
    }

    fn formatCutMessage(self: *Agent, cut: *const CutCall, stop: inference.engine.StopReason) ![]u8 {
        var message: std.Io.Writer.Allocating = .init(self.alloc);
        defer message.deinit();
        const w = &message.writer;
        const label = if (cut.name.len > 0) cut.name else "a tool call";
        if (cut.reason == .unclosed and stop == .token_budget) {
            try w.print("{s}: the call ({d} bytes) hit the step's output token limit before it closed.", .{ label, cut.bytes });
        } else {
            try w.print("{s}: the call ({d} bytes) did not parse: ", .{ label, cut.bytes });
            switch (cut.reason) {
                .unclosed => try w.writeAll("the output stopped before the call was closed."),
                .no_name => try w.writeAll("no tool name could be read."),
                .invalid_escape => try w.print("an invalid escape at byte {d}", .{cut.at}),
                // Reading ran off the end: a list or object was never closed.
                .malformed => if (cut.at >= cut.bytes)
                    try w.print("it ended (byte {d}) with a `[` or `{{` left open", .{cut.at})
                else
                    try w.print("its syntax broke at byte {d}", .{cut.at}),
            }
            switch (cut.reason) {
                .invalid_escape, .malformed => if (cutExcerpt(.{
                    .bytes = cut.bytes,
                    .reason = cut.reason,
                    .at = cut.at,
                    .name = cut.name,
                    .head = cut.head,
                    .tail = cut.tail,
                })) |near|
                    try w.print(", here: \"{s}<<HERE>>{s}\".", .{ near.before, near.after })
                else
                    try w.writeByte('.'),
                else => {},
            }
        }
        if (cut.hint.len > 0) try w.print(" {s}", .{cut.hint});
        if (cut.bytes > large_call_bytes) try w.writeAll(" A call this large is fragile: split the file into smaller files (markup, style, script, modules), or write a large single file in parts with write_file (append: true).");
        try w.writeAll(" Nothing ran.");
        return try message.toOwnedSlice();
    }

    /// The line of a dropped call around where reading stopped, at most
    /// `excerpt_bytes` each side, when the kept ends of the body hold it.
    fn cutExcerpt(cut: inference.events.ToolCut) ?struct { before: []const u8, after: []const u8 } {
        const excerpt_bytes = 32;
        const text, const at = if (cut.at < cut.head.len)
            .{ cut.head, cut.at }
        else if (cut.tail.len > 0 and cut.at >= cut.bytes -| cut.tail.len and cut.at - (cut.bytes -| cut.tail.len) <= cut.tail.len)
            .{ cut.tail, cut.at - (cut.bytes -| cut.tail.len) }
        else
            return null;
        var start = at -| excerpt_bytes;
        if (std.mem.lastIndexOfScalar(u8, text[start..at], '\n')) |nl| start += nl + 1;
        while (start < at and (text[start] & 0xc0) == 0x80) start += 1;
        var end = @min(text.len, at + excerpt_bytes);
        if (std.mem.indexOfScalar(u8, text[at..end], '\n')) |nl| end = at + nl;
        while (end > at and end < text.len and (text[end] & 0xc0) == 0x80) end -= 1;
        return .{ .before = text[start..at], .after = text[at..end] };
    }

    /// Appends a call for each dropped one, named for its tool when the
    /// model named an offered tool, else `invalid_call`, with no arguments:
    /// the body never enters the history. `execute` answers it with the
    /// kept message instead of running it.
    fn substituteCuts(self: *Agent, stop: inference.engine.StopReason) !void {
        for (self.cut_calls.items) |*cut| {
            cut.message = try self.formatCutMessage(cut, stop);
            const offered = cut.name.len > 0 and tools.findOffered(self.workspace.offeredTools(), cut.name) != null;
            const name = try self.alloc.dupe(u8, if (offered) cut.name else "invalid_call");
            errdefer self.alloc.free(name);
            const arguments = try self.alloc.dupe(u8, "{}");
            errdefer self.alloc.free(arguments);
            cut.index = self.calls.items.len;
            try self.calls.append(self.alloc, .{ .id = 0, .name = name, .arguments = arguments });
        }
    }

    /// The kept message when `index` of this step's calls stands for a
    /// dropped one.
    fn cutMessage(self: *const Agent, index: usize) ?[]const u8 {
        for (self.cut_calls.items) |cut| if (cut.index == index) return cut.message;
        return null;
    }

    fn freeItem(self: *Agent, item: Item) void {
        self.alloc.free(item.content);
        self.alloc.free(item.reasoning);
        for (item.tool_calls) |call| {
            self.alloc.free(call.name);
            self.alloc.free(call.arguments);
        }
        if (item.tool_calls.len != 0) self.alloc.free(item.tool_calls);
        freeImages(self.alloc, item.images);
        self.alloc.free(item.refs);
        self.alloc.free(item.clips);
    }

    fn turnCount(self: *const Agent) usize {
        var count: usize = 0;
        for (self.history.items) |item| {
            if (item.role == .user) count += 1;
        }
        return count;
    }

    fn engineSink(self: *Agent) completer.Sink {
        return .{ .context = self, .call = engineEvent };
    }

    fn engineEvent(context: *anyopaque, e: inference.events.Event) anyerror!void {
        const self: *Agent = @ptrCast(@alignCast(context));
        try self.feed(e);
    }

    /// Maps one engine event: reasoning and answer text forward live, a
    /// decoded `tool_call` is retained for execution after the step, and
    /// `stop` is the loop's to publish.
    fn feed(self: *Agent, e: inference.events.Event) !void {
        switch (e) {
            .thinking => |text| {
                if (!self.thinking_open) self.thinking_started = std.Io.Clock.awake.now(self.io);
                self.thinking_open = true;
                try self.thinking.writer.writeAll(text);
                try self.events.send(self.events.context, .{ .thinking_delta = text });
                // A message steered while the step only reasons stops it at
                // the next checkpoint, so the model reasons again with it
                // in view instead of finishing a line of thought first.
                if (self.steering.items.len > 0 and !self.steer_break and self.answer.written().len == 0 and self.calls.items.len == 0) {
                    self.steer_break = true;
                    interrupt.request();
                }
            },
            .answer => |text| {
                if (self.thinking_open and !self.thinking_ended) try self.endThinking();
                try self.answer.writer.writeAll(text);
                try self.events.send(self.events.context, .{ .answer_delta = text });
            },
            // The profile decoded a native call; the host assigns its
            // correlation id once the step completes.
            .tool_progress => |p| {
                if (self.thinking_open and !self.thinking_ended) try self.endThinking();
                try self.events.send(self.events.context, .{ .call_progress = .{ .bytes = p.bytes, .body = p.body } });
                if (self.bash_write_abort == null and p.bytes >= 512) {
                    var arena = std.heap.ArenaAllocator.init(self.alloc);
                    defer arena.deinit();
                    const peeked = try peek_mod.peek(arena.allocator(), p.body);
                    if (std.mem.eql(u8, peeked.name, "bash")) if (peeked.get("command")) |cmd| {
                        // Wait until the opening command line is complete before judging it.
                        if (std.mem.indexOfScalar(u8, cmd.value, '\n')) |nl| {
                            if (tools.bash.authoredWrite(cmd.value, self.workspace.root)) |target| {
                                const head = std.mem.trim(u8, cmd.value[0..nl], " \t\r");
                                var kept = head[0..@min(head.len, 160)];
                                while (kept.len > 0 and !std.unicode.utf8ValidateSlice(kept)) kept = kept[0 .. kept.len - 1];
                                const target_owned = try self.alloc.dupe(u8, target);
                                errdefer self.alloc.free(target_owned);
                                const preview = try std.fmt.allocPrint(self.alloc, "{s}\n# [stopped early]", .{kept});
                                self.bash_write_abort = .{ .target = target_owned, .preview = preview };
                                interrupt.request();
                            }
                        }
                    };
                }
            },
            .tool_cut => |cut| {
                try self.events.send(self.events.context, .{ .call_progress = .{ .bytes = 0 } });
                if (self.bash_write_abort != null) {
                    try self.events.send(self.events.context, .{ .notice = "  — stopped a bash file write early; nothing ran, and the model is told why" });
                    return;
                }
                var note: [160]u8 = undefined;
                const why: []const u8 = switch (cut.reason) {
                    .unclosed => "was cut off",
                    .no_name => "named no tool",
                    .invalid_escape => "had an invalid escape",
                    .malformed => "did not parse",
                };
                try self.events.send(self.events.context, .{ .notice = std.fmt.bufPrint(&note, "  — a {s} call of {d} bytes {s}; nothing ran, and the model is told why", .{ if (cut.name.len > 0) cut.name else "tool", cut.bytes, why }) catch "  — a tool call did not parse; nothing ran" });
                try self.keepCut(cut);
            },
            .tool_call => |call| {
                const name = try self.alloc.dupe(u8, call.name);
                errdefer self.alloc.free(name);
                const arguments = try self.alloc.dupe(u8, call.arguments);
                errdefer self.alloc.free(arguments);
                try self.calls.append(self.alloc, .{ .id = 0, .name = name, .arguments = arguments, .repaired = call.repaired });
            },
            .stop => {},
        }
    }

    fn emitTurnEnd(self: *Agent, stop: Stop) !void {
        try self.events.send(self.events.context, .{
            .turn_end = .{
                // The step budget already announced itself with a notice; the
                // output budget is the step's own stop.
                .stop = switch (stop) {
                    .done => if (self.last_stop == .token_budget) .token_budget else .eos,
                    .budget => .eos,
                    .cancelled => .cancelled,
                },
                .stats = .{
                    .prompt_tokens = self.agg_prompt_tokens,
                    .generated = self.agg_generated,
                    .prefill_seconds = self.agg_prefill_seconds,
                    .decode_seconds = self.agg_decode_seconds,
                    .tool_seconds = self.agg_tool_seconds,
                    .wall_seconds = seconds(self.turn_started.durationTo(std.Io.Clock.awake.now(self.io))),
                    .accepted_per_step = if (self.agg_speculative_steps > 0) @as(f64, @floatFromInt(self.agg_accepted_drafts)) / @as(f64, @floatFromInt(self.agg_speculative_steps)) else null,
                    .replay = if (self.agg_replay) |r| .{ .cause = @tagName(r.cause), .prefilled = self.agg_replay_prefilled, .restored = r.restored } else null,
                    .results_cut = self.turn_clipped,
                    .results_elided = self.turn_cuts.results,
                    .turns_dropped = self.turn_cuts.turns,
                    .steps = self.steps_done - self.run_from,
                    .unverified_edits = self.dirty_since_check,
                    .compactions = self.turn_compactions,
                },
            },
        });
    }
};

/// The tool definitions handed to the profile, in registry order. The names,
/// descriptions, and schemas borrow the static registry; the slice is owned.
fn toolDefs(alloc: Allocator, offer: tools.Offered) Allocator.Error![]Profile.ToolDefinition {
    const offered = tools.offered(offer);
    const defs = try alloc.alloc(Profile.ToolDefinition, offered.len);
    for (offered, 0..) |tool, i| {
        defs[i] = .{ .name = tool.name, .description = tool.description, .parameters = tool.parameters };
    }
    return defs;
}

/// What compaction cut while one step was retried, so the transcript says
/// it once: whole earlier turns dropped, and results of the turn in
/// progress made stubs.
const Cuts = struct {
    turns: usize = 0,
    results: usize = 0,
    /// Steps whose reasoning left the model's view.
    reasoning: usize = 0,
    /// Write and edit calls shortened to a stub.
    arguments: usize = 0,
    /// Measured conversation tokens before and after the compaction pass.
    before: usize = 0,
    after: usize = 0,
};

/// A file in the hand-off ledger. Owned strings.
const Touched = struct { path: []u8, summary: []u8 };

/// Target path and opening command line of a streaming `bash` write aborted
/// early in `feed`. Owned strings.
const BashWriteAbort = struct {
    target: []u8,
    preview: []u8,

    fn deinit(self: BashWriteAbort, alloc: Allocator) void {
        alloc.free(self.target);
        alloc.free(self.preview);
    }
};

/// Collects the hand-off step's answer; its reasoning is not shown.
const Collector = struct {
    answer: std.Io.Writer.Allocating,
    calls: usize = 0,

    fn event(context: *anyopaque, e: inference.events.Event) anyerror!void {
        const self: *Collector = @ptrCast(@alignCast(context));
        switch (e) {
            .answer => |text| try self.answer.writer.writeAll(text),
            .tool_call, .tool_cut => self.calls += 1,
            else => {},
        }
    }
};

/// The share of the prompt ceiling past which a turn starts with a
/// compaction, so its steps do not begin a step from the window's edge.
const near_full_percent = 85;

/// Steps whose reasoning and write arguments stay in view when earlier
/// ones are cut: the model's latest work.
const keep_steps: usize = 2;

/// Consolidated compaction banner: `── context compacted · before → after
/// tokens (details)` when the token delta is known, else `── context compacted
/// · details`; falls back to `── context compacted` if `buf` is too small.
fn formatCompactionNotice(buf: []u8, cuts: Cuts) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    writeCompactionNotice(&w, cuts) catch return "── context compacted";
    return w.buffered();
}

fn writeCompactionNotice(w: *std.Io.Writer, cuts: Cuts) std.Io.Writer.Error!void {
    try w.writeAll("── context compacted · ");
    const has_tokens = cuts.before > cuts.after and cuts.after > 0;
    if (has_tokens) {
        try w.print("{f} → {f} tokens (", .{ values.grouped(cuts.before), values.grouped(cuts.after) });
    }
    var sep: []const u8 = "";
    const parts = [_]struct { n: usize, singular: []const u8, plural: []const u8 }{
        .{ .n = cuts.reasoning, .singular = "earlier thought dropped", .plural = "earlier thoughts dropped" },
        .{ .n = cuts.arguments, .singular = "earlier file write shortened", .plural = "earlier file writes shortened" },
        .{ .n = cuts.turns, .singular = "older turn dropped", .plural = "older turns dropped" },
        .{ .n = cuts.results, .singular = "earlier tool result elided", .plural = "earlier tool results elided" },
    };
    for (parts) |part| if (part.n > 0) {
        try w.print("{s}{d} {s}", .{ sep, part.n, if (part.n == 1) part.singular else part.plural });
        sep = ", ";
    };
    if (has_tokens) try w.writeByte(')');
}

/// What an elided tool result becomes: one line naming the call and the
/// result's size. Shared with `resume`, which replays elisions.
/// `text` up to its first newline.
fn firstLine(text: []const u8) []const u8 {
    return text[0 .. std.mem.indexOfScalar(u8, text, '\n') orelse text.len];
}

pub const elided_prefix = "[result elided to fit the context: ";

pub fn elisionStub(alloc: Allocator, name: []const u8, content: []const u8) Allocator.Error![]u8 {
    return alloc.print("{s}{s}, {d} lines]", .{ elided_prefix, name, countLines(content) });
}

/// The tool a result answered, from the assistant call in `items` that
/// carries its id; "tool" when they do not hold it.
pub fn callName(items: anytype, id: ?u32) []const u8 {
    const wanted = id orelse return "tool";
    for (items) |item| {
        for (item.tool_calls) |call| if (call.id == wanted) return call.name;
    }
    return "tool";
}

fn countLines(text: []const u8) usize {
    if (text.len == 0) return 0;
    const trailing: usize = if (text[text.len - 1] == '\n') 1 else 0;
    return std.mem.count(u8, text, "\n") + 1 - trailing;
}

/// Where a command's trailing `[bash: …]` notes begin: the newline before
/// the first of the run of lines that start with the prefix and end the
/// text, or `text.len` when it ends with none.
fn trailerStart(text: []const u8) usize {
    var start = text.len;
    while (std.mem.lastIndexOfScalar(u8, text[0..start], '\n')) |nl| {
        if (!std.mem.startsWith(u8, text[nl + 1 .. start], tools.bash.note_prefix)) break;
        start = nl;
    }
    return start;
}

/// The lines `bash`'s elision markers in `text` stand for, less the marker
/// lines themselves.
fn omittedIn(text: []const u8) usize {
    var extra: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, tools.bash.note_prefix) or !std.mem.endsWith(u8, line, tools.bash.omitted_suffix)) continue;
        const digits = line[tools.bash.note_prefix.len .. line.len - tools.bash.omitted_suffix.len];
        const count = std.fmt.parseInt(usize, digits, 10) catch continue;
        extra += count -| 1;
    }
    return extra;
}

/// `at` moved forward to the start of the next code point.
fn utf8Forward(text: []const u8, at: usize) usize {
    var i = at;
    while (i < text.len and (text[i] & 0xC0) == 0x80) i += 1;
    return i;
}

/// `at` moved back to the start of the code point it falls in.
fn utf8Boundary(text: []const u8, at: usize) usize {
    var i = at;
    while (i > 0 and i < text.len and (text[i] & 0xC0) == 0x80) i -= 1;
    return i;
}

/// The 1-based `offset` a `read_file` call asked for, 1 when absent or
/// unreadable: the continuation note counts from it.
fn readOffset(alloc: Allocator, arguments: []const u8) usize {
    const parsed = std.json.parseFromSlice(struct { offset: ?usize = null }, alloc, arguments, .{ .ignore_unknown_fields = true }) catch return 1;
    defer parsed.deinit();
    return parsed.value.offset orelse 1;
}

fn seconds(duration: std.Io.Duration) f64 {
    return @as(f64, @floatFromInt(duration.nanoseconds)) / std.time.ns_per_s;
}

// ----- tests -----

const testing = std.testing;

/// A scripted `Model`: each `run` emits the next answer text and, when one is
/// scripted, the calls the profile would have decoded. No engine, no tokens,
/// no clock.
const Stub = struct {
    answers: []const []const u8,
    /// One entry per step that produced calls; missing steps produce none.
    calls: []const []const Profile.ToolCall = &.{},
    /// Calls the profile dropped, per step, sent after the decoded ones.
    cuts: []const []const inference.events.ToolCut = &.{},
    /// Reasoning text per step, sent before the answer; missing steps think
    /// nothing.
    thinking: []const []const u8 = &.{},
    stops: []const engine.StopReason = &.{},
    index: usize = 0,
    /// When set, the run at this answer index reports `ContextFull` once
    /// instead of answering, to exercise compaction.
    context_full_at: ?usize = null,
    /// Reasoning per step sent after the answer, as a step that has begun
    /// its output would.
    late_thinking: []const []const u8 = &.{},
    /// Stops a step as the engine does when the interrupt is requested
    /// after its reasoning, early or late: cancelled, no calls.
    honor_interrupt: bool = false,
    /// Presses Ctrl-C on this agent right after the step's reasoning.
    cancel_agent: ?*Agent = null,
    /// Reports the step at this index as one whose reasoning the engine cut.
    cut_at: ?usize = null,
    /// Turn ends the loop offered to the cache.
    checkpoints: usize = 0,
    /// What `checkpoint` answers instead of a save, when set.
    checkpoint_failure: ?anyerror = null,
    /// The window `compact` measures against; a zero ceiling compacts as
    /// far as the floors allow.
    window_now: Window = .{ .capacity = 0, .reserve = 0 },
    /// When set, the run at this answer index stops at the window's end
    /// once, without consuming its answer.
    window_end_at: ?usize = null,
    /// When set, every run at this index stops at the window's end.
    window_end_always: ?usize = null,

    fn model(self: *Stub) Model {
        return .{ .context = self, .run = run, .count = count, .window = window, .measure = measure, .checkpoint = checkpoint };
    }
    fn window(context: *anyopaque) Window {
        const self: *Stub = @ptrCast(@alignCast(context));
        return self.window_now;
    }
    /// The messages after the system block at `count`'s density, plus
    /// four tokens of framing each.
    fn measure(context: *anyopaque, messages: []const Profile.Message, _: []const Profile.ToolDefinition) anyerror!usize {
        var total: usize = 0;
        for (messages) |m| {
            if (m.role == .system) continue;
            total += 4 + try count(context, m.content) + try count(context, m.reasoning_content);
            for (m.tool_calls) |call| total += try count(context, call.name) + try count(context, call.arguments);
        }
        return total;
    }
    fn checkpoint(context: *anyopaque) completer.Checkpoint {
        const self: *Stub = @ptrCast(@alignCast(context));
        self.checkpoints += 1;
        if (self.checkpoint_failure) |err| return .{ .failed = err };
        return .{ .saved = .{ .bytes = self.checkpoints, .digest = 7 } };
    }
    /// Four bytes per token: a fixed density the budget tests can compute.
    fn count(_: *anyopaque, text: []const u8) anyerror!usize {
        return @divCeil(text.len, 4);
    }
    fn run(context: *anyopaque, messages: []const Profile.Message, definitions: []const Profile.ToolDefinition, images: []const Image, sink: *completer.Sink) anyerror!Reply {
        _ = messages;
        _ = definitions;
        _ = images;
        const self: *Stub = @ptrCast(@alignCast(context));
        if (self.context_full_at) |at| {
            if (self.index == at) {
                self.context_full_at = null;
                return error.ContextFull;
            }
        }
        const ran_out = if (self.window_end_at == self.index) blk: {
            self.window_end_at = null;
            break :blk true;
        } else self.window_end_always == self.index;
        if (ran_out) {
            try sink.send(.{ .thinking = "out of room" });
            return .{ .outcome = .{ .stop = .token_budget, .timing = .{ .prompt_tokens = 1, .generated_tokens = 1 } }, .window_end = true };
        }
        if (self.index >= self.answers.len) return error.NoScript;
        const i = self.index;
        self.index += 1;
        const text = self.answers[i];
        if (i < self.thinking.len and self.thinking[i].len > 0) try sink.send(.{ .thinking = self.thinking[i] });
        if (self.cancel_agent) |agent| {
            interrupt.request();
            agent.userCancelled();
        }
        if (self.honor_interrupt and interrupt.requested()) return .{ .outcome = .{
            .stop = .cancelled,
            .timing = .{ .prompt_tokens = 1, .generated_tokens = 1 },
        } };
        // Feed in two pieces: the sink must survive a split piece.
        if (text.len > 0) {
            const half = text.len / 2;
            try sink.send(.{ .answer = text[0..half] });
            try sink.send(.{ .answer = text[half..] });
        }
        if (i < self.late_thinking.len and self.late_thinking[i].len > 0) {
            try sink.send(.{ .thinking = self.late_thinking[i] });
            if (self.honor_interrupt and interrupt.requested()) return .{ .outcome = .{
                .stop = .cancelled,
                .timing = .{ .prompt_tokens = 1, .generated_tokens = 1 },
            } };
        }
        if (i < self.calls.len) {
            for (self.calls[i]) |call| try sink.send(.{ .tool_call = call });
        }
        if (i < self.cuts.len) {
            for (self.cuts[i]) |cut| try sink.send(.{ .tool_cut = cut });
        }
        return .{ .outcome = .{
            .stop = if (i < self.stops.len) self.stops[i] else .eos,
            .timing = .{ .prompt_tokens = 1, .generated_tokens = 1 },
            .reasoning_cut = self.cut_at == i,
        } };
    }
};

const Capture = struct {
    alloc: Allocator,
    records: usize = 0,
    assistant_records: usize = 0,
    /// Calls carried by recorded assistant entries: the session must see the
    /// same host ids the history does.
    recorded_calls: usize = 0,
    recorded_cuts: usize = 0,
    /// `assistant` records that called tools and still carry a boundary:
    /// a turn ended on its step budget.
    bounded_calls: usize = 0,
    /// `cut` records: calls the profile dropped.
    dropped: usize = 0,
    compactions: usize = 0,
    /// `system` records: the block a resume renders.
    systems: usize = 0,
    notices: usize = 0,
    /// The text of the last notice, for the tests that read it.
    last_notice: std.ArrayList(u8) = .empty,
    thinking_ends: usize = 0,
    /// `E` per thinking end, `A` per run of answer text, `C` per call: the
    /// order a block closes in relative to what follows it.
    order: std.ArrayList(u8) = .empty,
    answers: std.Io.Writer.Allocating,
    results: std.ArrayList([]u8) = .empty,
    /// The detail row of the last tool result.
    last_summary: std.ArrayList(u8) = .empty,
    calls: usize = 0,
    diffs: usize = 0,
    turn_end: usize = 0,
    last_turn_stop: ?event_mod.StopReason = null,
    last_turn_stats: event_mod.TurnStats = .{},

    fn init(alloc: Allocator) Capture {
        return .{ .alloc = alloc, .answers = .init(alloc) };
    }
    fn deinit(self: *Capture) void {
        self.answers.deinit();
        self.order.deinit(self.alloc);
        self.last_notice.deinit(self.alloc);
        self.last_summary.deinit(self.alloc);
        for (self.results.items) |text| self.alloc.free(text);
        self.results.deinit(self.alloc);
    }
    fn eventsSeam(self: *Capture) Events {
        return .{ .context = self, .send = send, .record = record };
    }
    fn send(context: *anyopaque, e: Event) anyerror!void {
        const self: *Capture = @ptrCast(@alignCast(context));
        switch (e) {
            .answer_delta => |text| {
                try self.answers.writer.writeAll(text);
                const last = self.order.getLastOrNull();
                if (last == null or last.? != 'A') try self.order.append(self.alloc, 'A');
            },
            .tool_call => {
                self.calls += 1;
                try self.order.append(self.alloc, 'C');
            },
            .tool_result => |result| {
                try self.results.append(self.alloc, try self.alloc.dupe(u8, result.text));
                self.last_summary.clearRetainingCapacity();
                try self.last_summary.appendSlice(self.alloc, result.summary);
            },
            .diff => self.diffs += 1,
            .turn_end => |end| {
                self.turn_end += 1;
                self.last_turn_stop = end.stop;
                self.last_turn_stats = end.stats;
            },
            .notice => |text| {
                self.notices += 1;
                self.last_notice.clearRetainingCapacity();
                try self.last_notice.appendSlice(self.alloc, text);
            },
            .thinking_end => {
                self.thinking_ends += 1;
                try self.order.append(self.alloc, 'E');
            },
            else => {},
        }
    }
    fn record(context: *anyopaque, entry: Record) anyerror!void {
        const self: *Capture = @ptrCast(@alignCast(context));
        self.records += 1;
        switch (entry) {
            .assistant => |step| {
                self.assistant_records += 1;
                self.recorded_calls += step.calls.len;
                if (step.calls.len > 0 and step.boundary != null) self.bounded_calls += 1;
                if (step.reasoning_cut) self.recorded_cuts += 1;
            },
            .compaction => self.compactions += 1,
            .cut => self.dropped += 1,
            .system => self.systems += 1,
            else => {},
        }
    }
};

/// A temp workspace plus the canonical root the tests free.
const Fixture = struct {
    tmp: testing.TmpDir,
    ws: tools.Workspace,
    root: [:0]u8,

    fn init(alloc: Allocator) !Fixture {
        var tmp = testing.tmpDir(.{});
        const root = try tmp.dir.realPathFileAlloc(testing.io, ".", alloc);
        return .{ .tmp = tmp, .ws = .{ .io = testing.io, .dir = tmp.dir, .root = root }, .root = root };
    }
    fn deinit(self: *Fixture, alloc: Allocator) void {
        self.tmp.cleanup();
        alloc.free(self.root);
    }
};

const read_hello: Profile.ToolCall = .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"hello.txt\"}" };
const read_a: Profile.ToolCall = .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"a.txt\"}" };
const write_new: Profile.ToolCall = .{ .id = 0, .name = "write_file", .arguments = "{\"path\":\"new.txt\",\"content\":\"hello\"}" };

const search_zig: Profile.ToolCall = .{ .id = 0, .name = "web_search", .arguments = "{\"query\":\"zig std.http\"}" };

test "web off: no web definitions or guidelines, and a web call is not a tool" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{ "Searching.\n", "I cannot search." }, .calls = &.{&.{search_zig}} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(@as(usize, 6), agent.tool_defs.len);
    try testing.expect(std.mem.indexOf(u8, agent.system, "web_search") == null);
    _ = try agent.turn("search the web", &.{});
    try testing.expectEqual(Profile.Role.tool, agent.history.items[2].role);
    try testing.expectEqualStrings("web_search is not a tool I have", agent.history.items[2].content);
}

test "web on: eight definitions, the web guidelines, and a search answered by the service" {
    const alloc = testing.allocator;
    var fake: web.Fake = try .init(testing.io, &.{.{ .status = 200, .body =
        \\{"query":"zig std.http","provider":"parallel","results":[{"title":"std.http.Client","url":"https://ziglang.org/std/","snippet":"An HTTP client.","snippets":[],"published":null}],"providers_failed":[]}
    }});
    var task = try testing.io.concurrent(web.Fake.serve, .{ &fake, testing.io });
    defer fake.stop(testing.io, &task);
    var buffer: [64]u8 = undefined;
    var service: web.Service = .init(alloc, testing.io, fake.base(&buffer), "nuclis/test");
    defer service.deinit();

    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    fixture.ws.web = &service;
    var stub: Stub = .{ .answers = &.{ "Searching.\n", "Found it." }, .calls = &.{&.{search_zig}} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(@as(usize, 8), agent.tool_defs.len);
    try testing.expectEqualStrings("web_fetch", agent.tool_defs[7].name);
    try testing.expect(std.mem.indexOf(u8, agent.system, "- web_search: search for the concept") != null);
    try testing.expect(std.mem.indexOf(u8, agent.system, "- web_fetch: fetch a URL") != null);
    _ = try agent.turn("how do I make an HTTP request in zig?", &.{});
    try testing.expectEqualStrings("1. std.http.Client — https://ziglang.org/std/\n   An HTTP client.", agent.history.items[2].content);
    try testing.expectEqualStrings("/v1/search?q=zig%20std.http&n=8", fake.target(0));
    try testing.expect(std.mem.indexOf(u8, agent.system, "web_context") == null);
}

test "context tier: nine definitions, the web_context guideline, and the allowance per turn" {
    const alloc = testing.allocator;
    const context_body =
        \\{"query":"zig 0.15 usingnamespace","provider":"brave","sources":[{"url":"https://ziglang.org/n","title":"Release Notes","snippets":["usingnamespace is removed."]}],"providers_failed":[]}
    ;
    var fake: web.Fake = try .init(testing.io, &.{
        .{ .status = 200, .body = "{\"version\":\"0.5.0\",\"providers\":{\"brave\":\"ok\"},\"endpoints\":[\"/v1/context\"]}" },
        .{ .status = 200, .body = context_body },
    });
    var task = try testing.io.concurrent(web.Fake.serve, .{ &fake, testing.io });
    defer fake.stop(testing.io, &task);
    var buffer: [64]u8 = undefined;
    var service: web.Service = .init(alloc, testing.io, fake.base(&buffer), "nuclis/test");
    defer service.deinit();
    try service.probe(alloc);

    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    fixture.ws.web = &service;
    const ask: Profile.ToolCall = .{ .id = 0, .name = "web_context", .arguments = "{\"query\":\"zig 0.15 usingnamespace\"}" };
    var stub: Stub = .{ .answers = &.{ "Reading.\n", "It is removed." }, .calls = &.{&.{ask}} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(@as(usize, 9), agent.tool_defs.len);
    try testing.expectEqualStrings("web_context", agent.tool_defs[8].name);
    try testing.expect(std.mem.indexOf(u8, agent.system, "- web_context: answer a question") != null);
    // A spent allowance from an earlier turn is whole again at the next.
    service.billed = web.client.max_billed_calls;
    _ = try agent.turn("what replaces usingnamespace?", &.{});
    try testing.expectEqualStrings("1. Release Notes — https://ziglang.org/n\n   usingnamespace is removed.", agent.history.items[2].content);
    try testing.expectEqualStrings("/v1/context?q=zig%200.15%20usingnamespace&tokens=2048&urls=8", fake.target(1));
    try testing.expectEqual(@as(u8, 1), service.billed);
}

test "a fetch asks for the page the result budget holds, and a cut of it restates the offset" {
    const alloc = testing.allocator;
    // A service that answers more than was asked: 80 lines of 29 characters
    // from offset 100, past the stub's 256-token floor.
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(alloc);
    try body.appendSlice(alloc, "{\"url\":\"https://e.org/m\",\"provider\":\"local\",\"status\":200,\"content_type\":\"text/html\",\"text\":\"");
    for (0..80) |i| try body.print(alloc, "row {d:0>2} of the page, é.......\\n", .{i});
    try body.appendSlice(alloc, "\",\"start\":100,\"chars\":9000,\"truncated\":false}");
    var fake: web.Fake = try .init(testing.io, &.{.{ .status = 200, .body = body.items }});
    var task = try testing.io.concurrent(web.Fake.serve, .{ &fake, testing.io });
    defer fake.stop(testing.io, &task);
    var buffer: [64]u8 = undefined;
    var service: web.Service = .init(alloc, testing.io, fake.base(&buffer), "nuclis/test");
    defer service.deinit();

    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    fixture.ws.web = &service;
    const read: Profile.ToolCall = .{ .id = 0, .name = "web_fetch", .arguments = "{\"url\":\"https://e.org/m\",\"offset\":100}" };
    var stub: Stub = .{ .answers = &.{ "Reading.\n", "Read." }, .calls = &.{&.{read}} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    _ = try agent.turn("read the page", &.{});
    try testing.expectEqual(min_result_budget, agent.result_budget);
    try testing.expectEqualStrings("/v1/fetch?url=https%3A%2F%2Fe.org%2Fm&start=100&max_chars=704", fake.target(0));

    const shown = agent.history.items[2].content;
    const note_at = std.mem.indexOf(u8, shown, "\n[truncated to fit the context: characters 100 to ") orelse return error.TestUnexpectedResult;
    // Every kept row is whole, 29 characters with its newline (the last one's dropped).
    const rows = std.mem.count(u8, shown[0..note_at], "row ");
    try testing.expect(rows > 0 and rows < 80);
    var expected: [160]u8 = undefined;
    var expected_row: [96]u8 = undefined;
    const note = try std.fmt.bufPrint(&expected, "\n[truncated to fit the context: characters 100 to {d} of 9000 shown; continue with web_fetch offset={d}, or ask the page a question]", .{ 100 + 29 * rows - 1, 100 + 29 * rows - 1 });
    try testing.expect(std.mem.endsWith(u8, shown, note));
    const row = try std.fmt.bufPrint(&expected_row, "characters 100 to {d} of 9000 · cut to fit the context, continue with offset={d}", .{ 100 + 29 * rows - 1, 100 + 29 * rows - 1 });
    try testing.expectEqualStrings(row, capture.last_summary.items);
}

test "a steered message lands after the step's tool results; one left over is taken back" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "hello.txt", .data = "hi there" });
    var stub: Stub = .{
        .answers = &.{ "Reading.\n", "Done." },
        .calls = &.{&.{read_hello}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    // Typed while the first step ran: delivered after its tool result.
    try agent.steer("also count the words");
    try testing.expectEqual(@as(usize, 1), agent.pendingSteering());
    const stop = try agent.turn("what is in hello.txt?", &.{});
    try testing.expectEqual(Stop.done, stop);
    // user, assistant(call), tool, user(steered), assistant(answer).
    try testing.expectEqual(@as(usize, 5), agent.history.items.len);
    try testing.expectEqual(Profile.Role.tool, agent.history.items[2].role);
    try testing.expectEqual(Profile.Role.user, agent.history.items[3].role);
    try testing.expectEqualStrings("also count the words", agent.history.items[3].content);
    try testing.expectEqual(@as(usize, 0), agent.pendingSteering());

    // Steered after the last step: nothing delivers it, the driver takes it back.
    try agent.steer("one more");
    try testing.expectError(error.TooManySteered, blk: {
        try agent.steer("2");
        try agent.steer("3");
        try agent.steer("4");
        break :blk agent.steer("5");
    });
    const left = try agent.takeSteering();
    defer {
        for (left) |text| alloc.free(text);
        alloc.free(left);
    }
    try testing.expectEqual(@as(usize, 4), left.len);
    try testing.expectEqualStrings("one more", left[0]);
    try testing.expectEqual(@as(usize, 0), agent.pendingSteering());
}

test "one call then an answer: the loop executes the call and sends the result back" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "hello.txt", .data = "hi there" });

    var stub: Stub = .{
        .answers = &.{ "Let me read it.\n", "The file says hi there." },
        .calls = &.{&.{read_hello}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    const stop = try agent.turn("what is in hello.txt?", &.{});
    try testing.expectEqual(Stop.done, stop);
    try testing.expectEqual(@as(usize, 1), capture.calls);
    try testing.expectEqual(@as(usize, 1), capture.results.items.len);
    try testing.expectEqualStrings("hi there", capture.results.items[0]);
    // The answer stream is the model's text, calls excluded.
    try testing.expectEqualStrings("Let me read it.\nThe file says hi there.", capture.answers.written());
    try testing.expectEqual(@as(usize, 1), capture.turn_end);
    try testing.expectEqual(@as(usize, 2), capture.assistant_records);
    // The session records the call with the same host id the history carries.
    try testing.expectEqual(@as(usize, 1), capture.recorded_calls);
    // The conversation is native: user, assistant(answer + calls), tool, assistant.
    try testing.expectEqual(@as(usize, 4), agent.history.items.len);
    try testing.expectEqual(Profile.Role.assistant, agent.history.items[1].role);
    try testing.expectEqual(@as(usize, 1), agent.history.items[1].tool_calls.len);
    try testing.expectEqualStrings("read_file", agent.history.items[1].tool_calls[0].name);
    try testing.expectEqualStrings("Let me read it.\n", agent.history.items[1].content);
    try testing.expectEqual(Profile.Role.tool, agent.history.items[2].role);
    try testing.expectEqual(agent.history.items[1].tool_calls[0].id, agent.history.items[2].tool_call_id.?);
    try testing.expect(std.mem.indexOf(u8, agent.history.items[2].content, "hi there") != null);
    try testing.expectEqualStrings("The file says hi there.", agent.history.items[3].content);
    // Only the answer ends the turn: the step that called is no boundary.
    try testing.expectEqual(@as(usize, 1), stub.checkpoints);
}

test "a step whose reasoning was cut says so once and records it" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "hello.txt", .data = "hi there" });
    var stub: Stub = .{
        .answers = &.{ "", "It says hi there." },
        .calls = &.{&.{read_hello}},
        .thinking = &.{ "a long deliberation", "short" },
        .cut_at = 0,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("what is in hello.txt?", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.notices);
    try testing.expectEqual(@as(usize, 1), capture.recorded_cuts);
    try testing.expectEqual(@as(usize, 2), capture.thinking_ends);
}

test "a call whose result is empty still reaches the answer" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "hello.txt", .data = "hi there" });

    // A glob that matches nothing returns no text at all (the summary says
    // "no files"); the loop must feed that empty result back like any other.
    const glob_none: Profile.ToolCall = .{ .id = 0, .name = "glob", .arguments = "{\"pattern\":\"**/*\\\\.py\"}" };
    var stub: Stub = .{
        .answers = &.{ "Checking.\n", "No Python files here." },
        .calls = &.{&.{glob_none}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    const stop = try agent.turn("any python files?", &.{});
    try testing.expectEqual(Stop.done, stop);
    try testing.expectEqual(@as(usize, 1), capture.results.items.len);
    try testing.expectEqualStrings("", capture.results.items[0]);
    try testing.expectEqual(@as(usize, 4), agent.history.items.len);
    try testing.expectEqual(Profile.Role.tool, agent.history.items[2].role);
    try testing.expectEqualStrings("", agent.history.items[2].content);
    try testing.expectEqualStrings("No Python files here.", agent.history.items[3].content);
}

test "a mutation sends a diff event and the model reads the unified change" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "new.txt", .data = "old\n" });
    const edit_call: Profile.ToolCall = .{ .id = 0, .name = "edit_file", .arguments = "{\"path\":\"new.txt\",\"old_string\":\"old\",\"new_string\":\"hello\"}" };
    var stub: Stub = .{
        .answers = &.{ "", "done" },
        .calls = &.{&.{edit_call}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("edit it", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.calls);
    try testing.expectEqual(@as(usize, 1), capture.diffs);
    try testing.expectEqual(@as(usize, 1), capture.results.items.len);
    // `edit_file` echoes the unified diff so the model sees exactly what changed.
    try testing.expect(std.mem.indexOf(u8, agent.history.items[2].content, "-old\n+hello") != null);
    const contents = try fixture.tmp.dir.readFileAlloc(testing.io, "new.txt", alloc, .limited(1024));
    defer alloc.free(contents);
    try testing.expectEqualStrings("hello\n", contents);
}

test "a write_file create or replace draws a diff for the user without echoing it to the model" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{
        .answers = &.{ "", "done" },
        .calls = &.{&.{write_new}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("create it", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.diffs);
    try testing.expectEqualStrings("created new.txt (1 line)", agent.history.items[2].content);

    // Replacing an existing file via `write_file` keeps the diff event for the
    // transcript while returning a compact `+A −R` summary + tail seam.
    var replace_stub: Stub = .{
        .answers = &.{ "", "done" },
        .calls = &.{&.{.{ .id = 0, .name = "write_file", .arguments = "{\"path\":\"new.txt\",\"content\":\"updated\\n\"}" }}},
    };
    var replace_capture = Capture.init(alloc);
    defer replace_capture.deinit();
    var replace_agent = try Agent.init(alloc, testing.io, fixture.ws, replace_stub.model(), replace_capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer replace_agent.deinit();
    try testing.expectEqual(Stop.done, try replace_agent.turn("replace it", &.{}));
    try testing.expectEqual(@as(usize, 1), replace_capture.diffs);
    try testing.expectEqualStrings("replaced new.txt (1 line, +1 −1)\nends at:\n  1: updated", replace_agent.history.items[2].content);
}

test "a result over the context budget is cut at a line and told how to continue" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    // 200 lines of 10 bytes; a default page from line 11 is 120 of them,
    // 300 stub tokens.
    var content: std.Io.Writer.Allocating = .init(alloc);
    defer content.deinit();
    for (1..201) |i| try content.writer.print("line {d:0>4}\n", .{i});
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "long.txt", .data = content.written() });
    var stub: Stub = .{
        .answers = &.{ "", "ok" },
        .calls = &.{&.{.{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"long.txt\",\"offset\":11}" }}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("read it", &.{}));
    // The stub's window has no room, so the budget is its floor.
    try testing.expectEqual(min_result_budget, agent.result_budget);
    const shown = capture.results.items[0];
    // The kept prefix ends on a line boundary and fits the budget.
    const note_at = std.mem.indexOf(u8, shown, "\n[truncated to fit the context: ") orelse return error.TestUnexpectedResult;
    try testing.expect(Stub.count(undefined, shown[0..note_at]) catch unreachable <= min_result_budget);
    try testing.expect(shown[note_at - 1] != '\n');
    try testing.expect(std.mem.startsWith(u8, shown, "line 0011\n"));
    // The note counts from the call's own offset.
    const kept = countLines(shown[0..note_at]);
    // Whole lines: the last kept one is `line` and the number it should be.
    var last_line: [9]u8 = undefined;
    const want_last = try std.fmt.bufPrint(&last_line, "line {d:0>4}", .{10 + kept});
    try testing.expect(std.mem.endsWith(u8, shown[0..note_at], want_last));
    try testing.expect(note_at == want_last.len or shown[note_at - want_last.len - 1] == '\n');
    var expected: [64]u8 = undefined;
    const hint = try std.fmt.bufPrint(&expected, "{d} of 120 lines shown; continue with read_file offset={d},", .{ kept, 11 + kept });
    try testing.expect(std.mem.indexOf(u8, shown, hint) != null);
    // The model reads the cut text, not the whole file.
    try testing.expectEqualStrings(shown, agent.history.items[2].content);

    // A result that fits is left alone.
    try testing.expect((try agent.fit(read_a, "short", null, null)) == null);
}

test "a command's output over the budget is cut in the middle, keeping its tail and exit status" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    // 200 lines of 25 bytes, which bash already elides to 120 and a marker:
    // still about 800 stub tokens, over the 256 floor.
    var stub: Stub = .{
        .answers = &.{ "", "ok" },
        .calls = &.{&.{.{ .id = 0, .name = "bash", .arguments = "{\"command\":\"for i in $(seq -w 1 200); do echo \\\"build step $i of the log\\\"; done; echo 'error: the last failure'; exit 2\"}" }}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("run it", &.{}));
    try testing.expectEqual(min_result_budget, agent.result_budget);
    const shown = capture.results.items[0];
    try testing.expect(Stub.count(undefined, shown) catch unreachable <= min_result_budget);
    // The head, the note at a line boundary, the tail, and the exit status.
    try testing.expect(std.mem.startsWith(u8, shown, "build step 001 of the log\n"));
    const note_at = std.mem.indexOf(u8, shown, "[… ") orelse return error.TestUnexpectedResult;
    try testing.expect(note_at > 0 and shown[note_at - 1] == '\n');
    const note_tail = " lines cut to fit the context …]\n";
    const note_end = std.mem.indexOfPos(u8, shown, note_at, note_tail) orelse return error.TestUnexpectedResult;
    try testing.expect(std.mem.startsWith(u8, shown[note_end + note_tail.len ..], "build step "));
    try testing.expect(std.mem.endsWith(u8, shown, "build step 200 of the log\nerror: the last failure\n\n[bash: exit code 2]"));
    // The note counts what it left out: the kept lines and it make the whole.
    const cut = try std.fmt.parseInt(usize, shown[note_at + "[… ".len .. note_end], 10);
    // The cut swallowed bash's own elision marker and counts its lines too:
    // 201 lines of output, the blank line, the exit note.
    try testing.expect(std.mem.indexOf(u8, shown, "lines omitted") == null);
    try testing.expectEqual(@as(usize, 203), countLines(shown) - 1 + cut);
    try testing.expectEqualStrings(shown, agent.history.items[2].content);
    // The head has about a third of the room and the tail two thirds.
    const head_lines = countLines(shown[0..note_at]);
    const tail_lines = countLines(shown[note_end..]) - 1;
    try testing.expect(tail_lines > head_lines);
    var want: [96]u8 = undefined;
    try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "exit 2 · 201 lines · {d} lines cut from the middle for the context", .{cut}), capture.last_summary.items);
    try testing.expectEqual(@as(usize, 1), capture.last_turn_stats.results_cut);
}

test "a command's one long line is cut inside it, and notes that alone overflow fall back to the prefix cut" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{"x"} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    const bash_call: Profile.ToolCall = .{ .id = 0, .name = "bash", .arguments = "{\"command\":\"x\"}" };
    const long = &@as([400]u8, @splat('x')) ++ "\n[bash: exit code 1]";

    agent.result_budget = 40;
    var fitted = (try agent.fit(bash_call, long, null, null)).?;
    defer fitted.deinit(alloc);
    try testing.expect(Stub.count(undefined, fitted.text) catch unreachable <= 40);
    try testing.expect(std.mem.startsWith(u8, fitted.text, "xx"));
    try testing.expect(std.mem.indexOf(u8, fitted.text, "x\n[… 1 line cut to fit the context …]\nx") != null);
    try testing.expect(std.mem.endsWith(u8, fitted.text, "x\n[bash: exit code 1]"));
    try testing.expectEqual(@as(usize, 1), fitted.middle_cut);

    // No room for the notes and a cut: the prefix cut, as for any tool.
    agent.result_budget = 12;
    var prefix = (try agent.fit(bash_call, long, null, null)).?;
    defer prefix.deinit(alloc);
    try testing.expectEqual(@as(usize, 0), prefix.middle_cut);
    try testing.expect(std.mem.indexOf(u8, prefix.text, "[truncated to fit the context: ") != null);
}

test "a single line over the budget is cut inside the line at a code point" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{"x"} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.result_budget = 4;
    // 40 bytes of two-byte code points on one line: 10 stub tokens.
    var fitted = (try agent.fit(read_a, "éééééééééééééééééééé", null, null)).?;
    defer fitted.deinit(alloc);
    const note_at = std.mem.indexOf(u8, fitted.text, "\n[truncated").?;
    try testing.expect(note_at > 0 and note_at <= 16);
    try testing.expect(std.unicode.utf8ValidateSlice(fitted.text[0..note_at]));
    try testing.expectEqual(@as(usize, 1), fitted.total_lines);
}

test "the step budget stops a model that keeps calling" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    var stub: Stub = .{
        .answers = &.{ "why?\n", "", "", "" },
        .calls = &.{ &.{read_a}, &.{read_a}, &.{read_a}, &.{read_a} },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), 2, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.budget, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 2), capture.calls); // two completions, each one call
    try testing.expectEqual(@as(usize, 2), capture.results.items.len);
    // The status bar reads this against the budget.
    try testing.expectEqual(agent.budget, agent.steps_done);
    // A turn that stopped on a call has no answer to notify with.
    try testing.expect(agent.turnAnswer() == null);
    // Its last step still ends the turn: its state is saved and recorded
    // with the step, so a resume restores it.
    try testing.expectEqual(@as(usize, 1), stub.checkpoints);
    try testing.expectEqual(@as(usize, 1), capture.bounded_calls);
}

test "a save that fails says so once, and the turn goes on" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{"Done."}, .checkpoint_failure = error.NoSpaceLeft };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.notices);
    try testing.expectEqualStrings("  — the turn's state was not saved (NoSpaceLeft): a resume reads the conversation again", capture.last_notice.items);
    try testing.expectEqualStrings("Done.", agent.turnAnswer().?);
}

test "a turn stopped at its budget continues with more steps and no new message" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    var stub: Stub = .{
        .answers = &.{ "", "", "", "Done." },
        .calls = &.{ &.{read_a}, &.{read_a}, &.{read_a} },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), 2, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.continue_hint = " · Enter continues";

    try testing.expectEqual(Stop.budget, try agent.turn("go", &.{}));
    try testing.expectEqualStrings("  — step budget reached (2 steps) · Enter continues", capture.last_notice.items);
    try testing.expectEqual(@as(usize, 1), stub.checkpoints);
    const users = agent.history.items.len;
    try testing.expect(agent.canProceed());
    try testing.expectEqual(Stop.done, try agent.proceed(2));
    // The model is told the budget grew, past the earlier "one step left".
    try testing.expect(std.mem.indexOf(u8, agent.history.items[users - 1].content, "gave this turn 2 more steps") != null);
    try testing.expectEqual(@as(usize, 4), agent.steps_done);
    try testing.expectEqual(@as(usize, 4), agent.turn_budget);
    try testing.expectEqualStrings("Done.", agent.turnAnswer().?);
    // The continued turn saves again only at its own end, the answer.
    try testing.expectEqual(@as(usize, 2), stub.checkpoints);
    // Nothing but the two steps' own items joined the history.
    var added_users: usize = 0;
    for (agent.history.items[users..]) |item| added_users += @intFromBool(item.role == .user);
    try testing.expectEqual(@as(usize, 0), added_users);
    // An answered turn has nothing to continue.
    try testing.expect(!agent.canProceed());
    try testing.expectError(error.NothingToContinue, agent.proceed(2));
}

test "the last two steps of a budget warn the model in its results" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    var stub: Stub = .{
        .answers = &.{ "", "", "", "Summary." },
        .calls = &.{ &.{read_a}, &.{read_a}, &.{read_a} },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), 4, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    var notes: [3]bool = undefined;
    var n: usize = 0;
    for (agent.history.items) |item| if (item.role == .tool) {
        notes[n] = std.mem.indexOf(u8, item.content, "[host: ") != null;
        n += 1;
    };
    try testing.expectEqual(@as(usize, 3), n);
    // Step 1 leaves three steps: no note. Steps 2 and 3 leave two and one.
    try testing.expect(!notes[0] and notes[1] and notes[2]);
    try testing.expect(std.mem.indexOf(u8, agent.history.items[agent.history.items.len - 2].content, "one step left") != null);
}

test "a bash heredoc into a workspace file is refused with the file tools named" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const heredoc: Profile.ToolCall = .{ .id = 0, .name = "bash", .arguments = "{\"command\":\"cat > made.txt <<'EOF'\\nhi\\nEOF\"}" };
    var stub: Stub = .{ .answers = &.{ "", "ok" }, .calls = &.{&.{heredoc}} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("make it", &.{}));
    const told = capture.results.items[0];
    try testing.expect(std.mem.indexOf(u8, told, "not run") != null and std.mem.indexOf(u8, told, "edit_file") != null);
    try testing.expectError(error.FileNotFound, fixture.tmp.dir.access(testing.io, "made.txt", .{}));
}

test "a bash command that would discard uncommitted work is refused, and the work stays" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const setup = std.process.run(alloc, testing.io, .{
        .argv = &.{ "/bin/sh", "-c", "git init -q . && echo one > a.txt && git add a.txt && git -c user.email=t@example.com -c user.name=t commit -qm init && echo work > a.txt" },
        .cwd = .{ .dir = fixture.tmp.dir },
    }) catch return error.SkipZigTest;
    defer alloc.free(setup.stdout);
    defer alloc.free(setup.stderr);
    if (setup.term != .exited or setup.term.exited != 0) return error.SkipZigTest;
    const reset: Profile.ToolCall = .{ .id = 0, .name = "bash", .arguments = "{\"command\":\"git reset --hard\"}" };
    var stub: Stub = .{ .answers = &.{ "", "ok" }, .calls = &.{&.{reset}} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("throw away my changes", &.{}));
    const told = capture.results.items[0];
    try testing.expect(std.mem.indexOf(u8, told, "not run") != null and std.mem.indexOf(u8, told, "git stash") != null);
    const kept = try fixture.tmp.dir.readFileAlloc(testing.io, "a.txt", alloc, .limited(16));
    defer alloc.free(kept);
    try testing.expectEqualStrings("work\n", kept);
}

test "the turn's answer is its final message, never an earlier turn's" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    var stub: Stub = .{ .answers = &.{ "First answer.", "Reading.\n", "" }, .calls = &.{ &.{}, &.{read_a}, &.{} } };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expect(agent.turnAnswer() == null);
    try testing.expectEqual(Stop.done, try agent.turn("one", &.{}));
    try testing.expectEqualStrings("First answer.", agent.turnAnswer().?);
    // The second turn ends on an empty message: no answer, not the first.
    try testing.expectEqual(Stop.done, try agent.turn("two", &.{}));
    try testing.expect(agent.turnAnswer() == null);
    // The clipboard's answer is the last text, the lead-in to a call included.
    try testing.expectEqualStrings("Reading.\n", agent.lastAnswer().?);
}

test "a steer during reasoning restarts the step with the message in view" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{
        .answers = &.{ "never shown", "Done." },
        .thinking = &.{"pondering the wrong question"},
        .honor_interrupt = true,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    defer interrupt.clear();
    try agent.steer("actually, the other file");
    try testing.expectEqual(Stop.done, try agent.turn("look", &.{}));
    // user, user(steered), assistant: the interrupted step left nothing.
    try testing.expectEqual(@as(usize, 3), agent.history.items.len);
    try testing.expectEqualStrings("actually, the other file", agent.history.items[1].content);
    try testing.expectEqualStrings("Done.", agent.history.items[2].content);
    try testing.expectEqualStrings("", agent.history.items[2].reasoning);
    try testing.expectEqual(@as(usize, 1), capture.assistant_records);
    try testing.expectEqual(@as(usize, 1), capture.notices);
    try testing.expectEqual(@as(usize, 1), capture.thinking_ends);
    try testing.expectEqualStrings("Done.", capture.answers.written());
    try testing.expectEqual(@as(usize, 2), agent.steps_done);
    try testing.expect(!interrupt.requested());
    try testing.expect(!agent.steer_break);
}

test "a steer after the answer began waits for the step boundary" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "hello.txt", .data = "hi there" });
    var stub: Stub = .{
        .answers = &.{ "Reading.\n", "Done." },
        .calls = &.{&.{read_hello}},
        .late_thinking = &.{"more reasoning after the answer"},
        .honor_interrupt = true,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    defer interrupt.clear();
    try agent.steer("also count the words");
    try testing.expectEqual(Stop.done, try agent.turn("what is in hello.txt?", &.{}));
    // user, assistant(call), tool, user(steered), assistant(answer).
    try testing.expectEqual(@as(usize, 5), agent.history.items.len);
    try testing.expectEqualStrings("also count the words", agent.history.items[3].content);
    try testing.expectEqual(@as(usize, 0), capture.notices);
    try testing.expect(!interrupt.requested());
}

test "a cancel during a steering break still ends the turn" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{
        .answers = &.{"never shown"},
        .thinking = &.{"pondering"},
        .honor_interrupt = true,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    defer interrupt.clear();
    stub.cancel_agent = &agent;
    try agent.steer("actually, the other file");
    try testing.expectEqual(Stop.cancelled, try agent.turn("look", &.{}));
    // Undelivered: the driver takes it back, as after any cancelled turn.
    try testing.expectEqual(@as(usize, 1), agent.pendingSteering());
    const left = try agent.takeSteering();
    defer {
        for (left) |text| alloc.free(text);
        alloc.free(left);
    }
}

test "a cancelled step stops the loop before any call runs" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    var stub: Stub = .{
        .answers = &.{"go"},
        .calls = &.{&.{read_a}},
        .stops = &.{.cancelled},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.cancelled, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 0), capture.calls);
    try testing.expectEqual(@as(usize, 0), capture.results.items.len);
    try testing.expectEqual(@as(usize, 0), stub.checkpoints);
}

test "a cancel between calls answers the rest without running them" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "hello.txt", .data = "hi there" });
    var stub: Stub = .{
        .answers = &.{ "", "Done." },
        .calls = &.{&.{ read_a, read_hello }},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    defer interrupt.clear();
    // Pending before the calls run, as a Ctrl-C during the first would be.
    interrupt.request();
    try testing.expectEqual(Stop.cancelled, try agent.turn("read both", &.{}));
    // Ending right after tool execution avoids a cancelled model step that
    // would reset the live KV/recurrent state.
    try testing.expectEqual(@as(usize, 1), stub.index);
    try testing.expectEqual(@as(usize, 1), capture.assistant_records);
    try testing.expectEqual(@as(usize, 2), capture.results.items.len);
    try testing.expect(std.mem.indexOf(u8, capture.results.items[0], "a") != null);
    try testing.expectEqualStrings("[not run: the user cancelled the turn]", capture.results.items[1]);
    // Every call has its result in the history, so the next render is valid.
    try testing.expectEqual(Profile.Role.tool, agent.history.items[3].role);
}

test "an abort drops only a turn in progress, and is recorded" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{"first"} };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("one", &.{}));
    // A failed command after a finished turn: nothing is in progress.
    agent.abortTurn();
    try testing.expectEqual(@as(usize, 2), agent.history.items.len);
    try testing.expectEqual(@as(usize, 0), capture.compactions);
    // A turn that fails (the stub has no second answer) is dropped.
    try testing.expectError(error.NoScript, agent.turn("two", &.{}));
    agent.abortTurn();
    try testing.expectEqual(@as(usize, 2), agent.history.items.len);
    try testing.expectEqual(@as(usize, 1), capture.compactions);
}

test "an unknown tool is an error result the model reads, not a failure" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const unknown: Profile.ToolCall = .{ .id = 0, .name = "nope", .arguments = "{\"x\":1}" };
    var stub: Stub = .{
        .answers = &.{ "", "I could not do that." },
        .calls = &.{&.{unknown}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.results.items.len);
    try testing.expectEqualStrings("nope is not a tool I have", capture.results.items[0]);
}

test "a dropped call is answered with why, and the turn goes on" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{
        .answers = &.{ "", "Written in parts." },
        .cuts = &.{&.{.{ .bytes = 6000, .reason = .unclosed, .at = 6000, .name = "write_file", .head = "call:write_file{", .hint = "HINT" }}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 2), stub.index);
    try testing.expectEqual(@as(usize, 1), capture.dropped);
    try testing.expectEqual(@as(usize, 1), capture.results.items.len);
    const told = capture.results.items[0];
    try testing.expect(std.mem.startsWith(u8, told, "write_file: the call (6000 bytes) did not parse: the output stopped before the call was closed. HINT"));
    try testing.expect(std.mem.indexOf(u8, told, "split the file into smaller files") != null);
    // The history carries the substitute call, never the dropped body.
    const step = agent.history.items[agent.history.items.len - 3];
    try testing.expectEqual(@as(usize, 1), step.tool_calls.len);
    try testing.expectEqualStrings("write_file", step.tool_calls[0].name);
    try testing.expectEqualStrings("{}", step.tool_calls[0].arguments);
}

test "a tool call cut at token_budget says the output limit was hit and mentions append" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{
        .answers = &.{ "", "Split it." },
        .stops = &.{ .token_budget, .eos },
        .cuts = &.{&.{.{ .bytes = 17168, .reason = .unclosed, .at = 17168, .name = "write_file", .head = "{\"name\":\"write_file\"", .hint = "HINT" }}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.results.items.len);
    const told = capture.results.items[0];
    try testing.expect(std.mem.indexOf(u8, told, "write_file: the call (17168 bytes) hit the step's output token limit before it closed.") != null);
    try testing.expect(std.mem.indexOf(u8, told, "append: true") != null);
}

test "identical failing calls nudge on the second try and end the turn on the third" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const bad_edit: Profile.ToolCall = .{ .id = 0, .name = "edit_file", .arguments = "{\"path\":\"missing.txt\",\"old_string\":\"a\",\"new_string\":\"b\"}" };
    var stub: Stub = .{
        .answers = &.{ "", "", "", "never reached" },
        .calls = &.{ &.{bad_edit}, &.{bad_edit}, &.{bad_edit}, &.{} },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 3), stub.index);
    try testing.expect(std.mem.indexOf(u8, capture.last_notice.items, "repeated three times") != null);
    // The second failure carried the host nudge in the model's history.
    const second_result = agent.history.items[4].content;
    try testing.expect(std.mem.indexOf(u8, second_result, "already failed earlier in this turn") != null);
}

test "write_file full replacement is refused when the file changed on disk since read_file" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "v1\n" });
    const mutate: Profile.ToolCall = .{ .id = 0, .name = "bash", .arguments = "{\"command\":\"printf 'v2\\\\n' > /tmp/ignored || true\"}" };
    _ = mutate;
    const write_a: Profile.ToolCall = .{ .id = 0, .name = "write_file", .arguments = "{\"path\":\"a.txt\",\"content\":\"v3\\n\"}" };
    var stub: Stub = .{
        .answers = &.{ "", "", "ok" },
        .calls = &.{ &.{read_a}, &.{write_a}, &.{} },
    };
    // Modify a.txt between step 1 and step 2 via a custom model wrapper? Simpler:
    // invoke `staleWriteRefusal` directly after recording a read, then check disk untouched.
    _ = &stub;
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var one: Stub = .{ .answers = &.{ "", "done" }, .calls = &.{ &.{read_a}, &.{} } };
    var agent = try Agent.init(alloc, testing.io, fixture.ws, one.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("read", &.{}));
    // External change after read_file.
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "external\n" });
    var refusal = (try agent.staleWriteRefusal(write_a)).?;
    defer refusal.deinit(alloc);
    try testing.expect(refusal.is_error);
    try testing.expect(std.mem.indexOf(u8, refusal.text, "changed on disk since you last read it") != null);
    // Calling again after reads were cleared lets a fresh write proceed once re-read.
    try testing.expect((try agent.staleWriteRefusal(write_a)) == null);
}

test "a call naming no offered tool is answered as invalid_call; two steps of only dropped calls end the turn" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const body = "call:nope{a:1,b=2,c:3}\nmore";
    const cut: inference.events.ToolCut = .{ .bytes = body.len, .reason = .malformed, .at = 15, .name = "nope", .head = body };
    const open = "call:nope{a:[{b:1}";
    const ended: inference.events.ToolCut = .{ .bytes = open.len, .reason = .malformed, .at = open.len, .name = "nope", .head = open, .tail = open };
    var stub: Stub = .{
        .answers = &.{ "", "" },
        .cuts = &.{ &.{cut}, &.{ended} },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 2), capture.dropped);
    try testing.expectEqual(@as(usize, 2), capture.results.items.len);
    try testing.expect(std.mem.indexOf(u8, capture.results.items[0], "its syntax broke at byte 15, here: \"call:nope{a:1,b<<HERE>>=2,c:3}\".") != null);
    try testing.expect(std.mem.indexOf(u8, capture.results.items[1], "it ended (byte 18) with a `[` or `{` left open, here: \"call:nope{a:[{b:1}<<HERE>>\".") != null);
    try testing.expect(std.mem.indexOf(u8, capture.last_notice.items, "the turn stops") != null);
    var named_invalid = false;
    for (agent.history.items) |item| for (item.tool_calls) |call| {
        if (std.mem.eql(u8, call.name, "invalid_call")) named_invalid = true;
    };
    try testing.expect(named_invalid);
}

test "restore rebuilds the conversation and continues the correlation ids" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "data" });
    var stub: Stub = .{
        .answers = &.{ "again", "done" },
        .calls = &.{&.{read_a}},
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    const restored = [_]Profile.Message{
        .{ .role = .user, .content = "first" },
        .{ .role = .assistant, .content = "looking\n", .tool_calls = &.{.{ .id = 5, .name = "read_file", .arguments = "{\"path\":\"a.txt\"}" }} },
        .{ .role = .tool, .content = "data", .tool_call_id = 5 },
    };
    try agent.restore(&restored, &.{});
    try testing.expectEqual(@as(usize, 3), agent.history.items.len);
    try testing.expectEqual(@as(u32, 6), agent.next_id);
    // The next turn continues the conversation: the restored items are its
    // prefix, and the host id picks up past the highest restored one.
    try testing.expectEqual(Stop.done, try agent.turn("more", &.{}));
    // user, assistant(call), tool, assistant — restored three first.
    try testing.expectEqual(@as(usize, 7), agent.history.items.len);
    try testing.expectEqualStrings("first", agent.history.items[0].content);
    try testing.expectEqual(Profile.Role.assistant, agent.history.items[1].role);
    try testing.expectEqual(@as(u32, 5), agent.history.items[1].tool_calls[0].id);
    try testing.expectEqual(Profile.Role.tool, agent.history.items[2].role);
    // The new call's id follows the restored one.
    try testing.expectEqual(@as(u32, 6), agent.history.items[4].tool_calls[0].id);
}

test "a resumed session renders under its recorded system block, and /new under a fresh one" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{ "one", "two", "three", "four" } };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root, .date = "2026-11-20" });
    defer agent.deinit();
    // A new conversation records the block it renders under, once.
    _ = try agent.turn("first", &.{});
    _ = try agent.turn("second", &.{});
    try testing.expectEqual(@as(usize, 1), capture.systems);
    // A resume takes the session's own block when only the date or skills
    // index changed since, and records none: the file holds it.
    agent.resetConversation();
    const older = try std.mem.replaceOwned(u8, alloc, agent.fresh_system, "Today is 2026-11-20.", "Today is 2026-09-22.");
    defer alloc.free(older);
    try testing.expect(try agent.adoptSystem(older));
    try testing.expectEqualStrings(older, agent.system);
    _ = try agent.turn("third", &.{});
    try testing.expectEqual(@as(usize, 1), capture.systems);
    // One that differs in instructions or more (another workspace, other tools)
    // is not kept: the fresh block renders, and is recorded at the next turn.
    agent.resetConversation();
    const with_ins = try std.fmt.allocPrint(alloc, "{s}\n<project_instructions file=\"AGENTS.md\">\nUse Brave.\n</project_instructions>\n", .{older});
    defer alloc.free(with_ins);
    try testing.expect(!try agent.adoptSystem(with_ins));
    try testing.expect(agent.system.ptr == agent.fresh_system.ptr);
    try testing.expect(!try agent.adoptSystem("You are a prompt for other tools."));
    try testing.expect(agent.system.ptr == agent.fresh_system.ptr);
    _ = try agent.turn("fourth", &.{});
    try testing.expectEqual(@as(usize, 2), capture.systems);
    // The same text as the fresh block, or none recorded, is the fresh one;
    // a file without one gets it recorded at its next turn.
    try testing.expect(!try agent.adoptSystem(agent.fresh_system));
    try testing.expect(agent.adopted_system == null);
    try testing.expect(!try agent.adoptSystem(null));
    try testing.expect(agent.system.ptr == agent.fresh_system.ptr);
    agent.resetConversation();
    try testing.expect(agent.system.ptr == agent.fresh_system.ptr);
}

test "the tools block the profile renders is pinned to its measured size" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const defs = try toolDefs(a, .{});
    const sys = try system_prompt.build(a, .{ .root = "/w" });
    const messages = [_]Profile.Message{
        .{ .role = .system, .content = sys },
        .{ .role = .user, .content = "read a then run it" },
    };
    const with_tools = try Profile.qwen4.render(a, &messages, defs, .low, .{});
    const without = try Profile.qwen4.render(a, &messages, &.{}, .low, .{});
    // The six tools' block in the Qwen4 rendering, in bytes. Pinned so a
    // tool description edit cannot grow the context silently.
    try testing.expectEqual(@as(usize, 4933), with_tools.len - without.len);
}

test "every step that reasoned closes its own thinking block" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    // Two tool-call steps with reasoning, one answer step with reasoning,
    // and the answer step's thinking must close on the answer, not later.
    var stub: Stub = .{
        .answers = &.{ "", "", "done" },
        .calls = &.{ &.{read_a}, &.{read_a} },
        .thinking = &.{ "look", "look again", "answer" },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    try testing.expectEqual(@as(usize, 3), capture.thinking_ends);
    try testing.expectEqual(@as(usize, 3), capture.assistant_records);
    try testing.expectEqualStrings("ECECEA", capture.order.items);

    // The turn's stop is the answering step's: a step that ran out of
    // output budget says so at the end of the turn.
    try testing.expectEqual(event_mod.StopReason.eos, capture.last_turn_stop.?);
    var cut: Stub = .{ .answers = &.{"partial"}, .stops = &.{.token_budget} };
    var cut_capture = Capture.init(alloc);
    defer cut_capture.deinit();
    var cut_agent = try Agent.init(alloc, testing.io, fixture.ws, cut.model(), cut_capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer cut_agent.deinit();
    try testing.expectEqual(Stop.done, try cut_agent.turn("go", &.{}));
    try testing.expectEqual(event_mod.StopReason.token_budget, cut_capture.last_turn_stop.?);

    // A step without reasoning sends no end at all.
    var silent: Stub = .{ .answers = &.{"hi"} };
    var quiet = Capture.init(alloc);
    defer quiet.deinit();
    var plain = try Agent.init(alloc, testing.io, fixture.ws, silent.model(), quiet.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer plain.deinit();
    try testing.expectEqual(Stop.done, try plain.turn("hello", &.{}));
    try testing.expectEqual(@as(usize, 0), quiet.thinking_ends);
}

test "a full window first elides the turn's older tool results, keeping the last two" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    // Four files, so no read repeats another (a repeat would be a pointer).
    for ([_][]const u8{ "a.txt", "b.txt", "c.txt", "d.txt" }) |name| try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = "one\ntwo\nthree" });
    const read = struct {
        fn of(comptime name: []const u8) Profile.ToolCall {
            return .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"" ++ name ++ "\"}" };
        }
    };
    // Four read steps, then the window is full at the fifth completion.
    var stub: Stub = .{
        .answers = &.{ "", "", "", "", "done" },
        .calls = &.{ &.{read.of("a.txt")}, &.{read.of("b.txt")}, &.{read.of("c.txt")}, &.{read.of("d.txt")} },
        .context_full_at = 4,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    try testing.expectEqual(Stop.done, try agent.turn("read it four times", &.{}));
    // [user, (assistant, tool) x4, assistant]: the two oldest results are
    // stubs, the two newest are what the tool returned.
    try testing.expectEqual(@as(usize, 10), agent.history.items.len);
    try testing.expectEqualStrings("[result elided to fit the context: read_file, 3 lines]", agent.history.items[2].content);
    try testing.expectEqualStrings("[result elided to fit the context: read_file, 3 lines]", agent.history.items[4].content);
    try testing.expectEqualStrings("one\ntwo\nthree", agent.history.items[6].content);
    try testing.expectEqualStrings("one\ntwo\nthree", agent.history.items[8].content);
    // The stubs keep answering their calls.
    try testing.expectEqual(agent.history.items[1].tool_calls[0].id, agent.history.items[2].tool_call_id.?);
    try testing.expectEqual(@as(usize, 1), capture.compactions);
    try testing.expectEqual(@as(usize, 1), capture.notices);
    try testing.expect(std.mem.startsWith(u8, capture.last_notice.items, "── context compacted · "));
    try testing.expect(std.mem.indexOf(u8, capture.last_notice.items, "2 earlier tool results elided") != null);
    try testing.expectEqual(@as(usize, 1), capture.last_turn_stats.compactions);
    // No earlier turn existed to drop; the turn's own results were enough.
    try testing.expectEqual(@as(usize, 0), agent.turn_start);
}

test "elision stubs the oldest results first and stops at the low-water mark" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    // Four results of 400 tokens (1,600 bytes at the stub's density).
    var bytes: [1600]u8 = @splat('x');
    for (1..41) |n| bytes[n * 40 - 1] = '\n';
    const body: []const u8 = &bytes;
    for ([_][]const u8{ "a.txt", "b.txt", "c.txt", "d.txt" }) |name| try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = body });
    const read = struct {
        fn of(comptime name: []const u8) Profile.ToolCall {
            return .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"" ++ name ++ "\"}" };
        }
    };
    // A 500-token question and four results: 2,164 tokens against a mark
    // of 2,000, which one stub reaches.
    var stub: Stub = .{
        .answers = &.{ "", "", "", "", "done" },
        .calls = &.{ &.{read.of("a.txt")}, &.{read.of("b.txt")}, &.{read.of("c.txt")}, &.{read.of("d.txt")} },
        .context_full_at = 4,
        .window_now = .{ .capacity = 2000 * 100 / low_water_percent, .reserve = 0 },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    const question: []const u8 = &@as([2000]u8, @splat('q'));
    try testing.expectEqual(Stop.done, try agent.turn(question, &.{}));
    try testing.expectEqual(resultBudget(2000 * 100 / low_water_percent), agent.result_budget);
    try testing.expectEqualStrings("[result elided to fit the context: read_file, 40 lines]", agent.history.items[2].content);
    // read_file returns the lines without the file's last newline.
    for ([_]usize{ 4, 6, 8 }) |i| try testing.expectEqualStrings(body[0 .. body.len - 1], agent.history.items[i].content);
    try testing.expectEqual(@as(usize, 1), capture.compactions);
    try testing.expectEqual(@as(usize, 1), capture.notices);
}

test "a full window cuts earlier reasoning, then earlier write arguments, before anything else" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "b.txt", .data = "one" });
    const big_write: Profile.ToolCall = .{ .id = 0, .name = "write_file", .arguments = "{\"path\":\"a.txt\",\"content\":\"" ++ @as([1200]u8, @splat('x')) ++ "\"}" };
    const read_b: Profile.ToolCall = .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"b.txt\"}" };
    var stub: Stub = .{
        .answers = &.{ "", "", "", "done" },
        .thinking = &.{ &@as([2000]u8, @splat('t')), "r", "r" },
        .calls = &.{ &.{big_write}, &.{read_b}, &.{read_b} },
        .context_full_at = 3,
        .window_now = .{ .capacity = 300 * 100 / low_water_percent, .reserve = 0 },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("go", &.{}));
    // The oldest step lost its reasoning and its write's content; the two
    // latest steps kept theirs, and nothing else was cut.
    const first = agent.history.items[1];
    try testing.expectEqual(@as(usize, 0), first.reasoning.len);
    try testing.expect(std.mem.startsWith(u8, first.tool_calls[0].arguments, "{\"path\":\"a.txt\",\"content\":\"[shortened to fit the context: 1 line written"));
    try testing.expectEqualStrings("r", agent.history.items[3].reasoning);
    try testing.expectEqual(@as(usize, 2), capture.compactions);
    try testing.expectEqualStrings("go", agent.history.items[0].content);
}

test "past the cheap cuts a full window hands off: one message with the ledger, the summary, and the request" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "b.txt", .data = "one" });
    const read_b: Profile.ToolCall = .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"b.txt\"}" };
    var stub: Stub = .{
        .answers = &.{ "", "Goal: read b", "done" },
        .calls = &.{&.{read_b}},
        .context_full_at = 1,
        .window_now = .{ .capacity = 300 * 100 / low_water_percent, .reserve = 0 },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    const question: []const u8 = "read b " ++ @as([1600]u8, @splat('q'));
    try testing.expectEqual(Stop.done, try agent.turn(question, &.{}));
    try testing.expectEqual(@as(usize, 3), stub.index);
    try testing.expectEqual(@as(usize, 2), agent.history.items.len);
    const text = agent.history.items[0].content;
    try testing.expect(std.mem.startsWith(u8, text, handoff_mod.header));
    try testing.expect(std.mem.indexOf(u8, text, "1. read b qq") != null);
    try testing.expect(std.mem.indexOf(u8, text, "## Summary\nGoal: read b\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "## The request in progress\nread b qq") != null);
    try testing.expectEqualStrings("done", agent.history.items[1].content);
}

test "a hand-off's row says the conversation's tokens before and after" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{ "Here is a long answer " ++ @as([400]u8, @splat('a')), "Goal: x" } };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    try testing.expectEqual(Stop.done, try agent.turn("tell me " ++ @as([400]u8, @splat('q')), &.{}));
    const before = try agent.measured();
    try testing.expect(try agent.handoff(""));
    const after = try agent.measured();
    const expected = try std.fmt.allocPrint(alloc, "── session handed off · {f} → {f} tokens", .{ values.grouped(before), values.grouped(after) });
    defer alloc.free(expected);
    try testing.expectEqualStrings(expected, capture.last_notice.items);
}

test "compaction drops earlier turns before it elides the turn's own results" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    for ([_][]const u8{ "a.txt", "b.txt", "c.txt" }) |name| try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = "one\ntwo\nthree" });
    const read = struct {
        fn of(comptime name: []const u8) Profile.ToolCall {
            return .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"" ++ name ++ "\"}" };
        }
    };
    var stub: Stub = .{
        .answers = &.{ "first", "", "", "", "done" },
        .calls = &.{ &.{}, &.{read.of("a.txt")}, &.{read.of("b.txt")}, &.{read.of("c.txt")} },
        .context_full_at = 4,
        // A 500-token first turn over a mark of 300; the second turn is small.
        .window_now = .{ .capacity = 300 * 100 / low_water_percent, .reserve = 0 },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    const question: []const u8 = &@as([2000]u8, @splat('q'));
    try testing.expectEqual(Stop.done, try agent.turn(question, &.{}));
    try testing.expectEqual(Stop.done, try agent.turn("read three", &.{}));
    // The first turn went; all three results of the second stay verbatim.
    try testing.expectEqualStrings("read three", agent.history.items[0].content);
    for ([_]usize{ 2, 4, 6 }) |i| try testing.expectEqualStrings("one\ntwo\nthree", agent.history.items[i].content);
    try testing.expectEqual(@as(usize, 1), capture.compactions);
    try testing.expectEqual(@as(usize, 1), capture.notices);
    try testing.expect(std.mem.startsWith(u8, capture.last_notice.items, "── context compacted · "));
    try testing.expect(std.mem.indexOf(u8, capture.last_notice.items, "1 older turn dropped") != null);
}

test "large-context compaction prefers handoff over cheap cuts when surviving replay exceeds max_replay_tokens" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "b.txt", .data = "one" });
    const big_write: Profile.ToolCall = .{ .id = 0, .name = "write_file", .arguments = "{\"path\":\"a.txt\",\"content\":\"" ++ @as([1200]u8, @splat('x')) ++ "\"}" };
    const read_b: Profile.ToolCall = .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"b.txt\"}" };

    // 256k window: target = 131,072 > max_replay_tokens (32,768).
    // Conversation carries ~133k tokens of non-cuttable user text (above
    // `target`) plus cuttable Turn 1 reasoning and write_file args: cheap cuts
    // would still leave > 32,768 tokens to re-prefill, so `compact` goes
    // straight to `handoff()` without emitting cheap-cut compactions.
    const big_prompt = try alloc.alloc(u8, (131_072 + 2048) * 4);
    defer alloc.free(big_prompt);
    @memset(big_prompt, 'q');

    {
        var stub: Stub = .{
            .answers = &.{ "", "", "", "Summary: large session.", "done" },
            .thinking = &.{ &@as([2000]u8, @splat('t')), "r", "r" },
            .calls = &.{ &.{big_write}, &.{read_b}, &.{read_b} },
            .context_full_at = 3,
            .window_now = .{ .capacity = 262_144, .reserve = 0 },
        };
        var capture = Capture.init(alloc);
        defer capture.deinit();
        var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
        defer agent.deinit();

        try testing.expectEqual(Stop.done, try agent.turn(big_prompt, &.{}));
        // Direct hand-off: no cheap-cut compactions recorded, history replaced by hand-off + final answer.
        try testing.expectEqual(@as(usize, 0), capture.compactions);
        try testing.expectEqual(@as(usize, 2), agent.history.items.len);
        try testing.expect(std.mem.startsWith(u8, agent.history.items[0].content, handoff_mod.header));
        try testing.expect(std.mem.indexOf(u8, agent.history.items[0].content, "Summary: large session.") != null);
    }

    // With `handoff_enabled == false`, cheap cuts still run on the same 256k window.
    {
        var stub: Stub = .{
            .answers = &.{ "", "", "", "done" },
            .thinking = &.{ &@as([2000]u8, @splat('t')), "r", "r" },
            .calls = &.{ &.{big_write}, &.{read_b}, &.{read_b} },
            .context_full_at = 3,
            .window_now = .{ .capacity = 262_144, .reserve = 0 },
        };
        var capture = Capture.init(alloc);
        defer capture.deinit();
        var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
        defer agent.deinit();
        agent.handoff_enabled = false;

        try testing.expectEqual(Stop.done, try agent.turn(big_prompt, &.{}));
        try testing.expectEqual(@as(usize, 0), agent.history.items[1].reasoning.len);
        try testing.expect(std.mem.startsWith(u8, agent.history.items[1].tool_calls[0].arguments, "{\"path\":\"a.txt\",\"content\":\"[shortened to fit the context:"));
        try testing.expect(capture.compactions >= 1);
    }

    // If direct hand-off fails (empty summary), `compact` falls back to cheap
    // cuts without invoking `handoff()` a second time in the same step.
    {
        var stub: Stub = .{
            .answers = &.{ "", "", "", "", "done" },
            .thinking = &.{ &@as([2000]u8, @splat('t')), "r", "r" },
            .calls = &.{ &.{big_write}, &.{read_b}, &.{read_b} },
            .context_full_at = 3,
            .window_now = .{ .capacity = 262_144, .reserve = 0 },
        };
        var capture = Capture.init(alloc);
        defer capture.deinit();
        var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
        defer agent.deinit();

        try testing.expectEqual(Stop.done, try agent.turn(big_prompt, &.{}));
        try testing.expectEqual(@as(usize, 0), agent.history.items[1].reasoning.len);
        try testing.expect(capture.compactions >= 1);
        // 3 tool steps + 1 failed direct handoff + 1 retry step = 5 answers
        // (would consume a 6th if handoff ran a second time after cheap cuts).
        try testing.expectEqual(@as(usize, 5), stub.index);
    }
}

test "several turns dropped in one step are one notice and one record each" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    // A zero ceiling compacts as far as the floors allow: every earlier turn.
    var stub: Stub = .{ .answers = &.{ "one", "two", "three", "four" }, .context_full_at = 3 };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    for ([_][]const u8{ "a", "b", "c", "d" }) |prompt| try testing.expectEqual(Stop.done, try agent.turn(prompt, &.{}));
    try testing.expectEqual(@as(usize, 2), agent.history.items.len);
    try testing.expectEqualStrings("d", agent.history.items[0].content);
    // The session replays each drop; the transcript says it once.
    try testing.expectEqual(@as(usize, 3), capture.compactions);
    try testing.expectEqual(@as(usize, 1), capture.notices);
    try testing.expect(std.mem.startsWith(u8, capture.last_notice.items, "── context compacted · "));
    try testing.expect(std.mem.indexOf(u8, capture.last_notice.items, "3 older turns dropped") != null);
    try testing.expectEqual(@as(usize, 3), capture.last_turn_stats.turns_dropped);
    try testing.expectEqual(@as(usize, 1), capture.last_turn_stats.compactions);
}

test "the turn end counts the results cut and elided, and the next turn starts at zero" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var content: std.Io.Writer.Allocating = .init(alloc);
    defer content.deinit();
    for (1..201) |i| try content.writer.print("line {d:0>4}\n", .{i});
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "long.txt", .data = content.written() });
    for ([_][]const u8{ "a.txt", "b.txt", "c.txt" }) |name| try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = "one\ntwo\nthree" });
    const read = struct {
        fn of(comptime name: []const u8) Profile.ToolCall {
            return .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"" ++ name ++ "\"}" };
        }
    };
    // The long page is cut to the result budget; the window is full at the
    // fifth completion, which stubs the two oldest of the four results.
    var stub: Stub = .{
        .answers = &.{ "", "", "", "", "done", "again" },
        .calls = &.{ &.{read.of("long.txt")}, &.{read.of("a.txt")}, &.{read.of("b.txt")}, &.{read.of("c.txt")} },
        .context_full_at = 4,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    try testing.expectEqual(Stop.done, try agent.turn("read four", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.last_turn_stats.results_cut);
    try testing.expectEqual(@as(usize, 2), capture.last_turn_stats.results_elided);
    try testing.expectEqual(@as(usize, 0), capture.last_turn_stats.turns_dropped);

    try testing.expectEqual(Stop.done, try agent.turn("and now?", &.{}));
    try testing.expectEqual(@as(usize, 0), capture.last_turn_stats.results_cut + capture.last_turn_stats.results_elided + capture.last_turn_stats.turns_dropped);
}

test "compaction notice combines cuts and before/after tokens with singular and plural nouns" {
    var buf: [256]u8 = undefined;
    try testing.expectEqualStrings(
        "── context compacted · 59,366 → 20,860 tokens (20 earlier thoughts dropped, 1 earlier file write shortened)",
        formatCompactionNotice(&buf, .{ .before = 59366, .after = 20860, .reasoning = 20, .arguments = 1 }),
    );
    try testing.expectEqualStrings(
        "── context compacted · 1 older turn dropped",
        formatCompactionNotice(&buf, .{ .turns = 1 }),
    );
    var tiny: [4]u8 = undefined;
    try testing.expectEqualStrings("── context compacted", formatCompactionNotice(&tiny, .{ .turns = 12 }));
}

test "a step that reaches the window's end compacts and runs once more" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{ "first", "second" }, .window_end_at = 1 };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    try testing.expectEqual(Stop.done, try agent.turn("one", &.{}));
    try testing.expectEqual(Stop.done, try agent.turn("two", &.{}));
    // The cut step is neither recorded nor in the history; its rerun is.
    try testing.expectEqual(@as(usize, 2), capture.assistant_records);
    try testing.expectEqual(@as(usize, 2), agent.history.items.len);
    try testing.expectEqualStrings("second", agent.history.items[1].content);
    // The turn dropped, and the rerun said so.
    try testing.expectEqual(@as(usize, 1), capture.compactions);
    try testing.expectEqual(@as(usize, 2), capture.notices);
    // Its reasoning block was closed before the rerun.
    try testing.expectEqual(@as(usize, 1), capture.thinking_ends);
}

test "a second end of the window is the caller's ContextFull" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{ "first", "second" }, .window_end_always = 1 };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    try testing.expectEqual(Stop.done, try agent.turn("one", &.{}));
    try testing.expectError(error.ContextFull, agent.turn("two", &.{}));
    try testing.expectEqual(@as(usize, 1), capture.assistant_records);
    // Nothing to compact at all: the first end of the window is already the caller's.
    agent.abortTurn();
    var alone: Stub = .{ .answers = &.{"never"}, .window_end_always = 0 };
    var again = try Agent.init(alloc, testing.io, fixture.ws, alone.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer again.deinit();
    again.handoff_enabled = false;
    try testing.expectError(error.ContextFull, again.turn("hello", &.{}));
}

test "a repeated read of an unchanged range points at the earlier result; a changed file is read again" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "one\ntwo\nthree" });
    const part: Profile.ToolCall = .{ .id = 0, .name = "read_file", .arguments = "{\"path\":\"./a.txt\",\"offset\":2,\"count\":1}" };
    const edit: Profile.ToolCall = .{ .id = 0, .name = "edit_file", .arguments = "{\"path\":\"a.txt\",\"old_string\":\"two\",\"new_string\":\"TWO\"}" };
    var stub: Stub = .{
        .answers = &.{ "", "", "", "", "done" },
        .calls = &.{ &.{read_a}, &.{part}, &.{edit}, &.{part} },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("read, reread, edit, reread", &.{}));
    // [user, (assistant, tool) x4, assistant]
    try testing.expectEqualStrings("one\ntwo\nthree", agent.history.items[2].content);
    // Line 2 lies inside step 1's whole-file read, under another spelling.
    try testing.expectEqualStrings("[unchanged since step 1: lines 2 to 2 of this file are in that result above]", agent.history.items[4].content);
    // After the edit the content differs, so the line is served again.
    try testing.expectEqualStrings("TWO\n[lines 2 to 2 of 3 · truncated, continue with offset=3]", agent.history.items[8].content);
}

test "a failed edit clears the file's reads, so the next read returns the text" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "one\ntwo\nthree" });
    const miss: Profile.ToolCall = .{ .id = 0, .name = "edit_file", .arguments = "{\"path\":\"a.txt\",\"old_string\":\"zzzz\",\"new_string\":\"y\"}" };
    var stub: Stub = .{
        .answers = &.{ "", "", "", "done" },
        .calls = &.{ &.{read_a}, &.{miss}, &.{read_a} },
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("read, miss an edit, reread", &.{}));
    // [user, (assistant, tool) x3, assistant]
    try testing.expectEqualStrings("one\ntwo\nthree", agent.history.items[2].content);
    try testing.expect(std.mem.startsWith(u8, agent.history.items[4].content, "edit_file: old_string was not found"));
    try testing.expectEqualStrings("one\ntwo\nthree", agent.history.items[6].content);
}

test "with nothing left to elide, a full window is the caller's error" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var stub: Stub = .{ .answers = &.{"never"}, .context_full_at = 0 };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;
    try testing.expectError(error.ContextFull, agent.turn("hello", &.{}));
    try testing.expectEqual(@as(usize, 0), capture.compactions);
}

test "the primed prefix is what the first turn's rendering starts with" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const defs = try toolDefs(a, .{});
    const sys = try system_prompt.build(a, .{ .root = "/w" });
    inline for (.{ .off, .low, .xhigh }) |effort| {
        const head = try Profile.qwen4.prefix(a, &.{.{ .role = .system, .content = sys }}, defs, effort, .{});
        const full = try Profile.qwen4.render(a, &.{ .{ .role = .system, .content = sys }, .{ .role = .user, .content = "hello" } }, defs, effort, .{});
        // The first turn is an increment over the primed text, never a replay.
        try testing.expect(increment(head, full) != null);
        try testing.expect(head.len > 2000);
    }
}

test "compaction drops a whole prior turn, tool response included" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "a" });
    var stub: Stub = .{
        .answers = &.{ "", "first", "second" },
        .calls = &.{&.{read_a}},
        .context_full_at = 2,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, stub.model(), capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();
    agent.handoff_enabled = false;

    try testing.expectEqual(Stop.done, try agent.turn("one", &.{}));
    // Turn one is [user, assistant(call), tool, assistant].
    try testing.expectEqual(@as(usize, 4), agent.history.items.len);
    try testing.expectEqual(Profile.Role.tool, agent.history.items[2].role);

    try testing.expectEqual(Stop.done, try agent.turn("two", &.{}));
    // Compaction dropped all of turn one, including its tool result, so the
    // history is exactly the second turn and stays structurally valid.
    try testing.expectEqual(@as(usize, 2), agent.history.items.len);
    try testing.expectEqualStrings("two", agent.history.items[0].content);
    try testing.expectEqual(Profile.Role.user, agent.history.items[0].role);
    try testing.expectEqualStrings("second", agent.history.items[1].content);
    // The drop is in the session file, not only on the screen.
    try testing.expectEqual(@as(usize, 1), capture.compactions);
}

test "turn_end marks unverified edits until a passing bash command runs" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const write_call: Profile.ToolCall = .{ .id = 0, .name = "write_file", .arguments = "{\"path\":\"a.txt\",\"content\":\"hi\\n\"}" };
    const pass_cmd: Profile.ToolCall = .{ .id = 0, .name = "bash", .arguments = "{\"command\":\"true\"}" };

    var stub_dirty: Stub = .{
        .answers = &.{ "", "wrote it" },
        .calls = &.{&.{write_call}},
    };
    var cap_dirty = Capture.init(alloc);
    defer cap_dirty.deinit();
    var agent_dirty = try Agent.init(alloc, testing.io, fixture.ws, stub_dirty.model(), cap_dirty.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent_dirty.deinit();
    try testing.expectEqual(Stop.done, try agent_dirty.turn("write", &.{}));
    try testing.expect(cap_dirty.last_turn_stats.unverified_edits);

    var stub_checked: Stub = .{
        .answers = &.{ "", "", "checked" },
        .calls = &.{ &.{write_call}, &.{pass_cmd} },
    };
    var cap_checked = Capture.init(alloc);
    defer cap_checked.deinit();
    var agent_checked = try Agent.init(alloc, testing.io, fixture.ws, stub_checked.model(), cap_checked.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent_checked.deinit();
    try testing.expectEqual(Stop.done, try agent_checked.turn("write and check", &.{}));
    try testing.expect(!cap_checked.last_turn_stats.unverified_edits);
}

test "a streaming bash file write interrupts early and feeds back the refusal" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    interrupt.clear();
    defer interrupt.clear();

    const EarlyAbortModel = struct {
        step: usize = 0,
        fn run(ctx: *anyopaque, _: []const Profile.Message, _: []const Profile.ToolDefinition, _: []const Image, sink: *completer.Sink) anyerror!Reply {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            defer self.step += 1;
            if (self.step == 0) {
                const pad: [512]u8 = @splat('a');
                const body = "{\"name\":\"bash\",\"args\":{\"command\":\"cat > index.html << 'EOF'\\n" ++ pad;
                try sink.send(.{ .tool_progress = .{ .bytes = body.len, .body = body } });
                try testing.expect(interrupt.requested());
                try sink.send(.{ .tool_cut = .{ .bytes = body.len, .reason = .unclosed, .at = body.len, .name = "bash", .head = body[0..64], .tail = body[body.len - 64 ..] } });
                return .{ .outcome = .{ .stop = .cancelled, .timing = .{} } };
            }
            try sink.send(.{ .answer = "switching to write_file" });
            return .{ .outcome = .{ .stop = .eos, .timing = .{} } };
        }
        fn measure(_: *anyopaque, _: []const Profile.Message, _: []const Profile.ToolDefinition) anyerror!usize {
            return 100;
        }
        fn count(_: *anyopaque, text: []const u8) anyerror!usize {
            return text.len;
        }
        fn window(_: *anyopaque) completer.Window {
            return .{ .capacity = 8192, .reserve = 1024 };
        }
        fn checkpoint(_: *anyopaque) completer.Checkpoint {
            return .none;
        }
    };

    var mock: EarlyAbortModel = .{};
    const model: Model = .{
        .context = &mock,
        .run = EarlyAbortModel.run,
        .measure = EarlyAbortModel.measure,
        .count = EarlyAbortModel.count,
        .window = EarlyAbortModel.window,
        .checkpoint = EarlyAbortModel.checkpoint,
    };
    var capture = Capture.init(alloc);
    defer capture.deinit();
    var agent = try Agent.init(alloc, testing.io, fixture.ws, model, capture.eventsSeam(), budget_default, .{ .root = fixture.ws.root });
    defer agent.deinit();

    try testing.expectEqual(Stop.done, try agent.turn("build index.html", &.{}));
    try testing.expectEqual(@as(usize, 2), mock.step);
    try testing.expect(std.mem.indexOf(u8, capture.results.items[0], "stopped early and not run") != null);
    try testing.expect(std.mem.indexOf(u8, capture.results.items[0], "append: true") != null);
    try testing.expect(std.mem.indexOf(u8, agent.history.items[1].tool_calls[0].arguments, "cat > index.html") != null);
}
