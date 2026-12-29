//! The completion side of a conversation: renders messages through the
//! model's profile, continues the live session when the render extends what
//! it consumed, else restores the longest cached state (`cache.zig`), else
//! prefills, then runs `inference.engine.complete`. A template that rewrites
//! the model's past turns never extends what the session consumed: there
//! the session moves back to the prompt's end (`Mark`). The agent loop and the
//! API's language-model service drive it through the same `Model` seam; it
//! owns no conversation, only the session's consumed-text bookkeeping
//! (docs/engine/session.md § The agent's token cache). That text is the
//! render with each image or clip's digest after its placeholder run
//! (`keyedRender`), so a state is reused only under the same media.
const std = @import("std");
const inference = @import("inference");
const engine = @import("engine.zig");
const config = @import("config.zig");
const registry_mod = @import("registry.zig");
pub const cache = @import("completer/cache.zig");

const Allocator = std.mem.Allocator;
const Profile = inference.profiles;

/// Adapts state that has a `send`-like method for inference events. The
/// agent loop installs one whose handler parses the answer channel; tests
/// install a recorder.
pub const Sink = struct {
    context: *anyopaque,
    call: *const fn (*anyopaque, inference.events.Event) anyerror!void,

    pub fn send(self: *Sink, event: inference.events.Event) !void {
        try self.call(self.context, event);
    }
};

/// One image or audio clip attached to a user message: where it came from,
/// its digest, and the encoder's rows the completer substitutes at prefill.
/// A clip's `prepared` grid is its rows by 1 and its `width` the clip's
/// samples at 16 kHz. Owned by the history item that carries it.
pub const Media = struct {
    kind: Kind = .image,
    path: []u8,
    /// The file's size in bytes, for the transcript's detail row.
    bytes: u64,
    /// SHA-256 of the encoded bytes (`digestOf`): what tells two media with
    /// the same placeholder run apart in the cache's keys.
    digest: [32]u8,
    prepared: inference.engine.PreparedImage,

    pub const Kind = enum { image, audio };

    pub fn ref(self: Media) Profile.ImageRef {
        return .{ .width_tokens = self.prepared.width_tokens, .height_tokens = self.prepared.height_tokens };
    }
    pub fn audioRef(self: Media) Profile.AudioRef {
        return .{ .tokens = self.prepared.width_tokens };
    }
    pub fn deinit(self: *Media, alloc: Allocator) void {
        alloc.free(self.path);
        alloc.free(self.prepared.features);
        self.* = undefined;
    }
};

/// The digest a `Media` carries for these encoded bytes.
pub fn digestOf(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

/// Frees a list of media and the list.
pub fn freeImages(alloc: Allocator, images: []Media) void {
    for (images) |*image| image.deinit(alloc);
    if (images.len != 0) alloc.free(images);
}

/// One open model: the engine and everything sized by its vocabulary or
/// keyed by its files. A switch or a context change replaces it in place, so
/// the pointers a completer holds into it stay valid.
pub const Open = struct {
    eng: engine.Engine,
    settings: config.Resolved,
    /// Owned: the file, its draft source, and the digest its sidecar
    /// verified (null without one).
    model_path: []u8,
    draft_path: ?[]u8,
    digest: ?[]u8,
    logits: []f32,
    /// Sized for sampling whatever the current temperature: the effort can
    /// switch profiles mid-session.
    candidates: []inference.sampling.Candidate,
    generated: []u32,
    history: inference.sampling.History,
    /// False once unloaded: a switch whose fallback also failed leaves
    /// nothing to free.
    alive: bool = true,

    pub fn init(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, settings: config.Resolved) !Open {
        return initWithLoras(alloc, io, model_path, settings, &.{});
    }

    /// `init` with LoRA adapters over the base weights
    /// (`Engine.openWithOptions`); `loras` is borrowed for the call only.
    pub fn initWithLoras(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, settings: config.Resolved, loras: []const inference.lora.Spec) !Open {
        return initWithOptions(alloc, io, model_path, settings, loras, null);
    }

    /// `init` with LoRA adapters and an optional SSD-paged KV cache directory
    /// (`<root>/cache/kv`); both are borrowed for the call only.
    pub fn initWithOptions(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, settings: config.Resolved, loras: []const inference.lora.Spec, kv_cache_dir: ?[]const u8) !Open {
        if (settings.ctx_size == 0 or settings.ctx_size > config.max_context or settings.max_tokens == 0 or settings.max_tokens > config.max_output_tokens) return error.InvalidGenerationBudget;
        const path = try alloc.dupe(u8, model_path);
        errdefer alloc.free(path);
        const draft_path = try settings.draftPath(alloc, path);
        errdefer if (draft_path) |d| alloc.free(d);
        const draft: inference.engine.DraftRequest = if (settings.speculative) .{ .preferred = draft_path } else .none;
        var eng = try engine.Engine.openWithOptions(alloc, io, path, settings.backend, settings.ctx_size, settings.kv_precision, settings.forced_profile, draft, .{ .loras = loras, .kv_paging = settings.kv_paging, .kv_cache_dir = kv_cache_dir });
        errdefer eng.deinit();
        // The file's own profile from here on: the configuration guessed one
        // from the catalogue name without opening the file (`config show`).
        if (eng.profile == null) return error.UnsupportedPromptTemplate;
        const vocab = eng.vocab.tokens.len;
        const logits = try alloc.alloc(f32, vocab);
        errdefer alloc.free(logits);
        const candidates = try alloc.alloc(inference.sampling.Candidate, vocab);
        errdefer alloc.free(candidates);
        const generated = try alloc.alloc(u32, @max(settings.max_tokens, config.max_output_tokens));
        errdefer alloc.free(generated);
        var history = try inference.sampling.History.init(alloc, vocab);
        errdefer history.deinit();
        return .{ .eng = eng, .settings = settings, .model_path = path, .draft_path = draft_path, .digest = try readDigest(alloc, io, path), .logits = logits, .candidates = candidates, .generated = generated, .history = history };
    }

    pub fn deinit(self: *Open, alloc: std.mem.Allocator) void {
        if (!self.alive) return;
        self.alive = false;
        self.history.deinit();
        alloc.free(self.generated);
        alloc.free(self.candidates);
        alloc.free(self.logits);
        self.eng.deinit();
        if (self.digest) |d| alloc.free(d);
        if (self.draft_path) |d| alloc.free(d);
        alloc.free(self.model_path);
    }

    pub fn profile(self: *const Open) Profile.Profile {
        return self.eng.profile.?;
    }
};

/// The digest the model's sidecar verified, or null without a readable one.
fn readDigest(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) !?[]u8 {
    // The sidecar's strings live in the arena; only the digest outlives it.
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const sidecar_path = registry_mod.sidecarPath(a, model_path) catch return null;
    const sidecar = registry_mod.readSidecar(a, io, .cwd(), sidecar_path) catch return null;
    return if (sidecar) |record| try alloc.dupe(u8, record.sha256) else null;
}

/// What one completion step reported. `outcome` is the engine's; `replay`
/// is set when the conversation could not continue the session where it
/// stood and was prefilled again from a cached state or from empty.
pub const Reply = struct {
    outcome: inference.engine.Outcome,
    replay: ?Replay = null,
    /// The step ran out of room below its output budget: it reached the
    /// window's end, not `max_tokens`.
    window_end: bool = false,
    /// The rendered conversation's tokens, and how many of them the session
    /// already held (continued or restored) rather than prefilled.
    prompt_tokens: usize = 0,
    reused_tokens: usize = 0,
    /// Why the step kept less than the session held, and how many tokens it
    /// lost: those the session held when the step began (before any move
    /// back to a `Mark` since the last step) beyond what it kept.
    reuse: Reuse = .first,
    lost_tokens: usize = 0,
};

/// Why a step's prompt reused what it did (docs/benchmarks: the agent-turn
/// breakdown reads it).
pub const Reuse = enum {
    /// Nothing was in the session: a new conversation.
    first,
    /// Everything the session held was kept.
    full,
    /// The session moved back to the last prompt's end because the profile
    /// renders a step's own output differently (`rewritesTurn`).
    rewound,
    /// A `Replay.Cause` named the loss.
    resumed,
    cancel,
    rewrite,
    rewind_out_of_reach,
    effort,
    context,
    model,
    failure,
    /// The session was reset for another reason (a failed restore or
    /// step back).
    reset,

    fn of(cause: Replay.Cause) Reuse {
        return switch (cause) {
            inline else => |c| @field(Reuse, @tagName(c)),
        };
    }
};

/// Why a step re-prefilled the conversation, and how much of it a cached
/// state restored instead.
pub const Replay = struct {
    cause: Cause,
    /// Tokens restored from the cache rather than prefilled; 0 on a miss.
    restored: usize = 0,

    pub const Cause = enum {
        /// A stored conversation is rendered into a fresh session.
        resumed,
        /// The previous step was cancelled and its state discarded.
        cancel,
        /// An earlier message renders differently (compaction, elision).
        rewrite,
        /// The session's windowed layers no longer hold the rows its mark
        /// needs (`Session.hold` was dropped).
        rewind_out_of_reach,
        /// The reasoning effort changed the system block.
        effort,
        /// The engine was re-opened at another context size.
        context,
        /// Another model was loaded; its profile renders the conversation.
        model,
        /// A failed turn reset the session.
        failure,
    };
};

/// The completion side of a step. `messages` is the conversation to render
/// (system first) and `tools` are the definitions the profile renders into
/// that system message; the implementation forwards every engine event to
/// `sink`.
pub const Model = struct {
    context: *anyopaque,
    /// `media` are the attachments of every rendered message, in render
    /// order (a message's images, then its clips); their refs are already
    /// on the messages.
    run: *const fn (*anyopaque, messages: []const Profile.Message, definitions: []const Profile.ToolDefinition, media: []const Media, sink: *Sink) anyerror!Reply,
    /// Tokens `text` costs in the model's vocabulary; what the result budget
    /// is measured in. Empty text costs zero, never an error: tool results
    /// may be empty.
    count: *const fn (*anyopaque, text: []const u8) anyerror!usize,
    /// Runs the projector over an image's encoded bytes; `NoVision` without
    /// one. The features are allocated with the given allocator.
    encode_image: *const fn (*anyopaque, Allocator, bytes: []const u8) anyerror!inference.engine.PreparedImage = noVision,
    /// Runs the audio encoder over a clip's encoded bytes; `NoAudio` without
    /// one. The rows are allocated with the given allocator, the grid being
    /// rows by 1 and `width` the clip's samples at 16 kHz.
    encode_audio: *const fn (*anyopaque, Allocator, bytes: []const u8) anyerror!inference.engine.PreparedImage = noAudio,
    /// The window and what a step reserves of it now (`Window`).
    window: *const fn (*anyopaque) Window,
    /// Tokens the render of `messages` costs, without feeding it: what
    /// compaction measures against the window.
    measure: *const fn (*anyopaque, messages: []const Profile.Message, definitions: []const Profile.ToolDefinition) anyerror!usize,
    /// Called when a step ends its turn (an answer, or the step budget): a
    /// boundary the next render starts with, worth keeping. Says where the
    /// state was saved to disk, which the session records for a resume, or
    /// why it was not; never an error.
    checkpoint: *const fn (*anyopaque) Checkpoint = noCheckpoint,
};

/// What `Model.checkpoint` did with the turn's state.
pub const Checkpoint = union(enum) {
    /// Nothing to keep: no tier would take it, or it is held already.
    none,
    /// Kept, in memory only.
    kept,
    /// Written to disk at this boundary (and kept in memory when it fits).
    saved: cache.Boundary,
    /// Not saved: the rewind, the copy, or the write failed.
    failed: anyerror,

    pub fn boundary(self: Checkpoint) ?cache.Boundary {
        return switch (self) {
            .saved => |b| b,
            else => null,
        };
    }
};

fn noCheckpoint(_: *anyopaque) Checkpoint {
    return .none;
}

fn noVision(_: *anyopaque, _: Allocator, _: []const u8) anyerror!inference.engine.PreparedImage {
    return error.NoVision;
}

fn noAudio(_: *anyopaque, _: Allocator, _: []const u8) anyerror!inference.engine.PreparedImage {
    return error.NoAudio;
}

/// Opens and closes a media digest in the keyed render: 0xFF is never
/// valid UTF-8, so no rendered text spells it.
const media_mark: u8 = 0xFF;

/// `full` with `media_mark ++ hex digest ++ media_mark` after each image or
/// audio placeholder run, the runs paired in order with the tail of `media`
/// (earlier attachments may have been compacted out of the render).
/// `ImageSpanMismatch` when the runs outnumber the media or a kind differs.
/// Caller owns the result.
pub fn keyedRender(alloc: Allocator, full: []const u8, image_pad: ?[]const u8, audio_pad: ?[]const u8, media: []const Media) ![]u8 {
    const pads = [2]?[]const u8{ image_pad, audio_pad };
    var runs: usize = 0;
    var i: usize = 0;
    while (i < full.len) i = if (pastLiteral(full, i)) |after| after else if (runAt(full, i, pads)) |run| blk: {
        runs += 1;
        break :blk run.end;
    } else i + 1;
    if (runs == 0) return alloc.dupe(u8, full);
    if (runs > media.len) return error.ImageSpanMismatch;
    const tail = media[media.len - runs ..];
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.ensureTotalCapacity(alloc, full.len + runs * 66);
    var next: usize = 0;
    i = 0;
    var copied: usize = 0;
    while (i < full.len) {
        if (pastLiteral(full, i)) |after| {
            i = after;
            continue;
        }
        const run = runAt(full, i, pads) orelse {
            i += 1;
            continue;
        };
        const item = tail[next];
        if (run.kind != item.kind) return error.ImageSpanMismatch;
        try out.appendSlice(alloc, full[copied..run.end]);
        try out.append(alloc, media_mark);
        try out.appendSlice(alloc, &std.fmt.bytesToHex(item.digest, .lower));
        try out.append(alloc, media_mark);
        next += 1;
        copied = run.end;
        i = run.end;
    }
    try out.appendSlice(alloc, full[copied..]);
    return out.toOwnedSlice(alloc);
}

const Run = struct { kind: Media.Kind, end: usize };

/// Past the literal span opening at `i`, if one does: content the profile
/// framed holds no placeholder run, whatever it spells.
fn pastLiteral(text: []const u8, i: usize) ?usize {
    if (text[i] != inference.tokenizer.literal_open) return null;
    const close = std.mem.indexOfScalarPos(u8, text, i, inference.tokenizer.literal_close) orelse return text.len;
    return close + 1;
}

/// The placeholder run starting at `i`, if one does.
fn runAt(text: []const u8, i: usize, pads: [2]?[]const u8) ?Run {
    for (pads, [2]Media.Kind{ .image, .audio }) |maybe, kind| {
        const pad = maybe orelse continue;
        if (pad.len == 0 or !std.mem.startsWith(u8, text[i..], pad)) continue;
        var end = i;
        while (std.mem.startsWith(u8, text[end..], pad)) end += pad.len;
        return .{ .kind = kind, .end = end };
    }
    return null;
}

/// `keyed` without its media digests: the text the tokenizer reads. Caller
/// owns the result.
pub fn plainText(alloc: Allocator, keyed: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.ensureTotalCapacity(alloc, keyed.len);
    var inside = false;
    for (keyed) |byte| {
        if (byte == media_mark) {
            inside = !inside;
        } else if (!inside) out.appendAssumeCapacity(byte);
    }
    return out.toOwnedSlice(alloc);
}

/// Whether keyed text holds media.
fn holdsMedia(keyed: []const u8) bool {
    return std.mem.indexOfScalar(u8, keyed, media_mark) != null;
}

/// What did not fit when a completion reported `ContextFull`: the tokens the
/// step needed against the window. For the message the user reads.
pub const Overflow = struct { needed: usize, capacity: usize };

/// The context window and the output a step reserves of it. The prompt may
/// grow to `ceiling()`; the result budget, the status bar, and compaction
/// are all sized from it.
pub const Window = struct {
    capacity: usize,
    reserve: usize,

    pub fn ceiling(self: Window) usize {
        return self.capacity -| self.reserve;
    }
};

/// What the fit check requires to be left after the prompt.
pub const Reserve = union(enum) {
    /// The whole output buffer (`max_tokens`).
    whole,
    /// One token: a client sized `max_tokens` from its own idea of the
    /// window, so the budget is capped at what the window leaves.
    clamp,
    /// The step's thinking cap plus this many answer tokens, at most the
    /// buffer; the step may generate past it up to the buffer while the
    /// window has room, and stops at the window's end (`Reply.window_end`).
    step: usize,
};

/// The text still to prefill for `full` given what the model has consumed, or
/// null when the conversation must be replayed from an empty session.
pub fn increment(seen: []const u8, full: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, full, seen)) return null;
    return full[seen.len..];
}

/// Whether `full` begins with the prompt prefix `seen[0..mark_bytes]` so
/// rewinding to the prompt-end mark avoids replaying the earlier conversation
/// (for example when a profile re-renders a step's tool call with sorted keys
/// or after a budget cut).
fn markPrefixMatches(seen: []const u8, full: []const u8, mark_bytes: usize) bool {
    return mark_bytes <= seen.len and mark_bytes < full.len and std.mem.startsWith(u8, full, seen[0..mark_bytes]);
}

/// The fewest tokens a state saved inside a step's prompt holds: below this a
/// Qwen snapshot (150 MB before its first row) is not worth keeping.
pub const min_save_tokens = 64;

/// Where a step's prompt ended on an attention-only model, which can move
/// back there by position (`inference.engine.rewindSession`) when the next
/// render shares only that much: always, where the profile rewrites its
/// turns (`Profile.rewritesTurn`); else on a request sent again. Owns
/// `history`, the penalty set at that point.
pub const Mark = struct {
    bytes: usize,
    position: usize,
    /// The token fed at `position - 1`, which a drafter is re-fed.
    last: u32,
    /// The token fed at `position - 2`, when this step fed it (`Tail`).
    before: ?u32,
    history: ?std.bit_set.Dynamic,
    /// A hybrid model's recurrent layers at `position`, taken as the prompt
    /// was fed (`Saving`): with it the mark is reached by a copy back instead
    /// of by position. Owned by the mark.
    state: ?inference.session.Recurrent = null,
};

/// The most bytes a mark's recurrent copy may take; a model past it replays
/// instead.
pub const max_mark_bytes = 1 << 30;

/// The last tokens of a prompt the session holds in full after moving back
/// to its `Mark`: a request sent again re-runs `last` from `position - 1`
/// for the next token's logits (`Completer.stepBack`).
pub const Tail = struct {
    position: usize,
    last: u32,
    before: ?u32,
};

/// The real `Model`: renders through the artifact's profile and completes one
/// step, keeping the session's consumed-text bookkeeping so a growing
/// conversation prefills only its remainder when it can.
pub const Completer = struct {
    alloc: Allocator,
    eng: *engine.Engine,
    effort: Profile.Effort,
    sampler: *inference.sampling.Sampler,
    /// Mirrors the session for the sampler's penalties; reset wherever the
    /// session is.
    history: ?*inference.sampling.History,
    buffers: inference.engine.CompletionBuffers,
    /// Nominal per-step output budget (`generation.max_tokens`); 0 uses
    /// `buffers.generated.len`.
    max_tokens: usize = 0,
    /// Extra tokens past `max_tokens` granted while an open tool call streams,
    /// capped by `buffers.generated.len` and remaining context capacity.
    tool_grace: usize = 0,
    /// `agent.thinking_budget`: applied per step at the current effort.
    thinking_budget: usize = 0,
    /// Speculative decoding for this turn, resolved from the configuration
    /// and flags; the engine must have been opened with a matching drafter.
    speculative: inference.engine.Speculative = .{},
    observer: ?inference.observer.Observer = null,
    /// Rendered prompt plus generated text the session has consumed. Empty
    /// after a reset, which is what makes the next render replay.
    seen: std.ArrayList(u8) = .empty,
    /// The effort `seen` was rendered at: a render at another one differs
    /// in the system block, which names the replay's cause.
    seen_effort: Profile.Effort = .off,
    /// Bytes of `seen` that are the primed prefix; more means a conversation.
    primed_len: usize = 0,
    /// Set when `run` last reported `ContextFull`, for the caller's message.
    overflow: ?Overflow = null,
    /// While a step's prompt is prefilled: why it re-reads the conversation,
    /// if it does, so the live row can say so before the step's `Reply`.
    replaying: ?Replay = null,
    /// The last step's output stopped at its budget, not where the model
    /// ended it (`checkpoint`).
    budget_stop: bool = false,
    /// States at turn boundaries and primed prefixes, restored instead of
    /// re-prefilled when a render starts with one (`cache.zig`).
    cache: cache.Memory,
    /// Primed prefixes and turn ends across processes; null when disabled
    /// or unavailable.
    disk: ?cache.Disk = null,
    /// Save each turn's end to disk: only where a session file is written,
    /// since nothing else can resume it.
    save_turns: bool = false,
    /// The disk key of this conversation's last saved turn, replaced by the
    /// next one.
    saved_turn: ?inference.prefix_cache.Key = null,
    /// The resumed conversation's last saved turn, tried once by the next
    /// step's fallback.
    hint: ?cache.Boundary = null,
    /// Why the next step will not continue where the session stands, when
    /// the reason is known before the render (a reset, a cancel, a re-prime).
    cause: ?Replay.Cause = null,
    /// Where the last step's prompt ended, when the next render cannot
    /// continue past it (`Mark`).
    mark: ?Mark = null,
    /// Left by a move back to `mark`; cleared with it (`dropMark`).
    tail: ?Tail = null,
    /// What must be left after the prompt for a step to start; less is
    /// `ContextFull`. The generation is always capped at what is left.
    reserve: Reserve = .whole,
    /// Tokens moved back over by `rewindToMark` since the last step began,
    /// reported as that step's loss (`Reply.lost_tokens`).
    rewound: usize = 0,

    pub fn model(self: *Completer) Model {
        return .{ .context = self, .run = run, .count = count, .window = windowOf, .measure = measure, .encode_image = encodeImage, .encode_audio = encodeAudio, .checkpoint = checkpoint };
    }

    fn stepLimit(self: *const Completer) usize {
        return if (self.max_tokens != 0) @min(self.max_tokens, self.buffers.generated.len) else self.buffers.generated.len;
    }

    /// The tokens `reserve` requires at the current effort and budget.
    pub fn reserveTokens(self: *const Completer) usize {
        const slice = self.stepLimit();
        return switch (self.reserve) {
            .whole => slice,
            .clamp => 1,
            .step => |answer| @min(slice, (config.thinkingBudget(self.thinking_budget, self.effort, slice) orelse 0) + answer),
        };
    }

    /// The window the engine opened and the reserve a step needs of it now.
    pub fn window(self: *const Completer) Window {
        return .{ .capacity = self.eng.model.session().capacity, .reserve = self.reserveTokens() };
    }

    fn windowOf(context: *anyopaque) Window {
        const self: *Completer = @ptrCast(@alignCast(context));
        return self.window();
    }

    fn measure(context: *anyopaque, messages: []const Profile.Message, definitions: []const Profile.ToolDefinition) anyerror!usize {
        const self: *Completer = @ptrCast(@alignCast(context));
        const rendered = try self.eng.render(messages, definitions, self.effort);
        defer self.alloc.free(rendered);
        const tokens = try self.eng.encode(rendered);
        defer self.alloc.free(tokens);
        return tokens.len;
    }

    /// The audio encoder over one clip's bytes, with the rows moved to the
    /// caller's allocator. `NoAudio` when no encoder is loaded.
    fn encodeAudio(context: *anyopaque, alloc: Allocator, bytes: []const u8) anyerror!inference.engine.PreparedImage {
        const self: *Completer = @ptrCast(@alignCast(context));
        const heard = try self.eng.encodeAudio(bytes);
        defer self.eng.alloc.free(heard.features);
        return .{ .width_tokens = heard.tokens, .height_tokens = 1, .features = try alloc.dupe(f32, heard.features), .width = std.math.cast(u32, heard.samples) orelse std.math.maxInt(u32) };
    }

    /// The session holds media rows: the drafter's cache is stale over
    /// them, so speculation stays off until the session drops them.
    fn mediaFed(self: *const Completer) bool {
        return holdsMedia(self.seen.items);
    }

    /// The tokens of keyed text.
    fn encodeKeyed(self: *Completer, keyed: []const u8) ![]u32 {
        if (!holdsMedia(keyed)) return self.eng.encode(keyed);
        const plain = try plainText(self.alloc, keyed);
        defer self.alloc.free(plain);
        return self.eng.encode(plain);
    }

    /// The projector over one image's bytes, with the features moved to the
    /// caller's allocator. `NoVision` when no projector is loaded.
    fn encodeImage(context: *anyopaque, alloc: Allocator, bytes: []const u8) anyerror!inference.engine.PreparedImage {
        const self: *Completer = @ptrCast(@alignCast(context));
        var prepared = try self.eng.encodeImage(bytes);
        const engine_owned = prepared.features;
        defer self.eng.alloc.free(engine_owned);
        prepared.features = try alloc.dupe(f32, engine_owned);
        return prepared;
    }

    /// Where a primed prefix came from.
    pub const Primed = struct {
        tokens: usize = 0,
        from: enum { prefill, memory, disk } = .prefill,
    };

    /// Whether the session holds at most a primed system prefix (no user turns
    /// fed yet). Used by interactive frontends to re-prime immediately on
    /// effort changes before Turn 1.
    pub fn isIdle(self: *const Completer) bool {
        return self.seen.items.len <= self.primed_len;
    }

    /// Updates `self.effort` and, while the session is idle (`isIdle()`),
    /// re-primes the system prefix at the new effort immediately (restoring
    /// from memory/disk cache or prefilling) so Turn 1 achieves `reuse = .full`
    /// and `lost_tokens = 0`. Returns null without touching the session when a
    /// conversation is already active or when already primed at `effort`.
    pub fn reprimeIfIdle(self: *Completer, effort: Profile.Effort, system: []const u8, definitions: []const Profile.ToolDefinition) !?Primed {
        self.effort = effort;
        if (!self.isIdle()) return null;
        if (self.seen.items.len > 0 and self.seen_effort == effort) return null;
        return try self.prime(system, definitions);
    }

    /// Puts the system block and tools in the session now, so the first turn
    /// — and every session that starts from the same prefix — pays only its
    /// own message: restored from the memory tier, else the disk tier, else
    /// prefilled and saved to both. On failure the session is reset;
    /// `ContextFull` (with `overflow` set) means the window cannot hold the
    /// prefix plus the output budget. `tokens` is 0 when the profile has no
    /// prefix to prime.
    pub fn prime(self: *Completer, system: []const u8, definitions: []const Profile.ToolDefinition) !Primed {
        const text = try self.eng.prefix(&.{.{ .role = .system, .content = system }}, definitions, self.effort);
        defer self.alloc.free(text);
        if (text.len == 0) return .{};
        const tokens = try self.eng.encode(text);
        defer self.alloc.free(tokens);
        const session = self.eng.model.session();
        const reserve = self.reserveTokens();
        if (tokens.len + reserve > session.capacity) {
            self.overflow = .{ .needed = tokens.len + reserve, .capacity = session.capacity };
            return error.ContextFull;
        }
        // Re-priming under a conversation replays it on the next step.
        if (self.seen.items.len > self.primed_len) self.cause = self.cause orelse .effort;
        if (self.cache.exact(text)) |entry| {
            if (self.restoreEntry(entry)) {
                self.primed_len = text.len;
                return .{ .tokens = tokens.len, .from = .memory };
            } else |_| self.cache.remove(entry);
        }
        // A per-layer observer is a per-token contract: those runs prefill.
        const layer_observer = self.observer != null and self.observer.?.layer != null;
        const disk_key = if (self.disk) |*d| d.key(cache.textDigest(text), session.layout_digest) else undefined;
        if (!layer_observer) if (self.disk) |*d| {
            if (d.load(self.alloc, disk_key) catch null) |loaded| {
                var snap = loaded;
                if (self.restoreSnapshot(&snap, text, tokens)) {
                    self.primed_len = text.len;
                    return .{ .tokens = tokens.len, .from = .disk };
                } else |_| snap.deinit();
            }
        };
        self.dropMark();
        self.eng.model.reset();
        if (self.history) |h| h.reset();
        self.seen.clearRetainingCapacity();
        self.primed_len = 0;
        // With a drafter, prime through `commitPrompt` so the primed snapshot
        // carries the block's cache rows; a per-layer observer keeps the
        // ordinary prefill (speculation is off then).
        if (self.eng.model.drafter() != null and !layer_observer) {
            inference.engine.commitPrompt(self.eng, tokens, self.buffers.logits, self.observer) catch |err| {
                self.eng.model.reset();
                return err;
            };
        } else {
            self.eng.model.prefill(tokens, self.buffers.logits, null, null, null, null, self.observer) catch |err| {
                self.eng.model.reset();
                return err;
            };
        }
        if (self.history) |h| for (tokens) |token| try h.observe(token);
        try self.seen.appendSlice(self.alloc, text);
        self.seen_effort = self.effort;
        self.primed_len = text.len;
        if (self.eng.model.pagedStats() == null) {
            var snap = try self.eng.model.snapshot(self.alloc);
            // A failed save costs the next process a prefill, nothing more.
            if (!layer_observer) if (self.disk) |*d| d.save(self.alloc, disk_key, &snap) catch {};
            self.keep(snap);
        }
        return .{ .tokens = tokens.len };
    }

    /// Restores a disk snapshot of `text` (`tokens`) and keeps it in memory.
    /// The snapshot is consumed on success, the caller's on failure.
    fn restoreSnapshot(self: *Completer, snap: *inference.session.Snapshot, text: []const u8, tokens: []const u32) !void {
        self.dropMark();
        self.eng.model.reset();
        errdefer self.eng.model.reset();
        try self.eng.model.restore(snap);
        if (self.history) |h| {
            h.reset();
            for (tokens) |token| try h.observe(token);
        }
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.alloc, text);
        self.seen_effort = self.effort;
        self.keep(snap.*);
    }

    /// Hands `snap`, taken where the session stands, to the memory tier
    /// under `seen` and the current history. Consumes `snap` either way.
    fn keep(self: *Completer, snap: inference.session.Snapshot) void {
        self.keepAs(snap, self.seen.items);
    }

    /// `keep` under `consumed`, the text the session has consumed when that
    /// is not `seen` (a state saved inside a step's prompt).
    fn keepAs(self: *Completer, snap: inference.session.Snapshot, consumed: []const u8) void {
        var owned = snap;
        const text = self.alloc.dupe(u8, consumed) catch {
            owned.deinit();
            return;
        };
        const bits: ?std.bit_set.Dynamic = if (self.history) |h| h.seen.clone(self.alloc) catch {
            self.alloc.free(text);
            owned.deinit();
            return;
        } else null;
        _ = self.cache.insert(.{ .text = text, .tokens = owned.position, .history = bits, .snapshot = owned });
    }

    /// Puts the session at `entry`'s state. On failure the session is reset.
    fn restoreEntry(self: *Completer, entry: *const cache.Entry) !void {
        self.dropMark();
        // A reset first: `restore` needs a ready session, and a cancelled
        // step leaves a failed one.
        self.eng.model.reset();
        errdefer self.eng.model.reset();
        try self.eng.model.restore(&entry.snapshot);
        if (self.history) |h| {
            h.reset();
            if (entry.history) |bits| {
                h.seen.setUnion(bits);
                h.revision += 1;
            }
        }
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.alloc, entry.text);
        self.seen_effort = self.effort;
    }

    /// The step ended its turn: keep the state under what it consumed, in
    /// memory and, when turns are saved, on disk in place of this
    /// conversation's previous turn. With a `Mark`, the session first moves
    /// back to the prompt's end, the last point the next render shares.
    fn checkpoint(context: *anyopaque) Checkpoint {
        const self: *Completer = @ptrCast(@alignCast(context));
        if (self.seen.items.len == 0 or self.eng.model.pagedStats() != null) return .none;
        // The next render cannot continue past the prompt's end: go back
        // there first, so the state kept is one it can use. An output cut
        // at its budget may not render as generated either (a call it was
        // writing is dropped), and a resume would then miss the whole state.
        if (self.mark) |m| if (self.eng.profile.?.rewritesTurn(self.effort) or self.budget_stop) self.rewindToMark(m) catch |err| return .{ .failed = err };
        const to_disk = self.save_turns and self.disk != null;
        const in_memory = self.cache.budget > 0 and self.cache.exact(self.seen.items) == null;
        if (!to_disk and !in_memory) return .none;
        var snap = self.eng.model.snapshot(self.alloc) catch |err| return .{ .failed = err };
        var result: Checkpoint = if (in_memory) .kept else .none;
        if (to_disk) {
            const boundary: cache.Boundary = .of(self.seen.items);
            const d = &self.disk.?;
            const k = d.key(boundary.digest, snap.layout_digest);
            if (d.save(self.alloc, k, &snap)) {
                if (self.saved_turn) |old| if (!std.meta.eql(old, k)) d.remove(old);
                self.saved_turn = k;
                result = .{ .saved = boundary };
            } else |err| result = .{ .failed = err };
        }
        if (in_memory) self.keep(snap) else snap.deinit();
        return result;
    }

    /// Continues a stored conversation: `reset(.resumed)`, and the next
    /// step tries `boundary` (its last saved turn) on disk first.
    pub fn resumeFrom(self: *Completer, boundary: ?cache.Boundary) void {
        self.reset(.resumed);
        self.hint = boundary;
        self.saved_turn = null;
    }

    /// Restores the disk state at `b` when `full` starts with it; the tokens
    /// restored, or null on a miss. The penalty history is rebuilt from the
    /// text's encoding.
    fn restoreBoundary(self: *Completer, b: cache.Boundary, full: []const u8) ?usize {
        if (!b.prefixes(full)) return null;
        const d = &(self.disk orelse return null);
        const text = full[0..b.bytes];
        var snap = (d.load(self.alloc, d.key(b.digest, self.eng.model.session().layout_digest)) catch return null) orelse return null;
        const tokens = self.encodeKeyed(text) catch {
            snap.deinit();
            return null;
        };
        defer self.alloc.free(tokens);
        const position = snap.position;
        self.restoreSnapshot(&snap, text, tokens) catch {
            snap.deinit();
            return null;
        };
        return position;
    }

    /// Forgets every cached state (a re-opened engine cannot restore them).
    pub fn dropCache(self: *Completer) void {
        self.cache.clear();
    }

    fn count(context: *anyopaque, text: []const u8) anyerror!usize {
        const self: *Completer = @ptrCast(@alignCast(context));
        // The encoder refuses an empty prompt; an empty result (a glob with
        // no match, a command with no output) simply costs nothing.
        if (text.len == 0) return 0;
        const tokens = try self.eng.encode(text);
        defer self.alloc.free(tokens);
        return tokens.len;
    }

    /// Forgets what the session consumed, so the next step renders from an
    /// empty session (or a cached prefix). `cause` names the replay when a
    /// conversation continues (`/resume`, a re-opened engine, a failed
    /// turn); null for a new one. The session itself is reset on the next
    /// render.
    pub fn reset(self: *Completer, cause: ?Replay.Cause) void {
        self.dropMark();
        self.seen.clearRetainingCapacity();
        self.primed_len = 0;
        self.cause = cause;
        // A new conversation keeps the last one's saved turn: it can still
        // be resumed. It loses nothing of the last one's.
        if (cause == null) {
            self.saved_turn = null;
            self.rewound = 0;
        }
    }

    pub fn deinit(self: *Completer) void {
        self.dropMark();
        self.cache.deinit();
        if (self.disk) |*d| d.close();
        self.seen.deinit(self.alloc);
    }

    /// Moves the session back to `m` (`Mark`) and forgets it. On failure the
    /// session is reset, as after a failed restore.
    fn rewindToMark(self: *Completer, m: Mark) !void {
        self.mark = null;
        self.rewound += self.eng.model.session().position -| m.position;
        var bits = m.history;
        defer if (bits) |*b| b.deinit(self.alloc);
        var state = m.state;
        defer if (state) |*r| r.deinit();
        self.eng.model.release();
        const moved = if (state) |*r| self.eng.model.restoreRecurrent(r) else inference.engine.rewindSession(self.eng, m.position, m.last);
        moved catch |err| {
            if (err == error.RewindOutOfRange) self.cause = .rewind_out_of_reach;
            self.eng.model.reset();
            if (self.eng.model.drafter()) |d| d.reset();
            if (self.history) |h| h.reset();
            self.seen.clearRetainingCapacity();
            self.primed_len = 0;
            return err;
        };
        if (self.history) |h| {
            h.reset();
            if (bits) |b| {
                h.seen.setUnion(b);
                h.revision += 1;
            }
        }
        self.seen.shrinkRetainingCapacity(m.bytes);
        self.tail = .{ .position = m.position, .last = m.last, .before = m.before };
    }

    /// After a cancel: back to the prompt's end when the mark is in reach
    /// (the next step then reports the generated tokens as rewound), else
    /// the session is reset and the next step replays.
    fn settleCancel(self: *Completer) void {
        // A failed rewind has reset the session already.
        if (self.mark) |m| return self.rewindToMark(m) catch self.reset(.cancel);
        self.eng.model.reset();
        if (self.eng.model.drafter()) |d| d.reset();
        if (self.history) |h| h.reset();
        self.reset(.cancel);
    }

    fn dropMark(self: *Completer) void {
        if (self.mark) |*m| {
            if (m.history) |*b| b.deinit(self.alloc);
            if (m.state) |*r| r.deinit();
        }
        if (self.mark != null) self.eng.model.release();
        self.mark = null;
        self.tail = null;
    }

    /// Moves the session one token back from its `tail`, for a render that
    /// adds nothing to `seen`; the token to feed again. On failure the
    /// caller resets the session.
    fn stepBack(self: *Completer) !u32 {
        const t = self.tail orelse return error.NoTail;
        if (self.eng.model.session().position != t.position or t.position < 2) return error.NoTail;
        // Only a drafter is re-fed the token before.
        const before = t.before orelse if (self.eng.model.drafter() == null) t.last else return error.NoTail;
        try inference.engine.rewindSession(self.eng, t.position - 1, before);
        return t.last;
    }

    /// The `Mark` of a step that re-ran `t.last` (`stepBack`): the same
    /// prompt end, so the request can be sent again once more.
    fn markStepped(self: *Completer, full: []const u8, t: Tail) !void {
        const bits: ?std.bit_set.Dynamic = if (self.history) |h| try h.seen.clone(self.alloc) else null;
        self.mark = .{ .bytes = full.len, .position = t.position, .last = t.last, .before = t.before, .history = bits };
        self.holdMark();
    }
    /// Keeps the mark's rows, and the one or two a drafter steps back
    /// through, in reach of the windowed layers.
    fn holdMark(self: *Completer) void {
        if (self.mark) |m| self.eng.model.hold(m.position -| 2);
    }

    /// Marks where this step's prompt ends (`Mark`). A hybrid model's mark
    /// is reached only through the recurrent copy `Saving` takes there, and
    /// is dropped after the step without one. `tokens` encodes `full` from
    /// `seen`, at session position `reused`.
    fn markPromptEnd(self: *Completer, full: []const u8, tokens: []const u32, reused: usize) !void {
        const profile = self.eng.profile orelse return;
        const start = self.seen.items.len;
        const end = profile.promptEnd(full);
        if (end <= start) return;
        const fed = if (end == full.len) tokens.len else blk: {
            const head = try self.encodeKeyed(full[start..end]);
            defer self.alloc.free(head);
            // A cut before a control token encodes alike; anything else is
            // not a mark.
            if (head.len >= tokens.len or !std.mem.eql(u32, head, tokens[0..head.len])) return;
            break :blk head.len;
        };
        var bits: ?std.bit_set.Dynamic = if (self.history) |h| try h.seen.clone(self.alloc) else null;
        if (bits) |*b| for (tokens[0..fed]) |token| if (token < b.bit_length) b.set(token);
        self.mark = .{ .bytes = end, .position = reused + fed, .last = tokens[fed - 1], .before = if (fed >= 2) tokens[fed - 2] else null, .history = bits };
        self.holdMark();
    }

    /// States kept inside a step's prompt: the system block's end, the
    /// boundary every conversation under the same system prompt shares
    /// (the agent primes it; a server request does not), kept in the cache;
    /// and, for a model that cannot rewind by position, the history's end as
    /// the mark's recurrent copy (`Mark.state`), so a step whose output the
    /// next render drops (a call cut at its budget, a cancel) moves back to
    /// it instead of replaying the turn. Fed to `complete` as
    /// `inference.engine.Saves`.
    const Saving = struct {
        completer: *Completer,
        full: []const u8,
        offsets: [2]usize = undefined,
        bytes: [2]usize = undefined,
        kinds: [2]Kind = undefined,
        count: usize = 0,

        const Kind = enum { snapshot, mark };

        /// Picks each boundary that lies inside the remainder and encodes as
        /// a prefix of `tokens`: the system block while the memory tier
        /// keeps states and has not got it, at `min_save_tokens` or more;
        /// the history's end for a hybrid model whose copy fits
        /// `max_mark_bytes`.
        fn plan(self: *Saving, messages: []const Profile.Message, definitions: []const Profile.ToolDefinition, tokens: []const u32, reused: usize) !void {
            const c = self.completer;
            if (c.observer) |o| if (o.layer != null) return;
            if (c.cache.budget > 0) {
                const system = try c.eng.prefix(messages[0..Profile.leadingSystemCount(messages)], definitions, c.effort);
                defer c.alloc.free(system);
                if (std.mem.startsWith(u8, self.full, system)) try self.add(system.len, tokens, reused, .snapshot);
            }
            const target = &c.eng.model;
            if (target.hasRecurrentState() and target.session().recurrentBytes() <= max_mark_bytes)
                try self.add(c.eng.profile.?.promptEnd(self.full), tokens, reused, .mark);
        }

        fn add(self: *Saving, end: usize, tokens: []const u32, reused: usize, kind: Kind) !void {
            const c = self.completer;
            const start = c.seen.items.len;
            const after = if (self.count > 0) self.bytes[self.count - 1] else start;
            if (end <= after or end > self.full.len) return;
            // Only a prompt-end recurrent mark may sit at `full.len` (profiles
            // with no generation prompt, or a turn resumed after tool results).
            if (kind == .snapshot and end == self.full.len) return;
            if (kind == .snapshot and c.cache.exact(self.full[0..end]) != null) return;
            const head_len = if (end == self.full.len) tokens.len else blk: {
                const head = try c.eng.encode(self.full[start..end]);
                defer c.alloc.free(head);
                if (head.len == 0 or head.len >= tokens.len or !std.mem.eql(u32, head, tokens[0..head.len])) return;
                break :blk head.len;
            };
            if (head_len == 0) return;
            if (kind == .snapshot and reused + head_len < min_save_tokens) return;
            if (self.count > 0 and head_len <= self.offsets[self.count - 1]) return;
            self.offsets[self.count] = head_len;
            self.bytes[self.count] = end;
            self.kinds[self.count] = kind;
            self.count += 1;
        }

        fn saves(self: *Saving) ?inference.engine.Saves {
            if (self.count == 0) return null;
            return .{ .offsets = self.offsets[0..self.count], .context = self, .save = save };
        }

        fn save(context: *anyopaque, i: usize) void {
            const self: *Saving = @ptrCast(@alignCast(context));
            const c = self.completer;
            switch (self.kinds[i]) {
                .snapshot => {
                    const snap = c.eng.model.snapshot(c.alloc) catch return;
                    c.keepAs(snap, self.full[0..self.bytes[i]]);
                },
                .mark => {
                    const m = &(c.mark orelse return);
                    if (m.bytes != self.bytes[i] or m.position != c.eng.model.session().position or m.state != null) return;
                    m.state = c.eng.model.saveRecurrent(c.alloc) catch null;
                },
            }
        }
    };

    fn run(context: *anyopaque, messages: []const Profile.Message, definitions: []const Profile.ToolDefinition, media: []const Media, sink: *Sink) anyerror!Reply {
        const self: *Completer = @ptrCast(@alignCast(context));
        var replay: ?Replay = null;
        // What the session held when the step began, including any primed
        // system block. `Completer.reset(null)` clears `seen` lazily without
        // resetting the model yet, so empty `seen` carries no held prefix.
        const rewound_before = self.rewound;
        const held_before = if (self.seen.items.len > 0) self.eng.model.session().position + rewound_before else rewound_before;
        self.rewound = 0;
        const profile = self.eng.profile orelse return error.UnsupportedPromptTemplate;
        for (media) |item| if (item.kind == .audio and profile.audioPlaceholder() == null) return error.AudioUnsupported;
        const rendered = try self.eng.render(messages, definitions, self.effort);
        defer self.alloc.free(rendered);
        const full = try keyedRender(self.alloc, rendered, profile.imagePlaceholder(), profile.audioPlaceholder(), media);
        defer self.alloc.free(full);
        const rest = blk: {
            var continued: ?[]const u8 = if (self.seen.items.len > 0) increment(self.seen.items, full) else null;
            // A request sent again, or a step not followed by `checkpoint`
            // (an answer cut at its budget), finds the session past its mark.
            if (continued == null and self.cause == null) if (self.mark) |m| {
                if (markPrefixMatches(self.seen.items, full, m.bytes)) {
                    if (self.rewindToMark(m)) {
                        continued = full[self.seen.items.len..];
                    } else |_| {}
                }
            };
            // Only a conversation that was in the session counts as a replay.
            const cause: ?Replay.Cause = self.cause orelse if (continued != null or self.seen.items.len == 0)
                null
            else if (self.seen_effort != self.effort) .effort else .rewrite;
            // A resumed conversation's last turn, from disk, unless memory
            // holds as much.
            if (self.hint) |b| {
                self.hint = null;
                const held = if (self.cache.longest(full)) |e| e.text.len else 0;
                if (b.bytes > held and b.bytes > self.seen.items.len) if (self.restoreBoundary(b, full)) |restored| {
                    if (cause) |c| replay = .{ .cause = c, .restored = restored };
                    break :blk full[self.seen.items.len..];
                };
            }
            // A cached state further along than the session wins even when
            // the session could continue: a re-prime under a conversation
            // left it at the system block.
            if (self.cache.longest(full)) |entry| if (continued == null or entry.text.len > self.seen.items.len) {
                const restored = entry.tokens;
                if (self.restoreEntry(entry)) {
                    if (cause) |c| replay = .{ .cause = c, .restored = restored };
                    break :blk full[self.seen.items.len..];
                } else |_| {
                    self.cache.remove(entry);
                    // The failed restore reset the session.
                    continued = null;
                }
            };
            if (continued) |rest| {
                if (cause) |c| replay = .{ .cause = c };
                break :blk rest;
            }
            self.eng.model.reset();
            if (self.history) |h| h.reset();
            self.seen.clearRetainingCapacity();
            if (cause) |c| replay = .{ .cause = c };
            break :blk full;
        };
        // A render the session already holds in full (a request sent again
        // after an answer at the render's end) re-runs its last token for
        // the next token's logits; failing that, it is prefilled again.
        const tail = self.tail;
        var stepped: ?u32 = null;
        const remainder = if (rest.len > 0) rest else if (self.stepBack()) |t| blk: {
            stepped = t;
            break :blk rest;
        } else |_| blk: {
            self.eng.model.reset();
            if (self.history) |h| h.reset();
            self.seen.clearRetainingCapacity();
            break :blk full;
        };
        self.cause = null;
        self.replaying = replay;
        defer self.replaying = null;
        self.primed_len = @min(self.primed_len, self.seen.items.len);
        const tokens = if (stepped) |t| try self.alloc.dupe(u32, &.{t}) else try self.encodeKeyed(remainder);
        defer self.alloc.free(tokens);
        const session = self.eng.model.session();
        const reused = session.position;
        const reserve = self.reserveTokens();
        const step_cap = self.stepLimit();
        const limit = outputBudget(session.position, tokens.len, step_cap, session.capacity, reserve) orelse {
            self.overflow = .{ .needed = session.position + tokens.len + reserve, .capacity = session.capacity };
            return error.ContextFull;
        };
        // The remainder's placeholder runs are the last media rendered:
        // consumed text is a prefix of the render and compaction drops whole
        // earlier turns, so the media still rendered are a suffix.
        var prefill = try self.mediaPrefill(tokens, remainder, media);
        defer if (prefill) |*p| p.deinit(self.alloc);
        const media_fed = self.mediaFed() or prefill != null;
        self.dropMark();
        var saving: Saving = .{ .completer = self, .full = full };
        // A save inside a prompt is a text prefill's (`InvalidSaves`).
        if (prefill == null) saving.plan(messages, definitions, tokens, reused) catch {};
        // Allocation is the only failure: no mark, a replay next turn.
        if (stepped != null) self.markStepped(full, tail.?) catch {} else self.markPromptEnd(full, tokens, reused) catch {};
        errdefer self.dropMark();
        // The effort is the one this render used (Ctrl-T changes it between
        // turns): off, the completion never opens in reasoning.
        var buffers = self.buffers;
        buffers.effort = self.effort;
        buffers.thinking_budget = config.thinkingBudget(self.thinking_budget, self.effort, limit);
        buffers.saves = saving.saves();
        buffers.keep_cancelled = self.mark != null;
        const grace_room = @min(self.buffers.generated.len -| limit, (session.capacity -| (reused + tokens.len)) -| limit);
        buffers.tool_grace = @min(self.tool_grace, grace_room);
        buffers.tools = definitions;
        const settings: inference.engine.Speculative = if (media_fed) .{ .enabled = false, .draft_length = self.speculative.draft_length } else self.speculative;
        const outcome = try inference.engine.complete(
            self.eng,
            tokens,
            limit,
            self.sampler,
            self.history,
            settings,
            buffers,
            if (prefill) |p| p.value() else null,
            self.observer,
            sink,
        );
        // The model consumed the prompt and every generated token except the
        // last one sampled (the stop token or the budget's final token).
        try self.seen.appendSlice(self.alloc, remainder);
        self.seen_effort = self.effort;
        const timing = outcome.timing;
        const fed = if (timing.generated_tokens > 0) self.buffers.generated[0 .. timing.generated_tokens - 1] else self.buffers.generated[0..0];
        const fed_text = try inference.bpe.decode(self.alloc, self.eng.vocab, fed, true, .{});
        defer self.alloc.free(fed_text);
        try self.seen.appendSlice(self.alloc, fed_text);
        // A hybrid model's mark the prompt never reached has no copy.
        if (self.mark) |m| if (m.state == null and self.eng.model.hasRecurrentState()) self.dropMark();
        self.budget_stop = outcome.stop == .token_budget or outcome.stop == .context_limit;
        const window_end = outcome.stop == .context_limit or (outcome.stop == .token_budget and limit < step_cap);
        if (window_end) self.overflow = .{ .needed = reused + tokens.len + step_cap, .capacity = session.capacity };
        const classified = classifyReuse(held_before, reused, rewound_before + self.rewound, replay);
        // A rewind inside this step is already counted in `lost`.
        self.rewound = 0;
        if (outcome.stop == .cancelled) self.settleCancel();
        return .{ .outcome = outcome, .replay = replay, .window_end = window_end, .prompt_tokens = reused + tokens.len, .reused_tokens = reused, .reuse = classified.reuse, .lost_tokens = classified.lost };
    }

    /// The spans and concatenated rows for the media runs in `tokens`
    /// (`remainder` encoded), paired by kind with the media whose digests
    /// `remainder` names, in order; null when it names none.
    fn mediaPrefill(self: *Completer, tokens: []const u32, remainder: []const u8, media: []const Media) !?inference.engine.MediaPrefill {
        const runs = std.mem.count(u8, remainder, &.{media_mark}) / 2;
        if (runs == 0) return null;
        // `keyedRender` paired the render's runs with the tail of `media`;
        // the remainder holds the last of them.
        if (runs > media.len) return error.ImageSpanMismatch;
        const tail = media[media.len - runs ..];
        var images: std.ArrayList(inference.engine.PreparedImage) = .empty;
        defer images.deinit(self.alloc);
        var clips: std.ArrayList(inference.engine.PreparedImage) = .empty;
        defer clips.deinit(self.alloc);
        for (tail) |item| try (if (item.kind == .image) &images else &clips).append(self.alloc, item.prepared);
        return try self.eng.mediaSpans(self.alloc, tokens, images.items, clips.items);
    }
};

/// Classifies a step's prefix reuse and lost tokens from what the session held
/// before the step (`held_before`), how many tokens it kept (`reused`), any
/// mark rewind (`rewound`), and any replay cause (`replay`).
pub fn classifyReuse(held_before: usize, reused: usize, rewound: usize, replay: ?Replay) struct { reuse: Reuse, lost: usize } {
    const lost = held_before -| reused;
    const reuse: Reuse = if (replay) |r| .of(r.cause) else if (held_before == 0)
        .first
    else if (lost == 0) .full else if (rewound > 0) .rewound else .reset;
    return .{ .reuse = reuse, .lost = lost };
}

/// The tokens a completion may generate after a prompt of `prompt` tokens
/// fed at `position` in a window of `capacity`, from an output buffer of
/// `slice`: the slice, capped at what the window leaves; null when less than
/// `floor` (at least 1) is left.
pub fn outputBudget(position: usize, prompt: usize, slice: usize, capacity: usize, floor: usize) ?usize {
    if (position + prompt > capacity) return null;
    const left = capacity - position - prompt;
    if (left < @max(floor, 1)) return null;
    return @min(slice, left);
}

// ----- tests -----

const testing = std.testing;

test "increment is the unseen suffix, or null when the conversation must replay" {
    try testing.expectEqualStrings("<|im_end|>\n<|im_start|>user\nmore", increment("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nanswer", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nanswer<|im_end|>\n<|im_start|>user\nmore").?);
    try testing.expectEqualStrings("whole", increment("", "whole").?);
    try testing.expect(increment("system A", "system B") == null);
}

test "the keyed render names each media run's digest; the plain text drops them" {
    const alloc = testing.allocator;
    var paths = [2][1]u8{ .{'a'}, .{'b'} };
    const media = [_]Media{
        .{ .kind = .image, .path = &paths[0], .bytes = 1, .digest = @splat(0x11), .prepared = .{ .width_tokens = 2, .height_tokens = 1, .features = &.{} } },
        .{ .kind = .audio, .path = &paths[1], .bytes = 1, .digest = @splat(0x22), .prepared = .{ .width_tokens = 1, .height_tokens = 1, .features = &.{} } },
    };
    const full = "u<i><i>x<a>y";
    const keyed = try keyedRender(alloc, full, "<i>", "<a>", &media);
    defer alloc.free(keyed);
    const ones = std.fmt.bytesToHex(media[0].digest, .lower);
    const twos = std.fmt.bytesToHex(media[1].digest, .lower);
    const want = "u<i><i>\xff" ++ ones ++ "\xffx<a>\xff" ++ twos ++ "\xffy";
    try testing.expectEqualStrings(want, keyed);
    const plain = try plainText(alloc, keyed);
    defer alloc.free(plain);
    try testing.expectEqualStrings(full, plain);
    // Earlier media compacted out of the render: the runs take the tail.
    const tail = try keyedRender(alloc, "x<a>", "<i>", "<a>", &media);
    defer alloc.free(tail);
    try testing.expectEqualStrings("x<a>\xff" ++ twos ++ "\xff", tail);
    // Another clip under the same run is another key.
    var other = media;
    other[1].digest = @splat(0x33);
    const changed = try keyedRender(alloc, full, "<i>", "<a>", &other);
    defer alloc.free(changed);
    try testing.expect(!std.mem.eql(u8, keyed, changed));
    try testing.expectError(error.ImageSpanMismatch, keyedRender(alloc, "<i>x<i>", "<i>", "<a>", media[1..]));
    try testing.expectError(error.ImageSpanMismatch, keyedRender(alloc, "<a>", "<i>", "<a>", media[0..1]));
    // A placeholder spelled inside framed content is text, not a run.
    const framed = try keyedRender(alloc, "\xfe<i>\xfdx<a>", "<i>", "<a>", media[1..]);
    defer alloc.free(framed);
    try testing.expectEqualStrings("\xfe<i>\xfdx<a>\xff" ++ twos ++ "\xff", framed);
}

test "the output budget is the slice capped at what is left, or nothing below the floor" {
    // The whole slice as the floor.
    try testing.expectEqual(@as(?usize, 100), outputBudget(0, 900, 100, 1000, 100));
    try testing.expectEqual(@as(?usize, null), outputBudget(0, 901, 100, 1000, 100));
    // Clamped: a floor of one token.
    try testing.expectEqual(@as(?usize, 99), outputBudget(0, 901, 100, 1000, 1));
    try testing.expectEqual(@as(?usize, 1), outputBudget(500, 499, 16384, 1000, 1));
    try testing.expectEqual(@as(?usize, null), outputBudget(500, 500, 16384, 1000, 1));
    try testing.expectEqual(@as(?usize, null), outputBudget(500, 500, 16384, 1000, 0));
    try testing.expectEqual(@as(?usize, null), outputBudget(500, 501, 1, 1000, 1));
    // A step's reserve: it starts with the reserve left and may run to the window's end.
    try testing.expectEqual(@as(?usize, 3500), outputBudget(0, 12884, 8192, 16384, 3072));
    try testing.expectEqual(@as(?usize, null), outputBudget(0, 13313, 8192, 16384, 3072));
    try testing.expectEqual(@as(?usize, 8192), outputBudget(0, 1964, 8192, 16384, 3072));
}

test "a step reserves its thinking cap and the answer, never more than the buffer" {
    var generated: [8192]u32 = undefined;
    var c: Completer = undefined;
    c.buffers = .{ .logits = &.{}, .candidates = &.{}, .generated = &generated, .effort = .low };
    c.max_tokens = 0;
    c.tool_grace = 0;
    c.thinking_budget = 1024;
    c.effort = .low;
    c.reserve = .{ .step = 2048 };
    try testing.expectEqual(@as(usize, 3072), c.reserveTokens());
    c.effort = .medium;
    try testing.expectEqual(@as(usize, 4096), c.reserveTokens());
    c.effort = .off;
    try testing.expectEqual(@as(usize, 2048), c.reserveTokens());
    c.effort = .xhigh;
    c.thinking_budget = 4096;
    // The cap leaves the answer its 2,048: 6,144 + 2,048, the whole buffer.
    try testing.expectEqual(@as(usize, 8192), c.reserveTokens());
    c.effort = .medium;
    c.thinking_budget = 2048;
    try testing.expectEqual(@as(usize, 6144), c.reserveTokens());
    c.reserve = .whole;
    try testing.expectEqual(@as(usize, 8192), c.reserveTokens());
    c.reserve = .clamp;
    try testing.expectEqual(@as(usize, 1), c.reserveTokens());
    try testing.expectEqual(@as(usize, 13312), (Window{ .capacity = 16384, .reserve = 3072 }).ceiling());
}

test "Saving.add schedules a prompt-end recurrent mark at full.len while rejecting a full-prompt snapshot" {
    var c: Completer = undefined;
    c.seen = .empty;
    var saving: Completer.Saving = .{ .completer = &c, .full = "prompt" };
    const tokens = [_]u32{ 1, 2, 3 };
    // A snapshot never sits at full.len; a mark does when the profile has no generation prompt.
    try saving.add(saving.full.len, &tokens, 0, .snapshot);
    try testing.expectEqual(@as(usize, 0), saving.count);
    try saving.add(saving.full.len, &tokens, 0, .mark);
    try testing.expectEqual(@as(usize, 1), saving.count);
    try testing.expectEqual(@as(usize, tokens.len), saving.offsets[0]);
    try testing.expectEqual(saving.full.len, saving.bytes[0]);
    try testing.expectEqual(Completer.Saving.Kind.mark, saving.kinds[0]);
}

test "an Inkling 2 call with unsorted argument keys misses increment but matches the prompt-end mark" {
    const alloc = testing.allocator;
    const tools = [_]Profile.ToolDefinition{.{
        .name = "read_file",
        .description = "Read a file.",
        .parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"count\":{\"type\":\"integer\"}},\"required\":[\"path\"]}",
    }};
    const prompt1 = try Profile.inkling2.render(alloc, &.{
        .{ .role = .system, .content = "S" },
        .{ .role = .user, .content = "read it" },
    }, &tools, .medium, .{});
    defer alloc.free(prompt1);
    const mark_bytes = Profile.Profile.inkling2.promptEnd(prompt1);
    try testing.expectEqual(prompt1.len, mark_bytes);

    // Model emitted keys in unsorted order (`path` before `count`).
    const seen = try std.mem.concat(alloc, u8, &.{
        prompt1,
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"index.html\",\"count\":120}}<|end_message|>",
    });
    defer alloc.free(seen);

    const call: Profile.ToolCall = .{ .id = 1, .name = "read_file", .arguments = "{\"path\":\"index.html\",\"count\":120}" };
    const full = try Profile.inkling2.render(alloc, &.{
        .{ .role = .system, .content = "S" },
        .{ .role = .user, .content = "read it" },
        .{ .role = .assistant, .content = "", .tool_calls = &.{call} },
        .{ .role = .tool, .content = "line 1", .tool_call_id = 1 },
    }, &tools, .medium, .{});
    defer alloc.free(full);

    // `writeCall` sorted the keys (`count` before `path`), breaking `increment`,
    // but `markPrefixMatches` still matches `prompt1` so rewind stays one step.
    try testing.expect(increment(seen, full) == null);
    try testing.expect(markPrefixMatches(seen, full, mark_bytes));
}

test "idle effort re-prime preserves full prefix reuse and zero lost tokens on Turn 1" {
    const alloc = testing.allocator;
    var c: Completer = undefined;
    c.seen = .empty;
    defer c.seen.deinit(alloc);
    c.primed_len = 0;
    c.seen_effort = .low;
    c.effort = .low;

    const system = "You are concise.";
    const tools = [_]Profile.ToolDefinition{.{
        .name = "read_file",
        .description = "Read a file.",
        .parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}",
    }};

    // Startup prime at .low: session is idle.
    const prefix_low = try Profile.qwen4.prefix(alloc, &.{.{ .role = .system, .content = system }}, &tools, .low, .{});
    defer alloc.free(prefix_low);
    try c.seen.appendSlice(alloc, prefix_low);
    c.primed_len = prefix_low.len;
    c.seen_effort = .low;
    try testing.expect(c.isIdle());

    // Calling reprimeIfIdle with the same effort is a no-op (returns null without touching eng).
    try testing.expect((try c.reprimeIfIdle(.low, system, &tools)) == null);

    // Without re-priming, switching effort to .high invalidates the .low prefix on Turn 1.
    const turn1_high = try Profile.qwen4.render(alloc, &.{
        .{ .role = .system, .content = system },
        .{ .role = .user, .content = "hello" },
    }, &tools, .high, .{});
    defer alloc.free(turn1_high);
    try testing.expect(increment(c.seen.items, turn1_high) == null);
    const missed = classifyReuse(3300, 0, 0, .{ .cause = .effort });
    try testing.expectEqual(Reuse.effort, missed.reuse);
    try testing.expectEqual(@as(usize, 3300), missed.lost);

    // After idle re-prime at .high, Turn 1 continues the primed prefix with reuse = .full and lost = 0.
    const prefix_high = try Profile.qwen4.prefix(alloc, &.{.{ .role = .system, .content = system }}, &tools, .high, .{});
    defer alloc.free(prefix_high);
    c.seen.clearRetainingCapacity();
    try c.seen.appendSlice(alloc, prefix_high);
    c.primed_len = prefix_high.len;
    c.seen_effort = .high;
    try testing.expect(c.isIdle());
    try testing.expect(increment(c.seen.items, turn1_high) != null);
    const hit = classifyReuse(3300, 3300, 0, null);
    try testing.expectEqual(Reuse.full, hit.reuse);
    try testing.expectEqual(@as(usize, 0), hit.lost);

    // Once Turn 1 has fed beyond `primed_len`, the session is no longer idle and
    // `reprimeIfIdle` updates `c.effort` without wiping the active conversation.
    try c.seen.appendSlice(alloc, "user turn 1");
    try testing.expect(!c.isIdle());
    try testing.expect((try c.reprimeIfIdle(.xhigh, system, &tools)) == null);
    try testing.expectEqual(Profile.Effort.xhigh, c.effort);
}
