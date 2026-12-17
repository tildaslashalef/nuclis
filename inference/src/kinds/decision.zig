//! The decision path beside `Engine`: a decision checkpoint answering typed
//! questions about states. `Decider` runs Laya, a bidirectional encoder: one
//! sequence per question and state, nothing shared, so the Metal plan packs
//! every sequence of a batch. `prepare` and `decideJobs` answer several
//! calls at once (a server batching its requests). Limits are host
//! constants, never the caller's. Contract: docs/models/laya.md.
const std = @import("std");
const hf = @import("../text/tokenizer/hf_json.zig");
const decision = @import("../text/profiles/decision.zig");
const laya_family = @import("../families/laya/root.zig");
const profile = laya_family.profile;
const laya = laya_family.model;

/// Fails the build unless `Family` has the surface a decision family
/// provides: a `model` with its `Backend`, `Laya` and `Sequence`, and a
/// `profile` that prepares, assembles and calibrates.
pub fn checkFamily(comptime Family: type) void {
    inline for (.{ "model", "profile", "Backend" }) |name| {
        if (!@hasDecl(Family, name)) @compileError("decision family lacks `" ++ name ++ "`");
    }
    inline for (.{ "Backend", "Laya", "Sequence" }) |name| {
        if (!@hasDecl(Family.model, name)) @compileError("decision family's model lacks `" ++ name ++ "`");
    }
    inline for (.{ "parseQuestion", "parseAgentConfig", "prepare", "assemble", "calibrate", "Specials" }) |name| {
        if (!@hasDecl(Family.profile, name)) @compileError("decision family's profile lacks `" ++ name ++ "`");
    }
}

comptime {
    checkFamily(laya_family);
}

pub const max_states = 64;
pub const max_questions = 32;
/// TypeSafe's limit for a choice; a model whose budget cannot hold that
/// many refuses the question itself (`OptionsExceedBudget`).
pub const max_options = 255;
pub const max_state_bytes = 1024 * 1024;
const max_tokenizer_bytes = 64 * 1024 * 1024;
const max_config_bytes = 1024 * 1024;

pub const Backend = laya.Backend;
/// Metal when the build has it.
pub const default_backend: Backend = if (@import("../gpu/metal/root.zig").enabled) .metal else .cpu;

pub const Question = decision.Question;
pub const Kind = decision.Kind;

/// Validates a question definition; `arena` owns it.
pub const parseQuestion = profile.parseQuestion;

pub const State = struct {
    /// An object or list state is already rendered as JSON
    /// (`profile.pythonJson`).
    text: []const u8,
    /// Which end survives a cut: a list state (a conversation) keeps its
    /// tail.
    truncate: profile.Truncate = .tail,
};

pub const Options = struct {
    /// Softmax of the raw logits (temperature 1).
    uncalibrated: bool = false,
};

pub const Answer = struct {
    calibrated: profile.Calibrated,
    /// In the question's key order.
    logits: []const f32,
    /// `"<type>:<2|3-5|6-10|11+>"`, the temperature's bucket.
    bucket: []const u8,
    /// The sequence the model read for this question and state.
    sequence: profile.Sequence,
};

pub const StateResult = struct {
    /// One per question, in order.
    answers: []const Answer,
    /// The state's length in tokens.
    state_tokens: usize,
    /// Whether any question's sequence cut the state.
    truncated: bool,
    /// Every sequence's length summed (the package's `usage.input_tokens`).
    input_tokens: usize,
};

pub const Timings = struct {
    tokenize_ns: u64 = 0,
    encode_ns: u64 = 0,
};

pub const Decider = struct {
    laya: Laya,

    /// Opens the checkpoint directory `dir`.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, backend: Backend) !Decider {
        return .{ .laya = try Laya.open(gpa, io, dir, backend) };
    }

    pub fn deinit(self: *Decider, io: std.Io) void {
        self.laya.deinit(io);
        self.* = undefined;
    }

    /// The token budget of one sequence (`max_len`), for messages.
    pub fn sequenceBudget(self: *const Decider) usize {
        return self.laya.config.budget.max_len;
    }

    /// Answers every question about every state; `arena` owns the results.
    pub fn decide(self: *const Decider, arena: std.mem.Allocator, io: std.Io, states: []const State, questions: []const Question, options: Options, timings: *Timings) ![]StateResult {
        var clock = std.Io.Clock.awake.now(io);
        var job = try self.prepare(arena, states, questions, options);
        timings.tokenize_ns += lap(io, &clock);
        try self.decideJobs(arena, io, &.{&job}, timings);
        return job.results;
    }

    /// One call's sequences, tokenized and assembled in `arena`, which also
    /// owns its results once `decideJobs` ran. Fails alone: a job that
    /// cannot be built never reaches the model.
    pub fn prepare(self: *const Decider, arena: std.mem.Allocator, states: []const State, questions: []const Question, options: Options) !Job {
        if (states.len == 0 or questions.len == 0) return error.NothingToDecide;
        if (states.len > max_states) return error.TooManyStates;
        if (questions.len > max_questions) return error.TooManyQuestions;
        for (questions) |q| if (q.texts.len > max_options) return error.TooManyOptions;
        for (states) |s| if (s.text.len > max_state_bytes) return error.StateTooLarge;
        const results = try arena.alloc(StateResult, states.len);
        const answers = try arena.alloc(Answer, states.len * questions.len);
        for (results, 0..) |*r, si| r.* = .{ .answers = answers[si * questions.len ..][0..questions.len], .state_tokens = 0, .truncated = false, .input_tokens = 0 };
        var job: Job = .{ .arena = arena, .questions = questions, .options = options, .results = results, .answers = answers, .rows = 0, .laya = undefined };
        job.laya = try self.laya.prepare(&job, states);
        return job;
    }

    /// Runs every sequence of every job, then answers each job in its own
    /// arena. A sequence's logits do not depend on its neighbours, so
    /// batching changes timing, never answers. `scratch` holds the batch's
    /// lists only.
    pub fn decideJobs(self: *const Decider, scratch: std.mem.Allocator, io: std.Io, jobs: []const *Job, timings: *Timings) !void {
        var clock = std.Io.Clock.awake.now(io);
        try self.laya.run(scratch, io, jobs);
        timings.encode_ns += lap(io, &clock);
    }
};

/// A prepared call (`Decider.prepare`): its sequences, where their logits
/// land, and its results once `decideJobs` ran. Everything lives in `arena`.
pub const Job = struct {
    arena: std.mem.Allocator,
    questions: []const Question,
    options: Options,
    /// One per state, in order; filled by `decideJobs`.
    results: []StateResult,
    answers: []Answer,
    /// Tokens over every sequence: the rows the job takes in a batch.
    rows: usize,
    laya: LayaJob,
};

/// The most rows one Metal pass packs; a batch of jobs is cut to fit it.
pub const batch_rows = laya_family.gpu.max_rows;

/// Test support: writes Laya's tiny checkpoint into a directory (weights
/// only; `skip` drops a tensor, `extra` adds one).
pub const writeTiny = laya.writeTiny;

const Laya = struct {
    storage: std.heap.ArenaAllocator,
    tokenizer: hf.Tokenizer,
    config: profile.AgentConfig,
    specials: profile.Specials,
    model: laya.Laya,

    /// `tokenizer/tokenizer.json`, `tokenizer/tokenizer_config.json`,
    /// `rl_agent_config.json`, `encoder/config.json`, `model.safetensors`.
    fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, backend: Backend) !Laya {
        var storage: std.heap.ArenaAllocator = .init(gpa);
        errdefer storage.deinit();
        const arena = storage.allocator();
        const tokenizer_bytes = try readFile(gpa, io, dir, &.{ "tokenizer", "tokenizer.json" }, max_tokenizer_bytes);
        defer gpa.free(tokenizer_bytes);
        var tokenizer = try hf.parse(gpa, tokenizer_bytes, .{});
        errdefer tokenizer.deinit();
        const config_bytes = try readFile(gpa, io, dir, &.{"rl_agent_config.json"}, max_config_bytes);
        defer gpa.free(config_bytes);
        const config = try profile.parseAgentConfig(arena, config_bytes);
        const tokenizer_config = try readFile(gpa, io, dir, &.{ "tokenizer", "tokenizer_config.json" }, max_config_bytes);
        defer gpa.free(tokenizer_config);
        const specials = try profile.Specials.find(gpa, &tokenizer, tokenizer_config);
        var model = try laya.Laya.open(gpa, io, dir, backend);
        errdefer model.deinit(io);
        return .{ .storage = storage, .tokenizer = tokenizer, .config = config, .specials = specials, .model = model };
    }

    fn deinit(self: *Laya, io: std.Io) void {
        self.model.deinit(io);
        self.tokenizer.deinit();
        self.storage.deinit();
    }

    fn prepare(self: *const Laya, job: *Job, states: []const State) !LayaJob {
        const arena = job.arena;
        const questions = job.questions;
        const prepared = try arena.alloc(profile.Prepared, questions.len);
        for (prepared, questions) |*p, q| p.* = try profile.prepare(arena, &self.tokenizer, self.specials, q);
        const count = states.len * questions.len;
        const out: LayaJob = .{
            .sequences = try arena.alloc(laya.Sequence, count),
            .outs = try arena.alloc([]f32, count),
            .built = try arena.alloc(profile.Sequence, count),
        };
        for (job.results, states, 0..) |*result, state, si| {
            const state_ids = try self.tokenizer.encode(arena, try self.specials.unmask(arena, state.text), .{});
            result.state_tokens = state_ids.len;
            for (questions, prepared, 0..) |q, p, qi| {
                const k = si * questions.len + qi;
                out.built[k] = try profile.assemble(arena, self.specials, p, state_ids, state.truncate, self.config.budget);
                out.sequences[k] = .{ .ids = out.built[k].ids, .markers = out.built[k].markers, .kind = q.kind };
                out.outs[k] = try arena.alloc(f32, out.built[k].markers.len);
                job.rows += out.built[k].ids.len;
            }
        }
        return out;
    }

    /// Every sequence of every job in one model batch (the Metal plan packs
    /// them), then each job calibrated.
    fn run(self: *const Laya, scratch: std.mem.Allocator, io: std.Io, jobs: []const *Job) !void {
        var total: usize = 0;
        for (jobs) |job| total += job.laya.sequences.len;
        const sequences = try scratch.alloc(laya.Sequence, total);
        const outs = try scratch.alloc([]f32, total);
        var at: usize = 0;
        for (jobs) |job| {
            const l = job.laya;
            @memcpy(sequences[at..][0..l.sequences.len], l.sequences);
            @memcpy(outs[at..][0..l.outs.len], l.outs);
            at += l.sequences.len;
        }
        try self.model.logitsBatch(io, scratch, sequences, outs);
        for (jobs) |job| try self.answer(job);
    }

    fn answer(self: *const Laya, job: *Job) !void {
        const questions = job.questions;
        const l = job.laya;
        for (job.results, 0..) |*result, si| {
            for (questions, 0..) |q, qi| {
                const k = si * questions.len + qi;
                const logits = l.outs[k];
                const temperature = if (job.options.uncalibrated) 1 else self.config.temperatureFor(q.kind, logits.len);
                var buffer: [16]u8 = undefined;
                job.answers[k] = .{
                    .calibrated = try profile.calibrate(job.arena, q.kind, logits, temperature),
                    .logits = logits,
                    .bucket = try job.arena.dupe(u8, profile.bucket(&buffer, q.kind, logits.len)),
                    .sequence = l.built[k],
                };
                result.truncated = result.truncated or l.built[k].truncated;
                result.input_tokens += l.built[k].ids.len;
            }
        }
    }
};

const LayaJob = struct {
    sequences: []laya.Sequence,
    outs: [][]f32,
    built: []profile.Sequence,
};

fn lap(io: std.Io, clock: *std.Io.Timestamp) u64 {
    const now = std.Io.Clock.awake.now(io);
    const elapsed: u64 = @intCast(@max(0, clock.durationTo(now).toNanoseconds()));
    clock.* = now;
    return elapsed;
}

fn readFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, parts: []const []const u8, limit: usize) ![]u8 {
    var path_parts: [4][]const u8 = undefined;
    path_parts[0] = dir;
    @memcpy(path_parts[1..][0..parts.len], parts);
    const path = try std.fs.path.join(gpa, path_parts[0 .. 1 + parts.len]);
    defer gpa.free(path);
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(limit));
}
