//! Explicit full-artifact check of the vocabulary, the tokenizer, and the
//! profile's captured prompts. No GPU, server, or tensor payload is needed.
//! A GGUF's template digest selects the profile (or, for Qwen4 ahead of its
//! profile, the pinned expectations directly), which selects the fixture
//! and the expected vocabulary facts; a directory is a Laya checkpoint, whose
//! `tokenizer/tokenizer.json` is checked against the oracle's fixtures.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");

const Expect = struct {
    tokens: usize,
    merges: usize,
    bos: ?u32,
    /// The EOS ids the profile's pinned files declare (Gemma's K-quant and
    /// QAT files differ).
    eos: []const u32,
    /// When non-null, `vocab.padding` must match this id.
    padding: ?u32 = null,
    texts: []const []const u8,
    ids: []const u32,
    /// Control-token ids that must retain `.control` kind, and (when true)
    /// require zero `.user_defined` tokens in the whole vocabulary.
    control_ids: []const u32 = &.{},
    no_user_defined: bool = false,
    /// Optional framed prompt (with `literal_open`/`literal_close`) and its
    /// exact published token sequence.
    framed_prompt: ?struct { text: []const u8, ids: []const u32 } = null,
    fixture: []const u8,
    /// Whether the saved single-piece inputs go through the byte-level
    /// `encodePiece` (GPT-2 vocabularies only).
    byte_level: bool,
};

const Selection = struct { name: []const u8, expect: Expect, profile: ?inference.profiles.Profile };

const qwen4_template_sha256 = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78";

const qwen4_readme_prompt = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n" ++
    [_]u8{inference.tokenizer.literal_open} ++
    "Write a Python function to merge two sorted linked lists. <think>" ++
    [_]u8{inference.tokenizer.literal_close} ++
    "<|im_end|>\n<|im_start|>assistant\n<think>";

const qwen4_readme_ids = [_]u32{
    248045, 8678,   198, 24342, 286,   4879, 369,    716, 310,    1496,  13,   248046,
    198,    248045, 846, 198,   7734,  264,  12654,  709, 310,    10562, 1330, 10300,
    10278,  11140,  13,  361,   26003, 29,   248046, 198, 248045, 74455, 198,  248068,
};

const qwen4_expect: Expect = .{
    .tokens = 248_320,
    .merges = 247_587,
    .bos = null,
    .eos = &.{248046},
    .padding = 248044,
    .texts = &.{
        "<|endoftext|>",   "<|im_start|>",     "<|im_end|>",  "<|vision_start|>",
        "<|vision_end|>",  "<|image_pad|>",    "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "<think>",     "</think>",
        "system",          "user",             "assistant",
    },
    .ids = &.{
        248044, 248045, 248046, 248053,
        248054, 248056, 248058, 248059,
        248066, 248067, 248068, 248069,
        8678,   846,    74455,
    },
    .control_ids = &.{ 248044, 248045, 248046, 248053, 248054, 248056, 248058, 248059, 248066, 248067, 248068, 248069 },
    .no_user_defined = true,
    .framed_prompt = .{ .text = qwen4_readme_prompt, .ids = &qwen4_readme_ids },
    .fixture = @embedFile("src/profiles/fixtures/qwen4-text.json"),
    .byte_level = true,
};

fn select(doc: inference.gguf.Document) error{ UnsupportedPromptTemplate, UnsupportedProfile }!Selection {
    if (inference.profiles.forDocument(doc)) |profile| {
        return .{ .name = @tagName(profile), .expect = try expectations(profile), .profile = profile };
    }
    // Fallback by template digest when a family's tokenizer expectations exist
    // ahead of its prompt profile.
    if (doc.string("tokenizer.chat_template")) |template| {
        var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(template, &digest, .{});
        if (std.mem.eql(u8, &std.fmt.bytesToHex(digest, .lower), qwen4_template_sha256)) {
            return .{ .name = "qwen4", .expect = qwen4_expect, .profile = null };
        }
    }
    return error.UnsupportedPromptTemplate;
}

/// The pinned facts of a gated profile; one with no pinned file is
/// `error.UnsupportedProfile`.
fn expectations(profile: inference.profiles.Profile) error{UnsupportedProfile}!Expect {
    return switch (profile) {
        .qwen38 => .{
            .tokens = 248_320,
            .merges = 247_587,
            .bos = 248044,
            .eos = &.{248046},
            .texts = &.{ "<|im_start|>", "<|im_end|>", "<think>", "</think>", "user", "assistant" },
            .ids = &.{ 248045, 248046, 248068, 248069, 846, 74455 },
            .fixture = @embedFile("src/profiles/fixtures/qwen38-text.json"),
            .byte_level = true,
        },
        .gemma4, .gemma4_e => .{
            .tokens = 262_144,
            .merges = 514_906,
            .bos = 2,
            .eos = &.{ 106, 1 },
            .texts = &.{ "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>", "<eos>", "user", "model", "system", "thought", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>" },
            .ids = &.{ 105, 106, 100, 101, 98, 1, 2364, 4368, 9731, 45518, 46, 47, 48, 49, 50, 51, 52 },
            .fixture = if (profile == .gemma4_e) @embedFile("src/profiles/fixtures/gemma4_e-text.json") else @embedFile("src/profiles/fixtures/gemma4-text.json"),
            .byte_level = false,
        },
        .muse_glimmer => error.UnsupportedProfile,
        .inkling2 => .{
            .tokens = 200_058,
            .merges = 424_413,
            .bos = null,
            .eos = &.{200006},
            .texts = &.{ "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>", "<|content_image|>", "<|content_model_end_sampling|>", "<|content_thinking|>", "<|end_message|>", "<|content_xml|>", "<|content_invoke_tool_json|>", "<|unused_200054|>" },
            .ids = &.{ 200000, 200001, 200002, 200003, 200004, 200005, 200006, 200008, 200010, 200024, 200049, 200054 },
            .fixture = @embedFile("src/profiles/fixtures/inkling2-text.json"),
            .byte_level = true,
        },
    };
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.ExpectedModelPath;
    const stat = try std.Io.Dir.cwd().statFile(init.io, args[1], .{});
    if (stat.kind == .directory) return checkLaya(init.gpa, init.io, args[1]);
    var model = try inference.weights.Mapped.open(init.gpa, init.io, args[1]);
    defer model.deinit(init.io);
    const doc = model.document;
    const directory = model.directory();
    const selection = try select(doc);
    const expect = selection.expect;
    var vocab = try inference.vocabulary.load(init.gpa, doc, directory, .{});
    defer vocab.deinit();
    if (vocab.tokens.len != expect.tokens or vocab.merge_ranks.count() != expect.merges or vocab.bos != expect.bos) return error.ArtifactMismatch;
    if (expect.padding) |pad| if (vocab.padding != pad) return error.ArtifactMismatch;
    if (std.mem.indexOfScalar(u32, expect.eos, vocab.eos orelse return error.ArtifactMismatch) == null) return error.ArtifactMismatch;
    for (expect.texts, expect.ids) |text, id| {
        if (vocab.tokenId(text) != id) return error.TokenIdMismatch;
    }
    for (expect.control_ids) |id| {
        if (id >= vocab.tokens.len or vocab.tokens[id].kind != .control) return error.TokenTypeMismatch;
    }
    if (expect.no_user_defined) {
        for (vocab.tokens) |token| if (token.kind == .user_defined) return error.TokenTypeMismatch;
    }
    // The stop set the engine resolves at load must exist in this vocabulary.
    if (selection.profile) |profile| {
        for (profile.stopTokens()) |text| if (vocab.tokenId(text) == null) return error.MissingStopToken;
    }
    std.debug.print("Vocabulary check passed ({s}): {d} tokens, {d} merges; selected fixture IDs match.\n", .{ selection.name, vocab.tokens.len, vocab.merge_ranks.count() });
    try checkFixtures(init.gpa, &vocab, expect, selection.profile != null);
}

fn checkFixtures(alloc: std.mem.Allocator, vocab: *const inference.vocabulary.Vocabulary, expect: Expect, require_prompts: bool) !void {
    const Case = struct { text: []const u8, tokens: []const u32, parse_special: bool };
    const Prompt = struct { prompt: []const u8, tokens: []const u32 };
    const Fixture = struct { token_cases: []const Case, prompt_cases: []const Prompt };
    const fixtures = try std.json.parseFromSlice(Fixture, alloc, expect.fixture, .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    if (fixtures.value.token_cases.len == 0 or (require_prompts and fixtures.value.prompt_cases.len == 0)) return error.EmptyFixture;
    var encoder = try inference.tokenizer.Encoder.init(alloc, vocab);
    defer encoder.deinit();
    const seen = try alloc.alloc(bool, vocab.tokens.len);
    defer alloc.free(seen);
    @memset(seen, false);
    var pieces: usize = 0;
    for (fixtures.value.token_cases) |case| {
        const ids = try encoder.encode(alloc, case.text, case.parse_special, .{});
        defer alloc.free(ids);
        if (!std.mem.eql(u32, ids, case.tokens)) {
            std.debug.print("Mismatch for {s}: expected {any}, got {any}\n", .{ case.text, case.tokens, ids });
            return error.TokenizationMismatch;
        }
        const decoded = try inference.bpe.decode(alloc, vocab, case.tokens, true, .{});
        defer alloc.free(decoded);
        if (!std.mem.eql(u8, decoded, case.text)) return error.DetokenizationMismatch;
        for (case.tokens) |id| seen[id] = true;
        // These saved inputs are single pre-tokenizer pieces (or empty), so
        // they can test the BPE core before Unicode splitting is implemented.
        if (expect.byte_level and (case.text.len == 0 or std.mem.eql(u8, case.text, "hello") or std.mem.eql(u8, case.text, " hello"))) {
            const piece_ids = try inference.bpe.encodePiece(alloc, vocab, case.text, .{});
            defer alloc.free(piece_ids);
            if (!std.mem.eql(u32, piece_ids, case.tokens)) return error.BpeMismatch;
            pieces += 1;
        }
    }
    for (fixtures.value.prompt_cases) |case| {
        const ids = try encoder.encode(alloc, case.prompt, true, .{});
        defer alloc.free(ids);
        if (!std.mem.eql(u32, ids, case.tokens)) return error.PromptTokenizationMismatch;
        const decoded = try inference.bpe.decode(alloc, vocab, case.tokens, true, .{});
        defer alloc.free(decoded);
        if (!std.mem.eql(u8, decoded, case.prompt)) return error.DetokenizationMismatch;
        for (case.tokens) |id| seen[id] = true;
    }
    if (expect.framed_prompt) |framed| {
        const ids = try encoder.encode(alloc, framed.text, true, .{});
        defer alloc.free(ids);
        if (!std.mem.eql(u32, ids, framed.ids)) {
            std.debug.print("Framed prompt mismatch: expected {any}, got {any}\n", .{ framed.ids, ids });
            return error.PromptTokenizationMismatch;
        }
        const plain = try inference.tokenizer.withoutLiteralMarks(alloc, framed.text);
        defer alloc.free(plain);
        const decoded = try inference.bpe.decode(alloc, vocab, framed.ids, true, .{});
        defer alloc.free(decoded);
        if (!std.mem.eql(u8, decoded, plain)) return error.DetokenizationMismatch;
        for (framed.ids) |id| seen[id] = true;
    }
    var normal_pieces: usize = 0;
    for (seen, 0..) |present, index| {
        if (!present or vocab.tokens[index].kind != .normal or !expect.byte_level) continue;
        const id: u32 = @intCast(index);
        const raw = try inference.bpe.decode(alloc, vocab, &.{id}, true, .{});
        defer alloc.free(raw);
        const encoded = try inference.bpe.encodePiece(alloc, vocab, raw, .{});
        defer alloc.free(encoded);
        if (!std.mem.eql(u32, encoded, &.{id})) return error.TokenPieceMismatch;
        normal_pieces += 1;
    }
    const prompt_count = fixtures.value.prompt_cases.len + @intFromBool(expect.framed_prompt != null);
    std.debug.print("BPE check passed: {d} single-piece cases, {d} distinct normal token pieces; {d} captured token sequences decode exactly.\n", .{ pieces, normal_pieces, fixtures.value.token_cases.len + prompt_count });
    std.debug.print("Native encoding matches all {d} standalone and {d} full-prompt token sequences.\n", .{ fixtures.value.token_cases.len, prompt_count });
}

/// One Laya checkpoint's oracle fixtures and the tokenizer facts they were
/// taken with; the vocabulary size picks the set.
const LayaSet = struct {
    name: []const u8,
    tokens: usize,
    merges: usize,
    /// `cls`, `sep`, `mask`.
    specials: [3]u32,
    tokens_json: []const u8,
    requests_json: []const u8,
};

const laya_sets = [_]LayaSet{
    .{
        .name = "laya",
        .tokens = 50_368,
        .merges = 50_009,
        .specials = .{ 50281, 50282, 50284 },
        .tokens_json = @embedFile("src/models/fixtures/laya/tokens.json"),
        .requests_json = @embedFile("src/models/fixtures/laya/requests.json"),
    },
    .{
        .name = "laya-multilingual",
        .tokens = 256_000,
        .merges = 580_604,
        .specials = .{ 2, 1, 4 },
        .tokens_json = @embedFile("src/models/fixtures/laya-multilingual/tokens.json"),
        .requests_json = @embedFile("src/models/fixtures/laya-multilingual/requests.json"),
    },
};

/// The oracle's text set, and every text each fixture request tokenized: its
/// head, options (at most 48 tokens, maybe shrunk), and state (maybe cut at
/// the tail, or at the head for list states), found in the recorded sequence.
fn checkLaya(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "tokenizer", "tokenizer.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024));
    defer gpa.free(bytes);
    var tokenizer = try inference.hf_tokenizer.parse(gpa, bytes, .{});
    defer tokenizer.deinit();
    const vocab = &tokenizer.vocab;
    const set = for (&laya_sets) |*set| {
        if (vocab.tokens.len == set.tokens) break set;
    } else return error.ArtifactMismatch;
    if (vocab.merge_ranks.count() != set.merges) return error.ArtifactMismatch;
    const config_path = try std.fs.path.join(gpa, &.{ dir, "tokenizer", "tokenizer_config.json" });
    defer gpa.free(config_path);
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(1024 * 1024));
    defer gpa.free(config);
    const specials = try inference.profiles.laya.Specials.find(gpa, &tokenizer, config);
    if (!std.mem.eql(u32, &.{ specials.cls, specials.sep, specials.mask }, &set.specials)) return error.TokenIdMismatch;

    const Case = struct { text: []const u8, ids: []const u32 };
    const cases = try std.json.parseFromSlice(struct { token_cases: []const Case }, gpa, set.tokens_json, .{ .ignore_unknown_fields = true });
    defer cases.deinit();
    var decoded_cases: usize = 0;
    for (cases.value.token_cases) |case| {
        const ids = try tokenizer.encode(gpa, case.text, .{});
        defer gpa.free(ids);
        if (!std.mem.eql(u32, ids, case.ids)) {
            std.debug.print("Mismatch for {f}: expected {any}, got {any}\n", .{ std.json.fmt(case.text, .{}), case.ids, ids });
            return error.TokenizationMismatch;
        }
        // Byte-level decoding restores text that NFC leaves alone and no marker
        // strips; a Metaspace decode keeps the U+2581 prepended to each gap.
        if (tokenizer.shape != .byte_level) continue;
        const normalized = try inference.hf_tokenizer.nfc.normalize(gpa, case.text);
        defer if (normalized) |n| gpa.free(n);
        if (normalized != null or std.mem.indexOf(u8, case.text, "[MASK]") != null) continue;
        const decoded = try inference.bpe.decode(gpa, vocab, ids, true, .{});
        defer gpa.free(decoded);
        if (!std.mem.eql(u8, decoded, case.text)) return error.DetokenizationMismatch;
        decoded_cases += 1;
    }

    const Request = struct { name: []const u8, ids: []const u32, markers: []const usize, head_text: []const u8, options: []const []const u8, state_text: []const u8, truncate_left: bool };
    const requests = try std.json.parseFromSlice(struct { requests: []const Request }, gpa, set.requests_json, .{ .ignore_unknown_fields = true });
    defer requests.deinit();
    if (cases.value.token_cases.len == 0 or requests.value.requests.len == 0) return error.EmptyFixture;
    const sep = specials.sep;
    for (requests.value.requests) |r| {
        const first = r.markers[0];
        try expectPrefix(gpa, &tokenizer, r.name, r.head_text, r.ids[1 .. first - 1]);
        if (r.ids[first - 1] != sep) return error.SequenceMismatch;
        const state_start = std.mem.indexOfScalarPos(u32, r.ids, r.markers[r.markers.len - 1], sep).? + 1;
        for (r.markers, r.options, 0..) |at, option, i| {
            const end = if (i + 1 < r.markers.len) r.markers[i + 1] else state_start - 1;
            const text = try std.mem.concat(gpa, u8, &.{ " ", option });
            defer gpa.free(text);
            if (end - at - 1 > 48) return error.SequenceMismatch;
            try expectPrefix(gpa, &tokenizer, r.name, text, r.ids[at + 1 .. end]);
        }
        const state = r.ids[state_start .. r.ids.len - 1];
        const all = try tokenizer.encode(gpa, r.state_text, .{});
        defer gpa.free(all);
        const kept = if (state.len > all.len) null else if (r.truncate_left) all[all.len - state.len ..] else all[0..state.len];
        if (kept == null or !std.mem.eql(u32, kept.?, state)) {
            std.debug.print("{s}: state tokens differ\n", .{r.name});
            return error.TokenizationMismatch;
        }
    }
    std.debug.print("Laya tokenizer check passed ({s}): {d} tokens, {d} merges; {d} text cases ({d} decoded back), {d} request sequences.\n", .{ set.name, vocab.tokens.len, vocab.merge_ranks.count(), cases.value.token_cases.len, decoded_cases, requests.value.requests.len });
    try checkLayaProfile(gpa, io, dir, &tokenizer, specials, set.requests_json);
}

/// The profile end to end on the oracle's requests: each question and state
/// as given builds exactly the recorded sequence, and the recorded logits
/// calibrate to the package's answer (rounded to 4 places, as it reports).
fn checkLayaProfile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, tokenizer: *const inference.hf_tokenizer.Tokenizer, specials: inference.profiles.laya.Specials, requests_json: []const u8) !void {
    const profile = inference.profiles.laya;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const config_path = try std.fs.path.join(arena, &.{ dir, "rl_agent_config.json" });
    const config = try profile.parseAgentConfig(arena, try std.Io.Dir.cwd().readFileAlloc(io, config_path, arena, .limited(1024 * 1024)));
    const root = try std.json.parseFromSliceLeaky(std.json.Value, arena, requests_json, .{});
    if (root.object.get("requests").?.array.items.len == 0) return error.EmptyFixture;
    var worst: check_stats.Worst = .{};
    for (root.object.get("requests").?.array.items) |request| {
        const r = request.object;
        const name = r.get("name").?.string;
        var diag: profile.Diagnostic = .{};
        const question = profile.parseQuestion(arena, name, r.get("question").?, &diag) catch |err| {
            std.debug.print("{s}\n", .{diag.message()});
            return err;
        };
        const state = r.get("state").?;
        const state_text = try specials.unmask(arena, switch (state) {
            .string => |t| t,
            else => try profile.pythonJson(arena, state),
        });
        const state_ids = try tokenizer.encode(arena, state_text, .{});
        const prepared = try profile.prepare(arena, tokenizer, specials, question);
        const sequence = try profile.assemble(arena, specials, prepared, state_ids, if (state == .array) .head else .tail, config.budget);
        const want_ids = try std.json.parseFromValueLeaky([]const u32, arena, r.get("ids").?, .{});
        const want_markers = try std.json.parseFromValueLeaky([]const usize, arena, r.get("markers").?, .{});
        if (!std.mem.eql(u32, sequence.ids, want_ids) or !std.mem.eql(usize, sequence.markers, want_markers)) {
            std.debug.print("{s}: the profile built {d} ids, markers {any}; the oracle {d}, {any}\n", .{ name, sequence.ids.len, sequence.markers, want_ids.len, want_markers });
            return error.SequenceMismatch;
        }
        const logits = try std.json.parseFromValueLeaky([]const f32, arena, r.get("logits").?, .{});
        const answer = try profile.calibrate(arena, question.kind, logits, config.temperatureFor(question.kind, logits.len));
        const want = r.get("answer").?.object;
        var got: std.ArrayList(f64) = .empty;
        var expected: std.ArrayList(f64) = .empty;
        try got.appendSlice(arena, &.{ answer.confidence, answer.answer_confidence });
        try expected.appendSlice(arena, &.{ jsonNumber(want.get("confidence").?), jsonNumber(want.get("answer_confidence").?) });
        switch (question.kind) {
            .noul => {
                try got.append(arena, answer.value);
                try expected.append(arena, jsonNumber(want.get("noul").?));
            },
            .choice, .score => {
                if (question.kind == .score) {
                    try got.append(arena, answer.value);
                    try expected.append(arena, jsonNumber(want.get("score").?));
                } else if (!std.mem.eql(u8, question.keys[answer.best], want.get("choice").?.string)) return error.AnswerMismatch;
                const probabilities = want.get("probabilities").?.object;
                for (question.keys, answer.probabilities) |key, p| {
                    try got.append(arena, p);
                    try expected.append(arena, jsonNumber(probabilities.get(key).?));
                }
            },
        }
        for (got.items, expected.items) |g, e| {
            const d = @abs(profile.round4(g) - e);
            worst.observe(d);
            if (check_stats.exceeds(d, 1.5e-4)) {
                std.debug.print("{s}: answer {d} against the package's {d}\n", .{ name, profile.round4(g), e });
                return error.AnswerMismatch;
            }
        }
    }
    std.debug.print("Laya profile check passed: {d} requests rebuilt exactly; answers within {e:.1} of the package's (4-place rounding).\n", .{ root.object.get("requests").?.array.items.len, worst.shown() });
}

fn jsonNumber(value: std.json.Value) f64 {
    return switch (value) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => std.math.nan(f64),
    };
}

/// `text` must encode to ids that begin with `recorded` (budgets only cut).
fn expectPrefix(gpa: std.mem.Allocator, tokenizer: *const inference.hf_tokenizer.Tokenizer, name: []const u8, text: []const u8, recorded: []const u32) !void {
    const ids = try tokenizer.encode(gpa, text, .{});
    defer gpa.free(ids);
    if (recorded.len > ids.len or !std.mem.eql(u32, ids[0..recorded.len], recorded)) {
        std.debug.print("{s}: {f} encodes to {any}, sequence holds {any}\n", .{ name, std.json.fmt(text, .{}), ids, recorded });
        return error.TokenizationMismatch;
    }
}
