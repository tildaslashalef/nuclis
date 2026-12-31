//! Nemotron 3.5 ASR assembled from its GGUF (bind.zig): the encoder
//! (encoder.zig), the transducer (rnnt.zig), the piece
//! table (text/tokenizer/pieces.zig) and the language prompts. A `Model` is
//! shared and immutable once open (and its Metal plan built); a
//! `Transcriber` is one utterance stream: samples in, tokens out as each
//! chunk of rows completes, the text and the detected language read back at
//! any time, on the CPU reference or on Metal (`gpu.zig`, once
//! `Model.openMetal`). docs/models/nemotron-asr.md.
const std = @import("std");
const runtime = @import("../../core/runtime/weights.zig");
const pieces = @import("../../text/tokenizer/pieces.zig");
const parakeet = @import("bind.zig");
pub const Refusal = parakeet.Refusal;
const encoder = @import("encoder.zig");
const rnnt = @import("rnnt.zig");
const rnnt_boost = @import("boost.zig");
const beam_mod = @import("beam.zig");
const nemotron_metal = @import("gpu.zig");

pub const Prompt = parakeet.Prompt;

pub const Model = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    /// The open file the weights are views into.
    source: runtime.Mapped,
    encoder_binding: encoder.Binding,
    transducer_binding: rnnt.Binding,
    encoder: encoder.Encoder,
    table: pieces.Table,
    /// The prompt dictionary, sorted by locale.
    prompts: []const Prompt,
    /// The prompt `auto` names.
    default_prompt: usize,
    /// By token id: the locale of a special language-tag piece, else null.
    tags: []const ?[]const u8,
    /// Owns `prompts` and `tags`.
    arena: std.heap.ArenaAllocator,
    /// The device weights, once `openMetal` built them.
    metal: ?*nemotron_metal.Plan = null,

    /// Opens the GGUF file at `path`, refusing what is not this model (a
    /// directory is `NotRegularFile`). The result is heap-allocated: the
    /// encoder points into it.
    pub fn open(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !*Model {
        var refusal: Refusal = .{};
        return openDiagnosed(alloc, io, path, &refusal);
    }

    /// `open`, naming in `refusal` the metadata key or the tensor the file was
    /// refused for; none when it could not be read at all.
    pub fn openDiagnosed(alloc: std.mem.Allocator, io: std.Io, path: []const u8, refusal: *Refusal) !*Model {
        refusal.* = .{};
        const self = try alloc.create(Model);
        errdefer alloc.destroy(self);
        self.alloc = alloc;
        self.io = io;
        self.metal = null;
        self.arena = .init(alloc);
        errdefer self.arena.deinit();
        try self.bindFile(path, refusal);
        errdefer {
            self.transducer_binding.deinit();
            self.encoder_binding.deinit();
            self.source.deinit(io);
            self.table.deinit();
        }
        // The joint's outputs are the table's ids; the blank is a special one.
        const vocab = self.transducer_binding.weights.config.vocab;
        if (self.table.count() < vocab) return error.VocabularyMismatch;
        const tags = try self.arena.allocator().alloc(?[]const u8, self.table.count());
        for (tags, 0..) |*t, id| t.* = if (self.table.isSpecial(@intCast(id))) rnnt.languageTag(self.table.piece(@intCast(id)).?) else null;
        self.tags = tags;
        const word_start = try self.arena.allocator().alloc(bool, vocab);
        for (word_start, 0..) |*w, id| w.* = !self.table.isSpecial(@intCast(id)) and std.mem.startsWith(u8, self.table.piece(@intCast(id)) orelse "", self.table.replacement);
        self.transducer_binding.weights.word_start = word_start;
        self.encoder = try encoder.Encoder.init(alloc, io, &self.encoder_binding.weights);
        return self;
    }

    /// Fills the source, the prompts, the table and the two bindings from the
    /// file at `path`; on an error, none of them is left open.
    fn bindFile(self: *Model, path: []const u8, refusal: *Refusal) !void {
        const alloc = self.alloc;
        self.source = try .open(alloc, self.io, path);
        errdefer self.source.deinit(self.io);
        const file = &self.source;
        const doc = &file.document;
        if (!std.mem.eql(u8, doc.string("general.architecture") orelse "", parakeet.architecture)) {
            refusal.set("general.architecture");
            return error.NotAnAsrModel;
        }
        const bound = try parakeet.bindDiagnosed(alloc, doc, refusal);
        self.default_prompt = bound.default_prompt;
        const directory = file.directory();
        const prompts = parakeet.readPrompts(self.arena.allocator(), doc, directory, .{}) catch |err| {
            if (err != error.OutOfMemory) refusal.set(parakeet.locales_key);
            return err;
        };
        sortPrompts(prompts);
        self.prompts = prompts;
        self.table = parakeet.readTable(alloc, doc, directory, .{}) catch |err| {
            if (err != error.OutOfMemory) refusal.set("tokenizer.ggml.tokens");
            return err;
        };
        errdefer self.table.deinit();
        self.encoder_binding = try parakeet.encoderWeights(alloc, file.view(), &bound);
        errdefer self.encoder_binding.deinit();
        self.transducer_binding = try parakeet.transducerWeights(alloc, file.view(), &bound);
    }

    /// Builds the Metal plan on a new backend, once: what a `.metal`
    /// transcriber runs on.
    pub fn openMetal(self: *Model) !void {
        if (self.metal != null) return;
        self.metal = try nemotron_metal.Plan.create(self.alloc, self.io, &self.encoder, &self.transducer_binding.weights);
    }

    pub fn close(self: *Model) void {
        const alloc = self.alloc;
        if (self.metal) |plan| plan.destroy();
        self.encoder.deinit();
        self.transducer_binding.deinit();
        self.encoder_binding.deinit();
        self.source.deinit(self.io);
        self.table.deinit();
        self.arena.deinit();
        alloc.destroy(self);
    }

    /// Device memory the Metal plan created (its converted weights and
    /// scratch), beside the mapped file; 0 on the CPU.
    pub fn deviceBytes(self: *const Model) u64 {
        return if (self.metal) |plan| plan.backend.created_bytes else 0;
    }

    /// `phrases` against this model's pieces at `bonus` (owned; `deinit`).
    pub fn boost(self: *const Model, alloc: std.mem.Allocator, phrases: []const []const u8, bonus: f32, follow: f32) rnnt_boost.Error!rnnt_boost.Boost {
        return rnnt_boost.Boost.init(alloc, phrases, bonus, follow, &self.table);
    }

    /// The prompt id of a `prompt_dictionary` key (`de-DE`, `de`, `auto`).
    pub fn promptId(self: *const Model, locale: []const u8) ?usize {
        for (self.prompts) |p| if (std.mem.eql(u8, p.locale, locale)) return p.id;
        return null;
    }

    /// The prompts of a comma-separated list of locales (`ar,en-US,auto`)
    /// into `out`; their count. Each is a `prompt_dictionary` key, named
    /// once; at most `max_languages`; `auto` only last.
    pub fn languages(self: *const Model, list: []const u8, out: *[max_languages]usize) error{ UnknownLanguage, TooManyLanguages, DuplicateLanguage, FallbackNotLast }!usize {
        var n: usize = 0;
        var names = std.mem.splitScalar(u8, list, ',');
        while (names.next()) |raw| {
            const name = std.mem.trim(u8, raw, " ");
            const p = self.promptId(name) orelse return error.UnknownLanguage;
            if (n == max_languages) return error.TooManyLanguages;
            if (std.mem.indexOfScalar(usize, out[0..n], p) != null) return error.DuplicateLanguage;
            if (n > 0 and out[n - 1] == self.default_prompt) return error.FallbackNotLast;
            out[n] = p;
            n += 1;
        }
        return n;
    }

    /// The language tag's locale (`ar-AR`) that names `prompt`, or null.
    pub fn localeOf(self: *const Model, prompt: usize) ?[]const u8 {
        for (self.tags) |tag| if (tag) |t| if (self.promptId(t) == prompt) return t;
        return null;
    }

    /// A stable locale name for `prompt`: `"auto"` for the default, else the
    /// tag's locale, else the first `prompt_dictionary` key with this id.
    pub fn promptName(self: *const Model, prompt: usize) []const u8 {
        if (prompt == self.default_prompt) return "auto";
        if (self.localeOf(prompt)) |locale| return locale;
        for (self.prompts) |p| if (p.id == prompt) return p.locale;
        return "unknown";
    }

    /// Whether token `id` writes text: not special, not only spaces.
    pub fn writesText(self: *const Model, id: u32) bool {
        if (self.table.isSpecial(id)) return false;
        var rest = self.table.piece(id) orelse return false;
        while (std.mem.startsWith(u8, rest, self.table.replacement)) rest = rest[self.table.replacement.len..];
        return std.mem.trim(u8, rest, " ").len > 0;
    }

    /// Decodes `tokens` into `out`, skipping special tokens.
    pub fn writeTokensText(self: *const Model, tokens: []const rnnt.Token, out: *std.Io.Writer) std.Io.Writer.Error!void {
        var started = false;
        for (tokens) |t| try self.table.decodeNext(t.id, &started, out);
    }

    fn tokenInfo(self: *const Model, id: u32) Arbiter.TokenInfo {
        if (self.table.isSpecial(id)) return .{ .writes_text = false, .continuation = false, .script = .none };
        const piece = self.table.piece(id) orelse return .{ .writes_text = false, .continuation = false, .script = .none };
        return .{
            .writes_text = self.writesText(id),
            .continuation = !std.mem.startsWith(u8, piece, self.table.replacement),
            .script = scriptOf(piece),
        };
    }
};

/// Distinct encoder rows on which `tokens` wrote text.
pub fn countTextRows(model: *const Model, tokens: []const rnnt.Token) usize {
    var rows: usize = 0;
    var last: ?u32 = null;
    for (tokens) |t| {
        if (!model.writesText(t.id)) continue;
        if (last != t.row) {
            rows += 1;
            last = t.row;
        }
    }
    return rows;
}

/// One listed language's reading of the utterance (`Transcriber.alternatives`).
pub const Alternative = struct {
    /// The listed prompt's locale (`de-DE`, `ar-AR`, `en-US`, or `auto`).
    language: []const u8,
    /// Decoded text of this language's tokens, trimmed.
    text: []const u8,
    /// Non-special tokens emitted by this language.
    tokens: usize,
    /// Distinct encoder rows on which this language wrote text.
    text_rows: usize,
    /// For `auto`, the last language tag it emitted, if any.
    tag: ?[]const u8 = null,
};

fn sortPrompts(prompts: []Prompt) void {
    std.mem.sortUnstable(Prompt, prompts, {}, struct {
        fn less(_: void, a: Prompt, b: Prompt) bool {
            return std.mem.lessThan(u8, a.locale, b.locale);
        }
    }.less);
}

/// Where a transcriber runs.
pub const Engine = @import("../../core/backend.zig").Backend;

/// Languages one transcriber listens for at once (`setLanguages`).
pub const max_languages = nemotron_metal.max_prompts;
/// Largest RNN-T beam width (`setBeam`).
pub const max_beam = beam_mod.max_beam;
/// Rows without text from the language that has the words, after which the
/// next words choose again: 1.04 s, the transcript segmenter's pause.
pub const choose_again_rows = 13;
/// Rows after a settled stretch's last text within which another
/// language's word is the same word, heard a row or two later: 320 ms.
pub const echo_rows = 4;
/// Rows of silence from the incumbent after which another language writing
/// cleanly past it triggers a mid-utterance code-switch handoff: 320 ms.
pub const switch_gap_rows = 4;
/// Distinct text rows a switching language must write strictly after the
/// incumbent's last text row before taking over a code-switch handoff.
pub const switch_min_rows = 2;
/// Coverage margin for a later-listed language to replace an earlier one:
/// at least `coverage_num / coverage_den`× (1.5×) as many text rows and at
/// least `coverage_min_diff` (3) more text rows (or `cross_script_min_diff` =
/// 2 when the two write different scripts, e.g. English vs Arabic).
pub const coverage_num: usize = 3;
pub const coverage_den: usize = 2;
pub const coverage_min_diff: usize = 3;
pub const cross_script_min_diff: usize = 2;
/// Short-stretch acoustic confidence tie-breaker between distinct-script
/// listed languages (e.g. a 1–4 row Arabic reply vs 1-word Latin noise):
/// skipped whenever phrase boosting touched either hypothesis.
pub const short_tie_max_rows: usize = 4;
pub const confidence_margin: f32 = 0.75;

/// Pure row-by-row multi-language arbiter over per-language token lists
/// (docs/models/nemotron-asr.md § Languages and phrases). List order is
/// priority: the earliest listed language with text in the open stretch keeps
/// it unless a later one out-covers it (or beats it on acoustic confidence
/// across different scripts on a short unboosted stretch); `auto` (last)
/// replaces only while writing the same script. When the incumbent pauses
/// `switch_gap_rows` while another language writes cleanly past it (mid-utterance
/// code-switching, e.g. English/Arabic), the incumbent's stretch settles and
/// hands off without discarding its words. Advancing by any partition of rows
/// produces the exact same output.
pub const Arbiter = struct {
    /// The open stretch's language, once one wrote text in it.
    chosen: ?usize = null,
    /// The one chosen last.
    last: ?usize = null,
    /// Per language: where its tokens of the open stretch begin.
    start: [max_languages]usize = @splat(0),
    /// Output tokens before this never change.
    settled: usize = 0,
    /// Rows already arbitrated (tokens with `row < arbitrated` have been seen).
    arbitrated: usize = 0,

    pub const TokenInfo = struct {
        writes_text: bool,
        continuation: bool,
        script: Script,
    };

    /// Replays row by row from `arbitrated` to `total_rows`, settling stretches
    /// that pause `choose_again_rows` or hand off on a code-switch (or on
    /// `final`), and updates `out`. Returns whether `out` changed.
    pub fn advance(
        self: *Arbiter,
        alloc: std.mem.Allocator,
        lists: []const []const rnnt.Token,
        has_fallback: bool,
        total_rows: usize,
        final: bool,
        ctx: anytype,
        comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo,
        out: *std.ArrayList(rnnt.Token),
    ) !bool {
        std.debug.assert(lists.len > 0 and lists.len <= max_languages);
        const before_len = out.items.len;
        const before_settled = self.settled;
        const before_chosen = self.chosen;
        var changed = false;

        var rows = self.arbitrated;
        while (rows < total_rows) {
            rows += 1;
            // Check mid-utterance code-switch handoff before re-picking the
            // whole stretch, so a continuing second language settles the first
            // instead of overwriting it.
            if (self.chosen) |cur| {
                const cur_slice = openSlice(lists[cur], self.start[cur], rows);
                if (lastTextRow(cur_slice, ctx, infoFn)) |spoke| {
                    if (rows >= spoke + switch_gap_rows and rows < spoke + choose_again_rows) {
                        if (self.handoffCandidate(lists, has_fallback, cur, spoke, rows, ctx, infoFn)) |next| {
                            try replaceTail(alloc, out, self.settled, cur_slice);
                            self.handoffAt(lists, cur, spoke, rows, out.items.len, ctx, infoFn);
                            self.chosen = next;
                            self.last = next;
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            const k = self.pickAt(lists, has_fallback, rows, ctx, infoFn) orelse continue;
            self.chosen = k;
            self.last = k;
            const slice = openSlice(lists[k], self.start[k], rows);
            const spoke = lastTextRow(slice, ctx, infoFn).?;
            if (rows >= spoke + choose_again_rows) {
                try replaceTail(alloc, out, self.settled, slice);
                self.settleAt(lists, spoke, rows, out.items.len, ctx, infoFn);
                changed = true;
            }
        }
        self.arbitrated = total_rows;

        if (final) {
            if (self.chosen) |k| {
                const slice = openSlice(lists[k], self.start[k], total_rows);
                const spoke = lastTextRow(slice, ctx, infoFn).?;
                try replaceTail(alloc, out, self.settled, slice);
                self.settleAt(lists, spoke, total_rows, out.items.len, ctx, infoFn);
                changed = true;
            } else {
                self.settleAt(lists, total_rows, total_rows, out.items.len, ctx, infoFn);
            }
        } else if (self.chosen) |k| {
            const slice = openSlice(lists[k], self.start[k], total_rows);
            const open = out.items.len - self.settled;
            if (changed or before_chosen != k or before_settled != self.settled or slice.len != open) {
                try replaceTail(alloc, out, self.settled, slice);
                changed = true;
            }
        }
        return changed or out.items.len != before_len;
    }

    fn outcovers(candidate: usize, incumbent: usize, min_diff: usize) bool {
        return candidate * coverage_den >= incumbent * coverage_num and candidate >= incumbent + min_diff;
    }

    /// Whether another language is cleanly continuing after incumbent `cur`
    /// stopped at `spoke` (mid-utterance code-switch), rather than overlapping
    /// and out-covering `cur`'s own stretch.
    fn handoffCandidate(
        self: *const Arbiter,
        lists: []const []const rnnt.Token,
        has_fallback: bool,
        cur: usize,
        spoke: usize,
        rows: usize,
        ctx: anytype,
        comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo,
    ) ?usize {
        const cur_slice = openSlice(lists[cur], self.start[cur], rows);
        const cur_rows = sliceTextRows(cur_slice, ctx, infoFn);
        if (cur_rows == 0) return null;
        const cur_script = firstScriptOf(cur_slice, ctx, infoFn);
        const listed = if (has_fallback) lists.len - 1 else lists.len;
        // Prefer listed languages in priority order.
        var best: ?usize = null;
        var best_tail: usize = 0;
        for (0..listed) |i| {
            if (i == cur) continue;
            const slice = openSlice(lists[i], self.start[i], rows);
            const tail = tailTextRows(slice, spoke, ctx, infoFn);
            if (tail < switch_min_rows) continue;
            const overlap = prefixTextRows(slice, spoke, ctx, infoFn);
            // If `i` already transcribed much of `cur`'s stretch, it is a
            // competing reading of the whole stretch, not a code-switch.
            if (overlap * 2 >= cur_rows) continue;
            if (best == null or tail > best_tail) {
                best = i;
                best_tail = tail;
            }
        }
        if (best != null or !has_fallback) return best;
        const f = lists.len - 1;
        if (f == cur) return null;
        const f_slice = openSlice(lists[f], self.start[f], rows);
        const f_tail = tailTextRows(f_slice, spoke, ctx, infoFn);
        if (f_tail < switch_min_rows) return null;
        const f_overlap = prefixTextRows(f_slice, spoke, ctx, infoFn);
        if (f_overlap * 2 >= cur_rows) return null;
        const f_script = tailFirstScriptOf(f_slice, spoke, ctx, infoFn);
        return if (cur_script != .none and f_script != .none and f_script != cur_script) f else null;
    }

    fn pickAt(
        self: *const Arbiter,
        lists: []const []const rnnt.Token,
        has_fallback: bool,
        rows: usize,
        ctx: anytype,
        comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo,
    ) ?usize {
        const listed = if (has_fallback) lists.len - 1 else lists.len;
        var best: ?usize = null;
        var best_rows: usize = 0;
        var best_slice: []const rnnt.Token = &.{};
        var best_script: Script = .none;
        for (0..listed) |i| {
            const slice = openSlice(lists[i], self.start[i], rows);
            const r = sliceTextRows(slice, ctx, infoFn);
            if (r == 0) continue;
            const s = firstScriptOf(slice, ctx, infoFn);
            if (best == null) {
                best = i;
                best_rows = r;
                best_slice = slice;
                best_script = s;
                continue;
            }
            const distinct = best_script != .none and s != .none and s != best_script;
            const min_diff = if (distinct) cross_script_min_diff else coverage_min_diff;
            const wins_coverage = outcovers(r, best_rows, min_diff);
            const wins_confidence = distinct and best_rows <= short_tie_max_rows and r >= best_rows and
                moreConfident(slice, best_slice, ctx, infoFn);
            if (wins_coverage or wins_confidence) {
                best = i;
                best_rows = r;
                best_slice = slice;
                best_script = s;
            }
        }
        if (!has_fallback) return best;
        const f = lists.len - 1;
        const f_slice = openSlice(lists[f], self.start[f], rows);
        const f_rows = sliceTextRows(f_slice, ctx, infoFn);
        if (f_rows == 0) return best;
        const b = best orelse return f;
        if (!outcovers(f_rows, best_rows, coverage_min_diff)) return b;
        return if (best_script == firstScriptOf(f_slice, ctx, infoFn)) f else b;
    }

    /// Settles on a mid-utterance code-switch at `spoke`: advances each
    /// language past `spoke` (without skipping `echo_rows` past it, so the
    /// switching language's first word right after `spoke` stays intact).
    fn handoffAt(
        self: *Arbiter,
        lists: []const []const rnnt.Token,
        cur: usize,
        spoke: usize,
        rows: usize,
        settled_len: usize,
        ctx: anytype,
        comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo,
    ) void {
        self.settled = settled_len;
        self.chosen = null;
        for (lists, 0..) |list, i| {
            const end = self.start[i] + openSlice(list, self.start[i], rows).len;
            var at = self.start[i];
            if (i == cur) {
                while (at < end and list[at].row <= spoke + echo_rows) at += 1;
            } else {
                while (at < end and list[at].row <= spoke) at += 1;
            }
            while (at < end and infoFn(ctx, list[at].id).continuation) at += 1;
            self.start[i] = at;
        }
    }

    fn settleAt(
        self: *Arbiter,
        lists: []const []const rnnt.Token,
        spoke: usize,
        rows: usize,
        settled_len: usize,
        ctx: anytype,
        comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo,
    ) void {
        self.settled = settled_len;
        self.chosen = null;
        for (lists, 0..) |list, i| {
            const end = self.start[i] + openSlice(list, self.start[i], rows).len;
            var at = self.start[i];
            while (at < end and list[at].row <= spoke + echo_rows) at += 1;
            // Not into a word: its pieces up to the next word's go too, bounded to rows <= R.
            while (at < end and infoFn(ctx, list[at].id).continuation) at += 1;
            self.start[i] = at;
        }
    }

    fn openSlice(list: []const rnnt.Token, start: usize, rows: usize) []const rnnt.Token {
        if (start >= list.len) return &.{};
        var end = start;
        while (end < list.len and list[end].row < rows) end += 1;
        return list[start..end];
    }

    fn sliceTextRows(tokens: []const rnnt.Token, ctx: anytype, comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo) usize {
        var count: usize = 0;
        var last: ?u32 = null;
        for (tokens) |t| {
            if (!infoFn(ctx, t.id).writes_text) continue;
            if (last != t.row) {
                count += 1;
                last = t.row;
            }
        }
        return count;
    }

    fn prefixTextRows(tokens: []const rnnt.Token, upto: usize, ctx: anytype, comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo) usize {
        var count: usize = 0;
        var last: ?u32 = null;
        for (tokens) |t| {
            if (t.row > upto) break;
            if (!infoFn(ctx, t.id).writes_text) continue;
            if (last != t.row) {
                count += 1;
                last = t.row;
            }
        }
        return count;
    }

    fn tailTextRows(tokens: []const rnnt.Token, after: usize, ctx: anytype, comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo) usize {
        var count: usize = 0;
        var last: ?u32 = null;
        for (tokens) |t| {
            if (t.row <= after) continue;
            if (!infoFn(ctx, t.id).writes_text) continue;
            if (last != t.row) {
                count += 1;
                last = t.row;
            }
        }
        return count;
    }

    fn tailFirstScriptOf(tokens: []const rnnt.Token, after: usize, ctx: anytype, comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo) Script {
        for (tokens) |t| {
            if (t.row <= after) continue;
            const s = infoFn(ctx, t.id).script;
            if (s != .none) return s;
        }
        return .none;
    }

    /// Whether `candidate` has clearly higher mean plain-logit log probability
    /// than `incumbent`, when neither stretch used phrase boosting and both
    /// recorded acoustic scores (`logp < 0`).
    fn moreConfident(
        candidate: []const rnnt.Token,
        incumbent: []const rnnt.Token,
        ctx: anytype,
        comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo,
    ) bool {
        const cand = meanTextLogp(candidate, ctx, infoFn) orelse return false;
        const inc = meanTextLogp(incumbent, ctx, infoFn) orelse return false;
        return cand >= inc + confidence_margin;
    }

    fn meanTextLogp(tokens: []const rnnt.Token, ctx: anytype, comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo) ?f32 {
        var sum: f64 = 0;
        var count: usize = 0;
        for (tokens) |t| {
            if (!infoFn(ctx, t.id).writes_text) continue;
            if (t.boosted or t.logp == 0) return null;
            sum += t.logp;
            count += 1;
        }
        if (count == 0) return null;
        return @floatCast(sum / @as(f64, @floatFromInt(count)));
    }

    fn lastTextRow(tokens: []const rnnt.Token, ctx: anytype, comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo) ?usize {
        var i = tokens.len;
        while (i > 0) {
            i -= 1;
            if (infoFn(ctx, tokens[i].id).writes_text) return tokens[i].row;
        }
        return null;
    }

    fn firstScriptOf(tokens: []const rnnt.Token, ctx: anytype, comptime infoFn: fn (@TypeOf(ctx), u32) TokenInfo) Script {
        for (tokens) |t| {
            const s = infoFn(ctx, t.id).script;
            if (s != .none) return s;
        }
        return .none;
    }

    fn replaceTail(alloc: std.mem.Allocator, out: *std.ArrayList(rnnt.Token), settled: usize, slice: []const rnnt.Token) !void {
        out.shrinkRetainingCapacity(settled);
        try out.appendSlice(alloc, slice);
    }
};

/// One utterance stream over a shared `Model`, on either engine (they gave
/// the same tokens on every clip measured: nemotron-asr.md § On Metal). Not
/// thread-safe; on Metal, one transcriber of a model records at a time.
pub const Transcriber = struct {
    alloc: std.mem.Allocator,
    model: *const Model,
    lookahead: usize,
    /// The first language's prompt.
    prompt: usize,
    /// RNN-T beam width (`1` is greedy; `2..=max_beam` enables beam search).
    beam_width: usize = 1,
    finished: bool = false,
    run: Run,
    /// Every token emitted since the last reset, language tags included.
    /// With several languages, the tokens of the language chosen for each
    /// stretch of words (`setLanguages`).
    tokens: std.ArrayList(rnnt.Token) = .empty,
    /// The encoder's rows of the push in progress (CPU).
    rows: std.ArrayList(f32) = .empty,
    /// With several languages: the first one's tokens, the CPU's other
    /// decoders (Metal's are its stream's), one prompt's rows, the choice.
    own: std.ArrayList(rnnt.Token) = .empty,
    alternates: std.ArrayList(Alternate) = .empty,
    prompted: std.ArrayList(f32) = .empty,
    arbiter: Arbiter = .{},

    pub const Run = union(Engine) {
        cpu: Cpu,
        metal: nemotron_metal.Stream,
    };
    const Cpu = struct { stream: encoder.Stream, decoder: rnnt.Decoder, beam: ?beam_mod.Beam = null };

    const Alternate = struct {
        prompt: usize,
        decoder: rnnt.Decoder,
        beam: ?beam_mod.Beam = null,
        tokens: std.ArrayList(rnnt.Token) = .empty,
    };

    const Hypothesis = struct { prompt: usize, decoder: *rnnt.Decoder, beam: *?beam_mod.Beam, tokens: *std.ArrayList(rnnt.Token) };

    /// `.metal` needs `model.openMetal()` first.
    pub fn init(alloc: std.mem.Allocator, model: *const Model, lookahead: usize, prompt: usize, engine: Engine) !Transcriber {
        const run: Run = switch (engine) {
            .cpu => blk: {
                var stream = try encoder.Stream.init(alloc, &model.encoder, lookahead, prompt);
                errdefer stream.deinit();
                break :blk .{ .cpu = .{ .stream = stream, .decoder = try rnnt.Decoder.init(alloc, model.io, &model.transducer_binding.weights) } };
            },
            .metal => .{ .metal = try nemotron_metal.Stream.init(alloc, model.metal orelse return error.MetalNotOpen, lookahead, prompt) },
        };
        return .{ .alloc = alloc, .model = model, .lookahead = lookahead, .prompt = prompt, .run = run };
    }

    pub fn deinit(self: *Transcriber) void {
        switch (self.run) {
            .cpu => |*r| {
                r.stream.deinit();
                r.decoder.deinit();
                if (r.beam) |*bm| bm.deinit();
            },
            .metal => |*s| s.deinit(),
        }
        self.dropAlternates();
        self.alternates.deinit(self.alloc);
        self.tokens.deinit(self.alloc);
        self.rows.deinit(self.alloc);
        self.own.deinit(self.alloc);
        self.prompted.deinit(self.alloc);
        self.* = undefined;
    }

    fn dropAlternates(self: *Transcriber) void {
        for (self.alternates.items) |*a| {
            a.decoder.deinit();
            if (a.beam) |*bm| bm.deinit();
            a.tokens.deinit(self.alloc);
        }
        self.alternates.clearRetainingCapacity();
    }

    /// Shows each encoder stage's rows and each greedy step as they happen
    /// (the first language's).
    pub fn observe(self: *Transcriber, stages: ?encoder.Observer, steps: ?rnnt.Observer) void {
        switch (self.run) {
            .cpu => |*r| {
                r.stream.observer = stages;
                r.decoder.observer = steps;
            },
            .metal => |*s| {
                s.observer = stages;
                s.decoder.observer = steps;
            },
        }
    }

    /// The languages it listens for, decoded over one encoder pass.
    pub fn languageCount(self: *const Transcriber) usize {
        return 1 + switch (self.run) {
            .cpu => self.alternates.items.len,
            .metal => |s| s.alternates.items.len,
        };
    }

    fn hypothesis(self: *Transcriber, i: usize) Hypothesis {
        if (i == 0) return .{ .prompt = self.prompt, .decoder = self.firstDecoder(), .beam = self.firstBeam(), .tokens = &self.own };
        switch (self.run) {
            .cpu => {
                const a = &self.alternates.items[i - 1];
                return .{ .prompt = a.prompt, .decoder = &a.decoder, .beam = &a.beam, .tokens = &a.tokens };
            },
            .metal => |*s| {
                const a = &s.alternates.items[i - 1];
                return .{ .prompt = a.prompt, .decoder = &a.decoder, .beam = &a.beam, .tokens = &a.tokens };
            },
        }
    }

    fn firstDecoder(self: *Transcriber) *rnnt.Decoder {
        return switch (self.run) {
            .cpu => |*r| &r.decoder,
            .metal => |*s| &s.decoder,
        };
    }

    fn firstBeam(self: *Transcriber) *?beam_mod.Beam {
        return switch (self.run) {
            .cpu => |*r| &r.beam,
            .metal => |*s| &s.beam,
        };
    }

    /// Appends 16 kHz samples; returns how many tokens the rows they
    /// completed emitted (or at least 1 when a multi-language or beam-search
    /// revision changed `tokens`).
    pub fn push(self: *Transcriber, pcm: []const f32) !usize {
        const before = self.tokens.items.len;
        const several = self.languageCount() > 1;
        const prev_hash = if (!several and self.beam_width > 1) tokensHash(self.tokens.items) else 0;
        const out = if (several) &self.own else &self.tokens;
        switch (self.run) {
            .cpu => |*r| {
                self.rows.clearRetainingCapacity();
                try r.stream.push(pcm, &self.rows);
                try self.decodeCpu(r, out, false);
            },
            .metal => |*s| try s.push(pcm, out),
        }
        if (several) return if (try self.merge(false)) @max(1, self.tokens.items.len -| before) else 0;
        if (self.beam_width > 1) {
            const changed = self.tokens.items.len != before or tokensHash(self.tokens.items) != prev_hash;
            return if (changed) @max(1, self.tokens.items.len -| before) else 0;
        }
        return self.tokens.items.len - before;
    }

    /// Ends the utterance as a whole-clip pass ends; returns the tokens of
    /// the last rows. Further pushes need a `reset`.
    pub fn finish(self: *Transcriber) !usize {
        const before = self.tokens.items.len;
        const several = self.languageCount() > 1;
        const prev_hash = if (!several and self.beam_width > 1) tokensHash(self.tokens.items) else 0;
        const out = if (several) &self.own else &self.tokens;
        switch (self.run) {
            .cpu => |*r| {
                self.rows.clearRetainingCapacity();
                try r.stream.finish(&self.rows);
                try self.decodeCpu(r, out, true);
            },
            .metal => |*s| try s.finish(out),
        }
        self.finished = true;
        if (several) return if (try self.merge(true)) @max(1, self.tokens.items.len -| before) else 0;
        if (self.beam_width > 1) {
            const changed = self.tokens.items.len != before or tokensHash(self.tokens.items) != prev_hash;
            return if (changed) @max(1, self.tokens.items.len -| before) else 0;
        }
        return self.tokens.items.len - before;
    }

    /// The CPU's rows through every language's prompt block and decoder.
    fn decodeCpu(self: *Transcriber, r: *Cpu, out: *std.ArrayList(rnnt.Token), final: bool) !void {
        if (!r.stream.raw) {
            if (r.beam) |*bm| return bm.pushCpu(self.rows.items, out, final);
            return r.decoder.push(self.rows.items, out);
        }
        if (self.rows.items.len == 0) {
            if (final and self.beam_width > 1) {
                try r.beam.?.writeBestTokens(out, true);
                for (self.alternates.items) |*a| try a.beam.?.writeBestTokens(&a.tokens, true);
            }
            return;
        }
        try self.prompted.resize(self.alloc, self.rows.items.len);
        try self.model.encoder.applyPrompt(self.alloc, self.rows.items, self.prompt, self.prompted.items);
        if (r.beam) |*bm| try bm.pushCpu(self.prompted.items, out, final) else try r.decoder.push(self.prompted.items, out);
        for (self.alternates.items) |*a| {
            try self.model.encoder.applyPrompt(self.alloc, self.rows.items, a.prompt, self.prompted.items);
            if (a.beam) |*bm| try bm.pushCpu(self.prompted.items, &a.tokens, final) else try a.decoder.push(self.prompted.items, &a.tokens);
        }
    }

    /// Replays the row-by-row arbiter up to `rowsDecoded()` (settling on
    /// `final`). Returns whether `self.tokens` changed.
    fn merge(self: *Transcriber, final: bool) !bool {
        const n = self.languageCount();
        var lists: [max_languages][]const rnnt.Token = undefined;
        for (0..n) |i| lists[i] = self.languageTokens(i);
        const has_fallback = self.languagePrompt(n - 1) == self.model.default_prompt;
        if (self.beam_width > 1) {
            // Beam search can revise tail tokens of any hypothesis, so replay
            // the pure arbiter over the latest lists to keep output consistent.
            const prev_len = self.tokens.items.len;
            const prev_hash = tokensHash(self.tokens.items);
            self.arbiter = .{};
            self.tokens.clearRetainingCapacity();
            _ = try self.arbiter.advance(self.alloc, lists[0..n], has_fallback, self.rowsDecoded(), final, self.model, Model.tokenInfo, &self.tokens);
            return self.tokens.items.len != prev_len or tokensHash(self.tokens.items) != prev_hash;
        }
        return self.arbiter.advance(self.alloc, lists[0..n], has_fallback, self.rowsDecoded(), final, self.model, Model.tokenInfo, &self.tokens);
    }

    /// `tokens` up to here no longer change: the words before the open
    /// stretch with several languages, the beam's common prefix when
    /// `beam_width > 1`, and every token on single-language greedy.
    pub fn settled(self: *const Transcriber) usize {
        if (self.finished) return self.tokens.items.len;
        if (self.languageCount() > 1) return self.arbiter.settled;
        if (self.beam_width > 1) {
            const bm = switch (self.run) {
                .cpu => |r| r.beam,
                .metal => |s| s.beam,
            };
            return if (bm) |b| @min(self.tokens.items.len, b.commonPrefixLen()) else self.tokens.items.len;
        }
        return self.tokens.items.len;
    }

    /// Rows up to which `tokens[0..settled()]` is complete: `rowsDecoded()`
    /// unless an open multi-language stretch or beam tail holds back later tokens.
    pub fn settledRows(self: *const Transcriber) usize {
        const s = self.settled();
        if (s < self.tokens.items.len) return self.tokens.items[s].row;
        return self.rowsDecoded();
    }

    /// A new utterance: fresh encoder caches, the decoders from their
    /// start, no tokens.
    pub fn reset(self: *Transcriber) !void {
        switch (self.run) {
            .cpu => |*r| {
                var fresh = try encoder.Stream.init(self.alloc, &self.model.encoder, self.lookahead, self.prompt);
                fresh.observer = r.stream.observer;
                fresh.raw = r.stream.raw;
                r.stream.deinit();
                r.stream = fresh;
                try r.decoder.reset();
                if (r.beam) |*bm| try bm.reset();
                for (self.alternates.items) |*a| {
                    try a.decoder.reset();
                    if (a.beam) |*bm| try bm.reset();
                    a.tokens.clearRetainingCapacity();
                }
            },
            .metal => |*s| try s.reset(),
        }
        self.tokens.clearRetainingCapacity();
        self.own.clearRetainingCapacity();
        self.arbiter = .{};
        self.finished = false;
    }

    /// The languages to listen for from the next chunk on, at most
    /// `max_languages` distinct prompts: each decodes the same encoder rows
    /// and the words take the one that writes them (`merge`). The model's
    /// default prompt (`auto`) may only come last, as the fallback. The
    /// caches and the tokens so far stay; the next words choose afresh.
    pub fn setLanguages(self: *Transcriber, prompts: []const usize) !void {
        if (prompts.len == 0 or prompts.len > max_languages) return error.TooManyLanguages;
        const limit = self.model.encoder.weights.config.prompts;
        for (prompts, 0..) |p, i| {
            if (p >= limit) return error.UnsupportedPrompt;
            if (std.mem.indexOfScalar(usize, prompts[0..i], p) != null) return error.DuplicateLanguage;
            if (p == self.model.default_prompt and i + 1 != prompts.len) return error.FallbackNotLast;
        }
        const boost = self.firstDecoder().boost;
        const cur_row = self.rowsDecoded();
        switch (self.run) {
            .cpu => |*r| {
                r.stream.prompt = prompts[0];
                r.stream.raw = prompts.len > 1;
                self.dropAlternates();
                for (prompts[1..]) |p| {
                    var decoder = try rnnt.Decoder.init(self.alloc, self.model.io, &self.model.transducer_binding.weights);
                    errdefer decoder.deinit();
                    decoder.row = cur_row;
                    var ab: ?beam_mod.Beam = null;
                    if (self.beam_width > 1) {
                        var bm = try beam_mod.Beam.init(self.alloc, self.model.io, &self.model.transducer_binding.weights, self.beam_width);
                        bm.row = cur_row;
                        ab = bm;
                    }
                    errdefer if (ab) |*bm| bm.deinit();
                    try self.alternates.append(self.alloc, .{ .prompt = p, .decoder = decoder, .beam = ab });
                }
            },
            .metal => |*s| {
                try s.setPrompt(prompts[0]);
                try s.setAlternates(prompts[1..]);
            },
        }
        self.prompt = prompts[0];
        self.own.clearRetainingCapacity();
        self.arbiter = .{ .settled = self.tokens.items.len, .arbitrated = self.rowsDecoded() };
        const idle_reset: usize = if (prompts.len > 1) choose_again_rows else 0;
        for (0..self.languageCount()) |i| {
            const hyp = self.hypothesis(i);
            hyp.decoder.idle_reset_rows = idle_reset;
            if (hyp.beam.*) |*bm| bm.idle_reset_rows = idle_reset;
        }
        self.setBoost(boost);
    }

    /// Sets the RNN-T beam width (`1` is greedy; `2..=max_beam` enables beam
    /// search across all active languages).
    pub fn setBeam(self: *Transcriber, width: usize) !void {
        if (width == 0 or width > max_beam) return error.InvalidBeamWidth;
        if (width == self.beam_width) return;
        const boost = self.firstDecoder().boost;
        const cur_row = self.rowsDecoded();
        switch (self.run) {
            .cpu => |*r| {
                if (r.beam) |*bm| {
                    bm.deinit();
                    r.beam = null;
                }
                for (self.alternates.items) |*a| {
                    if (a.beam) |*bm| {
                        bm.deinit();
                        a.beam = null;
                    }
                }
                if (width > 1) {
                    var bm = try beam_mod.Beam.init(self.alloc, self.model.io, &self.model.transducer_binding.weights, width);
                    errdefer bm.deinit();
                    bm.row = cur_row;
                    r.beam = bm;
                    for (self.alternates.items) |*a| {
                        var ab = try beam_mod.Beam.init(self.alloc, self.model.io, &self.model.transducer_binding.weights, width);
                        ab.row = cur_row;
                        a.beam = ab;
                    }
                } else {
                    r.decoder.row = cur_row;
                    for (self.alternates.items) |*a| a.decoder.row = cur_row;
                }
            },
            .metal => |*s| try s.setBeam(width),
        }
        self.beam_width = width;
        const idle_reset: usize = if (self.languageCount() > 1) choose_again_rows else 0;
        for (0..self.languageCount()) |i| {
            const hyp = self.hypothesis(i);
            hyp.decoder.idle_reset_rows = idle_reset;
            if (hyp.beam.*) |*bm| bm.idle_reset_rows = idle_reset;
        }
        self.setBoost(boost);
    }

    /// Current RNN-T beam width (`1` is greedy).
    pub fn beamWidth(self: *const Transcriber) usize {
        return self.beam_width;
    }

    /// Changes the encoder's lookahead (`0`, `3`, `6`, or `13` rows of 80 ms)
    /// from the next chunk on; encoder caches and tokens so far stay.
    pub fn setLookahead(self: *Transcriber, lookahead: usize) !void {
        if (std.mem.indexOfScalar(usize, &encoder.lookaheads, lookahead) == null) return error.UnsupportedLookahead;
        switch (self.run) {
            .cpu => |*r| r.stream.lookahead = lookahead,
            .metal => |*s| s.lookahead = lookahead,
        }
        self.lookahead = lookahead;
    }

    /// Phrases to lean toward from the next row on, or none; `boost` is
    /// borrowed and must outlive its use here.
    pub fn setBoost(self: *Transcriber, boost: ?*const rnnt_boost.Boost) void {
        for (0..self.languageCount()) |i| {
            const hyp = self.hypothesis(i);
            hyp.decoder.boost = boost;
            hyp.decoder.boosting.reset();
            if (hyp.beam.*) |*bm| bm.boost = boost;
        }
    }

    /// Encoder rows decoded so far (80 ms each).
    pub fn rowsDecoded(self: *const Transcriber) usize {
        return switch (self.run) {
            .cpu => |r| if (r.beam) |b| b.row else r.decoder.row,
            .metal => |s| if (s.beam) |b| b.row else s.decoder.row,
        };
    }

    /// The path's plain-logit log probability since the last reset: the
    /// language chosen last's, else the first's.
    pub fn score(self: *const Transcriber) f64 {
        const i = self.arbiter.last orelse 0;
        const hyp = @constCast(self).hypothesis(i);
        if (hyp.beam.*) |b| return b.bestScore(self.finished);
        return hyp.decoder.score;
    }

    /// The text so far: special tokens (the language tags) skipped.
    pub fn writeText(self: *const Transcriber, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try self.model.writeTokensText(self.tokens.items, out);
    }

    /// The immutable prefix of the text so far (`tokens[0..settled()]`):
    /// special tokens skipped.
    pub fn writeSettledText(self: *const Transcriber, out: *std.Io.Writer) std.Io.Writer.Error!void {
        try self.model.writeTokensText(self.tokens.items[0..self.settled()], out);
    }

    /// The prompt id of the `i`-th listed language.
    pub fn languagePrompt(self: *const Transcriber, i: usize) usize {
        if (i == 0) return self.prompt;
        return switch (self.run) {
            .cpu => self.alternates.items[i - 1].prompt,
            .metal => |s| s.alternates.items[i - 1].prompt,
        };
    }

    /// Every token emitted by the `i`-th listed language since the last reset.
    pub fn languageTokens(self: *const Transcriber, i: usize) []const rnnt.Token {
        if (i == 0) return if (self.languageCount() > 1) self.own.items else self.tokens.items;
        return switch (self.run) {
            .cpu => self.alternates.items[i - 1].tokens.items,
            .metal => |s| s.alternates.items[i - 1].tokens.items,
        };
    }

    /// Each listed language's reading of the utterance, in list order; strings
    /// live in `arena`.
    pub fn alternatives(self: *const Transcriber, arena: std.mem.Allocator) ![]const Alternative {
        const n = self.languageCount();
        const out = try arena.alloc(Alternative, n);
        for (0..n) |i| {
            const prompt = self.languagePrompt(i);
            const toks = self.languageTokens(i);
            var buf: std.Io.Writer.Allocating = .init(arena);
            try self.model.writeTokensText(toks, &buf.writer);
            var count: usize = 0;
            var tag: ?[]const u8 = null;
            for (toks) |t| {
                if (self.model.table.isSpecial(t.id)) {
                    if (prompt == self.model.default_prompt and t.id < self.model.tags.len) {
                        if (self.model.tags[t.id]) |tg| tag = tg;
                    }
                } else count += 1;
            }
            out[i] = .{
                .language = self.model.promptName(prompt),
                .text = std.mem.trim(u8, buf.written(), " "),
                .tokens = count,
                .text_rows = countTextRows(self.model, toks),
                .tag = tag,
            };
        }
        return out;
    }

    /// The locale of the active or most recent stretch's language: with
    /// several languages, a chosen non-`auto` language names its locale even
    /// before terminal punctuation (so mid-utterance code-switching reports
    /// the new language immediately); otherwise the last language tag emitted.
    pub fn language(self: *const Transcriber) ?[]const u8 {
        if (self.languageCount() > 1) {
            if (self.arbiter.chosen orelse self.arbiter.last) |idx| {
                const p = self.languagePrompt(idx);
                if (p != self.model.default_prompt) {
                    if (self.model.localeOf(p)) |locale| return locale;
                }
            }
        }
        var i = self.tokens.items.len;
        while (i > 0) {
            i -= 1;
            const id = self.tokens.items[i].id;
            if (id < self.model.tags.len) if (self.model.tags[id]) |tag| return tag;
        }
        return null;
    }
};
fn tokensHash(tokens: []const rnnt.Token) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (tokens) |t| {
        h = (h ^ @as(u64, t.id)) *% 0x100000001b3;
        h = (h ^ @as(u64, t.row)) *% 0x100000001b3;
    }
    return h;
}

/// A writing system, as far as telling one language's transcript from
/// another's needs.
pub const Script = enum { none, latin, greek, cyrillic, hebrew, arabic, indic, thai, hangul, cjk, other };

/// The script of the first letter in `text` (UTF-8); `.none` without one.
pub fn scriptOf(text: []const u8) Script {
    var it = (std.unicode.Utf8View.init(text) catch return .none).iterator();
    while (it.nextCodepoint()) |cp| {
        const s: Script = switch (cp) {
            'A'...'Z', 'a'...'z', 0xC0...0xD6, 0xD8...0xF6, 0xF8...0x24F, 0x1E00...0x1EFF => .latin,
            0x370...0x3FF => .greek,
            0x400...0x52F => .cyrillic,
            0x590...0x5FF => .hebrew,
            0x600...0x6FF, 0x750...0x77F, 0xFB50...0xFDFF, 0xFE70...0xFEFF => .arabic,
            0x900...0xDFF => .indic,
            0xE00...0xE7F => .thai,
            0x1100...0x11FF, 0x3130...0x318F, 0xAC00...0xD7AF => .hangul,
            0x3040...0x30FF, 0x4E00...0x9FFF => .cjk,
            // Digits, punctuation, symbols.
            else => if (cp < 0xC0 or cp == 0xD7 or cp == 0xF7 or (cp >= 0x2000 and cp <= 0x2BFF)) .none else .other,
        };
        if (s != .none) return s;
    }
    return .none;
}

test "a transcript's script is its first letter's" {
    try std.testing.expectEqual(Script.arabic, scriptOf("\u{2581}إزيك"));
    try std.testing.expectEqual(Script.latin, scriptOf("\u{2581}¿qué"));
    try std.testing.expectEqual(Script.cyrillic, scriptOf("Привет"));
    try std.testing.expectEqual(Script.indic, scriptOf("पकड़ने"));
    try std.testing.expectEqual(Script.hangul, scriptOf("몸ون"));
    try std.testing.expectEqual(Script.cjk, scriptOf("今日"));
    try std.testing.expectEqual(Script.none, scriptOf("\u{2581}, 42?"));
}

test "open refuses a directory, another model's file, and one without pieces, by name" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const directory = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(directory);
    var refusal: Refusal = .{};
    try std.testing.expectError(error.NotRegularFile, Model.openDiagnosed(gpa, io, directory, &refusal));
    try std.testing.expectEqual(null, refusal.name());
    const path = try std.fs.path.join(gpa, &.{ directory, "m.gguf" });
    defer gpa.free(path);

    const other = try @import("../../core/formats/gguf_writer.zig").image(gpa, &.{.{ .key = "general.architecture", .value = .{ .string = "cohere_v2" } }}, &.{}, {}, struct {
        fn fill(_: void, _: usize, _: []u8) void {}
    }.fill);
    defer gpa.free(other);
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = other });
    try std.testing.expectError(error.NotAnAsrModel, Model.openDiagnosed(gpa, io, path, &refusal));
    try std.testing.expectEqualStrings("general.architecture", refusal.name().?);

    try parakeet.writeInventory(gpa, io, tmp.dir, "m.gguf", &.{ "en", "auto" });
    try std.testing.expectError(error.InvalidToken, Model.openDiagnosed(gpa, io, path, &refusal));
    try std.testing.expectEqualStrings("tokenizer.ggml.tokens", refusal.name().?);
}

// ----- Arbiter unit tests (pure token lists, no model file) -----

fn mockTokenInfo(_: void, id: u32) Arbiter.TokenInfo {
    return switch (id) {
        // 1..99: Latin word starts; 100..199: Latin continuations.
        1...99 => .{ .writes_text = true, .continuation = false, .script = .latin },
        100...199 => .{ .writes_text = true, .continuation = true, .script = .latin },
        // 200..299: Arabic word starts.
        200...299 => .{ .writes_text = true, .continuation = false, .script = .arabic },
        // 300+: special / non-text tokens (e.g. language tags).
        else => .{ .writes_text = false, .continuation = false, .script = .none },
    };
}

fn runArbiter(
    alloc: std.mem.Allocator,
    lists: []const []const rnnt.Token,
    has_fallback: bool,
    total_rows: usize,
    step: usize,
) ![]rnnt.Token {
    var arbiter: Arbiter = .{};
    var out: std.ArrayList(rnnt.Token) = .empty;
    errdefer out.deinit(alloc);
    var cur: usize = 0;
    while (cur < total_rows) {
        cur = @min(total_rows, cur + step);
        _ = try arbiter.advance(alloc, lists, has_fallback, cur, false, {}, mockTokenInfo, &out);
    }
    _ = try arbiter.advance(alloc, lists, has_fallback, total_rows, true, {}, mockTokenInfo, &out);
    try std.testing.expectEqual(out.items.len, arbiter.settled);
    return out.toOwnedSlice(alloc);
}

test "arbiter: pushes of 1, 3, 4, 7, 25 rows equal one push" {
    const alloc = std.testing.allocator;
    // Stretch 1 (rows 1..4): lang 0 writes 4 rows, lang 1 writes an echo at row 6
    // plus a continuation piece at row 20 (past settle row 17) and a second stretch
    // at rows 24..30; lang 2 (auto) writes both stretches.
    const l0 = [_]rnnt.Token{
        .{ .id = 1, .row = 1 },
        .{ .id = 2, .row = 2 },
        .{ .id = 3, .row = 3 },
        .{ .id = 4, .row = 4 },
        .{ .id = 300, .row = 5 }, // tag
    };
    const l1 = [_]rnnt.Token{
        .{ .id = 10, .row = 6 }, // within echo_rows (4 + 4 = 8)
        .{ .id = 110, .row = 20 }, // continuation past settle row 17: must NOT be skipped
        .{ .id = 11, .row = 24 },
        .{ .id = 12, .row = 25 },
        .{ .id = 13, .row = 26 },
        .{ .id = 14, .row = 27 },
        .{ .id = 15, .row = 28 },
    };
    const l2 = [_]rnnt.Token{
        .{ .id = 20, .row = 1 },
        .{ .id = 21, .row = 2 },
        .{ .id = 22, .row = 3 },
        .{ .id = 23, .row = 4 },
        .{ .id = 24, .row = 24 },
        .{ .id = 25, .row = 25 },
        .{ .id = 26, .row = 26 },
    };
    const lists = [_][]const rnnt.Token{ &l0, &l1, &l2 };
    const total_rows: usize = 50;

    const whole = try runArbiter(alloc, &lists, true, total_rows, total_rows);
    defer alloc.free(whole);
    // Stretch 1 goes to l0 (4 rows vs l2's 4); stretch 2 goes to l1 (rows 20, 24..28).
    try std.testing.expectEqual(@as(usize, 11), whole.len);
    try std.testing.expectEqual(@as(u32, 1), whole[0].id);
    try std.testing.expectEqual(@as(u32, 110), whole[5].id);
    try std.testing.expectEqual(@as(u32, 15), whole[10].id);

    for ([_]usize{ 1, 3, 4, 7, 25 }) |step| {
        const piece = try runArbiter(alloc, &lists, true, total_rows, step);
        defer alloc.free(piece);
        try std.testing.expectEqualSlices(rnnt.Token, whole, piece);
    }
}

test "arbiter: list order flips an equal-coverage choice" {
    const alloc = std.testing.allocator;
    const de = [_]rnnt.Token{
        .{ .id = 1, .row = 1 },
        .{ .id = 2, .row = 2 },
        .{ .id = 3, .row = 3 },
        .{ .id = 4, .row = 4 },
    };
    const en = [_]rnnt.Token{
        .{ .id = 51, .row = 1 },
        .{ .id = 52, .row = 2 },
        .{ .id = 53, .row = 3 },
        .{ .id = 54, .row = 4 },
    };

    const de_first = try runArbiter(alloc, &.{ &de, &en }, false, 20, 4);
    defer alloc.free(de_first);
    try std.testing.expectEqualSlices(rnnt.Token, &de, de_first);

    const en_first = try runArbiter(alloc, &.{ &en, &de }, false, 20, 4);
    defer alloc.free(en_first);
    try std.testing.expectEqualSlices(rnnt.Token, &en, en_first);
}

test "arbiter: a 3-row prefix loses to a continuing language before row 13" {
    const alloc = std.testing.allocator;
    // Lang 0 writes a 3-row prefix; lang 1 continues through row 10.
    const prefix = [_]rnnt.Token{
        .{ .id = 1, .row = 0 },
        .{ .id = 2, .row = 1 },
        .{ .id = 3, .row = 2 },
    };
    const full = [_]rnnt.Token{
        .{ .id = 50, .row = 0 },
        .{ .id = 51, .row = 1 },
        .{ .id = 52, .row = 2 },
        .{ .id = 53, .row = 3 },
        .{ .id = 54, .row = 4 },
        .{ .id = 55, .row = 5 },
        .{ .id = 56, .row = 6 },
        .{ .id = 57, .row = 7 },
        .{ .id = 58, .row = 8 },
        .{ .id = 59, .row = 9 },
        .{ .id = 60, .row = 10 },
    };
    const lists = [_][]const rnnt.Token{ &prefix, &full };

    // At row 6 (well before row 13), lang 1 has 6 rows (>= 1.5*3 and >= 3+3) and takes over.
    var arbiter: Arbiter = .{};
    var out: std.ArrayList(rnnt.Token) = .empty;
    defer out.deinit(alloc);
    _ = try arbiter.advance(alloc, &lists, false, 6, false, {}, mockTokenInfo, &out);
    try std.testing.expectEqual(@as(?usize, 1), arbiter.chosen);
    try std.testing.expectEqual(@as(usize, 0), arbiter.settled);

    // Finish the clip: full wins the whole stretch, nothing dropped.
    _ = try arbiter.advance(alloc, &lists, false, 25, true, {}, mockTokenInfo, &out);
    try std.testing.expectEqualSlices(rnnt.Token, &full, out.items);
}

test "arbiter: auto fallback respects script and coverage margin" {
    const alloc = std.testing.allocator;
    // Arabic listed (3 rows across 1..7) vs auto writing Latin (7 rows across 1..7):
    // different script, so Arabic keeps the stretch despite auto's coverage margin.
    const ar = [_]rnnt.Token{
        .{ .id = 200, .row = 1 },
        .{ .id = 201, .row = 4 },
        .{ .id = 202, .row = 7 },
    };
    const auto_latin = [_]rnnt.Token{
        .{ .id = 1, .row = 1 },
        .{ .id = 2, .row = 2 },
        .{ .id = 3, .row = 3 },
        .{ .id = 4, .row = 4 },
        .{ .id = 5, .row = 5 },
        .{ .id = 6, .row = 6 },
        .{ .id = 7, .row = 7 },
    };
    const kept_ar = try runArbiter(alloc, &.{ &ar, &auto_latin }, true, 25, 4);
    defer alloc.free(kept_ar);
    try std.testing.expectEqualSlices(rnnt.Token, &ar, kept_ar);

    // Latin listed (3 rows across 1..7) vs auto writing Latin (7 rows across 1..7):
    // same script + coverage margin (7 >= 1.5*3 and 7 >= 3+3), so auto replaces.
    const en_short = [_]rnnt.Token{
        .{ .id = 50, .row = 1 },
        .{ .id = 51, .row = 4 },
        .{ .id = 52, .row = 7 },
    };
    const took_auto = try runArbiter(alloc, &.{ &en_short, &auto_latin }, true, 25, 4);
    defer alloc.free(took_auto);
    try std.testing.expectEqualSlices(rnnt.Token, &auto_latin, took_auto);

    // No listed language wrote: auto wins regardless of script.
    const empty = [_]rnnt.Token{};
    const only_auto = try runArbiter(alloc, &.{ &empty, &auto_latin }, true, 25, 4);
    defer alloc.free(only_auto);
    try std.testing.expectEqualSlices(rnnt.Token, &auto_latin, only_auto);
}

test "arbiter: mid-utterance English/Arabic code-switching preserves both halves and is push-size invariant" {
    const alloc = std.testing.allocator;
    // English on rows 1..5, short 2-row breath, Arabic on rows 7..10, short
    // breath, back to English on rows 12..15 (no 1.04 s pause anywhere).
    const en = [_]rnnt.Token{
        .{ .id = 1, .row = 1 },
        .{ .id = 2, .row = 2 },
        .{ .id = 3, .row = 3 },
        .{ .id = 4, .row = 4 },
        .{ .id = 5, .row = 5 },
        .{ .id = 6, .row = 12 },
        .{ .id = 7, .row = 13 },
        .{ .id = 8, .row = 14 },
        .{ .id = 9, .row = 15 },
    };
    const ar = [_]rnnt.Token{
        .{ .id = 200, .row = 7 },
        .{ .id = 201, .row = 8 },
        .{ .id = 202, .row = 9 },
        .{ .id = 203, .row = 10 },
    };
    const lists = [_][]const rnnt.Token{ &en, &ar };
    const whole = try runArbiter(alloc, &lists, false, 30, 30);
    defer alloc.free(whole);
    // All 5 English + 4 Arabic + 4 English tokens preserved in order!
    try std.testing.expectEqual(@as(usize, 13), whole.len);
    try std.testing.expectEqual(@as(u32, 1), whole[0].id);
    try std.testing.expectEqual(@as(u32, 5), whole[4].id);
    try std.testing.expectEqual(@as(u32, 200), whole[5].id);
    try std.testing.expectEqual(@as(u32, 203), whole[8].id);
    try std.testing.expectEqual(@as(u32, 6), whole[9].id);
    try std.testing.expectEqual(@as(u32, 9), whole[12].id);

    for ([_]usize{ 1, 2, 3, 4, 7, 15 }) |step| {
        const piece = try runArbiter(alloc, &lists, false, 30, step);
        defer alloc.free(piece);
        try std.testing.expectEqualSlices(rnnt.Token, whole, piece);
    }
}

test "arbiter: cross-script short reply beats 1-row noise and breaks ties by acoustic confidence unless boosted" {
    const alloc = std.testing.allocator;
    // 1-row Latin hallucination vs 3-row Arabic reply: Arabic wins (+2 cross-script margin).
    const en_noise = [_]rnnt.Token{.{ .id = 1, .row = 1 }};
    const ar_reply = [_]rnnt.Token{ .{ .id = 200, .row = 1 }, .{ .id = 201, .row = 2 }, .{ .id = 202, .row = 3 } };
    const picked = try runArbiter(alloc, &.{ &en_noise, &ar_reply }, false, 20, 4);
    defer alloc.free(picked);
    try std.testing.expectEqualSlices(rnnt.Token, &ar_reply, picked);

    // 2-row Latin low-confidence guess vs 2-row Arabic high-confidence reply:
    // Arabic wins by plain-logit confidence (>= +0.75 nats).
    const en_low = [_]rnnt.Token{ .{ .id = 1, .row = 1, .logp = -2.2 }, .{ .id = 2, .row = 2, .logp = -2.0 } };
    const ar_high = [_]rnnt.Token{ .{ .id = 200, .row = 1, .logp = -0.3 }, .{ .id = 201, .row = 2, .logp = -0.4 } };
    const by_conf = try runArbiter(alloc, &.{ &en_low, &ar_high }, false, 20, 4);
    defer alloc.free(by_conf);
    try std.testing.expectEqualSlices(rnnt.Token, &ar_high, by_conf);

    // If the earlier language had a boosted token, confidence tie-breaking is
    // skipped so phrase boosting never penalizes a language.
    const en_boosted = [_]rnnt.Token{ .{ .id = 1, .row = 1, .logp = -2.2, .boosted = true }, .{ .id = 2, .row = 2, .logp = -2.0 } };
    const kept_boosted = try runArbiter(alloc, &.{ &en_boosted, &ar_high }, false, 20, 4);
    defer alloc.free(kept_boosted);
    try std.testing.expectEqualSlices(rnnt.Token, &en_boosted, kept_boosted);
}
