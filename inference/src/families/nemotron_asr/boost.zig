//! Phrases a transducer's greedy decoding leans toward: names the recognizer
//! was never taught. A phrase is matched as text against the pieces the
//! decoder may emit next, so every segmentation of it counts and no encoder
//! is needed; a piece that starts or continues a phrase has `bonus` added to
//! its logit before the argmax. Decoding without phrases is unchanged.
//! docs/models/nemotron-asr.md § Prompt profile.
const std = @import("std");

/// The bounds a client's list is held to.
pub const max_phrases = 64;
pub const max_phrase_bytes = 48;
/// Logits added to a piece that starts a phrase and to one that continues
/// it, chosen by measurement (nemotron-asr.md § Phrase boosting).
pub const default_bonus: f32 = 2.0;
pub const default_follow: f32 = 6.0;

const space = "\u{2581}";
/// Phrase positions followed at once; more phrases sharing a prefix than
/// this lose the latest starts, never a crash.
const max_active = 64;

pub const Error = std.mem.Allocator.Error || error{InvalidPhrase};

pub const Boost = struct {
    alloc: std.mem.Allocator,
    /// Added to a piece that starts a phrase.
    bonus: f32,
    /// Added to a piece that continues one: larger, since a phrase begun
    /// and left is a misspelled word.
    follow: f32,
    /// Each phrase as the pieces spell it: `▁` before every word.
    phrases: [][]u8,
    /// `steps[i][off]`: the pieces that match phrase `i` at byte `off`.
    steps: [][][]Step,

    pub const Step = struct { token: u32, len: u16 };

    /// `pieces` answers `count()` and `piece(id) ?[]const u8`, and
    /// `isSpecial(id)`; it is read here only. A phrase is trimmed, its
    /// spaces collapsed; an empty one, one over `max_phrase_bytes`, one with
    /// a control character, or more than `max_phrases` is `InvalidPhrase`.
    pub fn init(alloc: std.mem.Allocator, phrases: []const []const u8, bonus: f32, follow: f32, pieces: anytype) Error!Boost {
        if (phrases.len > max_phrases) return error.InvalidPhrase;
        const spelled_all = try alloc.alloc([]u8, phrases.len);
        errdefer alloc.free(spelled_all);
        const steps_all = try alloc.alloc([][]Step, phrases.len);
        errdefer alloc.free(steps_all);
        var self: Boost = .{ .alloc = alloc, .bonus = bonus, .follow = follow, .phrases = spelled_all, .steps = steps_all };
        var built: usize = 0;
        errdefer for (self.phrases[0..built], self.steps[0..built]) |p, s| free(alloc, p, s);
        var buckets = try Buckets.init(alloc, pieces);
        defer buckets.deinit(alloc);
        for (phrases) |raw| {
            const spelled = try spell(alloc, raw);
            errdefer alloc.free(spelled);
            const steps = try alloc.alloc([]Step, spelled.len);
            var filled: usize = 0;
            errdefer {
                for (steps[0..filled]) |s| alloc.free(s);
                alloc.free(steps);
            }
            for (steps, 0..) |*at, off| {
                var list: std.ArrayList(Step) = .empty;
                errdefer list.deinit(alloc);
                const rest = spelled[off..];
                for (buckets.of(std.ascii.toLower(rest[0]))) |token| {
                    const piece = pieces.piece(token).?; // checked: `Buckets.init` holds only tokens with a piece
                    if (piece.len > rest.len or !startsWithIgnoreCase(rest, piece)) continue;
                    try list.append(alloc, .{ .token = token, .len = @intCast(piece.len) });
                }
                at.* = try list.toOwnedSlice(alloc);
                filled += 1;
            }
            self.phrases[built] = spelled;
            self.steps[built] = steps;
            built += 1;
        }
        return self;
    }

    pub fn deinit(self: *Boost) void {
        for (self.phrases, self.steps) |p, s| free(self.alloc, p, s);
        self.alloc.free(self.phrases);
        self.alloc.free(self.steps);
        self.* = undefined;
    }

    fn free(alloc: std.mem.Allocator, phrase: []u8, steps: [][]Step) void {
        for (steps) |s| alloc.free(s);
        alloc.free(steps);
        alloc.free(phrase);
    }

    /// `▁word▁word`, owned.
    fn spell(alloc: std.mem.Allocator, raw: []const u8) Error![]u8 {
        if (!valid(raw)) return error.InvalidPhrase;
        const text = std.mem.trim(u8, raw, " \t\r\n");
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var words = std.mem.tokenizeAny(u8, text, " \t");
        while (words.next()) |word| {
            try out.appendSlice(alloc, space);
            try out.appendSlice(alloc, word);
        }
        return out.toOwnedSlice(alloc);
    }
};

/// The vocabulary's non-special, non-empty pieces by first byte, each
/// bucket in ascending token order, so a phrase offset compares only the
/// pieces that can start there.
const Buckets = struct {
    /// `tokens[starts[b]..starts[b + 1]]` begin with byte `b`.
    starts: [257]usize,
    tokens: []u32,

    fn init(alloc: std.mem.Allocator, pieces: anytype) !Buckets {
        var self: Buckets = .{ .starts = @splat(0), .tokens = &.{} };
        for (0..pieces.count()) |id| if (first(pieces, @intCast(id))) |b| {
            self.starts[@as(usize, b) + 1] += 1;
        };
        for (1..self.starts.len) |b| self.starts[b] += self.starts[b - 1];
        self.tokens = try alloc.alloc(u32, self.starts[256]);
        var next: [256]usize = self.starts[0..256].*;
        for (0..pieces.count()) |id| if (first(pieces, @intCast(id))) |b| {
            self.tokens[next[b]] = @intCast(id);
            next[b] += 1;
        };
        return self;
    }

    fn deinit(self: *Buckets, alloc: std.mem.Allocator) void {
        alloc.free(self.tokens);
        self.* = undefined;
    }

    fn of(self: *const Buckets, byte: u8) []const u32 {
        return self.tokens[self.starts[byte]..self.starts[@as(usize, byte) + 1]];
    }

    /// The first byte of a piece a phrase may use (ASCII-lowercased so
    /// phrases match regardless of capitalization), or null for none.
    fn first(pieces: anytype, token: u32) ?u8 {
        if (pieces.isSpecial(token)) return null;
        const piece = pieces.piece(token) orelse return null;
        return if (piece.len == 0) null else std.ascii.toLower(piece[0]);
    }
};

/// Case-insensitive ASCII prefix match; non-ASCII UTF-8 bytes compare equal.
fn startsWithIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (prefix.len > haystack.len) return false;
    for (haystack[0..prefix.len], prefix) |a, b| {
        if (std.ascii.toLower(a) != std.ascii.toLower(b)) return false;
    }
    return true;
}

/// Whether `raw` can be a phrase: some text once trimmed, at most
/// `max_phrase_bytes`, UTF-8 with no control character but spaces and tabs.
pub fn valid(raw: []const u8) bool {
    const text = std.mem.trim(u8, raw, " \t\r\n");
    if (text.len == 0 or text.len > max_phrase_bytes or !std.unicode.utf8ValidateSlice(text)) return false;
    for (text) |c| if ((c < 0x20 and c != '\t') or c == 0x7f) return false;
    return true;
}

/// Where a decoder stands in the phrases: the positions its emitted pieces
/// have reached. Reset with the decoder.
pub const State = struct {
    active: [max_active]Pos = undefined,
    len: usize = 0,
    /// Provisional phrase bonus currently held by an in-progress phrase in
    /// beam search (`advanceScored`), refunded if the phrase is abandoned.
    pending: f32 = 0,

    const Pos = struct { phrase: u16, off: u16 };

    pub fn reset(self: *State) void {
        self.len = 0;
        self.pending = 0;
    }

    /// The token to emit: `best` (the plain argmax) unless a piece that
    /// starts or continues a phrase scores higher with the bonus. A bare
    /// `▁` never gets it: it begins every word.
    pub fn choose(self: *const State, boost: *const Boost, logits: []const f32, best: u32) u32 {
        var token = best;
        var value = logits[best];
        for (self.active[0..self.len]) |pos| {
            for (boost.steps[pos.phrase][pos.off]) |step| consider(logits, boost.follow, step.token, &token, &value);
        }
        for (boost.steps) |steps| for (steps[0]) |step| {
            if (step.len == space.len) continue;
            consider(logits, boost.bonus, step.token, &token, &value);
        };
        return token;
    }

    fn consider(logits: []const f32, bonus: f32, candidate: u32, token: *u32, value: *f32) void {
        if (candidate >= logits.len) return;
        const v = logits[candidate] + bonus;
        if (v > value.*) {
            token.* = candidate;
            value.* = v;
        }
    }

    fn appendUnique(list: *[max_active]Pos, len: *usize, pos: Pos) void {
        for (list[0..len.*]) |e| if (e.phrase == pos.phrase and e.off == pos.off) return;
        if (len.* < max_active) {
            list[len.*] = pos;
            len.* += 1;
        }
    }

    /// Moves past an emitted `token`: positions it continues advance (a
    /// phrase it completes is done), the others are dropped, and phrases it
    /// starts begin.
    pub fn advance(self: *State, boost: *const Boost, token: u32) void {
        var next: [max_active]Pos = undefined;
        var n: usize = 0;
        for (self.active[0..self.len]) |pos| {
            for (boost.steps[pos.phrase][pos.off]) |step| if (step.token == token) {
                const off = pos.off + step.len;
                if (off < boost.phrases[pos.phrase].len) {
                    appendUnique(&next, &n, .{ .phrase = pos.phrase, .off = @intCast(off) });
                }
            };
        }
        for (boost.steps, 0..) |steps, i| for (steps[0]) |step| if (step.token == token) {
            if (step.len < boost.phrases[i].len) {
                appendUnique(&next, &n, .{ .phrase = @intCast(i), .off = step.len });
            }
        };
        self.active = next;
        self.len = n;
    }

    /// Completion-safe advance for beam search: returns the score delta for
    /// emitting `token`. Provisional bonus awarded inside a phrase is locked
    /// in once a phrase completes and refunded in full if abandoned, so a
    /// shared prefix ("English" when "England" is boosted) leaves zero
    /// net distortion.
    pub fn advanceScored(self: *State, boost: *const Boost, token: u32) f32 {
        var next: [max_active]Pos = undefined;
        var n: usize = 0;
        var continued = false;
        var completed_active = false;
        for (self.active[0..self.len]) |pos| {
            for (boost.steps[pos.phrase][pos.off]) |step| if (step.token == token) {
                const off = pos.off + step.len;
                if (off == boost.phrases[pos.phrase].len) {
                    completed_active = true;
                } else {
                    continued = true;
                    appendUnique(&next, &n, .{ .phrase = pos.phrase, .off = @intCast(off) });
                }
            };
        }
        var started = false;
        var completed_single = false;
        for (boost.steps, 0..) |steps, i| for (steps[0]) |step| if (step.token == token) {
            if (step.len == space.len) continue;
            if (step.len == boost.phrases[i].len) {
                completed_single = true;
            } else {
                started = true;
                appendUnique(&next, &n, .{ .phrase = @intCast(i), .off = step.len });
            }
        };
        const old_pending = self.pending;
        var delta: f32 = 0;
        if (completed_active) {
            delta = @max(boost.bonus, boost.follow - old_pending);
            self.pending = 0;
        } else if (completed_single) {
            delta = boost.bonus - old_pending;
            self.pending = 0;
        } else if (continued) {
            const add = @min(boost.bonus, @max(@as(f32, 0), boost.follow - old_pending));
            delta = add;
            self.pending = old_pending + add;
        } else if (started) {
            delta = boost.bonus - old_pending;
            self.pending = boost.bonus;
        } else {
            delta = -old_pending;
            self.pending = 0;
        }
        self.active = next;
        self.len = n;
        return delta;
    }

    /// Lookahead bonus hint for candidate selection in beam search.
    pub fn bonusHint(self: *const State, boost: *const Boost, token: u32) f32 {
        for (self.active[0..self.len]) |pos| {
            for (boost.steps[pos.phrase][pos.off]) |step| if (step.token == token) return boost.follow;
        }
        for (boost.steps) |steps| for (steps[0]) |step| {
            if (step.len == space.len) continue;
            if (step.token == token) return boost.bonus;
        };
        return 0;
    }

    /// Collects distinct non-blank tokens that start or continue any phrase
    /// from the current state into `out`, returning the count written.
    pub fn collectCandidates(self: *const State, boost: *const Boost, vocab: usize, out: []u32) usize {
        var n: usize = 0;
        for (self.active[0..self.len]) |pos| {
            for (boost.steps[pos.phrase][pos.off]) |step| {
                if (step.token >= vocab) continue;
                if (std.mem.indexOfScalar(u32, out[0..n], step.token) != null) continue;
                if (n < out.len) {
                    out[n] = step.token;
                    n += 1;
                }
            }
        }
        for (boost.steps) |steps| for (steps[0]) |step| {
            if (step.len == space.len or step.token >= vocab) continue;
            if (std.mem.indexOfScalar(u32, out[0..n], step.token) != null) continue;
            if (n < out.len) {
                out[n] = step.token;
                n += 1;
            }
        };
        return n;
    }
};

const TestPieces = struct {
    list: []const []const u8,
    fn count(self: TestPieces) usize {
        return self.list.len;
    }
    fn piece(self: TestPieces, id: u32) ?[]const u8 {
        return self.list[id];
    }
    fn isSpecial(self: TestPieces, id: u32) bool {
        return std.mem.startsWith(u8, self.list[id], "<");
    }
};

test "a phrase is matched in any segmentation; its pieces win by the bonus, others do not" {
    const alloc = std.testing.allocator;
    // 0 ▁, 1 ▁S, 2 io, 3 b, 4 ha, 5 n, 6 ▁Si, 7 ob, 8 ▁the, 9 <blank>, 10 bhan
    const pieces: TestPieces = .{ .list = &.{ "▁", "▁S", "io", "b", "ha", "n", "▁Si", "ob", "▁the", "<blank>", "bhan" } };
    var boost = try Boost.init(alloc, &.{" Siobhan "}, 3.0, 3.0, pieces);
    defer boost.deinit();
    try std.testing.expectEqualStrings("▁Siobhan", boost.phrases[0]);

    var state: State = .{};
    var logits: [11]f32 = @splat(0);
    // The blank leads by 2: a phrase start (▁S or ▁Si) wins with the bonus,
    // the bare ▁ and an unrelated piece do not.
    logits[9] = 2;
    logits[1] = 0.5;
    logits[0] = 1.5;
    logits[8] = 1.9;
    try std.testing.expectEqual(@as(u32, 1), state.choose(&boost, &logits, 9));
    // A lead beyond the bonus stays.
    logits[9] = 4;
    try std.testing.expectEqual(@as(u32, 9), state.choose(&boost, &logits, 9));

    // After ▁S, "io" continues it; "ob" (which continues ▁Si) does not.
    state.advance(&boost, 1);
    @memset(&logits, 0);
    logits[9] = 2;
    logits[7] = 1.9;
    logits[2] = 0.1;
    try std.testing.expectEqual(@as(u32, 2), state.choose(&boost, &logits, 9));
    state.advance(&boost, 2);
    state.advance(&boost, 10); // "bhan" completes it
    try std.testing.expectEqual(@as(usize, 0), state.len);
    // A piece off the phrase drops the position.
    state.advance(&boost, 6);
    try std.testing.expectEqual(@as(usize, 1), state.len);
    state.advance(&boost, 8);
    try std.testing.expectEqual(@as(usize, 0), state.len);
}

test "phrases are bounded and must be text" {
    const alloc = std.testing.allocator;
    const pieces: TestPieces = .{ .list = &.{"▁a"} };
    try std.testing.expectError(error.InvalidPhrase, Boost.init(alloc, &.{"  "}, 1, 1, pieces));
    try std.testing.expectError(error.InvalidPhrase, Boost.init(alloc, &.{"a\x00b"}, 1, 1, pieces));
    const long: [max_phrase_bytes + 1]u8 = @splat('x');
    try std.testing.expectError(error.InvalidPhrase, Boost.init(alloc, &.{&long}, 1, 1, pieces));
    const many: [max_phrases + 1][]const u8 = @splat("a");
    try std.testing.expectError(error.InvalidPhrase, Boost.init(alloc, &many, 1, 1, pieces));
    var two = try Boost.init(alloc, &.{ "New  York", "a" }, 1, 1, pieces);
    defer two.deinit();
    try std.testing.expectEqualStrings("▁New▁York", two.phrases[0]);
}

test "each phrase offset's steps are the naive scan's over the whole vocabulary" {
    const alloc = std.testing.allocator;
    const pieces: TestPieces = .{ .list = &.{ "▁", "▁S", "io", "", "b", "<s>", "ha", "n", "▁Si", "ob", "▁the", "▁New", "▁Y", "ork", "o", "Yo", "bhan", "▁" } };
    var boost = try Boost.init(alloc, &.{ "Siobhan", "New York", "the oboe" }, 1, 1, pieces);
    defer boost.deinit();
    for (boost.phrases, boost.steps) |spelled, steps| for (steps, 0..) |got, off| {
        var want: std.ArrayList(Boost.Step) = .empty;
        defer want.deinit(alloc);
        const rest = spelled[off..];
        for (pieces.list, 0..) |piece, id| {
            if (pieces.isSpecial(@intCast(id)) or piece.len == 0 or !startsWithIgnoreCase(rest, piece)) continue;
            try want.append(alloc, .{ .token = @intCast(id), .len = @intCast(piece.len) });
        }
        try std.testing.expectEqualSlices(Boost.Step, want.items, got);
    };
}

test "case-insensitive matching and completion-safe beam scoring" {
    const alloc = std.testing.allocator;
    // 0 ▁, 1 ▁muon, 2 ▁MU, 3 on, 4 ▁Eng, 5 land, 6 lish, 7 <blank>
    const pieces: TestPieces = .{ .list = &.{ "▁", "▁muon", "▁MU", "on", "▁Eng", "land", "lish", "<blank>" } };
    var boost = try Boost.init(alloc, &.{ "Muon", "England" }, 2.0, 6.0, pieces);
    defer boost.deinit();

    // "Muon" matches both "▁muon" and "▁MU" + "on" regardless of case.
    var state: State = .{};
    var logits: [8]f32 = @splat(0);
    logits[7] = 1.5;
    logits[1] = 0.2; // ▁muon + 2.0 = 2.2 > 1.5
    try std.testing.expectEqual(@as(u32, 1), state.choose(&boost, &logits, 7));

    // Completion-safe scoring: "▁Eng" + "lish" refunds provisional bonus to 0 net distortion.
    var beam_state: State = .{};
    const d1 = beam_state.advanceScored(&boost, 4); // ▁Eng starts England
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), d1, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), beam_state.pending, 1e-6);
    const d2 = beam_state.advanceScored(&boost, 6); // lish abandons England
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), d2, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), beam_state.pending, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), d1 + d2, 1e-6);

    // "▁Eng" + "land" locks in full follow bonus (2.0 + 4.0 = 6.0).
    const c1 = beam_state.advanceScored(&boost, 4);
    const c2 = beam_state.advanceScored(&boost, 5);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), c1 + c2, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), beam_state.pending, 1e-6);
}

test "a failed allocation frees what was built" {
    const pieces: TestPieces = .{ .list = &.{ "▁a", "b", "▁c" } };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(alloc: std.mem.Allocator, p: TestPieces) !void {
            var b = try Boost.init(alloc, &.{ "ab", "c" }, 1, 1, p);
            b.deinit();
        }
    }.run, .{pieces});
}
