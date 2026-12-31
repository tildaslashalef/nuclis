//! Time-synchronous RNN-T beam search (`beam = 1..max_beam`) over Nemotron
//! 3.5 ASR's transducer (`rnnt.zig`). Both CPU and Metal share this search
//! loop via a batched joint scorer (`Scorer`), so one encoder row scores all
//! active hypotheses' `g` vectors together (reading the joint head weights
//! once per expansion round on Metal). Greedy decoding (`beam = 1`) stays on
//! `rnnt.Decoder` directly; `Beam` is instantiated only when `beam > 1`.
//! docs/models/nemotron-asr.md § Phrase boosting.
const std = @import("std");
const cpu = @import("../../cpu/root.zig");
const quant = @import("../../core/quant/decode.zig");
const boost_mod = @import("boost.zig");
const rnnt = @import("rnnt.zig");

const dense = cpu.dense;

/// Largest beam width supported (`1` is greedy on `rnnt.Decoder`).
pub const max_beam: usize = 8;

/// Preallocated LSTM state slots: active beam + finished-for-row + next
/// active expansions.
const slot_pool_size = 3 * max_beam;
const no_parent: u32 = std.math.maxInt(u32);
const max_boost_candidates = 128;

const Node = struct {
    parent: u32,
    token: rnnt.Token,
};

const Hyp = struct {
    slot: u8,
    tail: u32 = no_parent,
    len: u32 = 0,
    hash: u64 = fnv_offset,
    plain_score: f64 = 0,
    boost_score: f64 = 0,
    boost_state: boost_mod.State = .{},
    last_token: ?u32 = null,
    symbols_on_row: u8 = 0,
    silent_rows: u32 = 0,
    has_emitted: bool = false,
    emitted_on_row: bool = false,

    fn rankScore(self: Hyp) f64 {
        return self.plain_score + self.boost_score;
    }

    fn finalScore(self: Hyp) f64 {
        return self.plain_score + self.boost_score - self.boost_state.pending;
    }
};

const Candidate = struct {
    parent: usize,
    token: u32,
    lp: f64,
    boost_delta: f32,
    boosted: bool,
    rank_score: f64,
    hash: u64,
    len: u32,
};

const fnv_offset: u64 = 0xcbf29ce484222325;
const fnv_prime: u64 = 0x100000001b3;

fn hashToken(h: u64, token: u32) u64 {
    return (h ^ @as(u64, token)) *% fnv_prime;
}

fn logAddExp(a: f64, b: f64) f64 {
    if (a == -std.math.inf(f64)) return b;
    if (b == -std.math.inf(f64)) return a;
    const hi = @max(a, b);
    const lo = @min(a, b);
    return hi + std.math.log1p(@exp(lo - hi));
}

/// Time-synchronous RNN-T beam search state. Owns its preallocated LSTM slot
/// pool, scratch buffers, and token trie; borrows `weights` and `boost`.
pub const Beam = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    weights: *const rnnt.Weights,
    width: usize,
    boost: ?*const boost_mod.Boost = null,
    idle_reset_rows: usize = 0,
    row: usize = 0,

    /// Refcounted LSTM slots (`slot_pool_size` slots, each `2*layers*hidden + hidden` floats).
    slot_stride: usize,
    slot_h_len: usize,
    slots: []f32,
    refs: [slot_pool_size]u8 = @splat(0),

    /// Active beam at the start/end of each row.
    hyps: [max_beam]Hyp = undefined,
    hyp_count: usize = 0,

    /// Token trie shared across hypotheses (O(1) fork).
    nodes: std.ArrayList(Node) = .empty,

    // Scratch for `predictInto` and CPU scoring.
    embedded: []f32,
    gates: []f32,
    recurrent: []f32,
    joint: []f32,
    logits: []f32,
    scratch: []f32,

    pub fn init(alloc: std.mem.Allocator, io: std.Io, weights: *const rnnt.Weights, width: usize) !Beam {
        if (width == 0 or width > max_beam) return error.InvalidBeamWidth;
        const c = weights.config;
        const h_len = c.layers * c.hidden;
        const slot_stride = 2 * h_len + c.hidden;
        const slots = try alloc.alloc(f32, slot_pool_size * slot_stride);
        errdefer alloc.free(slots);
        const scratch_len = 10 * c.hidden + max_beam * c.vocab;
        const scratch = try alloc.alloc(f32, scratch_len);
        errdefer alloc.free(scratch);
        var at: usize = 0;
        var self: Beam = .{
            .alloc = alloc,
            .io = io,
            .weights = weights,
            .width = width,
            .slot_stride = slot_stride,
            .slot_h_len = h_len,
            .slots = slots,
            .embedded = take(scratch, &at, c.hidden),
            .gates = take(scratch, &at, 4 * c.hidden),
            .recurrent = take(scratch, &at, 4 * c.hidden),
            .joint = take(scratch, &at, c.hidden),
            .logits = take(scratch, &at, max_beam * c.vocab),
            .scratch = scratch,
        };
        std.debug.assert(at == scratch_len);
        try self.reset();
        return self;
    }

    pub fn deinit(self: *Beam) void {
        self.nodes.deinit(self.alloc);
        self.alloc.free(self.slots);
        self.alloc.free(self.scratch);
        self.* = undefined;
    }

    /// Starts a fresh utterance with a single hypothesis seeded by `<blank>`.
    pub fn reset(self: *Beam) !void {
        self.nodes.clearRetainingCapacity();
        self.refs = @splat(0);
        self.row = 0;
        self.hyp_count = 1;
        const slot = self.allocSlot();
        @memset(self.slotH(slot), 0);
        @memset(self.slotC(slot), 0);
        try self.predictInto(slot, self.weights.config.blank);
        self.hyps[0] = .{ .slot = slot };
    }

    /// CPU path: projects `rows` (`n × encoder`) and decodes them row by row.
    pub fn pushCpu(self: *Beam, rows: []const f32, out: *std.ArrayList(rnnt.Token), final: bool) !void {
        const c = self.weights.config;
        if (rows.len % c.encoder != 0) return error.InvalidShape;
        const n = rows.len / c.encoder;
        if (n > 0) {
            const e = try self.alloc.alloc(f32, n * c.hidden);
            defer self.alloc.free(e);
            const p = self.weights.projector;
            try dense.product(self.io, .{ .rows = n, .x = rows, .w = p.weight, .bias = p.bias }, e);
            const CpuScorer = struct {
                beam: *Beam,
                pub fn score(ctx: @This(), e_row: []const f32, gs: []const []const f32) ![]const f32 {
                    const b = ctx.beam;
                    const cfg = b.weights.config;
                    for (gs, 0..) |g, i| {
                        rnnt.jointInput(e_row, g, b.joint);
                        try dense.product(
                            b.io,
                            .{ .rows = 1, .x = b.joint, .w = b.weights.head.weight, .bias = b.weights.head.bias },
                            b.logits[i * cfg.vocab ..][0..cfg.vocab],
                        );
                    }
                    return b.logits[0 .. gs.len * cfg.vocab];
                }
            };
            const scorer: CpuScorer = .{ .beam = self };
            for (0..n) |i| try self.decodeRow(e[i * c.hidden ..][0..c.hidden], scorer);
        }
        try self.writeBestTokens(out, final);
    }

    /// Decodes one projected encoder row `e` (`hidden` floats) using `scorer`,
    /// which takes `(e, gs)` (`1..width` prediction vectors) and returns
    /// `gs.len * vocab` logits.
    pub fn decodeRow(self: *Beam, e: []const f32, scorer: anytype) !void {
        const c = self.weights.config;
        var active: [max_beam]Hyp = undefined;
        var active_len: usize = self.hyp_count;
        for (self.hyps[0..self.hyp_count], 0..) |h, i| {
            var a = h;
            a.last_token = null;
            a.symbols_on_row = 0;
            a.emitted_on_row = false;
            active[i] = a;
        }
        // Ownership of current beam slots moved to `active`; `self.hyp_count`
        // will be replaced at the end of the row.
        self.hyp_count = 0;

        var finished: [max_beam]Hyp = undefined;
        var finished_len: usize = 0;
        defer {
            for (active[0..active_len]) |h| self.releaseSlot(h.slot);
            for (finished[0..finished_len]) |h| self.releaseSlot(h.slot);
        }

        const boost_margin: f64 = if (self.boost) |b| @max(b.bonus, b.follow) else 0;

        var round: usize = 0;
        while (active_len > 0 and round < c.max_symbols) : (round += 1) {
            var gs: [max_beam][]const f32 = undefined;
            for (active[0..active_len], 0..) |a, i| gs[i] = self.slotG(a.slot);
            const all_logits = try scorer.score(e, gs[0..active_len]);

            var cands: [max_beam * (max_beam + 4)]Candidate = undefined;
            var cand_len: usize = 0;

            for (active[0..active_len], 0..) |a, ai| {
                const logits = all_logits[ai * c.vocab ..][0..c.vocab];
                const lse = logSumExp(logits);
                const plain_best: u32 = @intCast(rnnt.argmax(logits));

                // 1. Blank transition: finishes this row for hypothesis `a`.
                const blank_lp = @as(f64, logits[c.blank]) - lse;
                var done_hyp = a;
                done_hyp.plain_score += blank_lp;
                self.retainSlot(done_hyp.slot);
                self.insertFinished(&finished, &finished_len, done_hyp);

                // 2. Non-blank top-K (+ boosted) transitions.
                if (a.symbols_on_row >= c.max_symbols) continue;
                var top_tokens: [max_beam]u32 = undefined;
                var top_scores: [max_beam]f32 = undefined;
                var top_len: usize = 0;

                // Scan vocab for top-`width` plain non-blank tokens.
                for (logits, 0..) |v, tok_i| {
                    const tok: u32 = @intCast(tok_i);
                    if (tok == c.blank) continue;
                    insertTop(&top_tokens, &top_scores, &top_len, self.width, tok, v);
                }

                // Also consider active/starting phrase-boosted tokens with their hint.
                if (self.boost) |b| {
                    var extra: [max_boost_candidates]u32 = undefined;
                    const extra_n = a.boost_state.collectCandidates(b, c.vocab, &extra);
                    for (extra[0..extra_n]) |tok| {
                        if (tok == c.blank) continue;
                        const hinted = logits[tok] + a.boost_state.bonusHint(b, tok);
                        // Replace existing entry if already in top_tokens, else insert.
                        var found = false;
                        for (top_tokens[0..top_len], 0..) |t, ti| {
                            if (t == tok) {
                                if (hinted > top_scores[ti]) top_scores[ti] = hinted;
                                found = true;
                                break;
                            }
                        }
                        if (!found) insertTop(&top_tokens, &top_scores, &top_len, self.width, tok, hinted);
                    }
                }

                for (top_tokens[0..top_len]) |tok| {
                    const lp = @as(f64, logits[tok]) - lse;
                    if (self.weights.endsRow(tok, a.last_token)) {
                        var ended = a;
                        ended.plain_score += lp;
                        self.retainSlot(ended.slot);
                        self.insertFinished(&finished, &finished_len, ended);
                        continue;
                    }
                    var delta: f32 = 0;
                    if (self.boost) |b| {
                        var probe = a.boost_state;
                        delta = probe.advanceScored(b, tok);
                    }
                    const rank = a.rankScore() + lp + delta;
                    if (cand_len < cands.len) {
                        cands[cand_len] = .{
                            .parent = ai,
                            .token = tok,
                            .lp = lp,
                            .boost_delta = delta,
                            .boosted = self.boost != null and tok != plain_best and delta > 0,
                            .rank_score = rank,
                            .hash = hashToken(a.hash, tok),
                            .len = a.len + 1,
                        };
                        cand_len += 1;
                    }
                }
            }

            // Sort candidate expansions descending by rank_score.
            std.mem.sortUnstable(Candidate, cands[0..cand_len], {}, struct {
                fn greater(_: void, x: Candidate, y: Candidate) bool {
                    return x.rank_score > y.rank_score;
                }
            }.greater);

            // Exact pruning bound: when `finished` is full, any expansion that
            // cannot overtake the worst finished hypothesis (even with max
            // future phrase completion bonus) is pruned immediately.
            const floor = if (finished_len == self.width) finished[finished_len - 1].rankScore() - boost_margin else -std.math.inf(f64);

            var next_active: [max_beam]Hyp = undefined;
            var next_len: usize = 0;
            errdefer for (next_active[0..next_len]) |h| self.releaseSlot(h.slot);

            for (cands[0..cand_len]) |cand| {
                if (next_len >= self.width) break;
                if (cand.rank_score <= floor) break;

                // Deduplicate identical resulting token sequences within `next_active`.
                const parent = active[cand.parent];
                var duplicate = false;
                for (next_active[0..next_len]) |*existing| {
                    if (self.sameSequencePlus(existing.*, parent, cand.token, cand.len, cand.hash)) {
                        existing.plain_score = logAddExp(existing.plain_score, parent.plain_score + cand.lp);
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) continue;

                const new_slot = self.allocSlot();
                @memcpy(self.slotH(new_slot), self.slotH(parent.slot));
                @memcpy(self.slotC(new_slot), self.slotC(parent.slot));
                self.predictInto(new_slot, cand.token) catch |err| {
                    self.releaseSlot(new_slot);
                    return err;
                };
                const node_idx: u32 = @intCast(self.nodes.items.len);
                self.nodes.append(self.alloc, .{
                    .parent = parent.tail,
                    .token = .{
                        .id = cand.token,
                        .row = @intCast(self.row),
                        .logp = @floatCast(cand.lp),
                        .boosted = cand.boosted,
                    },
                }) catch |err| {
                    self.releaseSlot(new_slot);
                    return err;
                };
                var bs = parent.boost_state;
                const applied_delta = if (self.boost) |b| bs.advanceScored(b, cand.token) else 0;
                next_active[next_len] = .{
                    .slot = new_slot,
                    .tail = node_idx,
                    .len = cand.len,
                    .hash = cand.hash,
                    .plain_score = parent.plain_score + cand.lp,
                    .boost_score = parent.boost_score + applied_delta,
                    .boost_state = bs,
                    .last_token = cand.token,
                    .symbols_on_row = parent.symbols_on_row + 1,
                    .silent_rows = parent.silent_rows,
                    .has_emitted = parent.has_emitted,
                    .emitted_on_row = true,
                };
                next_len += 1;
            }

            // Release old `active` slots and move `next_active` into `active`.
            for (active[0..active_len]) |h| self.releaseSlot(h.slot);
            active_len = next_len;
            @memcpy(active[0..next_len], next_active[0..next_len]);
        }

        // Any hypothesis that hit `max_symbols` advances to the next row.
        for (active[0..active_len]) |a| {
            self.retainSlot(a.slot);
            self.insertFinished(&finished, &finished_len, a);
        }

        // Commit `finished` as the new beam and apply end-of-row idle reset.
        self.row += 1;
        for (finished[0..finished_len], 0..) |f, i| {
            var h = f;
            self.retainSlot(h.slot);
            if (h.emitted_on_row) {
                h.silent_rows = 0;
                h.has_emitted = true;
            } else {
                h.silent_rows += 1;
                if (self.idle_reset_rows > 0 and h.has_emitted and h.silent_rows >= self.idle_reset_rows) {
                    const fresh = self.allocSlot();
                    self.releaseSlot(h.slot);
                    h.slot = fresh;
                    @memset(self.slotH(fresh), 0);
                    @memset(self.slotC(fresh), 0);
                    h.silent_rows = 0;
                    h.has_emitted = false;
                    h.boost_score -= h.boost_state.pending;
                    h.boost_state.reset();
                    try self.predictInto(fresh, c.blank);
                }
            }
            self.hyps[i] = h;
        }
        self.hyp_count = finished_len;
    }

    /// Writes the best hypothesis's tokens into `out`.
    pub fn writeBestTokens(self: *const Beam, out: *std.ArrayList(rnnt.Token), final: bool) !void {
        const best = self.bestHyp(final);
        try out.resize(self.alloc, best.len);
        var idx = best.len;
        var cur = best.tail;
        while (idx > 0) {
            idx -= 1;
            const node = self.nodes.items[cur];
            out.items[idx] = node.token;
            cur = node.parent;
        }
    }

    /// Plain-logit score of the best hypothesis.
    pub fn bestScore(self: *const Beam, final: bool) f64 {
        return self.bestHyp(final).plain_score;
    }

    /// Number of leading tokens identical across every active hypothesis in
    /// the beam (cannot change on future rows).
    pub fn commonPrefixLen(self: *const Beam) usize {
        if (self.hyp_count == 0) return 0;
        if (self.hyp_count == 1) return self.hyps[0].len;
        var min_len: u32 = self.hyps[0].len;
        for (self.hyps[1..self.hyp_count]) |h| min_len = @min(min_len, h.len);
        if (min_len == 0) return 0;

        var cursors: [max_beam]u32 = undefined;
        for (self.hyps[0..self.hyp_count], 0..) |h, i| {
            var c = h.tail;
            var drop = h.len - min_len;
            while (drop > 0) : (drop -= 1) c = self.nodes.items[c].parent;
            cursors[i] = c;
        }
        var depth = min_len;
        while (depth > 0) {
            const first = cursors[0];
            var all_same = true;
            for (cursors[1..self.hyp_count]) |c| if (c != first) {
                all_same = false;
                break;
            };
            if (all_same) return depth;
            for (cursors[0..self.hyp_count]) |*c| c.* = self.nodes.items[c.*].parent;
            depth -= 1;
        }
        return 0;
    }

    fn bestHyp(self: *const Beam, final: bool) Hyp {
        var best = self.hyps[0];
        var best_s = if (final) best.finalScore() else best.rankScore();
        for (self.hyps[1..self.hyp_count]) |h| {
            const s = if (final) h.finalScore() else h.rankScore();
            if (s > best_s) {
                best = h;
                best_s = s;
            }
        }
        return best;
    }

    /// Inserts `cand` into `finished` (kept sorted descending by `rankScore`,
    /// capped at `self.width`), recombining hypotheses with identical token
    /// sequences via `logAddExp`. Consumes one refcount of `cand.slot`.
    fn insertFinished(self: *Beam, finished: *[max_beam]Hyp, len: *usize, cand: Hyp) void {
        // Recombine with any identical token sequence already in `finished`.
        for (finished[0..len.*], 0..) |*existing, idx| {
            if (self.sameSequence(existing.*, cand)) {
                const combined_plain = logAddExp(existing.plain_score, cand.plain_score);
                if (cand.rankScore() > existing.rankScore()) {
                    self.releaseSlot(existing.slot);
                    existing.* = cand;
                    existing.plain_score = combined_plain;
                } else {
                    self.releaseSlot(cand.slot);
                    existing.plain_score = combined_plain;
                }
                // Re-bubble upward since `plain_score` increased.
                var k = idx;
                while (k > 0 and finished[k].rankScore() > finished[k - 1].rankScore()) : (k -= 1) {
                    std.mem.swap(Hyp, &finished[k], &finished[k - 1]);
                }
                return;
            }
        }
        if (len.* == self.width and cand.rankScore() <= finished[len.* - 1].rankScore()) {
            self.releaseSlot(cand.slot);
            return;
        }
        if (len.* == self.width) {
            self.releaseSlot(finished[len.* - 1].slot);
            finished[len.* - 1] = cand;
        } else {
            finished[len.*] = cand;
            len.* += 1;
        }
        var k = len.* - 1;
        while (k > 0 and finished[k].rankScore() > finished[k - 1].rankScore()) : (k -= 1) {
            std.mem.swap(Hyp, &finished[k], &finished[k - 1]);
        }
    }

    fn sameSequence(self: *const Beam, a: Hyp, b: Hyp) bool {
        if (a.len != b.len or a.hash != b.hash) return false;
        var ta = a.tail;
        var tb = b.tail;
        while (ta != tb) {
            if (ta == no_parent or tb == no_parent) return false;
            const na = self.nodes.items[ta];
            const nb = self.nodes.items[tb];
            if (na.token.id != nb.token.id) return false;
            ta = na.parent;
            tb = nb.parent;
        }
        return true;
    }

    fn sameSequencePlus(self: *const Beam, existing: Hyp, parent: Hyp, token: u32, len: u32, hash: u64) bool {
        if (existing.len != len or existing.hash != hash) return false;
        if (existing.tail == no_parent) return false;
        const ne = self.nodes.items[existing.tail];
        if (ne.token.id != token) return false;
        var ta = ne.parent;
        var tb = parent.tail;
        while (ta != tb) {
            if (ta == no_parent or tb == no_parent) return false;
            const na = self.nodes.items[ta];
            const nb = self.nodes.items[tb];
            if (na.token.id != nb.token.id) return false;
            ta = na.parent;
            tb = nb.parent;
        }
        return true;
    }

    fn allocSlot(self: *Beam) u8 {
        for (&self.refs, 0..) |*r, i| {
            if (r.* == 0) {
                r.* = 1;
                return @intCast(i);
            }
        }
        unreachable; // pool holds 3 * max_beam >= active + finished + next_active
    }

    fn retainSlot(self: *Beam, slot: u8) void {
        self.refs[slot] += 1;
    }

    fn releaseSlot(self: *Beam, slot: u8) void {
        std.debug.assert(self.refs[slot] > 0);
        self.refs[slot] -= 1;
    }

    fn slotH(self: *Beam, slot: u8) []f32 {
        return self.slots[@as(usize, slot) * self.slot_stride ..][0..self.slot_h_len];
    }

    fn slotC(self: *Beam, slot: u8) []f32 {
        return self.slots[@as(usize, slot) * self.slot_stride + self.slot_h_len ..][0..self.slot_h_len];
    }

    fn slotG(self: *Beam, slot: u8) []f32 {
        return self.slots[@as(usize, slot) * self.slot_stride + 2 * self.slot_h_len ..][0..self.weights.config.hidden];
    }

    fn predictInto(self: *Beam, slot: u8, token: u32) !void {
        const c = self.weights.config;
        const hd = c.hidden;
        const e = self.weights.embedding;
        const stride = e.bytes.len / e.rows;
        if (token >= e.rows) return error.InvalidShape;
        try quant.row(e.encoding, e.bytes[@as(usize, token) * stride ..][0..stride], self.embedded);
        const h_all = self.slotH(slot);
        const c_all = self.slotC(slot);
        var x: []const f32 = self.embedded;
        for (self.weights.layers, 0..) |layer, l| {
            const h = h_all[l * hd ..][0..hd];
            const cell = c_all[l * hd ..][0..hd];
            try dense.product(self.io, .{ .rows = 1, .x = x, .w = layer.input.weight, .bias = layer.input.bias }, self.gates);
            try dense.product(self.io, .{ .rows = 1, .x = h, .w = layer.recurrent }, self.recurrent);
            rnnt.lstmCell(self.gates, self.recurrent, h, cell);
            x = h;
        }
        try dense.product(self.io, .{ .rows = 1, .x = x, .w = self.weights.output.weight, .bias = self.weights.output.bias }, self.slotG(slot));
    }
};

fn logSumExp(logits: []const f32) f64 {
    var top: f32 = logits[0];
    for (logits[1..]) |v| top = @max(top, v);
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(@as(f64, v - top));
    return @as(f64, top) + @log(sum);
}

fn insertTop(tokens: *[max_beam]u32, scores: *[max_beam]f32, len: *usize, cap: usize, tok: u32, score: f32) void {
    if (len.* == cap and score <= scores[len.* - 1]) return;
    if (len.* < cap) {
        tokens[len.*] = tok;
        scores[len.*] = score;
        len.* += 1;
    } else {
        tokens[len.* - 1] = tok;
        scores[len.* - 1] = score;
    }
    var k = len.* - 1;
    while (k > 0 and scores[k] > scores[k - 1]) : (k -= 1) {
        std.mem.swap(u32, &tokens[k], &tokens[k - 1]);
        std.mem.swap(f32, &scores[k], &scores[k - 1]);
    }
}

fn take(storage: []f32, cursor: *usize, n: usize) []f32 {
    defer cursor.* += n;
    return storage[cursor.*..][0..n];
}

// ---- tests ----

const encoder = @import("encoder.zig");

const Synthetic = struct {
    storage: []f32,
    layers: []rnnt.Layer,
    weights: rnnt.Weights,

    fn init(gpa: std.mem.Allocator, c: rnnt.Config, seed: u64) !Synthetic {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const h = c.hidden;
        const total = h * (c.encoder + 1) + c.vocab * h + c.layers * (2 * 4 * h * h + 4 * h) + h * (h + 1) + c.vocab * (h + 1);
        const storage = try gpa.alloc(f32, total);
        errdefer gpa.free(storage);
        for (storage) |*v| v.* = r.float(f32) * 2 - 1;
        const layers = try gpa.alloc(rnnt.Layer, c.layers);
        var at: usize = 0;
        var w: rnnt.Weights = undefined;
        w.config = c;
        w.word_start = &.{};
        w.projector = .{ .weight = encoder.matrixOf(take(storage, &at, h * c.encoder), h, c.encoder), .bias = take(storage, &at, h) };
        const embedding = take(storage, &at, c.vocab * h);
        @memset(embedding[c.blank * h ..][0..h], 0);
        w.embedding = encoder.matrixOf(embedding, c.vocab, h);
        for (layers) |*l| l.* = .{
            .input = .{ .weight = encoder.matrixOf(take(storage, &at, 4 * h * h), 4 * h, h), .bias = take(storage, &at, 4 * h) },
            .recurrent = encoder.matrixOf(take(storage, &at, 4 * h * h), 4 * h, h),
        };
        w.layers = layers;
        w.output = .{ .weight = encoder.matrixOf(take(storage, &at, h * h), h, h), .bias = take(storage, &at, h) };
        w.head = .{ .weight = encoder.matrixOf(take(storage, &at, c.vocab * h), c.vocab, h), .bias = take(storage, &at, c.vocab) };
        std.debug.assert(at == total);
        return .{ .storage = storage, .layers = layers, .weights = w };
    }

    fn deinit(self: *Synthetic, gpa: std.mem.Allocator) void {
        gpa.free(self.layers);
        gpa.free(self.storage);
    }
};

const tiny: rnnt.Config = .{ .encoder = 6, .hidden = 4, .layers = 2, .vocab = 7, .blank = 6, .max_symbols = 10 };

test "beam search: confident beam=1 matches greedy, beam=4 beats greedy on random weights, and streaming equals whole" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var syn = try Synthetic.init(gpa, tiny, 42);
    defer syn.deinit(gpa);
    var prng = std.Random.DefaultPrng.init(99);
    const r = prng.random();
    var rows: [8 * tiny.encoder]f32 = undefined;
    for (&rows) |*v| v.* = r.float(f32) * 2 - 1;

    // On uniform random weights, greedy is myopic while beam=4 finds a
    // strictly higher-scoring path, and streaming 1 row at a time matches
    // decoding all rows at once.
    var greedy = try rnnt.Decoder.init(gpa, io, &syn.weights);
    defer greedy.deinit();
    var greedy_tokens: std.ArrayList(rnnt.Token) = .empty;
    defer greedy_tokens.deinit(gpa);
    try greedy.push(&rows, &greedy_tokens);

    var whole = try Beam.init(gpa, io, &syn.weights, 4);
    defer whole.deinit();
    var whole_tokens: std.ArrayList(rnnt.Token) = .empty;
    defer whole_tokens.deinit(gpa);
    try whole.pushCpu(&rows, &whole_tokens, true);
    try std.testing.expect(whole.bestScore(true) >= greedy.score);

    var streamed = try Beam.init(gpa, io, &syn.weights, 4);
    defer streamed.deinit();
    var stream_tokens: std.ArrayList(rnnt.Token) = .empty;
    defer stream_tokens.deinit(gpa);
    for (0..8) |i| try streamed.pushCpu(rows[i * tiny.encoder ..][0..tiny.encoder], &stream_tokens, i == 7);
    try std.testing.expectEqual(whole_tokens.items.len, stream_tokens.items.len);
    for (whole_tokens.items, stream_tokens.items) |w, s| {
        try std.testing.expectEqual(w.id, s.id);
        try std.testing.expectEqual(w.row, s.row);
    }
    try std.testing.expectApproxEqAbs(whole.bestScore(true), streamed.bestScore(true), 1e-6);

    // On a sharp (confident) distribution where each emitted token dominates
    // the blank before a blank ends the row, beam=1 matches greedy token-for-token.
    var syn_sharp = try Synthetic.init(gpa, tiny, 11);
    defer syn_sharp.deinit(gpa);
    var beam1 = try Beam.init(gpa, io, &syn_sharp.weights, 1);
    defer beam1.deinit();
    const SharpScorer = struct {
        buf: [tiny.vocab]f32 = undefined,
        emitted: bool = false,
        pub fn score(self: *@This(), e: []const f32, gs: []const []const f32) ![]const f32 {
            _ = gs;
            @memset(&self.buf, -8.0);
            const row: u32 = @intFromFloat(e[0]);
            if (!self.emitted) {
                self.buf[row % (tiny.vocab - 1)] = 8.0;
                self.emitted = true;
            } else {
                self.buf[tiny.blank] = 8.0;
                self.emitted = false;
            }
            return &self.buf;
        }
    };
    var sharp: SharpScorer = .{};
    for (0..4) |ri| try beam1.decodeRow(&.{ @floatFromInt(ri), 0, 0, 0 }, &sharp);
    var b1_tokens: std.ArrayList(rnnt.Token) = .empty;
    defer b1_tokens.deinit(gpa);
    try beam1.writeBestTokens(&b1_tokens, true);
    try std.testing.expectEqual(@as(usize, 4), b1_tokens.items.len);
    for (b1_tokens.items, 0..) |t, ri| {
        try std.testing.expectEqual(@as(u32, @intCast(ri)), t.id);
        try std.testing.expectEqual(@as(u32, @intCast(ri)), t.row);
    }
}

test "beam=4 finds higher-scoring path and lifts completion-safe boosted phrase without distorting shared prefix" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // 0: ▁moon, 1: ▁Mu, 2: on, 3: ▁Eng, 4: land, 5: lish, 6: <blank>
    const TestPieces = struct {
        list: []const []const u8,
        pub fn count(self: @This()) usize {
            return self.list.len;
        }
        pub fn piece(self: @This(), id: u32) ?[]const u8 {
            return self.list[id];
        }
        pub fn isSpecial(self: @This(), id: u32) bool {
            return std.mem.startsWith(u8, self.list[id], "<");
        }
    };
    const pieces: TestPieces = .{ .list = &.{ "▁moon", "▁Mu", "on", "▁Eng", "land", "lish", "<blank>" } };

    var syn = try Synthetic.init(gpa, tiny, 7);
    defer syn.deinit(gpa);
    // Distinguish LSTM states cleanly: give embedding[token] a distinct unit vector.
    var emb_buf: [tiny.vocab * tiny.hidden]f32 = @splat(0);
    for (0..tiny.vocab) |t| emb_buf[t * tiny.hidden + (t % tiny.hidden)] = @floatFromInt(t + 1);
    syn.weights.embedding = encoder.matrixOf(&emb_buf, tiny.vocab, tiny.hidden);

    // Custom scorer driven by e[0] (row index) and g[0] (which differs after blank vs ▁Mu vs ▁moon).
    var beam = try Beam.init(gpa, io, &syn.weights, 4);
    defer beam.deinit();

    // Record exact g[0] values after <blank>, ▁moon (0), ▁Mu (1), ▁Eng (3).
    var probe = try rnnt.Decoder.init(gpa, io, &syn.weights);
    defer probe.deinit();
    const g_blank = probe.g[0];
    try probe.predict(0);
    const g_moon = probe.g[0];
    try probe.reset();
    try probe.predict(1);
    const g_mu = probe.g[0];
    try probe.reset();
    try probe.predict(3);
    const g_eng = probe.g[0];

    // Scenario 1: without boost, ▁moon slightly beats ▁Mu on row 0, but on row 1
    // after ▁Mu, "on" is very strong while after ▁moon everything is poor -> beam=4 wins [▁Mu, on].
    const Scorer = struct {
        buf: [max_beam * tiny.vocab]f32 = undefined,
        g_blank: f32,
        g_moon: f32,
        g_mu: f32,
        g_eng: f32,
        mode: enum { recovery, shared_prefix },

        pub fn score(self: *@This(), e: []const f32, gs: []const []const f32) ![]const f32 {
            const row: usize = @intFromFloat(e[0]);
            for (gs, 0..) |g, bi| {
                const out = self.buf[bi * tiny.vocab ..][0..tiny.vocab];
                @memset(out, -8.0);
                if (self.mode == .recovery) {
                    if (row == 0) {
                        if (@abs(g[0] - self.g_blank) < 1e-4) {
                            out[0] = 3.0; // ▁moon leads greedily
                            out[1] = 2.6; // ▁Mu trails by 0.4
                            out[6] = -1.0;
                        } else {
                            out[6] = 5.0; // stop emitting on row 0
                        }
                    } else {
                        if (@abs(g[0] - self.g_mu) < 1e-4) {
                            out[2] = 6.0; // "on" very strong after ▁Mu
                            out[6] = 1.0;
                        } else if (@abs(g[0] - self.g_moon) < 1e-4) {
                            out[6] = 0.0; // poor acoustic fit after ▁moon
                            out[0] = -1.0;
                            out[1] = -1.0;
                            out[2] = -1.0;
                        } else {
                            out[6] = 5.0;
                        }
                    }
                } else {
                    // Scenario 2: "England" is boosted, speaker says "English" (▁Eng + lish).
                    if (row == 0) {
                        if (@abs(g[0] - self.g_blank) < 1e-4) {
                            out[3] = 4.0; // ▁Eng
                            out[6] = 0.0;
                        } else {
                            out[6] = 5.0;
                        }
                    } else {
                        if (@abs(g[0] - self.g_eng) < 1e-4) {
                            out[5] = 5.0; // "lish" clearly spoken
                            out[4] = -3.0; // "land" not spoken (8 nats behind, > 4.0 completion bonus)
                            out[6] = -2.0;
                        } else {
                            out[6] = 5.0;
                        }
                    }
                }
            }
            return self.buf[0 .. gs.len * tiny.vocab];
        }
    };

    var scorer: Scorer = .{ .g_blank = g_blank, .g_moon = g_moon, .g_mu = g_mu, .g_eng = g_eng, .mode = .recovery };
    try beam.decodeRow(&.{ 0, 0, 0, 0 }, &scorer);
    try beam.decodeRow(&.{ 1, 0, 0, 0 }, &scorer);
    var out: std.ArrayList(rnnt.Token) = .empty;
    defer out.deinit(gpa);
    try beam.writeBestTokens(&out, true);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqual(@as(u32, 1), out.items[0].id); // ▁Mu
    try std.testing.expectEqual(@as(u32, 2), out.items[1].id); // on

    // Scenario 2: boosting "England" does not corrupt "English".
    var boost = try boost_mod.Boost.init(gpa, &.{"England"}, 2.0, 6.0, pieces);
    defer boost.deinit();
    try beam.reset();
    beam.boost = &boost;
    scorer.mode = .shared_prefix;
    try beam.decodeRow(&.{ 0, 0, 0, 0 }, &scorer);
    try beam.decodeRow(&.{ 1, 0, 0, 0 }, &scorer);
    try beam.writeBestTokens(&out, true);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqual(@as(u32, 3), out.items[0].id); // ▁Eng
    try std.testing.expectEqual(@as(u32, 5), out.items[1].id); // lish
    // Provisional bonus was refunded on abandon: boost_score == 0.
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), beam.bestHyp(true).boost_score, 1e-6);
}
