//! `make test-metal`'s cases for index-selected sparse attention
//! (`kernels/sparse.metal`, the `INDEXED` decode instantiations, and the
//! materialized body's mask), each against the CPU function it stands for,
//! at Qwen4's geometry (indexer 4 heads × 128, blocks of 4, a 512-block
//! budget; attention 16 / 2 heads × 256) and at its tiny model's (2 × 32,
//! a 4-block budget; 4 / 1 × 64, the general decode kernel): block keys,
//! scores, selection on the same scores with planted ties, indexed verify
//! rows, and the masked materialized chunk with its mask.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const cpu = inference.cpu;
const Backend = inference.metal.Backend;
const Buffer = inference.metal.Buffer;

const ratio = 4;
const eps: f32 = 1e-6;
const rope_base: f32 = 1e7;

/// One geometry of the indexer and the attention it selects for.
const Geometry = struct { index_heads: usize, index_width: usize, dims: usize, budget: usize, heads: usize, kv_heads: usize, head_size: usize };
const qwen4: Geometry = .{ .index_heads = 4, .index_width = 128, .dims = 64, .budget = 512, .heads = 16, .kv_heads = 2, .head_size = 256 };
const tiny: Geometry = .{ .index_heads = 2, .index_width = 32, .dims = 16, .budget = 4, .heads = 4, .kv_heads = 1, .head_size = 64 };

/// Complete blocks a query row at cache position `row` scores.
fn completeBlocks(row: usize) usize {
    return (row + 1) / ratio;
}
fn upload(b: *Backend, values: []const f32) !Buffer {
    const buffer = try b.create(@max(4, values.len * 4));
    @memcpy(buffer.floats()[0..values.len], values);
    return buffer;
}
fn uploadWords(b: *Backend, values: []const u32) !Buffer {
    const buffer = try b.create(@max(4, values.len * 4));
    @memcpy(@as([*]u32, @ptrCast(@alignCast(buffer.host)))[0..values.len], values);
    return buffer;
}
fn words(buffer: Buffer) []u32 {
    return @as([*]u32, @ptrCast(@alignCast(buffer.host)))[0 .. buffer.len / 4];
}
fn fill(random: std.Random, values: []f32, scale: f32) void {
    for (values) |*v| v.* = random.floatNorm(f32) * scale;
}

/// Largest |got − want| / max(1, |want|) after checking every element
/// against `bound`.
fn expectNear(name: []const u8, got: []const f32, want: []const f32, bound: f64) !f64 {
    var worst: check_stats.Worst = .{};
    for (got, want, 0..) |g, w, i| {
        const d = @abs(@as(f64, g) - w) / @max(1, @abs(@as(f64, w)));
        worst.observe(d);
        if (!(d <= bound)) {
            std.debug.print("{s}: element {d} got {d} want {d} (bound {e:.1})\n", .{ name, i, g, w, bound });
            return error.MetalMismatch;
        }
    }
    return worst.shown();
}

/// Block keys `first .. first + count` of `blocks` against `cpu.sparse.pool`,
/// the norm, and `cpu.rope.apply` at each block's first row; the blocks
/// before `first` must stay untouched.
fn checkBlockKeys(alloc: std.mem.Allocator, b: *Backend, random: std.Random, g: Geometry, blocks: usize, first: usize) !f64 {
    const w = g.index_width;
    const raw = try alloc.alloc(f32, blocks * ratio * w);
    defer alloc.free(raw);
    fill(random, raw, 2);
    const weight = try alloc.alloc(f32, w);
    defer alloc.free(weight);
    for (weight) |*x| x.* = 0.5 + random.float(f32);
    const raw_buffer = try upload(b, raw);
    defer b.release(raw_buffer) catch {};
    const weight_buffer = try upload(b, weight);
    defer b.release(weight_buffer) catch {};
    const table = try b.create(blocks * ratio * (g.dims / 2) * 8);
    defer b.release(table) catch {};
    try Backend.ropeTable(table, blocks * ratio, g.dims, rope_base, null);
    const out = try b.create(blocks * w * 4);
    defer b.release(out) catch {};
    @memset(out.floats(), 7);
    try b.begin();
    try b.sparseBlockKeys(raw_buffer, weight_buffer, table, out, w, ratio, first, blocks - first, w, w, g.dims, eps);
    try b.commit();
    const want = try alloc.alloc(f32, blocks * w);
    defer alloc.free(want);
    @memset(want[0 .. first * w], 7);
    for (first..blocks) |k| {
        const key = want[k * w ..][0..w];
        try cpu.sparse.pool(raw[k * ratio * w ..][0 .. ratio * w], ratio, key);
        try cpu.rmsNorm(key, key, eps);
        for (key, weight) |*x, s| x.* *= s;
        try cpu.rope.apply(key, key, .{ .dimensions = g.dims, .base = rope_base, .position = @intCast(k * ratio) });
    }
    return expectNear("block keys", out.floats(), want, 2e-5);
}

/// Compact block keys from a 16-row ring + chunk (starting mid-block across
/// ring wraparound) and compact block scores at F32, F16, and FP8 E4M3FN,
/// verified against `cpu.sparse.pool` + norm + RoPE + precision rounding and
/// `cpu.sparse.scores` over the rounded block keys.
fn checkCompactIndex(alloc: std.mem.Allocator, b: *Backend, random: std.Random, g: Geometry) !f64 {
    const w = g.index_width;
    const ring_rows: usize = 16;
    const total_rows: usize = 135; // 33 complete blocks + 3 trailing
    const blocks = total_rows / ratio;
    const raw = try alloc.alloc(f32, total_rows * w);
    defer alloc.free(raw);
    fill(random, raw, 2);
    const weight = try alloc.alloc(f32, w);
    defer alloc.free(weight);
    for (weight) |*x| x.* = 0.5 + random.float(f32);
    const weight_buf = try upload(b, weight);
    defer b.release(weight_buf) catch {};
    const table = try b.create(total_rows * (g.dims / 2) * 8);
    defer b.release(table) catch {};
    try Backend.ropeTable(table, total_rows, g.dims, rope_base, null);
    const ring = try b.create(ring_rows * w * 4);
    defer b.release(ring) catch {};
    const chunk_buf = try b.create(64 * w * 4);
    defer b.release(chunk_buf) catch {};

    // Compute exact F32 reference block keys on CPU.
    const want_f32 = try alloc.alloc(f32, blocks * w);
    defer alloc.free(want_f32);
    for (0..blocks) |k| {
        const key = want_f32[k * w ..][0..w];
        try cpu.sparse.pool(raw[k * ratio * w ..][0 .. ratio * w], ratio, key);
        try cpu.rmsNorm(key, key, eps);
        for (key, weight) |*x, s| x.* *= s;
        try cpu.rope.apply(key, key, .{ .dimensions = g.dims, .base = rope_base, .position = @intCast(k * ratio) });
    }

    const q_rows: usize = 7;
    const qw = g.index_heads * w;
    const queries = try alloc.alloc(f32, q_rows * qw);
    defer alloc.free(queries);
    fill(random, queries, 1);
    const q_buf = try upload(b, queries);
    defer b.release(q_buf) catch {};
    const scores_buf = try b.create(q_rows * blocks * 4);
    defer b.release(scores_buf) catch {};
    const want_scores = try alloc.alloc(f32, blocks);
    defer alloc.free(want_scores);
    const rounded_keys = try alloc.alloc(f32, blocks * w);
    defer alloc.free(rounded_keys);

    // Feed rows in uneven chunks that start and end mid-block and wrap ring_rows.
    const chunks = [_]usize{ 1, 2, 1, 3, 25, 1, 1, 5, 64, 32 };
    var worst: f64 = 0;
    for ([_]inference.session.Precision{ .f32, .f16, .fp8_e4m3 }) |prec| {
        @memset(ring.floats(), std.math.nan(f32));
        const out_buf = try b.create(blocks * prec.bytes(w));
        defer b.release(out_buf) catch {};
        var pos: usize = 0;
        for (chunks) |cnt| {
            @memcpy(chunk_buf.floats()[0 .. cnt * w], raw[pos * w ..][0 .. cnt * w]);
            const before = pos / ratio;
            const after = (pos + cnt) / ratio;
            try b.begin();
            if (after > before) {
                try b.sparseBlockKeysCompact(ring, chunk_buf, weight_buf, table, out_buf, w, ratio, before, after - before, pos, cnt, ring_rows, w, w, g.dims, eps, prec);
            }
            try b.sparseRingWrite(chunk_buf, ring, w, pos, cnt, ring_rows, 8, w);
            try b.commit();
            pos += cnt;
        }
        std.debug.assert(pos == total_rows);

        // Decode GPU block keys on CPU to check exact match + score oracle.
        switch (prec) {
            .f32 => {
                worst = @max(worst, try expectNear("compact block keys f32", out_buf.floats()[0 .. blocks * w], want_f32, 2e-5));
                @memcpy(rounded_keys, out_buf.floats()[0 .. blocks * w]);
            },
            .f16 => {
                const hs = @as([*]const f16, @ptrCast(@alignCast(out_buf.host)))[0 .. blocks * w];
                for (hs, rounded_keys, want_f32) |h, *r, wf| {
                    r.* = h;
                    const want_h: f32 = @as(f16, @floatCast(wf));
                    if (@abs(r.* - want_h) > @max(@as(f32, 2e-3), @abs(want_h) * 2e-3)) return error.MetalMismatch;
                }
            },
            .fp8_e4m3 => {
                try inference.quant.fp8E4m3Row(out_buf.host[0 .. blocks * w], rounded_keys);
                for (rounded_keys, want_f32) |r, wf| {
                    const want_f8 = inference.quant.fp8E4m3Decode(inference.quant_encode.fp8E4m3Encode(wf));
                    if (@abs(r - want_f8) > @max(@as(f32, 0.25), @abs(want_f8) * 0.15)) return error.MetalMismatch;
                }
            },
            .q8_0 => unreachable,
        }

        const scale = 1 / @sqrt(@as(f32, @floatFromInt(w)));
        try b.begin();
        try b.sparseScoresPrecision(q_buf, out_buf, scores_buf, g.index_heads, w, q_rows, blocks, qw, w, blocks, scale, prec);
        try b.commit();
        for (0..q_rows) |r| {
            try cpu.sparse.scores(queries[r * qw ..][0..qw], g.index_heads, rounded_keys, want_scores);
            worst = @max(worst, try expectNear("compact block scores", scores_buf.floats()[r * blocks ..][0..blocks], want_scores, 1e-5));
        }
    }
    return worst;
}

/// `rows` query rows against `blocks` keys vs `cpu.sparse.scores`.
fn checkScores(alloc: std.mem.Allocator, b: *Backend, random: std.Random, g: Geometry, rows: usize, blocks: usize) !f64 {
    const qw = g.index_heads * g.index_width;
    const queries = try alloc.alloc(f32, rows * qw);
    defer alloc.free(queries);
    fill(random, queries, 1);
    const keys = try alloc.alloc(f32, blocks * g.index_width);
    defer alloc.free(keys);
    fill(random, keys, 1);
    const q = try upload(b, queries);
    defer b.release(q) catch {};
    const k = try upload(b, keys);
    defer b.release(k) catch {};
    const stride = blocks + 3;
    const out = try b.create(rows * stride * 4);
    defer b.release(out) catch {};
    @memset(out.floats(), std.math.nan(f32));
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(g.index_width)));
    try b.begin();
    try b.sparseScores(q, k, out, g.index_heads, g.index_width, rows, blocks, qw, g.index_width, stride, scale);
    try b.commit();
    const want = try alloc.alloc(f32, blocks);
    defer alloc.free(want);
    var worst: f64 = 0;
    for (0..rows) |r| {
        try cpu.sparse.scores(queries[r * qw ..][0..qw], g.index_heads, keys, want);
        worst = @max(worst, try expectNear("block scores", out.floats()[r * stride ..][0..blocks], want, 1e-5));
    }
    return worst;
}

/// Selection over CPU-made scores: rows `position .. position + rows`,
/// with planted exact ties (many zeros, as the ReLU gives, and a band of
/// equal scores at the cut), against `cpu.sparse.select` exactly.
fn checkSelect(alloc: std.mem.Allocator, b: *Backend, random: std.Random, budget: usize, position: usize, rows: usize, tie_band: bool) !void {
    const blocks = completeBlocks(position + rows - 1);
    const stride = blocks + 1;
    const scores = try alloc.alloc(f32, rows * stride);
    defer alloc.free(scores);
    for (scores) |*s| s.* = switch (random.uintLessThan(u8, 4)) {
        0 => 0,
        1 => if (tie_band) 0.25 else random.float(f32),
        else => random.float(f32) * 2,
    };
    // A negative zero orders as zero; it never comes out of a ReLU sum, but
    // the kernel must not split the tie.
    if (scores.len > 3) scores[3] = -0.0;
    const s = try upload(b, scores);
    defer b.release(s) catch {};
    const lists = try b.create(rows * budget * 4);
    defer b.release(lists) catch {};
    @memset(words(lists), 0xffff_ffff);
    try b.begin();
    try b.sparseSelect(s, lists, position, rows, ratio, budget, stride, budget);
    try b.commit();
    const want = try alloc.alloc(u32, budget);
    defer alloc.free(want);
    const order = try alloc.alloc(u32, blocks);
    defer alloc.free(order);
    for (0..rows) |r| {
        const complete = completeBlocks(position + r);
        const kept = try cpu.sparse.select(scores[r * stride ..][0..complete], budget, want, order[0..complete]);
        const got = words(lists)[r * budget ..][0..kept];
        if (!std.mem.eql(u32, got, want[0..kept])) {
            for (got, want[0..kept], 0..) |x, y, i| if (x != y) {
                std.debug.print("selection: position {d}, row {d}, entry {d}: got block {d}, want {d}\n", .{ position, r, i, x, y });
                break;
            };
            return error.MetalMismatch;
        }
    }
}

/// Random ascending lists of `budget` blocks per row among its complete
/// blocks (the identity while they fit).
fn randomLists(alloc: std.mem.Allocator, random: std.Random, budget: usize, position: usize, rows: usize) ![]u32 {
    const lists = try alloc.alloc(u32, rows * budget);
    @memset(lists, 0);
    for (0..rows) |r| {
        const complete = completeBlocks(position + r);
        const list = lists[r * budget ..][0..budget];
        if (complete <= budget) {
            for (list[0..complete], 0..) |*x, i| x.* = @intCast(i);
            continue;
        }
        // Reservoir-free: take each block with the remaining odds.
        var need = budget;
        var at: usize = 0;
        for (0..complete) |k| {
            if (random.uintLessThan(usize, complete - k) < need) {
                list[at] = @intCast(k);
                at += 1;
                need -= 1;
            }
        }
    }
    return lists;
}

/// Rows `position + r`'s selected cache rows in ascending order, as the CPU
/// runtime's `gatherSelected`: the listed blocks', then the partial block's.
fn selectedRows(out: []u32, list: []const u32, budget: usize, n: usize) []u32 {
    const complete = n / ratio;
    if (complete <= budget) {
        for (out[0..n], 0..) |*x, i| x.* = @intCast(i);
        return out[0..n];
    }
    var at: usize = 0;
    for (list) |blk| for (0..ratio) |i| {
        out[at] = @intCast(blk * ratio + i);
        at += 1;
    };
    for (complete * ratio..n) |row| {
        out[at] = @intCast(row);
        at += 1;
    }
    return out[0..at];
}

/// Indexed attention over `count` rows at `position` (the verify split pass,
/// or with `materialized` the masked chunk body and its mask) against
/// `cpu.attention.apply` over each row's gathered rows; lossy caches compare
/// against the rounded operands.
fn checkIndexed(alloc: std.mem.Allocator, b: *Backend, random: std.Random, g: Geometry, position: usize, count: usize, precision: inference.session.Precision, materialized: bool) !f64 {
    const total = position + count;
    const kw = g.kv_heads * g.head_size;
    const qw = g.heads * g.head_size;
    const padded = Backend.attentionChunkRows(count);
    const keys32 = try alloc.alloc(f32, total * kw);
    defer alloc.free(keys32);
    const values32 = try alloc.alloc(f32, total * kw);
    defer alloc.free(values32);
    fill(random, keys32, 0.5);
    fill(random, values32, 0.5);
    switch (precision) {
        .f32 => {},
        .f16 => for ([_][]f32{ keys32, values32 }) |xs| for (xs) |*x| {
            x.* = @as(f16, @floatCast(x.*));
        },
        .fp8_e4m3 => for ([_][]f32{ keys32, values32 }) |xs| for (xs) |*x| {
            x.* = inference.quant.fp8E4m3Decode(inference.quant_encode.fp8E4m3Encode(x.*));
        },
        .q8_0 => unreachable,
    }
    const queries = try alloc.alloc(f32, padded * qw);
    defer alloc.free(queries);
    fill(random, queries, 0.5);
    const keys = try b.create(total * precision.bytes(kw));
    defer b.release(keys) catch {};
    const values = try b.create(total * precision.bytes(kw));
    defer b.release(values) catch {};
    switch (precision) {
        .f16 => {
            for ([_]struct { dst: Buffer, src: []const f32 }{ .{ .dst = keys, .src = keys32 }, .{ .dst = values, .src = values32 } }) |pair| {
                const halves = @as([*]f16, @ptrCast(@alignCast(pair.dst.host)))[0 .. total * kw];
                for (halves, pair.src) |*h, x| h.* = @floatCast(x);
            }
        },
        .fp8_e4m3 => {
            try inference.quant_encode.fp8E4m3Row(keys32, keys.host[0 .. total * kw]);
            try inference.quant_encode.fp8E4m3Row(values32, values.host[0 .. total * kw]);
        },
        .f32 => {
            @memcpy(keys.floats()[0 .. total * kw], keys32);
            @memcpy(values.floats()[0 .. total * kw], values32);
        },
        .q8_0 => unreachable,
    }
    const q = try upload(b, queries);
    defer b.release(q) catch {};
    const lists_host = try randomLists(alloc, random, g.budget, position, count);
    defer alloc.free(lists_host);
    const lists = try uploadWords(b, lists_host);
    defer b.release(lists) catch {};
    const out = try b.create(padded * qw * 4);
    defer b.release(out) catch {};
    @memset(out.floats(), std.math.nan(f32));
    const shape: Backend.AttentionChunkShape = .{ .query_heads = g.heads, .kv_heads = g.kv_heads, .key_width = g.head_size, .value_width = g.head_size, .position = position, .count = count, .q_stride = qw, .out_stride = qw, .scale = 1 / @sqrt(@as(f32, @floatFromInt(g.head_size))), .precision = precision };
    if (materialized) {
        const stride = Backend.sparseMaskWords(total, ratio) + 1;
        const mask = try b.create(count * stride * 4);
        defer b.release(mask) catch {};
        @memset(words(mask), 0xdead_beef);
        const scratch = try b.create(Backend.attentionStripScratch(g.heads, count, total));
        defer b.release(scratch) catch {};
        var masked = shape;
        masked.mask = .{ .words = mask, .stride = stride, .block = ratio };
        try b.begin();
        try b.sparseMask(lists, mask, position, count, ratio, g.budget, g.budget, stride);
        try b.attentionChunkMaterialized(keys, values, q, out, scratch, masked);
        try b.commit();
        // The mask's bits are exactly each row's selected blocks.
        for (0..count) |r| {
            const n = position + r + 1;
            const row_words = words(mask)[r * stride ..][0..stride];
            const complete = n / ratio;
            for (0..stride * 32) |blk| {
                const set = (row_words[blk / 32] >> @intCast(blk % 32)) & 1 != 0;
                const want = if (complete <= g.budget) blk < @divCeil(n, ratio) else (blk == complete and n % ratio != 0) or std.mem.indexOfScalar(u32, lists_host[r * g.budget ..][0..g.budget], @intCast(blk)) != null;
                if (set != want) {
                    std.debug.print("block mask: position {d}, row {d}, block {d}: got {}, want {}\n", .{ position, r, blk, set, want });
                    return error.MetalMismatch;
                }
            }
        }
    } else {
        const partials = try b.create(Backend.attentionVerifyPartials(count, g.heads, g.head_size) * 4);
        defer b.release(partials) catch {};
        var indexed = shape;
        indexed.index = .{ .blocks = lists, .block = ratio, .budget = g.budget };
        try b.begin();
        try b.attentionVerify(keys, values, q, partials, out, indexed);
        try b.commit();
    }
    const most = g.budget * ratio + ratio;
    const rows = try alloc.alloc(u32, @max(total, most));
    defer alloc.free(rows);
    const gathered_keys = try alloc.alloc(f32, rows.len * kw);
    defer alloc.free(gathered_keys);
    const gathered_values = try alloc.alloc(f32, rows.len * kw);
    defer alloc.free(gathered_values);
    const scratch = try alloc.alloc(f64, rows.len);
    defer alloc.free(scratch);
    const want = try alloc.alloc(f32, qw);
    defer alloc.free(want);
    var worst: f64 = 0;
    for (0..count) |r| {
        const chosen = selectedRows(rows, lists_host[r * g.budget ..][0..g.budget], g.budget, position + r + 1);
        for (chosen, 0..) |row, i| {
            @memcpy(gathered_keys[i * kw ..][0..kw], keys32[row * kw ..][0..kw]);
            @memcpy(gathered_values[i * kw ..][0..kw], values32[row * kw ..][0..kw]);
        }
        const n = chosen.len;
        try cpu.attention.apply(.{ .query_heads = g.heads, .kv_heads = g.kv_heads, .key_width = g.head_size, .value_width = g.head_size, .tokens = n, .visible_tokens = n, .scale = shape.scale, .queries = queries[r * qw ..][0..qw], .keys = gathered_keys[0 .. n * kw], .values = gathered_values[0 .. n * kw] }, want, scratch[0..n]);
        worst = @max(worst, expectNear(if (materialized) "masked materialized attention" else "indexed verify attention", out.floats()[r * qw ..][0..qw], want, 1e-5) catch |err| {
            std.debug.print("  heads {d}, precision {s}, position {d}, count {d}, row {d}\n", .{ g.heads, @tagName(precision), position, count, r });
            return err;
        });
    }
    return worst;
}

pub fn check(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x5ba7);
    const random = prng.random();
    var keys: f64 = 0;
    for ([_]Geometry{ qwen4, tiny }) |g| {
        keys = @max(keys, try checkBlockKeys(alloc, b, random, g, 700, 0));
        keys = @max(keys, try checkBlockKeys(alloc, b, random, g, 700, 661));
    }
    keys = @max(keys, try checkBlockKeys(alloc, b, random, qwen4, 16384, 16000));
    keys = @max(keys, try checkCompactIndex(alloc, b, random, qwen4));
    keys = @max(keys, try checkCompactIndex(alloc, b, random, tiny));
    var scores: f64 = 0;
    for ([_]struct { g: Geometry, rows: usize, blocks: usize }{ .{ .g = qwen4, .rows = 1, .blocks = 662 }, .{ .g = qwen4, .rows = 37, .blocks = 700 }, .{ .g = qwen4, .rows = 1, .blocks = 16384 }, .{ .g = tiny, .rows = 9, .blocks = 23 } }) |case|
        scores = @max(scores, try checkScores(alloc, b, random, case.g, case.rows, case.blocks));
    // Rows crossing the budget (the identity below it), a deep row, and the
    // tiny budget; each with and without a tie band at the cut.
    for ([_]bool{ false, true }) |band| {
        try checkSelect(alloc, b, random, 512, 2040, 16, band);
        try checkSelect(alloc, b, random, 512, 2647, 1, band);
        try checkSelect(alloc, b, random, 512, 65535, 1, band);
        try checkSelect(alloc, b, random, 512, 40000, 5, band);
        try checkSelect(alloc, b, random, 4, 14, 30, band);
    }
    var verify: f64 = 0;
    var chunk: f64 = 0;
    for ([_]inference.session.Precision{ .f32, .f16, .fp8_e4m3 }) |precision| {
        for ([_]struct { position: usize, count: usize }{ .{ .position = 2045, .count = 8 }, .{ .position = 2647, .count = 1 }, .{ .position = 9000, .count = 16 }, .{ .position = 2051, .count = 3 } }) |case|
            verify = @max(verify, try checkIndexed(alloc, b, random, qwen4, case.position, case.count, precision, false));
        for ([_]struct { position: usize, count: usize }{ .{ .position = 15, .count = 1 }, .{ .position = 14, .count = 7 }, .{ .position = 40, .count = 16 } }) |case|
            verify = @max(verify, try checkIndexed(alloc, b, random, tiny, case.position, case.count, precision, false));
        if (precision != .fp8_e4m3) {
            chunk = @max(chunk, try checkIndexed(alloc, b, random, qwen4, 2600, 40, precision, true));
            chunk = @max(chunk, try checkIndexed(alloc, b, random, qwen4, 2030, 70, precision, true));
            chunk = @max(chunk, try checkIndexed(alloc, b, random, tiny, 10, 37, precision, true));
        }
    }
    std.debug.print("sparse attention vs cpu.sparse and the gathered CPU attention, Qwen4 (indexer 4 × 128, 512 blocks; 16 / 2 × 256) and tiny (2 × 32, 4 blocks; 4 / 1 × 64) geometry: block keys within {e:.3}, scores {e:.3}, selection exact with ties, indexed verify (1-16 rows, F32/F16/FP8) {e:.3}, masked materialized chunk and its mask {e:.3}\n", .{ keys, scores, verify, chunk });
}
