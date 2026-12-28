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

/// `nu_sparse_blend_query`: linear blend of two F32 query vectors.
fn checkBlendQuery(alloc: std.mem.Allocator, b: *Backend, random: std.Random, count: usize, alpha: f32) !f64 {
    const a_host = try alloc.alloc(f32, count);
    defer alloc.free(a_host);
    const b_host = try alloc.alloc(f32, count);
    defer alloc.free(b_host);
    fill(random, a_host, 1);
    fill(random, b_host, 1);
    const a_buf = try upload(b, a_host);
    defer b.release(a_buf) catch {};
    const b_buf = try upload(b, b_host);
    defer b.release(b_buf) catch {};
    const out = try b.create(count * 4);
    defer b.release(out) catch {};
    try b.begin();
    try b.sparseBlendQuery(a_buf, b_buf, out, count, alpha);
    try b.commit();
    const want = try alloc.alloc(f32, count);
    defer alloc.free(want);
    for (want, a_host, b_host) |*w, x, y| w.* = alpha * x + (1.0 - alpha) * y;
    return expectNear("sparse blend query", out.floats()[0..count], want, 1e-6);
}

/// `nu_sparse_scores_cached_{f32,h,fp8}`: additive bonus for resident blocks
/// (`resident_only = false`) and `-inf` masking for non-resident blocks
/// (`resident_only = true`) across F32, F16, and FP8 E4M3FN block keys.
fn checkScoresCached(alloc: std.mem.Allocator, b: *Backend, random: std.Random, g: Geometry, rows: usize, blocks: usize) !f64 {
    const qw = g.index_heads * g.index_width;
    const queries = try alloc.alloc(f32, rows * qw);
    defer alloc.free(queries);
    fill(random, queries, 1);
    const raw_keys = try alloc.alloc(f32, blocks * g.index_width);
    defer alloc.free(raw_keys);
    fill(random, raw_keys, 1);
    const slots = try alloc.alloc(u32, blocks);
    defer alloc.free(slots);
    for (slots, 0..) |*s, idx| s.* = if (random.boolean()) @intCast(idx) else std.math.maxInt(u32);

    const q_buf = try upload(b, queries);
    defer b.release(q_buf) catch {};
    const slot_buf = try uploadWords(b, slots);
    defer b.release(slot_buf) catch {};
    const stride = blocks + 5;
    const out = try b.create(rows * stride * 4);
    defer b.release(out) catch {};
    const rounded_keys = try alloc.alloc(f32, blocks * g.index_width);
    defer alloc.free(rounded_keys);
    const want = try alloc.alloc(f32, blocks);
    defer alloc.free(want);
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(g.index_width)));

    var worst: f64 = 0;
    for ([_]inference.session.Precision{ .f32, .f16, .fp8_e4m3 }) |prec| {
        const k_buf = try b.create(blocks * prec.bytes(g.index_width));
        defer b.release(k_buf) catch {};
        switch (prec) {
            .f32 => {
                @memcpy(k_buf.floats()[0 .. blocks * g.index_width], raw_keys);
                @memcpy(rounded_keys, raw_keys);
            },
            .f16 => {
                const hs = @as([*]f16, @ptrCast(@alignCast(k_buf.host)))[0 .. blocks * g.index_width];
                for (hs, rounded_keys, raw_keys) |*h, *r, x| {
                    h.* = @floatCast(x);
                    r.* = h.*;
                }
            },
            .fp8_e4m3 => {
                try inference.quant_encode.fp8E4m3Row(raw_keys, k_buf.host[0 .. blocks * g.index_width]);
                try inference.quant.fp8E4m3Row(k_buf.host[0 .. blocks * g.index_width], rounded_keys);
            },
            .q8_0 => unreachable,
        }
        for ([_]bool{ false, true }) |resident_only| {
            const bonus: f32 = if (resident_only) 0.0 else 1.75;
            @memset(out.floats(), std.math.nan(f32));
            try b.begin();
            try b.sparseScoresCached(q_buf, k_buf, out, slot_buf, g.index_heads, g.index_width, rows, blocks, qw, g.index_width, stride, scale, bonus, resident_only, prec);
            try b.commit();
            for (0..rows) |r| {
                try cpu.sparse.scores(queries[r * qw ..][0..qw], g.index_heads, rounded_keys, want);
                const got = out.floats()[r * stride ..][0..blocks];
                for (got, want, slots, 0..) |gv, wv, slot, blk| {
                    const resident = slot != std.math.maxInt(u32);
                    if (resident_only and !resident) {
                        if (gv != -std.math.inf(f32)) {
                            std.debug.print("cached scores resident_only: row {d} block {d} got {d}, want -inf\n", .{ r, blk, gv });
                            return error.MetalMismatch;
                        }
                    } else {
                        const expected = wv + if (!resident_only and resident) bonus else @as(f32, 0.0);
                        const d = @abs(@as(f64, gv) - expected) / @max(1, @abs(@as(f64, expected)));
                        worst = @max(worst, d);
                        if (!(d <= 1e-5)) {
                            std.debug.print("cached scores ({s}, resident_only={}): row {d} block {d} got {d}, want {d}\n", .{ @tagName(prec), resident_only, r, blk, gv, expected });
                            return error.MetalMismatch;
                        }
                    }
                }
            }
        }
    }
    return worst;
}

/// Encodes one F32 row into a packed paged KV page at `row_in_page` (`0..ratio-1`
/// for K, `ratio..2*ratio-1` for V).
fn packPagedRow(prec: inference.session.Precision, src: []const f32, page: []u8, row_in_page: usize, kw: usize) void {
    switch (prec) {
        .f32 => @memcpy(std.mem.bytesAsSlice(f32, page)[row_in_page * kw ..][0..kw], src[0..kw]),
        .f16 => {
            const dst = std.mem.bytesAsSlice(f16, page)[row_in_page * kw ..][0..kw];
            for (dst, src[0..kw]) |*d, x| d.* = @floatCast(x);
        },
        .fp8_e4m3 => {
            const dst = page[row_in_page * kw ..][0..kw];
            for (dst, src[0..kw]) |*d, x| d.* = inference.quant_encode.fp8E4m3Encode(x);
        },
        .q8_0 => unreachable,
    }
}

/// `nu_paged_tail_promote`, `nu_paged_kv_write`, and `nu_attention_paged` +
/// `nu_attention_merge` over a shuffled physical `slot_table`, compared against
/// `cpu.attention.apply` over the rounded operands for both single-row decode
/// and mid-block multi-row prefill chunks.
fn checkPagedAttention(alloc: std.mem.Allocator, b: *Backend, random: std.Random, g: Geometry, position: usize, count: usize, precision: inference.session.Precision) !f64 {
    const total = position + count;
    const before = position / ratio;
    const after = total / ratio;
    const kw = g.kv_heads * g.head_size;
    const qw = g.heads * g.head_size;
    const elem: usize = switch (precision) {
        .f32 => 4,
        .f16 => 2,
        .fp8_e4m3 => 1,
        .q8_0 => unreachable,
    };
    const page_bytes = 2 * ratio * kw * elem;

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

    const lists_host = try randomLists(alloc, random, g.budget, position, count);
    defer alloc.free(lists_host);

    // Map every block needed by any row or written by the chunk into shuffled physical slots.
    const max_blocks = @max(1, after + 1);
    const slot_table_host = try alloc.alloc(u32, max_blocks);
    defer alloc.free(slot_table_host);
    @memset(slot_table_host, std.math.maxInt(u32));
    var needed: std.ArrayList(u32) = .empty;
    defer needed.deinit(alloc);
    for (before..after) |blk| {
        if (slot_table_host[blk] == std.math.maxInt(u32)) {
            slot_table_host[blk] = 0;
            try needed.append(alloc, @intCast(blk));
        }
    }
    for (0..count) |r| {
        const n = position + r + 1;
        const comp = n / ratio;
        if (comp <= g.budget) {
            for (0..comp) |blk| if (slot_table_host[blk] == std.math.maxInt(u32)) {
                slot_table_host[blk] = 0;
                try needed.append(alloc, @intCast(blk));
            };
        } else {
            for (lists_host[r * g.budget ..][0..g.budget]) |blk| if (slot_table_host[blk] == std.math.maxInt(u32)) {
                slot_table_host[blk] = 0;
                try needed.append(alloc, blk);
            };
        }
        if (n % ratio != 0 and comp < after and slot_table_host[comp] == std.math.maxInt(u32)) {
            slot_table_host[comp] = 0;
            try needed.append(alloc, @intCast(comp));
        }
    }
    // Shuffle physical slot assignments across `needed.items.len + 3` slots (leaving gaps).
    const slot_count = @max(1, needed.items.len + 3);
    const perm = try alloc.alloc(u32, slot_count);
    defer alloc.free(perm);
    for (perm, 0..) |*p, i| p.* = @intCast(i);
    random.shuffle(u32, perm);
    for (needed.items, 0..) |blk, i| slot_table_host[blk] = perm[i];

    const pool_buf = try b.create(slot_count * page_bytes);
    defer b.release(pool_buf) catch {};
    @memset(pool_buf.host[0..pool_buf.len], 0x7f); // poison unused slots
    const tail_buf = try b.create(page_bytes);
    defer b.release(tail_buf) catch {};
    @memset(tail_buf.host[0..tail_buf.len], 0x7f);

    // Pre-populate already-complete blocks `< before` and pre-existing partial tail rows.
    for (needed.items) |blk| {
        if (blk >= before) continue;
        const page = pool_buf.host[@as(usize, slot_table_host[blk]) * page_bytes ..][0..page_bytes];
        for (0..ratio) |in_blk| {
            const row = @as(usize, blk) * ratio + in_blk;
            packPagedRow(precision, keys32[row * kw ..][0..kw], page, in_blk, kw);
            packPagedRow(precision, values32[row * kw ..][0..kw], page, ratio + in_blk, kw);
        }
    }
    const init_tail = position % ratio;
    for (0..init_tail) |in_blk| {
        const row = before * ratio + in_blk;
        packPagedRow(precision, keys32[row * kw ..][0..kw], tail_buf.host[0..page_bytes], in_blk, kw);
        packPagedRow(precision, values32[row * kw ..][0..kw], tail_buf.host[0..page_bytes], ratio + in_blk, kw);
    }

    const k_new = try upload(b, keys32[position * kw ..][0 .. count * kw]);
    defer b.release(k_new) catch {};
    const v_new = try upload(b, values32[position * kw ..][0 .. count * kw]);
    defer b.release(v_new) catch {};
    const queries = try alloc.alloc(f32, count * qw);
    defer alloc.free(queries);
    fill(random, queries, 0.5);
    const q_buf = try upload(b, queries);
    defer b.release(q_buf) catch {};
    const lists_buf = try uploadWords(b, lists_host);
    defer b.release(lists_buf) catch {};
    const slot_buf = try uploadWords(b, slot_table_host);
    defer b.release(slot_buf) catch {};
    const partials = try b.create(Backend.attentionVerifyPartials(count, g.heads, g.head_size) * 4);
    defer b.release(partials) catch {};
    const out = try b.create(count * qw * 4);
    defer b.release(out) catch {};
    @memset(out.floats(), std.math.nan(f32));

    const scale = 1 / @sqrt(@as(f32, @floatFromInt(g.head_size)));
    try b.begin();
    if (init_tail > 0 and after > before) {
        try b.pagedTailPromote(tail_buf, pool_buf, slot_buf, init_tail, kw, ratio, before, precision);
    }
    try b.pagedKvWrite(k_new, v_new, pool_buf, tail_buf, slot_buf, position, count, kw, ratio, precision);
    try b.attentionPaged(pool_buf, tail_buf, q_buf, partials, out, lists_buf, slot_buf, .{
        .query_heads = g.heads,
        .kv_heads = g.kv_heads,
        .head_size = g.head_size,
        .position = position,
        .count = count,
        .q_stride = qw,
        .out_stride = qw,
        .scale = scale,
        .block_size = ratio,
        .budget = g.budget,
        .complete_total = after,
        .precision = precision,
    });
    try b.commit();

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
        try cpu.attention.apply(.{
            .query_heads = g.heads,
            .kv_heads = g.kv_heads,
            .key_width = g.head_size,
            .value_width = g.head_size,
            .tokens = n,
            .visible_tokens = n,
            .scale = scale,
            .queries = queries[r * qw ..][0..qw],
            .keys = gathered_keys[0 .. n * kw],
            .values = gathered_values[0 .. n * kw],
        }, want, scratch[0..n]);
        worst = @max(worst, expectNear("paged attention", out.floats()[r * qw ..][0..qw], want, 1e-5) catch |err| {
            std.debug.print("  paged heads {d}, precision {s}, position {d}, count {d}, row {d}\n", .{ g.heads, @tagName(precision), position, count, r });
            return err;
        });
    }
    return worst;
}

/// Verifies Inkling 2 `pagedBlockMinMax` + `inklingBlockScoresCached` (both
/// few-row `rows <= 4` and tiled `rows > 4` kernels, `resident_only` false/true)
/// across F32/F16/FP8 against the exact CPU upper-bound reference.
fn checkInklingPagedScores(alloc: std.mem.Allocator, b: *Backend, random: std.Random, heads: usize, kv_heads: usize, block_tokens: usize, rows: usize, blocks: usize, precision: inference.session.Precision) !f64 {
    const hd: usize = 128;
    const qw = heads * hd;
    const kw = kv_heads * hd;
    const elem: usize = switch (precision) {
        .f32 => 4,
        .f16 => 2,
        .fp8_e4m3 => 1,
        .q8_0 => unreachable,
    };
    const page_bytes = 2 * block_tokens * kw * elem;
    const key_bytes = 2 * kw * elem;
    const pinned_initial: usize = 2;
    const pinned_recent: usize = 4;
    const position = blocks * block_tokens - 1;

    const k_host = try alloc.alloc(f32, blocks * block_tokens * kw);
    defer alloc.free(k_host);
    fill(random, k_host, 1.5);
    switch (precision) {
        .f32 => {},
        .f16 => for (k_host) |*x| {
            x.* = @as(f16, @floatCast(x.*));
        },
        .fp8_e4m3 => for (k_host) |*x| {
            x.* = inference.quant.fp8E4m3Decode(inference.quant_encode.fp8E4m3Encode(x.*));
        },
        .q8_0 => unreachable,
    }
    const q_host = try alloc.alloc(f32, rows * qw);
    defer alloc.free(q_host);
    fill(random, q_host, 1.0);
    const s_host = try alloc.alloc(f32, rows * heads);
    defer alloc.free(s_host);
    fill(random, s_host, 1.0);

    // Assign every block a shuffled physical slot for min-max extraction.
    const pool_buf = try b.create(blocks * page_bytes);
    defer b.release(pool_buf) catch {};
    const keys_buf = try b.create(blocks * key_bytes);
    defer b.release(keys_buf) catch {};
    const slot_buf = try b.create(blocks * 4);
    defer b.release(slot_buf) catch {};
    const slots = @as([*]u32, @ptrCast(@alignCast(slot_buf.host)))[0..blocks];
    for (slots, 0..) |*s, i| s.* = @intCast(i);
    random.shuffle(u32, slots);
    for (0..blocks) |blk| {
        const page = pool_buf.host[@as(usize, slots[blk]) * page_bytes ..][0..page_bytes];
        for (0..block_tokens) |t| {
            const row = blk * block_tokens + t;
            packPagedRow(precision, k_host[row * kw ..][0..kw], page, t, kw);
        }
    }

    try b.begin();
    try b.pagedBlockMinMax(pool_buf, keys_buf, slot_buf, 0, blocks, kw, block_tokens, precision);
    try b.commit();

    // Mark ~40% of middle blocks non-resident to test bonus and resident_only masking.
    for (pinned_initial..blocks - pinned_recent) |blk| {
        if (random.boolean()) slots[blk] = std.math.maxInt(u32);
    }

    const q_buf = try b.create(rows * qw * 4);
    defer b.release(q_buf) catch {};
    @memcpy(q_buf.floats()[0 .. rows * qw], q_host);
    const s_buf = try b.create(rows * heads * 4);
    defer b.release(s_buf) catch {};
    @memcpy(s_buf.floats()[0 .. rows * heads], s_host);
    const out_buf = try b.create(rows * blocks * 4);
    defer b.release(out_buf) catch {};

    const scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    const bonus: f32 = 0.75;
    const g_ratio = heads / kv_heads;
    var worst: f64 = 0;

    for ([_]bool{ false, true }) |resident_only| {
        try b.begin();
        try b.inklingBlockScoresCached(q_buf, s_buf, keys_buf, out_buf, slot_buf, .{
            .heads = heads,
            .kv_heads = kv_heads,
            .head_size = hd,
            .rows = rows,
            .blocks = blocks,
            .position = position - (rows - 1),
            .ratio = block_tokens,
            .pinned_initial = pinned_initial,
            .pinned_recent = pinned_recent,
            .q_stride = qw,
            .sink_stride = heads,
            .out_stride = blocks,
            .scale = scale,
            .bonus = bonus,
            .resident_only = resident_only,
            .precision = precision,
        });
        try b.commit();

        const got = out_buf.floats()[0 .. rows * blocks];
        for (0..rows) |r| {
            const complete_r = ((position - (rows - 1)) + r + 1) / block_tokens;
            for (0..blocks) |blk| {
                const val = got[r * blocks + blk];
                const resident = slots[blk] != std.math.maxInt(u32);
                if (blk >= complete_r or (resident_only and !resident)) {
                    if (!std.math.isNegativeInf(val)) return error.InklingScoreMaskMismatch;
                    continue;
                }
                if (blk < pinned_initial or blk + pinned_recent >= complete_r) {
                    if (val != 1.0e30) return error.InklingScorePinMismatch;
                    continue;
                }
                var best: f32 = -std.math.inf(f32);
                for (0..kv_heads) |kv| {
                    for (0..g_ratio) |j| {
                        const h = kv * g_ratio + j;
                        var dot: f32 = 0;
                        for (0..hd) |d| {
                            var lo = k_host[(blk * block_tokens) * kw + kv * hd + d];
                            var hi = lo;
                            for (1..block_tokens) |t| {
                                const v = k_host[(blk * block_tokens + t) * kw + kv * hd + d];
                                lo = @min(lo, v);
                                hi = @max(hi, v);
                            }
                            const qv = q_host[r * qw + h * hd + d];
                            dot += @max(qv * lo, qv * hi);
                        }
                        const u = dot * scale - s_host[r * heads + h];
                        if (u > best) best = u;
                    }
                }
                if (!resident_only and resident) best += bonus;
                const diff = @abs(@as(f64, val) - @as(f64, best));
                if (diff > 1e-4) return error.InklingScoreMismatch;
                worst = @max(worst, diff);
            }
        }
    }
    return worst;
}

/// Verifies `attentionPagedRel` (Inkling 2 fused relative-position bias +
/// attention sinks + sigmoid gate over shuffled pool slots + `tail_page`)
/// across F32/F16/FP8 against `cpu.attention.apply` + sigmoid gate.
fn checkInklingPagedAttentionRel(alloc: std.mem.Allocator, b: *Backend, random: std.Random, heads: usize, kv_heads: usize, block_tokens: usize, budget: usize, rel_extent: usize, position: usize, count: usize, precision: inference.session.Precision) !f64 {
    const hd: usize = 128;
    const rl: usize = 16;
    const qw = heads * hd;
    const kw = kv_heads * hd;
    const rw = heads * rl;
    const elem: usize = switch (precision) {
        .f32 => 4,
        .f16 => 2,
        .fp8_e4m3 => 1,
        .q8_0 => unreachable,
    };
    const page_bytes = 2 * block_tokens * kw * elem;
    const total = position + count;
    const after = total / block_tokens;
    const pinned_recent = rel_extent / block_tokens;

    const k32 = try alloc.alloc(f32, total * kw);
    defer alloc.free(k32);
    const v32 = try alloc.alloc(f32, total * kw);
    defer alloc.free(v32);
    fill(random, k32, 0.5);
    fill(random, v32, 0.5);
    switch (precision) {
        .f32 => {},
        .f16 => for ([_][]f32{ k32, v32 }) |xs| for (xs) |*x| {
            x.* = @as(f16, @floatCast(x.*));
        },
        .fp8_e4m3 => for ([_][]f32{ k32, v32 }) |xs| for (xs) |*x| {
            x.* = inference.quant.fp8E4m3Decode(inference.quant_encode.fp8E4m3Encode(x.*));
        },
        .q8_0 => unreachable,
    }

    // Build sorted block lists that always pin the trailing `pinned_recent` blocks.
    const lists_host = try alloc.alloc(u32, count * budget);
    defer alloc.free(lists_host);
    @memset(lists_host, 0);
    for (0..count) |r| {
        const comp = (position + r + 1) / block_tokens;
        const row_list = lists_host[r * budget ..][0..budget];
        if (comp <= budget) {
            for (0..comp) |i| row_list[i] = @intCast(i);
        } else {
            const recent_start = comp - pinned_recent;
            const middle = budget - pinned_recent;
            for (0..middle) |i| row_list[i] = @intCast((i * recent_start) / middle);
            for (0..pinned_recent) |i| row_list[middle + i] = @intCast(recent_start + i);
        }
    }

    const slot_count = @max(1, after + 2);
    const slots = try alloc.alloc(u32, @max(1, after + 1));
    defer alloc.free(slots);
    for (slots, 0..) |*s, i| s.* = @intCast(i);
    random.shuffle(u32, slots[0..after]);

    const pool_buf = try b.create(slot_count * page_bytes);
    defer b.release(pool_buf) catch {};
    const tail_buf = try b.create(page_bytes);
    defer b.release(tail_buf) catch {};
    for (0..after) |blk| {
        const page = pool_buf.host[@as(usize, slots[blk]) * page_bytes ..][0..page_bytes];
        for (0..block_tokens) |t| {
            const row = blk * block_tokens + t;
            packPagedRow(precision, k32[row * kw ..][0..kw], page, t, kw);
            packPagedRow(precision, v32[row * kw ..][0..kw], page, block_tokens + t, kw);
        }
    }
    const tail_rows = total % block_tokens;
    for (0..tail_rows) |t| {
        const row = after * block_tokens + t;
        packPagedRow(precision, k32[row * kw ..][0..kw], tail_buf.host[0..page_bytes], t, kw);
        packPagedRow(precision, v32[row * kw ..][0..kw], tail_buf.host[0..page_bytes], block_tokens + t, kw);
    }

    // Pack `[q; gate; rel; sinks]` into one `qgrs` buffer matching `inkling2/gpu.zig`.
    const q_floats = count * qw;
    const rel_floats = count * rw;
    const sink_floats = count * heads;
    const qgrs = try b.create((2 * q_floats + rel_floats + sink_floats) * 4);
    defer b.release(qgrs) catch {};
    fill(random, qgrs.floats()[0 .. 2 * q_floats + rel_floats + sink_floats], 0.5);
    const gate_buf = qgrs.slice(q_floats * 4, q_floats * 4);
    const sinks_buf = qgrs.slice((2 * q_floats + rel_floats) * 4, sink_floats * 4);

    const rel_w_buf = try b.create(rel_extent * rl * 4);
    defer b.release(rel_w_buf) catch {};
    fill(random, rel_w_buf.floats()[0 .. rel_extent * rl], 0.25);

    const lists_buf = try b.create(count * budget * 4);
    defer b.release(lists_buf) catch {};
    @memcpy(@as([*]u32, @ptrCast(@alignCast(lists_buf.host)))[0 .. count * budget], lists_host);
    const slot_buf = try b.create(slots.len * 4);
    defer b.release(slot_buf) catch {};
    @memcpy(@as([*]u32, @ptrCast(@alignCast(slot_buf.host)))[0..slots.len], slots);
    const partials = try b.create(Backend.attentionVerifyPartials(count, heads, hd) * 4);
    defer b.release(partials) catch {};
    const out = try b.create(count * qw * 4);
    defer b.release(out) catch {};

    const scale: f32 = 1.0 / @sqrt(@as(f32, hd));
    try b.begin();
    try b.attentionPagedRel(pool_buf, tail_buf, qgrs, partials, out, lists_buf, slot_buf, rel_w_buf, .{
        .query_heads = heads,
        .kv_heads = kv_heads,
        .head_size = hd,
        .position = position,
        .count = count,
        .q_base_off = 0,
        .q_stride = qw,
        .rel_base_off = 2 * q_floats,
        .rel_stride = rw,
        .rel_extent = rel_extent,
        .out_stride = qw,
        .scale = scale,
        .block_size = block_tokens,
        .budget = budget,
        .complete_total = after,
        .precision = precision,
        .sinks = sinks_buf,
        .gate = gate_buf,
    });
    try b.commit();

    const max_seen = budget * block_tokens + block_tokens;
    const gk = try alloc.alloc(f32, max_seen * kw);
    defer alloc.free(gk);
    const gv = try alloc.alloc(f32, max_seen * kw);
    defer alloc.free(gv);
    const table = try alloc.alloc(f32, heads * rel_extent);
    defer alloc.free(table);
    const want = try alloc.alloc(f32, qw);
    defer alloc.free(want);
    const scratch = try alloc.alloc(f64, max_seen);
    defer alloc.free(scratch);

    const q_host = qgrs.floats()[0..q_floats];
    const gate_host = qgrs.floats()[q_floats .. 2 * q_floats];
    const rel_host = qgrs.floats()[2 * q_floats ..][0..rel_floats];
    const sinks_host = qgrs.floats()[2 * q_floats + rel_floats ..][0..sink_floats];
    const rel_w = rel_w_buf.floats()[0 .. rel_extent * rl];

    var worst: f64 = 0;
    for (0..count) |r| {
        const n = position + r + 1;
        const comp = n / block_tokens;
        const chosen_b = @min(comp, budget);
        var seen: usize = 0;
        for (0..chosen_b) |i| {
            const lb = if (comp <= budget) i else lists_host[r * budget + i];
            for (0..block_tokens) |t| {
                const src = lb * block_tokens + t;
                @memcpy(gk[seen * kw ..][0..kw], k32[src * kw ..][0..kw]);
                @memcpy(gv[seen * kw ..][0..kw], v32[src * kw ..][0..kw]);
                seen += 1;
            }
        }
        for (0..n % block_tokens) |t| {
            const src = comp * block_tokens + t;
            @memcpy(gk[seen * kw ..][0..kw], k32[src * kw ..][0..kw]);
            @memcpy(gv[seen * kw ..][0..kw], v32[src * kw ..][0..kw]);
            seen += 1;
        }
        for (0..heads) |h| {
            const rh = rel_host[r * rw + h * rl ..][0..rl];
            for (0..rel_extent) |d| {
                var s: f32 = 0;
                for (0..rl) |k| s += rh[k] * rel_w[d * rl + k];
                table[h * rel_extent + d] = s;
            }
        }
        try cpu.attention.apply(.{
            .query_heads = heads,
            .kv_heads = kv_heads,
            .key_width = hd,
            .value_width = hd,
            .tokens = seen,
            .visible_tokens = seen,
            .scale = scale,
            .queries = q_host[r * qw ..][0..qw],
            .keys = gk[0 .. seen * kw],
            .values = gv[0 .. seen * kw],
            .bias = .{ .table = table, .extent = rel_extent },
            .sinks = sinks_host[r * heads ..][0..heads],
        }, want, scratch[0..seen]);
        for (want, gate_host[r * qw ..][0..qw]) |*w, g| w.* *= cpu.sigmoid(g);
        worst = @max(worst, try expectNear("inkling paged attention rel", out.floats()[r * qw ..][0..qw], want, 1e-5));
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
    // Paged MFlashKV kernels (`sparse_paged.metal`): blend, cached scores, and paged attention.
    var paged_blend: f64 = 0;
    paged_blend = @max(paged_blend, try checkBlendQuery(alloc, b, random, 512, 0.5));
    paged_blend = @max(paged_blend, try checkBlendQuery(alloc, b, random, 64, 0.3));
    var paged_scores: f64 = 0;
    paged_scores = @max(paged_scores, try checkScoresCached(alloc, b, random, qwen4, 1, 662));
    paged_scores = @max(paged_scores, try checkScoresCached(alloc, b, random, qwen4, 5, 700));
    paged_scores = @max(paged_scores, try checkScoresCached(alloc, b, random, tiny, 3, 23));
    var paged_attn: f64 = 0;
    for ([_]inference.session.Precision{ .f32, .f16, .fp8_e4m3 }) |precision| {
        for ([_]struct { position: usize, count: usize }{
            .{ .position = 2647, .count = 1 }, // decode completing a block (tail promote)
            .{ .position = 2649, .count = 1 }, // decode mid-block (reads tail_page)
            .{ .position = 2045, .count = 7 }, // chunk starting & ending mid-block, crossing budget
            .{ .position = 2641, .count = 11 }, // chunk starting mid-block, ending on exact block boundary
        }) |case|
            paged_attn = @max(paged_attn, try checkPagedAttention(alloc, b, random, qwen4, case.position, case.count, precision));
        for ([_]struct { position: usize, count: usize }{
            .{ .position = 15, .count = 1 },
            .{ .position = 19, .count = 1 },
            .{ .position = 14, .count = 10 }, // ends on boundary 24, earlier rows have partial tail
            .{ .position = 25, .count = 13 },
        }) |case|
            paged_attn = @max(paged_attn, try checkPagedAttention(alloc, b, random, tiny, case.position, case.count, precision));
    }
    // Inkling 2 paged kernels: min-max block keys, Quest upper-bound scores (1-row & tiled), and relative-bias paged attention.
    var ink_scores: f64 = 0;
    var ink_attn: f64 = 0;
    for ([_]inference.session.Precision{ .f32, .f16, .fp8_e4m3 }) |precision| {
        ink_scores = @max(ink_scores, try checkInklingPagedScores(alloc, b, random, 24, 8, 16, 1, 20, precision));
        ink_scores = @max(ink_scores, try checkInklingPagedScores(alloc, b, random, 24, 8, 16, 9, 20, precision));
        ink_scores = @max(ink_scores, try checkInklingPagedScores(alloc, b, random, 4, 2, 4, 7, 14, precision));
        ink_attn = @max(ink_attn, try checkInklingPagedAttentionRel(alloc, b, random, 24, 8, 16, 8, 64, 159, 1, precision));
        ink_attn = @max(ink_attn, try checkInklingPagedAttentionRel(alloc, b, random, 24, 8, 16, 8, 64, 157, 6, precision));
        ink_attn = @max(ink_attn, try checkInklingPagedAttentionRel(alloc, b, random, 4, 2, 4, 8, 16, 45, 7, precision));
    }
    std.debug.print("sparse attention vs cpu.sparse and the gathered CPU attention, Qwen4 (indexer 4 × 128, 512 blocks; 16 / 2 × 256) and tiny (2 × 32, 4 blocks; 4 / 1 × 64) geometry: block keys within {e:.3}, scores {e:.3}, selection exact with ties, indexed verify (1-16 rows, F32/F16/FP8) {e:.3}, masked materialized chunk and its mask {e:.3}; paged kernels: blend {e:.3}, cached scores {e:.3}, paged attention {e:.3}; inkling2 paged: scores {e:.3}, rel attention {e:.3}\n", .{ keys, scores, verify, chunk, paged_blend, paged_scores, paged_attn, ink_scores, ink_attn });
}
