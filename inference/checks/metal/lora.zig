//! LoRA checks of the Metal fixture check (`ops/lora`): every encoder that
//! adds an attached adapter's delta against the CPU reference adding the
//! same entries (`cpu.matvec`, `cpu.applyLora`, `lora.addRow`). Sets are
//! assembled in memory over host base tensors, keyed by their addresses as
//! `lora.Set.load` keys a mapping's. The bases are F32 wherever a path's
//! activations stay F32 (plus Q8_0 on the matvecs and NVFP4 on the gathered
//! matvec), so the bound is F32 rounding: 2e-5 of the output's largest
//! magnitude. Scale zero must leave the base output bit for bit, and a
//! per-expert scale must multiply the base product exactly once.
const std = @import("std");
const inference = @import("inference");
const common = @import("common.zig");
const Backend = common.Backend;
const Buffer = common.Buffer;
const cpu = inference.cpu;
const lora = inference.lora;
const Allocator = std.mem.Allocator;

pub fn check(alloc: Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x10ae);
    const random = prng.random();
    try checkLifecycle(alloc, random, b);
    try checkLinear(alloc, io, b, random);
    try checkEmbedding(alloc, io, b, random);
    try checkExperts(alloc, io, b, random);
    if (b.lora != null) return error.LoraLeftAttached;
}

const EntrySpec = struct { kind: lora.Kind, rank: u32, in_dim: u32, out_dim: u32, experts: u32 = 1, scale: f32 };
const Site = struct { base: []const u8, entries: []const EntrySpec };

/// A set over `sites`, factors seeded in [-1/4, 1/4], everything in its arena.
fn buildSet(alloc: Allocator, random: std.Random, sites: []const Site) !lora.Set {
    var arena: std.heap.ArenaAllocator = .init(alloc);
    errdefer arena.deinit();
    const a = arena.allocator();
    var by_ptr: std.AutoHashMapUnmanaged(usize, []const lora.Entry) = .empty;
    var max_rank: u32 = 0;
    for (sites) |site| {
        const list = try a.alloc(lora.Entry, site.entries.len);
        for (list, site.entries) |*e, s| {
            const rank: usize = s.rank;
            const a_rows: usize = if (s.kind == .embedding) s.out_dim else s.in_dim;
            const b_rows: usize = if (s.kind == .embedding) s.in_dim else s.out_dim;
            const fa = try a.alloc(f32, s.experts * rank * a_rows);
            const fb = try a.alloc(f32, s.experts * b_rows * rank);
            for (fa) |*v| v.* = (random.float(f32) - 0.5) * 0.5;
            for (fb) |*v| v.* = (random.float(f32) - 0.5) * 0.5;
            e.* = .{ .kind = s.kind, .rank = s.rank, .in_dim = s.in_dim, .out_dim = s.out_dim, .experts = s.experts, .scale = s.scale, .a = fa, .b = fb };
            if (!e.fits(0, s.in_dim, s.out_dim)) return error.InvalidShape;
            max_rank = @max(max_rank, s.rank);
        }
        try by_ptr.put(a, @intFromPtr(site.base.ptr), list);
    }
    return .{ .arena = arena, .by_ptr = by_ptr, .max_rank = max_rank, .decoded_bytes = 0, .digest = @splat(0) };
}

/// One entry at 0.75, one at scale zero, or two stacked (the second of
/// rank 3) at 0.5 and -1.25.
const Variant = enum { single, zero, stacked };
fn variantSpecs(variant: Variant, kind: lora.Kind, rank: u32, in_dim: usize, out_dim: usize, experts: usize, out: *[2]EntrySpec) []const EntrySpec {
    out[0] = .{ .kind = kind, .rank = rank, .in_dim = @intCast(in_dim), .out_dim = @intCast(out_dim), .experts = @intCast(experts), .scale = 0.75 };
    switch (variant) {
        .single => return out[0..1],
        .zero => {
            out[0].scale = 0;
            return out[0..1];
        },
        .stacked => {
            out[0].scale = 0.5;
            out[1] = out[0];
            out[1].rank = 3;
            out[1].scale = -1.25;
            return out[0..2];
        },
    }
}

/// Encoded base weights in F32-aligned host memory.
const Region = struct {
    words: []f32,
    bytes: []u8,

    /// `rows` × `columns` (times `experts`) of `encoding`: F32 in [-1, 1],
    /// or the quantized encodings' random blocks.
    fn init(alloc: Allocator, random: std.Random, encoding: u32, experts: usize, rows: usize, columns: usize) !Region {
        const layout = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
        const len = experts * rows * (columns / layout.elements_per_block) * layout.bytes_per_block;
        const words = try alloc.alloc(f32, @divCeil(len, 4));
        const bytes = std.mem.sliceAsBytes(words)[0..len];
        if (encoding == 0) {
            for (words) |*v| v.* = random.float(f32) * 2 - 1;
        } else common.randomBlocks(random, bytes, encoding);
        return .{ .words = words, .bytes = bytes };
    }
    fn deinit(self: Region, alloc: Allocator) void {
        alloc.free(self.words);
    }
};

/// The largest magnitude in `values`, at least 1.
fn magnitude(values: []const f32) f32 {
    var m: f32 = 1;
    for (values) |v| m = @max(m, @abs(v));
    return m;
}

/// Every |got − want| within 2e-5 of `want`'s largest magnitude.
fn expectNear(name: []const u8, got: []const f32, want: []const f32) !void {
    const tolerance = 2e-5 * magnitude(want);
    for (got, want, 0..) |g, w, i| if (!(@abs(g - w) <= tolerance)) {
        std.debug.print("lora {s}[{d}]: got {d} want {d} tolerance {d}\n", .{ name, i, g, w, tolerance });
        return error.MetalMismatch;
    };
}

/// The same bits.
fn expectSame(name: []const u8, got: []const f32, want: []const f32) !void {
    if (std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want))) return;
    for (got, want, 0..) |g, w, i| if (@as(u32, @bitCast(g)) != @as(u32, @bitCast(w))) {
        std.debug.print("lora {s}[{d}]: got {d} want {d} bit for bit\n", .{ name, i, g, w });
        break;
    };
    return error.MetalMismatch;
}

/// `adapted` departs from `base` somewhere by at least 0.1 % of its largest
/// magnitude and by at least 1e-2, 1000 times the F32 tolerance: the delta
/// took effect.
fn expectMoved(name: []const u8, adapted: []const f32, base: []const f32) !void {
    var moved: f32 = 0;
    for (adapted, base) |a, x| moved = @max(moved, @abs(a - x));
    if (moved >= 1e-3 * magnitude(adapted) and moved >= 1e-2) return;
    std.debug.print("lora {s}: the delta moved the output by only {d}\n", .{ name, moved });
    return error.MetalMismatch;
}

/// `tokens` rows of `matrix` (its adapters included) on the CPU reference.
fn cpuRows(io: std.Io, matrix: cpu.Matrix, input: []const f32, in_stride: usize, output: []f32, out_stride: usize, tokens: usize, scratch: []f32) !void {
    for (0..tokens) |t| try cpu.matvec(io, matrix, input[t * in_stride ..][0..matrix.columns], output[t * out_stride ..][0..matrix.rows], scratch[0..matrix.columns]);
}

/// `count` rows through `matvec` (1), `matvecRows` (up to its maximum), or
/// `matmul`, on the generic kernels when `generic`; the rows into `out`.
fn linearGpu(b: *Backend, weights: Buffer, matrix: cpu.Matrix, x: Buffer, y: Buffer, count: usize, generic: bool, out: []f32) !void {
    b.generic_only = generic;
    defer b.generic_only = false;
    @memset(y.floats(), std.math.nan(f32));
    try b.begin();
    errdefer b.discard();
    switch (count) {
        1 => try b.matvec(weights, matrix, x.slice(0, matrix.columns * 4), y.slice(0, matrix.rows * 4)),
        2...Backend.matvec_rows_max => try b.matvecRows(weights, matrix, x, matrix.columns, y, matrix.rows, count),
        else => try b.matmul(weights, matrix, x, matrix.columns, y, matrix.rows, count),
    }
    try b.commit();
    @memcpy(out[0 .. count * matrix.rows], y.floats()[0 .. count * matrix.rows]);
}

const linear_counts = [_]usize{ 1, 4, 16, 65 };

/// A 256 → 96 matrix in F32 and Q8_0 at ranks 1, 8, and 32, each variant,
/// through `matvec`, `matvecRows`, and `matmul` (1, 4, 16, and 65 rows) on
/// the specialized and the generic kernels (Q8_0's half tiles excepted),
/// and a row window of it (`loraLinear`'s window, as a plan's split of a
/// fused projection) through `matvec` and `matvecRows`.
fn checkLinear(alloc: Allocator, io: std.Io, b: *Backend, random: std.Random) !void {
    const rows = 96;
    const columns = 256;
    const padded = Backend.matmulPadded(linear_counts[linear_counts.len - 1]);
    const x = try b.create(padded * columns * 4);
    defer b.release(x) catch {};
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const y = try b.create(padded * rows * 4);
    defer b.release(y) catch {};
    const host = try alloc.alloc(f32, 4 * padded * rows + columns);
    defer alloc.free(host);
    const got = host[0 .. padded * rows];
    const want = host[padded * rows ..][0 .. padded * rows];
    const base = host[2 * padded * rows ..][0 .. padded * rows];
    const plain = host[3 * padded * rows ..][0 .. padded * rows];
    const scratch = host[4 * padded * rows ..];
    var name_buffer: [96]u8 = undefined;
    for ([_]u32{ 0, 8 }) |encoding| {
        const region = try Region.init(alloc, random, encoding, 1, rows, columns);
        defer region.deinit(alloc);
        const weights = try common.uploadBytes(b, region.bytes);
        defer b.release(weights) catch {};
        const matrix: cpu.Matrix = .{ .encoding = encoding, .rows = rows, .columns = columns, .bytes = region.bytes };
        for ([_]u32{ 1, 8, 32 }) |rank| for (std.enums.values(Variant)) |variant| {
            var specs: [2]EntrySpec = undefined;
            var set = try buildSet(alloc, random, &.{.{ .base = region.bytes, .entries = variantSpecs(variant, .matrix, rank, columns, rows, 1, &specs) }});
            defer set.deinit();
            var adapted = matrix;
            adapted.lora = .{ .entries = set.forPtr(region.bytes.ptr).? };
            for ([_]bool{ false, true }) |generic| for (linear_counts) |count| {
                // The half tiles round the activations past this bound.
                if (encoding != 0 and !generic and count > Backend.matvec_rows_max) continue;
                const name = try std.fmt.bufPrint(&name_buffer, "linear enc {d} rank {d} {t} count {d} generic {any}", .{ encoding, rank, variant, count, generic });
                const n = count * rows;
                try cpuRows(io, matrix, x.floats(), columns, base, rows, count, scratch);
                try cpuRows(io, adapted, x.floats(), columns, want, rows, count, scratch);
                try b.attachLora(&set);
                defer b.detachLora();
                try linearGpu(b, weights, matrix, x, y, count, generic, got);
                b.detachLora();
                try linearGpu(b, weights, matrix, x, y, count, generic, plain);
                if (variant == .zero) {
                    try expectSame(name, got[0..n], plain[0..n]);
                } else {
                    try expectNear(name, got[0..n], want[0..n]);
                    try expectMoved(name, got[0..n], base[0..n]);
                }
                if (variant != .single or count > Backend.matvec_rows_max) continue;
                // Rows 32 ..< 64 alone, found through the window's `lora`.
                const stride = region.bytes.len / rows;
                var window = adapted;
                window.rows = 32;
                window.bytes = region.bytes[32 * stride ..][0 .. 32 * stride];
                try b.attachLora(&set);
                try linearGpu(b, weights.slice(32 * stride, 32 * stride), window, x, y, count, generic, got);
                b.detachLora();
                for (0..count) |t| try expectNear(name, got[t * 32 ..][0..32], want[t * rows + 32 ..][0..32]);
            };
        };
    }
}

/// A 48 × 64 F32 embedding at ranks 1 and 8, each variant: the lookup
/// against `lora.addRow`, and the tied head through `matvec`, `matvecRows`,
/// and `matmul` against the CPU matvec.
fn checkEmbedding(alloc: Allocator, io: std.Io, b: *Backend, random: std.Random) !void {
    const vocab = 48;
    const hidden = 64;
    const counts = [_]usize{ 1, 4, 16 };
    const padded = Backend.matmulPadded(counts[counts.len - 1]);
    const region = try Region.init(alloc, random, 0, 1, vocab, hidden);
    defer region.deinit(alloc);
    const weights = try common.uploadBytes(b, region.bytes);
    defer b.release(weights) catch {};
    const table: cpu.Matrix = .{ .encoding = 0, .rows = vocab, .columns = hidden, .bytes = region.bytes };
    const x = try b.create(padded * hidden * 4);
    defer b.release(x) catch {};
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const y = try b.create(padded * vocab * 4);
    defer b.release(y) catch {};
    const host = try alloc.alloc(f32, 3 * padded * vocab + hidden);
    defer alloc.free(host);
    const got = host[0 .. padded * vocab];
    const want = host[padded * vocab ..][0 .. padded * vocab];
    const base = host[2 * padded * vocab ..][0 .. padded * vocab];
    const scratch = host[3 * padded * vocab ..];
    var name_buffer: [96]u8 = undefined;
    for ([_]u32{ 1, 8 }) |rank| for (std.enums.values(Variant)) |variant| {
        var specs: [2]EntrySpec = undefined;
        var set = try buildSet(alloc, random, &.{.{ .base = region.bytes, .entries = variantSpecs(variant, .embedding, rank, hidden, vocab, 1, &specs) }});
        defer set.deinit();
        const ref: lora.Ref = .{ .entries = set.forPtr(region.bytes.ptr).? };
        try b.attachLora(&set);
        defer b.detachLora();
        for ([_]u32{ 0, 17, vocab - 1 }) |token| {
            const name = try std.fmt.bufPrint(&name_buffer, "embed rank {d} {t} token {d}", .{ rank, variant, token });
            @memset(y.floats(), std.math.nan(f32));
            try b.begin();
            errdefer b.discard();
            try b.embed(weights, table, token, y.slice(0, hidden * 4));
            try b.commit();
            const row = region.words[token * hidden ..][0..hidden];
            const expected = want[0..hidden];
            @memcpy(expected, row);
            try lora.checkRow(ref, token, hidden);
            lora.addRow(ref, token, expected);
            if (variant == .zero) try expectSame(name, y.floats()[0..hidden], row) else {
                try expectNear(name, y.floats()[0..hidden], expected);
                try expectMoved(name, y.floats()[0..hidden], row);
            }
        }
        var adapted = table;
        adapted.lora = ref;
        for ([_]bool{ false, true }) |generic| for (counts) |count| {
            const name = try std.fmt.bufPrint(&name_buffer, "tied head rank {d} {t} count {d} generic {any}", .{ rank, variant, count, generic });
            const n = count * vocab;
            try cpuRows(io, table, x.floats(), hidden, base, vocab, count, scratch);
            try cpuRows(io, adapted, x.floats(), hidden, want, vocab, count, scratch);
            try linearGpu(b, weights, table, x, y, count, generic, got);
            if (variant == .zero) {
                // The zero entry adds no dispatch: the base product alone.
                b.detachLora();
                try linearGpu(b, weights, table, x, y, count, generic, want);
                try b.attachLora(&set);
                try expectSame(name, got[0..n], want[0..n]);
            } else {
                try expectNear(name, got[0..n], want[0..n]);
                try expectMoved(name, got[0..n], base[0..n]);
            }
        };
    };
}

/// Which gathered expert encoder runs a case.
const ExpertPath = enum { direct, shared, grouped, lists };

const ExpertCase = struct {
    tensor: cpu.ExpertMatrix,
    weights: Buffer,
    indices: Buffer,
    lists: Buffer,
    scales: Buffer,
    x: Buffer,
    y: Buffer,
    tokens: usize,
    k: usize,

    fn slots(self: ExpertCase) usize {
        return self.tokens * self.k;
    }
    fn inStride(self: ExpertCase, path: ExpertPath) usize {
        return if (path == .shared) 0 else self.tensor.columns;
    }
    fn inGroup(self: ExpertCase, path: ExpertPath) usize {
        return switch (path) {
            .direct, .shared => 1,
            .grouped, .lists => self.k,
        };
    }

    /// The slots' rows through `path`, the base product scaled by `scales`
    /// when `scaled`; the rows into `out`.
    fn gpu(self: ExpertCase, b: *Backend, path: ExpertPath, scaled: bool, out: []f32) !void {
        const t = self.tensor;
        const base_scale: ?Buffer = if (scaled) self.scales else null;
        const n = self.slots();
        const in_stride = self.inStride(path);
        // The half tiles round the activations past this bound.
        b.generic_only = path == .lists and t.encoding != 0;
        defer b.generic_only = false;
        @memset(self.y.floats(), std.math.nan(f32));
        try b.begin();
        errdefer b.discard();
        switch (path) {
            .direct, .shared => try b.matvecExpertsScaled(self.weights, t, self.indices, base_scale, n, self.x, in_stride, self.y, t.rows),
            .grouped => try b.matvecExpertsGroupedScaled(self.weights, t, self.indices, base_scale, n, self.x, in_stride, self.k, self.y, t.rows),
            .lists => {
                try b.expertLists(self.indices, self.tokens, self.k, t.experts, self.lists);
                try b.matmulExpertsScaled(self.weights, t, self.lists, base_scale, self.tokens, self.k, self.x, in_stride, self.k, self.y, t.rows);
            },
        }
        try b.commit();
        @memcpy(out[0 .. n * t.rows], self.y.floats()[0 .. n * t.rows]);
    }

    /// The CPU reference of `gpu`: each slot's expert matrix, its base
    /// product scaled first when `scaled`, then `entries`' deltas.
    fn reference(self: ExpertCase, io: std.Io, path: ExpertPath, entries: ?[]const lora.Entry, scaled: bool, out: []f32, scratch: []f32) !void {
        const t = self.tensor;
        const idx = @as([*]const u32, @ptrCast(@alignCast(self.indices.host)))[0..self.slots()];
        const scales = self.scales.floats()[0..t.experts];
        const in_stride = self.inStride(path);
        const in_group = self.inGroup(path);
        for (idx, 0..) |e, s| {
            const input = self.x.floats()[(s / in_group) * in_stride ..][0..t.columns];
            const row = out[s * t.rows ..][0..t.rows];
            var matrix = try t.expert(e);
            if (!scaled) {
                if (entries) |list| matrix.lora = .{ .entries = list, .expert = e };
                try cpu.matvec(io, matrix, input, row, scratch[0..t.columns]);
                continue;
            }
            try cpu.matvec(io, matrix, input, row, scratch[0..t.columns]);
            for (row) |*v| v.* = @floatCast(@as(f64, scales[e]) * @as(f64, v.*));
            if (entries) |list| try cpu.applyLora(.{ .entries = list, .expert = e }, input, row);
        }
    }
};

/// Six experts of 128 → 64 in F32 and NVFP4, three tokens of two slots:
/// the direct, shared-input, and grouped gathered matvecs and the listed
/// tiles (the generic F32 tile for NVFP4), at ranks 1 and 8, each variant,
/// unscaled and with a per-expert base scale; and the scale alone on a
/// tensor without entries.
fn checkExperts(alloc: Allocator, io: std.Io, b: *Backend, random: std.Random) !void {
    const experts = 6;
    const rows = 64;
    const columns = 128;
    const tokens = 3;
    const k = 2;
    const slots = tokens * k;
    const indices = try b.create(slots * 4);
    defer b.release(indices) catch {};
    const idx = @as([*]u32, @ptrCast(@alignCast(indices.host)))[0..slots];
    // Two slots of one token never share an expert; tokens do.
    for (0..tokens) |t| {
        idx[t * k] = random.uintLessThan(u32, experts);
        idx[t * k + 1] = (idx[t * k] + 1 + random.uintLessThan(u32, experts - 1)) % experts;
    }
    const lists = try b.create(Backend.expertListsLayout(slots, experts).words * 4);
    defer b.release(lists) catch {};
    const scales = try b.create(experts * 4);
    defer b.release(scales) catch {};
    for (scales.floats()) |*v| v.* = 0.5 + random.float(f32) * 1.5;
    const x = try b.create(slots * columns * 4);
    defer b.release(x) catch {};
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const y = try b.create(slots * rows * 4);
    defer b.release(y) catch {};
    const host = try alloc.alloc(f32, 4 * slots * rows + columns);
    defer alloc.free(host);
    const got = host[0 .. slots * rows];
    const want = host[slots * rows ..][0 .. slots * rows];
    const base = host[2 * slots * rows ..][0 .. slots * rows];
    const plain = host[3 * slots * rows ..][0 .. slots * rows];
    const scratch = host[4 * slots * rows ..];
    var name_buffer: [112]u8 = undefined;
    for ([_]u32{ 0, 40 }) |encoding| {
        const region = try Region.init(alloc, random, encoding, experts, rows, columns);
        defer region.deinit(alloc);
        const weights = try common.uploadBytes(b, region.bytes);
        defer b.release(weights) catch {};
        const case: ExpertCase = .{
            .tensor = .{ .encoding = encoding, .experts = experts, .rows = rows, .columns = columns, .bytes = region.bytes },
            .weights = weights,
            .indices = indices,
            .lists = lists,
            .scales = scales,
            .x = x,
            .y = y,
            .tokens = tokens,
            .k = k,
        };
        for (std.enums.values(ExpertPath)) |path| {
            // The scale alone, with nothing attached.
            const name = try std.fmt.bufPrint(&name_buffer, "experts enc {d} {t} scale only", .{ encoding, path });
            try case.gpu(b, path, true, got);
            try case.reference(io, path, null, true, want, scratch);
            try expectNear(name, got, want);
            try case.gpu(b, path, false, plain);
            for (got, plain, 0..) |g, p, i| try expectSame(name, &.{g}, &.{p * scales.floats()[idx[i / rows]]});
        }
        for ([_]u32{ 1, 8 }) |rank| for (std.enums.values(Variant)) |variant| {
            var specs: [2]EntrySpec = undefined;
            var set = try buildSet(alloc, random, &.{.{ .base = region.bytes, .entries = variantSpecs(variant, .expert_matrix, rank, columns, rows, experts, &specs) }});
            defer set.deinit();
            const entries = set.forPtr(region.bytes.ptr).?;
            for (std.enums.values(ExpertPath)) |path| for ([_]bool{ false, true }) |scaled| {
                const name = try std.fmt.bufPrint(&name_buffer, "experts enc {d} rank {d} {t} {t} scaled {any}", .{ encoding, rank, variant, path, scaled });
                try case.reference(io, path, null, scaled, base, scratch);
                try case.reference(io, path, entries, scaled, want, scratch);
                try b.attachLora(&set);
                defer b.detachLora();
                try case.gpu(b, path, scaled, got);
                b.detachLora();
                try case.gpu(b, path, scaled, plain);
                if (variant == .zero) {
                    // A zero entry leaves the base product, scaled once if at all.
                    try expectSame(name, got, plain);
                } else {
                    try expectNear(name, got, want);
                    try expectMoved(name, got, base);
                }
            };
        };
    }
}

/// Attach, replace, detach, and attach again return every buffer; a set
/// with no sites attaches nothing; a recording refuses an attach.
fn checkLifecycle(alloc: Allocator, random: std.Random, b: *Backend) !void {
    const before = b.created_bytes;
    const matrix = try Region.init(alloc, random, 0, 1, 32, 64);
    defer matrix.deinit(alloc);
    const table = try Region.init(alloc, random, 0, 1, 16, 32);
    defer table.deinit(alloc);
    const experts = try Region.init(alloc, random, 0, 3, 16, 32);
    defer experts.deinit(alloc);
    var set = try buildSet(alloc, random, &.{
        .{ .base = matrix.bytes, .entries = &.{
            .{ .kind = .matrix, .rank = 4, .in_dim = 64, .out_dim = 32, .scale = 1 },
            .{ .kind = .matrix, .rank = 2, .in_dim = 64, .out_dim = 32, .scale = 0.5 },
        } },
        .{ .base = table.bytes, .entries = &.{.{ .kind = .embedding, .rank = 3, .in_dim = 32, .out_dim = 16, .scale = 1 }} },
        .{ .base = experts.bytes, .entries = &.{.{ .kind = .expert_matrix, .rank = 5, .in_dim = 32, .out_dim = 16, .experts = 3, .scale = 1 }} },
    });
    defer set.deinit();
    for (0..2) |_| {
        try b.attachLora(&set);
        const attached = b.lora orelse return error.LoraNotAttached;
        if (attached.entries.len != 4 or attached.by_ptr.count() != 3 or attached.max_rank != 5 or b.created_bytes <= before) return error.LoraNotAttached;
        if (!b.hasLora(matrix.bytes.ptr) or b.loraFor(table.bytes.ptr).?.len != 1 or b.loraFor(table.bytes.ptr).?[0].b_t == null) return error.LoraNotAttached;
        // A second attach replaces the first, buffers and all.
        const attached_bytes = b.created_bytes;
        try b.attachLora(&set);
        if (b.created_bytes != attached_bytes) return error.LoraLeaked;
        b.detachLora();
        if (b.lora != null or b.created_bytes != before) return error.LoraLeaked;
    }
    var empty: lora.Set = .{ .arena = .init(alloc), .by_ptr = .empty, .max_rank = 0, .decoded_bytes = 0, .digest = @splat(0) };
    defer empty.deinit();
    try b.attachLora(&empty);
    if (b.lora != null or b.created_bytes != before) return error.LoraLeaked;
    try b.begin();
    const refused = b.attachLora(&set);
    b.discard();
    if (refused) |_| return error.LoraAttachedWhileRecording else |err| if (err != error.MetalAlreadyRecording) return err;
    if (b.lora != null) return error.LoraAttachedWhileRecording;
}
