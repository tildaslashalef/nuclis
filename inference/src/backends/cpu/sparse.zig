//! Index-selected sparse attention's CPU pieces: pool a block's raw index
//! keys, score blocks against a query's index heads, and choose the
//! budget's highest-scoring blocks. Attention itself is `attention.apply`
//! over the chosen rows. Qwen4's Sparse Attention composes these
//! (docs/models/qwen4.md § Forward pass); nothing here knows its widths.
const std = @import("std");

pub const Error = error{ InvalidShape, NonFiniteInput, ScratchTooSmall };

/// out = the F32 mean of `rows` consecutive key rows of `out.len` values,
/// summed in row order.
pub fn pool(raw: []const f32, rows: usize, out: []f32) Error!void {
    if (rows == 0 or raw.len != rows * out.len) return error.InvalidShape;
    const n: f32 = @floatFromInt(rows);
    for (out, 0..) |*o, i| {
        var sum: f32 = 0;
        for (0..rows) |r| sum += raw[r * out.len + i];
        o.* = sum / n;
    }
}

/// out[b] = Σ_h max(0, q_h · k_b) / √width over the `heads` query rows of
/// `queries` (`heads · width`) and the `out.len` block keys of `keys`
/// (`out.len · width`), equal head weights, each dot product in F64.
pub fn scores(queries: []const f32, heads: usize, keys: []const f32, out: []f32) Error!void {
    if (heads == 0 or queries.len % heads != 0) return error.InvalidShape;
    const width = queries.len / heads;
    if (width == 0 or keys.len != out.len * width) return error.InvalidShape;
    const scale = 1 / @sqrt(@as(f64, @floatFromInt(width)));
    for (out, 0..) |*o, b| {
        const k = keys[b * width ..][0..width];
        var total: f64 = 0;
        for (0..heads) |h| {
            var dot: f64 = 0;
            for (queries[h * width ..][0..width], k) |q, x| dot += @as(f64, q) * x;
            total += @max(dot, 0);
        }
        o.* = @floatCast(total * scale);
        if (!std.math.isFinite(o.*)) return error.NonFiniteInput;
    }
}

/// Writes the `min(budget, scores.len)` blocks with the highest scores
/// into `out`, ascending by block index, and returns how many. Equal
/// scores go to the lower block index. `order` is scratch of
/// `scores.len` entries; `out` must hold the count.
pub fn select(scores_in: []const f32, budget: usize, out: []u32, order: []u32) Error!usize {
    const count = @min(budget, scores_in.len);
    if (out.len < count or order.len < scores_in.len or scores_in.len > std.math.maxInt(u32)) return error.ScratchTooSmall;
    for (scores_in) |s| if (std.math.isNan(s)) return error.NonFiniteInput;
    const ids = order[0..scores_in.len];
    for (ids, 0..) |*id, i| id.* = @intCast(i); // checked: `scores_in.len` fits u32 above
    const Rank = struct {
        values: []const f32,
        fn before(self: @This(), a: u32, b: u32) bool {
            const x = self.values[a];
            const y = self.values[b];
            return x > y or (x == y and a < b);
        }
    };
    if (count < scores_in.len) std.sort.pdq(u32, ids, Rank{ .values = scores_in }, Rank.before);
    @memcpy(out[0..count], ids[0..count]);
    std.sort.pdq(u32, out[0..count], {}, std.sort.asc(u32));
    return count;
}

test "pooling is the plain mean of each column over the rows" {
    var out: [2]f32 = undefined;
    try pool(&.{ 1, 10, 2, 20, 3, 30, 6, 60 }, 4, &out);
    try std.testing.expectEqualSlices(f32, &.{ 3, 30 }, &out);
    try std.testing.expectError(error.InvalidShape, pool(&.{ 1, 2, 3 }, 2, &out));
}

test "scores sum each head's positive dot product, scaled by the width" {
    // Two heads of width 4; block 0 aligns with head 0 and opposes head 1.
    const q = [_]f32{ 1, 0, 0, 0, -1, 0, 0, 0 };
    const k = [_]f32{ 2, 0, 0, 0, 0, 3, 0, 0, -1, 0, 0, 0 };
    var out: [3]f32 = undefined;
    try scores(&q, 2, &k, &out);
    // ReLU keeps only the positive half: 2/2, 0, and head 1's +1 over 2.
    try std.testing.expectEqualSlices(f32, &.{ 1, 0, 0.5 }, &out);
}

test "selection keeps the top scores, the lower index on a tie, ascending" {
    const s = [_]f32{ 0.5, 2, 1, 2, 3, 1 };
    var out: [6]u32 = undefined;
    var order: [6]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 3), try select(&s, 3, &out, &order));
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4 }, out[0..3]);
    // Block 2 beats block 5 on the tie at 1.
    try std.testing.expectEqual(@as(usize, 4), try select(&s, 4, &out, &order));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, out[0..4]);
    // A budget past the blocks keeps them all.
    try std.testing.expectEqual(@as(usize, 6), try select(&s, 512, &out, &order));
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5 }, &out);
    try std.testing.expectError(error.NonFiniteInput, select(&.{ 1, std.math.nan(f32) }, 1, &out, &order));
}
