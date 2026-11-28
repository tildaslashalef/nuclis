//! Attention over the depth: the host side of `kernels/depth.metal`, the
//! Metal counterparts of `cpu.depth` (`mix`, and `control`'s norms and
//! blend; its three products run on `matvec`). Methods of `Backend`, which
//! `root.zig` aliases so callers write `backend.depthMix(…)`.
const std = @import("std");
const root = @import("../root.zig");
const Backend = root.Backend;
const Buffer = root.Buffer;
const perElement = Backend.perElement;

/// The most states one `depthMix` row reads (the kernel's `NU_DEPTH_MAX`).
pub const depth_max_states = 32;
pub const DepthMixParams = extern struct { width: u32, count: u32, queries: u32, state_stride: u32, out_stride: u32, eps: f32, flags: u32 };
/// `cpu.depth.mix` for each of `tokens` tokens: its `count` states are rows
/// of `width` from `states + token · state_stride`, the `queries` rows of
/// `queries_buffer` are shared, and its outputs are `queries` rows of
/// `width` from `output + token · out_stride` (floats). The output must not
/// overlap the inputs.
pub fn depthMix(self: *Backend, states: Buffer, queries_buffer: Buffer, output: Buffer, width: usize, count: usize, queries: usize, tokens: usize, state_stride: usize, out_stride: usize, eps: f32) !void {
    if (width == 0 or count == 0 or count > depth_max_states or queries == 0 or tokens == 0 or !(eps > 0) or !std.math.isFinite(eps)) return error.InvalidShape;
    if (state_stride < count * width or out_stride < queries * width) return error.InvalidShape;
    const states_len = ((tokens - 1) * state_stride + count * width) * 4;
    const out_len = ((tokens - 1) * out_stride + queries * width) * 4;
    if (states.len < states_len or queries_buffer.len < queries * width * 4 or output.len < out_len) return error.InvalidShape;
    if (Buffer.overlaps(output, out_len, states, states_len) or Buffer.overlaps(output, out_len, queries_buffer, queries * width * 4)) return error.InvalidShape;
    const vec4 = !self.generic_only and width % 4 == 0 and state_stride % 4 == 0 and out_stride % 4 == 0 and states.offset % 16 == 0 and queries_buffer.offset % 16 == 0 and output.offset % 16 == 0;
    const p: DepthMixParams = .{ .width = @intCast(width), .count = @intCast(count), .queries = @intCast(queries), .state_stride = @intCast(state_stride), .out_stride = @intCast(out_stride), .eps = eps, .flags = if (vec4) 1 else 0 };
    try self.dispatch(.depth_mix, &.{ states, queries_buffer, output }, p, @intCast(tokens * queries), 256, .{});
}

pub const DepthMixCurParams = extern struct { width: u32, closed: u32, queries: u32, state_stride: u32, cur_stride: u32, out_stride: u32, eps: f32, flags: u32 };
/// `depthMix` reading `cur` directly as state `closed` (`closed + 1` states
/// total), skipping the staging copy into `states[closed]`.
pub fn depthMixCur(self: *Backend, states: Buffer, cur: Buffer, queries_buffer: Buffer, output: Buffer, width: usize, closed: usize, queries: usize, tokens: usize, state_stride: usize, cur_stride: usize, out_stride: usize, eps: f32) !void {
    if (width == 0 or closed + 1 > depth_max_states or queries == 0 or tokens == 0 or !(eps > 0) or !std.math.isFinite(eps)) return error.InvalidShape;
    if ((closed > 0 and state_stride < closed * width) or cur_stride < width or out_stride < queries * width) return error.InvalidShape;
    const states_len = if (closed == 0) 0 else ((tokens - 1) * state_stride + closed * width) * 4;
    const cur_len = ((tokens - 1) * cur_stride + width) * 4;
    const out_len = ((tokens - 1) * out_stride + queries * width) * 4;
    if (states.len < states_len or cur.len < cur_len or queries_buffer.len < queries * width * 4 or output.len < out_len) return error.InvalidShape;
    if ((closed > 0 and Buffer.overlaps(output, out_len, states, states_len)) or Buffer.overlaps(output, out_len, cur, cur_len) or Buffer.overlaps(output, out_len, queries_buffer, queries * width * 4)) return error.InvalidShape;
    const vec4 = !self.generic_only and width % 4 == 0 and state_stride % 4 == 0 and cur_stride % 4 == 0 and out_stride % 4 == 0 and states.offset % 16 == 0 and cur.offset % 16 == 0 and queries_buffer.offset % 16 == 0 and output.offset % 16 == 0;
    const p: DepthMixCurParams = .{ .width = @intCast(width), .closed = @intCast(closed), .queries = @intCast(queries), .state_stride = @intCast(state_stride), .cur_stride = @intCast(cur_stride), .out_stride = @intCast(out_stride), .eps = eps, .flags = if (vec4) 1 else 0 };
    try self.dispatch(.depth_mix_cur, &.{ states, cur, queries_buffer, output }, p, @intCast(tokens * queries), 256, .{});
}

pub const DepthMixCurNormParams = extern struct { width: u32, closed: u32, queries: u32, state_stride: u32, cur_stride: u32, out_row_stride: u32, out_query_stride: u32, norm_query_stride: u32, eps: f32 };
/// Fused `depthMixCur` + weighted `rmsNorm` (`width <= 4096`, float4-aligned),
/// writing query `j` of `token` to `output + token * out_row_stride + j *
/// out_query_stride` with weight `norm_weights + j * norm_query_stride`.
pub fn depthMixCurNorm(self: *Backend, states: Buffer, cur: Buffer, queries_buffer: Buffer, norm_weights: Buffer, output: Buffer, width: usize, closed: usize, queries: usize, tokens: usize, state_stride: usize, cur_stride: usize, out_row_stride: usize, out_query_stride: usize, norm_query_stride: usize, eps: f32) !void {
    if (width == 0 or width > 4096 or width % 4 != 0 or closed + 1 > depth_max_states or queries == 0 or tokens == 0 or !(eps > 0) or !std.math.isFinite(eps)) return error.InvalidShape;
    if (state_stride % 4 != 0 or cur_stride % 4 != 0 or out_row_stride % 4 != 0 or out_query_stride % 4 != 0 or norm_query_stride % 4 != 0) return error.InvalidShape;
    if (states.offset % 16 != 0 or cur.offset % 16 != 0 or queries_buffer.offset % 16 != 0 or norm_weights.offset % 16 != 0 or output.offset % 16 != 0) return error.InvalidShape;
    if ((closed > 0 and state_stride < closed * width) or cur_stride < width or out_row_stride < width) return error.InvalidShape;
    const states_len = if (closed == 0) 0 else ((tokens - 1) * state_stride + closed * width) * 4;
    const cur_len = ((tokens - 1) * cur_stride + width) * 4;
    const norm_len = ((queries - 1) * norm_query_stride + width) * 4;
    const out_len = ((tokens - 1) * out_row_stride + (queries - 1) * out_query_stride + width) * 4;
    if (states.len < states_len or cur.len < cur_len or queries_buffer.len < queries * width * 4 or norm_weights.len < norm_len or output.len < out_len) return error.InvalidShape;
    if ((closed > 0 and Buffer.overlaps(output, out_len, states, states_len)) or Buffer.overlaps(output, out_len, cur, cur_len) or Buffer.overlaps(output, out_len, queries_buffer, queries * width * 4) or Buffer.overlaps(output, out_len, norm_weights, norm_len)) return error.InvalidShape;
    const p: DepthMixCurNormParams = .{ .width = @intCast(width), .closed = @intCast(closed), .queries = @intCast(queries), .state_stride = @intCast(state_stride), .cur_stride = @intCast(cur_stride), .out_row_stride = @intCast(out_row_stride), .out_query_stride = @intCast(out_query_stride), .norm_query_stride = @intCast(norm_query_stride), .eps = eps };
    try self.dispatch(.depth_mix_cur_norm, &.{ states, cur, queries_buffer, norm_weights, output }, p, @intCast(tokens * queries), 256, .{});
}

pub const DepthMixCurJoinParams = extern struct {
    width: u32,
    closed: u32,
    queries: u32,
    modules: u32,
    rows: u32,
    state_stride: u32,
    cur_stride: u32,
    out_stride: u32,
    out_mod_stride: u32,
    msg_stride: u32,
    joined_stride: u32,
    eps: f32,
};
/// Fused `depthMixCur` + `controlJoin` / `controlJoin3` (`width <= 4096`,
/// float4-aligned): computes the mixed vector for each `(token, module)`,
/// stores it into `mixed_out` (deduplicated when `out_mod_stride == 0`), and
/// writes `[rms(mixed); rms(message)]` into `joined[(m*rows+token)*joined_stride]`.
pub fn depthMixCurJoin(
    self: *Backend,
    states: Buffer,
    cur: Buffer,
    queries_buffer: Buffer,
    message: Buffer,
    mixed_out: Buffer,
    joined: Buffer,
    width: usize,
    closed: usize,
    queries: usize,
    modules: usize,
    tokens: usize,
    state_stride: usize,
    cur_stride: usize,
    out_stride: usize,
    out_mod_stride: usize,
    msg_stride: usize,
    joined_stride: usize,
    eps: f32,
) !void {
    if (width == 0 or width > 4096 or width % 4 != 0 or closed + 1 > depth_max_states or tokens == 0 or modules == 0 or !(eps > 0) or !std.math.isFinite(eps)) return error.InvalidShape;
    if (queries != 1 and queries != modules) return error.InvalidShape;
    if (state_stride % 4 != 0 or cur_stride % 4 != 0 or out_stride % 4 != 0 or out_mod_stride % 4 != 0 or msg_stride % 4 != 0 or joined_stride % 4 != 0) return error.InvalidShape;
    if (states.offset % 16 != 0 or cur.offset % 16 != 0 or queries_buffer.offset % 16 != 0 or message.offset % 16 != 0 or mixed_out.offset % 16 != 0 or joined.offset % 16 != 0) return error.InvalidShape;
    if ((closed > 0 and state_stride < closed * width) or cur_stride < width or out_stride < (modules - 1) * out_mod_stride + width or msg_stride < modules * width or joined_stride < 2 * width) return error.InvalidShape;
    const states_len = if (closed == 0) 0 else ((tokens - 1) * state_stride + closed * width) * 4;
    const cur_len = ((tokens - 1) * cur_stride + width) * 4;
    const msg_len = ((tokens - 1) * msg_stride + modules * width) * 4;
    const out_len = ((tokens - 1) * out_stride + (modules - 1) * out_mod_stride + width) * 4;
    const join_len = ((modules * tokens - 1) * joined_stride + 2 * width) * 4;
    if (states.len < states_len or cur.len < cur_len or queries_buffer.len < queries * width * 4 or message.len < msg_len or mixed_out.len < out_len or joined.len < join_len) return error.InvalidShape;
    if (Buffer.overlaps(mixed_out, out_len, joined, join_len)) return error.InvalidShape;
    const p: DepthMixCurJoinParams = .{
        .width = @intCast(width),
        .closed = @intCast(closed),
        .queries = @intCast(queries),
        .modules = @intCast(modules),
        .rows = @intCast(tokens),
        .state_stride = @intCast(state_stride),
        .cur_stride = @intCast(cur_stride),
        .out_stride = @intCast(out_stride),
        .out_mod_stride = @intCast(out_mod_stride),
        .msg_stride = @intCast(msg_stride),
        .joined_stride = @intCast(joined_stride),
        .eps = eps,
    };
    try self.dispatch(.depth_mix_cur_join, &.{ states, cur, queries_buffer, message, mixed_out, joined }, p, @intCast(tokens * modules), 256, .{});
}

pub const ControlJoinParams = extern struct { width: u32, rows: u32, current_stride: u32, message_stride: u32, joined_stride: u32, eps: f32 };
/// `cpu.depth.control`'s product input: `joined[row] = [rms(current[row]);
/// rms(message[row])]` (`2 · width` floats, no gain). `joined` must not
/// overlap the inputs.
pub fn controlJoin(self: *Backend, current: Buffer, message: Buffer, joined: Buffer, width: usize, rows: usize, current_stride: usize, message_stride: usize, joined_stride: usize, eps: f32) !void {
    if (width == 0 or rows == 0 or current_stride < width or message_stride < width or joined_stride < 2 * width or !(eps > 0) or !std.math.isFinite(eps)) return error.InvalidShape;
    const joined_len = ((rows - 1) * joined_stride + 2 * width) * 4;
    const current_len = ((rows - 1) * current_stride + width) * 4;
    const message_len = ((rows - 1) * message_stride + width) * 4;
    if (current.len < current_len or message.len < message_len or joined.len < joined_len) return error.InvalidShape;
    if (Buffer.overlaps(joined, joined_len, current, current_len) or Buffer.overlaps(joined, joined_len, message, message_len)) return error.InvalidShape;
    const p: ControlJoinParams = .{ .width = @intCast(width), .rows = @intCast(rows), .current_stride = @intCast(current_stride), .message_stride = @intCast(message_stride), .joined_stride = @intCast(joined_stride), .eps = eps };
    try self.dispatch(.control_join, &.{ current, message, joined }, p, @intCast(2 * rows), 256, .{});
}

pub const ControlBlendParams = extern struct { width: u32, rows: u32, current_stride: u32, message_stride: u32, gate_stride: u32, out_stride: u32 };
/// `output = (1 − tanh(forget)) ⊙ current + tanh(gain) ⊙ message` per row,
/// `gain` and `forget` rows `gate_stride` apart. `output` may alias
/// `current` exactly (same offset and stride); it must not overlap the
/// other inputs.
pub fn controlBlend(self: *Backend, current: Buffer, message: Buffer, gain: Buffer, forget: Buffer, output: Buffer, width: usize, rows: usize, current_stride: usize, message_stride: usize, gate_stride: usize, out_stride: usize) !void {
    if (width == 0 or rows == 0 or current_stride < width or message_stride < width or gate_stride < width or out_stride < width) return error.InvalidShape;
    const len = struct {
        fn of(r: usize, stride: usize, w: usize) usize {
            return ((r - 1) * stride + w) * 4;
        }
    }.of;
    const out_len = len(rows, out_stride, width);
    if (current.len < len(rows, current_stride, width) or message.len < len(rows, message_stride, width) or gain.len < len(rows, gate_stride, width) or forget.len < len(rows, gate_stride, width) or output.len < out_len) return error.InvalidShape;
    const aliased = output.id == current.id and output.offset == current.offset and out_stride == current_stride;
    if (!aliased and Buffer.overlaps(output, out_len, current, len(rows, current_stride, width))) return error.InvalidShape;
    if (Buffer.overlaps(output, out_len, message, len(rows, message_stride, width)) or Buffer.overlaps(output, out_len, gain, len(rows, gate_stride, width)) or Buffer.overlaps(output, out_len, forget, len(rows, gate_stride, width))) return error.InvalidShape;
    const p: ControlBlendParams = .{ .width = @intCast(width), .rows = @intCast(rows), .current_stride = @intCast(current_stride), .message_stride = @intCast(message_stride), .gate_stride = @intCast(gate_stride), .out_stride = @intCast(out_stride) };
    try self.dispatch(.control_blend, &.{ current, message, gain, forget, output }, p, perElement(width * rows), 256, .{});
}

pub const control_max_rank = 128;
pub const ControlApplyParams = extern struct { width: u32, rank: u32, current_stride: u32, message_stride: u32, rank_stride: u32, out_stride: u32 };
/// Fused F32 loop controller gain + forget + blend: `output = (1 - tanh(W_f ·
/// h)) ⊙ current + tanh(W_g · h) ⊙ message` per row, `output` may alias
/// `current` exactly. Requires `rank` a multiple of 16 (<= 128) and 16-byte
/// aligned F32 weight matrices `[width, rank]`.
pub fn controlApply(self: *Backend, current: Buffer, message: Buffer, rank_in: Buffer, gain_w: Buffer, forget_w: Buffer, output: Buffer, width: usize, rank: usize, rows: usize, current_stride: usize, message_stride: usize, rank_stride: usize, out_stride: usize) !void {
    if (width == 0 or rank == 0 or rank > control_max_rank or rank % 16 != 0 or rows == 0) return error.InvalidShape;
    if (current_stride < width or message_stride < width or rank_stride < rank or out_stride < width) return error.InvalidShape;
    if (gain_w.offset % 16 != 0 or forget_w.offset % 16 != 0 or gain_w.len < width * rank * 4 or forget_w.len < width * rank * 4) return error.InvalidShape;
    const len = struct {
        fn of(r: usize, stride: usize, w: usize) usize {
            return ((r - 1) * stride + w) * 4;
        }
    }.of;
    const out_len = len(rows, out_stride, width);
    if (current.len < len(rows, current_stride, width) or message.len < len(rows, message_stride, width) or rank_in.len < len(rows, rank_stride, rank) or output.len < out_len) return error.InvalidShape;
    const aliased = output.id == current.id and output.offset == current.offset and out_stride == current_stride;
    if (!aliased and Buffer.overlaps(output, out_len, current, len(rows, current_stride, width))) return error.InvalidShape;
    if (Buffer.overlaps(output, out_len, message, len(rows, message_stride, width)) or Buffer.overlaps(output, out_len, rank_in, len(rows, rank_stride, rank))) return error.InvalidShape;
    const p: ControlApplyParams = .{ .width = @intCast(width), .rank = @intCast(rank), .current_stride = @intCast(current_stride), .message_stride = @intCast(message_stride), .rank_stride = @intCast(rank_stride), .out_stride = @intCast(out_stride) };
    try self.dispatch2(.control_apply, &.{ current, message, rank_in, gain_w, forget_w, output }, p, @intCast(@divCeil(width, 64)), @intCast(rows), 256);
}

pub const ControlJoin3Params = extern struct { width: u32, rows: u32, current_stride: u32, current_mod_stride: u32, message_stride: u32, joined_stride: u32, eps: f32 };
/// Batched `controlJoin` over 3 attention modules `(q, k, v)`: module `m` reads
/// `current + row * current_stride + m * current_mod_stride` (`current_mod_stride
/// = 0` shares one vector across all 3 modules) and `message + row *
/// message_stride + m * width`, writing `joined[(m * rows + row) * joined_stride]`.
pub fn controlJoin3(self: *Backend, current: Buffer, message: Buffer, joined: Buffer, width: usize, rows: usize, current_stride: usize, current_mod_stride: usize, message_stride: usize, joined_stride: usize, eps: f32) !void {
    if (width == 0 or rows == 0 or current_stride < 2 * current_mod_stride + width or message_stride < 3 * width or joined_stride < 2 * width or !(eps > 0) or !std.math.isFinite(eps)) return error.InvalidShape;
    const cur_len = ((rows - 1) * current_stride + 2 * current_mod_stride + width) * 4;
    const msg_len = ((rows - 1) * message_stride + 3 * width) * 4;
    const join_len = ((3 * rows - 1) * joined_stride + 2 * width) * 4;
    if (current.len < cur_len or message.len < msg_len or joined.len < join_len) return error.InvalidShape;
    if (Buffer.overlaps(joined, join_len, current, cur_len) or Buffer.overlaps(joined, join_len, message, msg_len)) return error.InvalidShape;
    const p: ControlJoin3Params = .{ .width = @intCast(width), .rows = @intCast(rows), .current_stride = @intCast(current_stride), .current_mod_stride = @intCast(current_mod_stride), .message_stride = @intCast(message_stride), .joined_stride = @intCast(joined_stride), .eps = eps };
    try self.dispatch2(.control_join3, &.{ current, message, joined }, p, 6, @intCast(rows), 256);
}

pub const ControlDown3Params = extern struct { columns: u32, rank: u32, rows: u32, joined_stride: u32, rank_stride: u32, down_off: [3]u32 };
/// Batched 3-module F32 down projection over a shared mapped weight span:
/// `down_off[m]` are 16-byte aligned byte offsets into `weights`.
pub fn controlDown3(self: *Backend, weights: Buffer, down_off: [3]u32, joined: Buffer, rank_out: Buffer, columns: usize, rank: usize, rows: usize, joined_stride: usize, rank_stride: usize) !void {
    if (columns == 0 or columns % 16 != 0 or rank == 0 or rows == 0 or joined_stride < columns or rank_stride < rank) return error.InvalidShape;
    if (joined.offset % 16 != 0 or joined_stride % 4 != 0 or weights.offset % 16 != 0) return error.InvalidShape;
    const mat_bytes = rank * columns * 4;
    for (down_off) |off| if (off % 16 != 0 or @as(usize, off) + mat_bytes > weights.len) return error.InvalidShape;
    const join_len = ((3 * rows - 1) * joined_stride + columns) * 4;
    const out_len = ((3 * rows - 1) * rank_stride + rank) * 4;
    if (joined.len < join_len or rank_out.len < out_len or Buffer.overlaps(rank_out, out_len, joined, join_len)) return error.InvalidShape;
    const p: ControlDown3Params = .{ .columns = @intCast(columns), .rank = @intCast(rank), .rows = @intCast(rows), .joined_stride = @intCast(joined_stride), .rank_stride = @intCast(rank_stride), .down_off = down_off };
    try self.dispatch2(.control_down3, &.{ weights, joined, rank_out }, p, @intCast(3 * rank), @intCast(rows), 32);
}

pub const ControlApply3Params = extern struct { width: u32, rank: u32, rows: u32, groups_per_mod: u32, current_stride: u32, current_mod_stride: u32, message_stride: u32, rank_stride: u32, out_stride: u32, gain_off: [3]u32, forget_off: [3]u32 };
/// Batched 3-module fused gain + forget + blend reading `current` with per-
/// module offset `current_mod_stride` (`0` shares one input across all 3
/// modules) and writing `output` (`out_stride`). `output` may alias `current`
/// identically when `current_mod_stride == width`.
pub fn controlApply3(self: *Backend, current: Buffer, message: Buffer, rank_in: Buffer, weights: Buffer, output: Buffer, gain_off: [3]u32, forget_off: [3]u32, width: usize, rank: usize, rows: usize, current_stride: usize, current_mod_stride: usize, message_stride: usize, rank_stride: usize, out_stride: usize) !void {
    if (width == 0 or rank == 0 or rank > control_max_rank or rank % 16 != 0 or rows == 0) return error.InvalidShape;
    if (current_stride < 2 * current_mod_stride + width or message_stride < 3 * width or rank_stride < rank or out_stride < 3 * width or weights.offset % 16 != 0) return error.InvalidShape;
    const mat_bytes = width * rank * 4;
    for (gain_off) |off| if (off % 16 != 0 or @as(usize, off) + mat_bytes > weights.len) return error.InvalidShape;
    for (forget_off) |off| if (off % 16 != 0 or @as(usize, off) + mat_bytes > weights.len) return error.InvalidShape;
    const cur_len = ((rows - 1) * current_stride + 2 * current_mod_stride + width) * 4;
    const msg_len = ((rows - 1) * message_stride + 3 * width) * 4;
    const r_len = ((3 * rows - 1) * rank_stride + rank) * 4;
    const out_len = ((rows - 1) * out_stride + 3 * width) * 4;
    if (current.len < cur_len or message.len < msg_len or rank_in.len < r_len or output.len < out_len) return error.InvalidShape;
    const aliased = output.id == current.id and output.offset == current.offset and out_stride == current_stride and current_mod_stride == width;
    if (!aliased and Buffer.overlaps(output, out_len, current, cur_len)) return error.InvalidShape;
    if (Buffer.overlaps(output, out_len, message, msg_len) or Buffer.overlaps(output, out_len, rank_in, r_len)) return error.InvalidShape;
    const gpm = @divCeil(width, 64);
    const p: ControlApply3Params = .{ .width = @intCast(width), .rank = @intCast(rank), .rows = @intCast(rows), .groups_per_mod = @intCast(gpm), .current_stride = @intCast(current_stride), .current_mod_stride = @intCast(current_mod_stride), .message_stride = @intCast(message_stride), .rank_stride = @intCast(rank_stride), .out_stride = @intCast(out_stride), .gain_off = gain_off, .forget_off = forget_off };
    try self.dispatch2(.control_apply3, &.{ current, message, rank_in, weights, output }, p, @intCast(3 * gpm), @intCast(rows), 256);
}
