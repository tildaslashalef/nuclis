//! Gemma 4's audio Metal kernels (`audio.gemma4a`) against the CPU reference.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const common = @import("common.zig");
const Backend = common.Backend;
const expectClose = common.expectClose;
const upload = common.upload;

/// Gemma 4's audio attention and light convolution against the CPU
/// reference's (`audio.gemma4a`), on random rows: 40 rows span four chunks,
/// so a query's window crosses chunk edges and the clip's start.
pub fn checkAudioKernels(alloc: std.mem.Allocator, b: *Backend) !void {
    const a = inference.audio.gemma4a;
    const rows: usize = 40;
    var prng = std.Random.DefaultPrng.init(0xa0d1);
    const random = prng.random();
    const q = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(q);
    const k = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(k);
    const v = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(v);
    const relk = try alloc.alloc(f32, a.relative * a.hidden);
    defer alloc.free(relk);
    var pds: [a.head_dim]f32 = undefined;
    for ([_][]f32{ q, k, v, relk }) |values| for (values) |*x| {
        x.* = random.floatNorm(f32) * 2;
    };
    for (&pds) |*x| x.* = 0.05 + random.float(f32);
    var scale: [a.head_dim]f32 = undefined;
    a.queryScale(&pds, &scale);
    // The CPU reference scales its copies; the kernel scales as it reads.
    const qs = try alloc.dupe(f32, q);
    defer alloc.free(qs);
    for (0..rows * a.heads) |r| for (qs[r * a.head_dim ..][0..a.head_dim], scale) |*x, s| {
        x.* *= s;
    };
    const ks = try alloc.dupe(f32, k);
    defer alloc.free(ks);
    for (ks) |*x| x.* *= a.key_scale;
    const want = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(want);
    a.attention(qs, ks, v, relk, rows, want);
    const out = try b.create(rows * a.hidden * 4);
    try b.begin();
    try b.audioAttention(try upload(b, q), try upload(b, k), try upload(b, v), try upload(b, relk), try upload(b, &scale), out, rows, a.key_scale, a.logit_cap);
    try b.commit();
    var worst: check_stats.Worst = .{};
    for (out.floats()[0 .. rows * a.hidden], want) |got, w| worst.observe(@abs(got - w) / @max(1, @abs(w)));
    if (!worst.within(2e-5)) {
        std.debug.print("audio_attention: worst relative difference {e}\n", .{worst.shown()});
        return error.MetalMismatch;
    }
    const start = try alloc.alloc(f32, rows * 2 * a.hidden);
    defer alloc.free(start);
    for (start) |*x| x.* = random.floatNorm(f32) * 3;
    const dw = try alloc.alloc(f32, a.hidden * a.conv_kernel);
    defer alloc.free(dw);
    for (dw) |*x| x.* = random.floatNorm(f32);
    a.gluConv(start, dw, rows, want);
    try b.begin();
    try b.gluConv(try upload(b, start), try upload(b, dw), out, rows, a.hidden);
    try b.commit();
    for (out.floats()[0 .. rows * a.hidden], want) |got, w| try expectClose("glu_conv", got, w, 1e-5 * @max(1, @abs(w)));
    std.debug.print("audio attention (40 rows across four chunks) and the GLU depthwise convolution vs the CPU reference: attention worst relative {e:.2} (bound 2e-5)\n", .{worst.shown()});
}
