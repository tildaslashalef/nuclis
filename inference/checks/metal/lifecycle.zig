//! Backend lifecycle checks of the Metal fixture check: buffer wrap and
//! unwrap, `metal.Created` cleanup, discarded recordings, the long-buffer
//! tick, the recording contract, and per-dispatch profiling.
const std = @import("std");
const inference = @import("inference");
const common = @import("common.zig");
const Backend = common.Backend;
const Buffer = common.Buffer;
const QuantFixture = common.QuantFixture;
const openBackend = common.openBackend;
const expectClose = common.expectClose;
const uploadBytes = common.uploadBytes;
const tiledMatrix = common.tiledMatrix;
const tiledMatrixRows = common.tiledMatrixRows;

/// Recording contract: dispatch outside begin/commit is rejected, and a
/// committed empty pass is fine.
pub fn checkRecordingContract(b: *Backend) !void {
    const x = try b.create(64);
    if (b.add(x, x, 16)) |_| return error.ExpectedNotRecording else |err| if (err != error.MetalNotRecording) return err;
    try b.begin();
    try b.commit();
}

/// Profiling: with a capacity of three timed dispatches per command buffer,
/// five recorded dispatches (two matvecs on a 35x1280 Q4_K matrix, three
/// adds) must yield three timed and two unsampled, keyed by kernel and
/// shape, with weight bytes attributed to the matvecs and results unchanged
/// by the per-dispatch encoders. `clear` empties the totals. Then the
/// benchmark control's dispatched kernels.
pub fn checkProfiling(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var diagnostic: [512]u8 = @splat(0);
    b.enableProfiling(3, &diagnostic) catch |err| {
        std.debug.print("profiling: {s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
        return err;
    };
    if (b.enableProfiling(3, &diagnostic)) |_| return error.ProfilingEnabledTwice else |err| if (err != error.MetalAlreadyRecording) return err;
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var sample_bytes: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
        sample_bytes = sample.bytes;
        break;
    };
    const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, 12, 35, 1280);
    defer alloc.free(region);
    const matrix: inference.cpu.Matrix = .{ .rows = 35, .columns = 1280, .encoding = 12, .bytes = region };
    const weights = try uploadBytes(b, region);
    const input = try b.create(1280 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 7)) / 7 - 0.5;
    const out = try b.create(35 * 4);
    const sum = try b.create(35 * 4);
    var expected: [35]f32 = undefined;
    var decoded: [1280]f32 = undefined;
    try inference.cpu.matvec(io, matrix, input.floats(), &expected, &decoded);
    try b.begin();
    try b.matvec(weights, matrix, input, out);
    try b.matvec(weights, matrix, input, sum);
    try b.add(sum, out, 35);
    try b.add(sum, out, 35);
    try b.add(sum, out, 35);
    try b.commit();
    for (sum.floats(), expected) |got, want| try expectClose("profiled matvec + adds", got, 4 * want, 1e-4 * @max(1, @abs(want)));
    const p = &b.profile.?;
    if (p.command_buffers != 1 or p.unsampled != 2 or p.pending.items.len != 0 or p.totals.count() != 2) {
        std.debug.print("profile: buffers {d} unsampled {d} pending {d} keys {d}\n", .{ p.command_buffers, p.unsampled, p.pending.items.len, p.totals.count() });
        return error.ProfileAccountingMismatch;
    }
    const mv = p.totals.get(.{ .kernel = .matvec_q4_k, .encoding = 12, .rows = 35, .columns = 1280 }) orelse return error.ProfileKeyMissing;
    const add = p.totals.get(.{ .kernel = .add, .encoding = null, .rows = 0, .columns = 0 }) orelse return error.ProfileKeyMissing;
    if (mv.dispatches != 2 or mv.bytes != 2 * region.len or !(mv.seconds > 0) or add.dispatches != 1 or add.bytes != 0 or !(add.seconds > 0)) {
        std.debug.print("profile: matvec {d} dispatches {d} bytes {d} s; add {d} dispatches {d} s\n", .{ mv.dispatches, mv.bytes, mv.seconds, add.dispatches, add.seconds });
        return error.ProfileTotalsMismatch;
    }
    // Encoder stamps lie inside the command buffer's GPU span, so their sum
    // cannot exceed it; the difference is the encoder-boundary cost.
    // Encoder stamps and the command buffer's GPUStart/EndTime come from
    // the same timeline but are sampled independently, and the overrun
    // grows with the span when the GPU runs slow: 22 µs on a 63 µs span,
    // 120 µs on a 597 µs one. Allow 40 µs or a quarter of the span.
    const attributed = mv.seconds + add.seconds;
    std.debug.print("profile check: command buffer {d:.1} us, attributed {d:.1} us\n", .{ p.gpu_seconds * 1e6, attributed * 1e6 });
    if (!(p.gpu_seconds + @max(40e-6, p.gpu_seconds / 4) >= attributed)) return error.ProfileExceedsCommandBuffer;
    p.clear();
    if (p.totals.count() != 0 or p.command_buffers != 0 or p.unsampled != 0) return error.ProfileClearFailed;
    // An empty pass commits nothing and must not count as a command buffer.
    try b.begin();
    try b.commit();
    if (p.command_buffers != 0) return error.ProfileCountedEmptyPass;

    // The benchmark control must remain a tile when production routes two
    // tokens to the multi-row matvec. Assert the dispatched kernels.
    const tile_matrix: inference.cpu.Matrix = .{ .rows = 32, .columns = 1280, .encoding = 12, .bytes = region[0 .. 32 * (region.len / 35)] };
    const batch_input = try b.create(Backend.matmulPadded(2) * 1280 * 4);
    for (batch_input.floats(), 0..) |*x, i| x.* = input.floats()[i % 1280];
    const batch_out = try b.create(Backend.matmulPadded(2) * 32 * 4);
    try b.begin();
    try b.matmulTile(weights, tile_matrix, batch_input, 1280, batch_out, 32, 2);
    try b.matmul(weights, tile_matrix, batch_input, 1280, batch_out, 32, 2);
    try b.commit();
    inline for (.{ .matmul_q4_k_8, .matvec_rows_q4_k_t2 }) |kernel| {
        const total = p.totals.get(.{ .kernel = kernel, .encoding = 12, .rows = 32, .columns = 1280 }) orelse return error.BenchmarkControlKernelMissing;
        if (total.dispatches != 1) return error.BenchmarkControlDispatchMismatch;
    }
}

/// `unwrap` releases the bridge's no-copy buffer: a stale handle to the
/// range fails its dispatch, the map forgets it, and the range wraps again
/// (at another length) for as many rounds as a long-lived server re-plans.
pub fn checkUnwrap(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const page = std.heap.pageSize();
    const memory = try std.heap.page_allocator.alloc(u8, 4 * page);
    defer std.heap.page_allocator.free(memory);
    @memset(memory, 0);
    const other = try b.create(page);
    const rounds = 1000;
    var last: ?Buffer = null;
    for (0..rounds) |i| {
        const bytes = memory[0 .. page * (1 + i % 3)];
        const wrapped = try b.wrap(bytes);
        if (last) |stale| if (stale.id == wrapped.id) return error.WrappedIdReused;
        b.unwrap(bytes);
        last = wrapped;
    }
    if (b.wrapped.count() != 0) return error.UnwrapKeptEntry;
    try b.begin();
    if (b.copy(other, last.?, page / 4)) |_| return error.UnwrappedBufferStillBound else |err| if (err != error.MetalExecutionFailed) return err;
    b.discard();
    std.debug.print("wrap/unwrap x{d}: each round's no-copy buffer released, a stale handle refused\n", .{rounds});
}

/// `metal.Created` releases every buffer it recorded when a plan's `init`
/// fails part way: each record allocation fails in turn, inside `topk`'s six
/// creations among them, and the backend's created bytes return to their
/// baseline every time.
pub fn checkCreated(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const base = b.created_bytes;
    var failures: usize = 0;
    var part_way: usize = 0;
    var index: usize = 0;
    while (true) : (index += 1) {
        var failing: std.testing.FailingAllocator = .init(alloc, .{ .fail_index = index, .resize_fail_index = index });
        var created: inference.metal.Created = .init(failing.allocator(), b);
        defer created.deinit();
        const made: ?anyerror = blk: {
            _ = created.create(256) catch |err| break :blk err;
            for (0..3) |_| _ = created.topk(16) catch |err| break :blk err;
            _ = created.create(64) catch |err| break :blk err;
            break :blk null;
        };
        if (made) |err| {
            if (err != error.OutOfMemory) return err;
            failures += 1;
            if (created.buffers.items.len > 0) part_way += 1;
            created.releaseAll();
            if (b.created_bytes != base) return error.CreatedLeaked;
            continue;
        }
        if (created.buffers.items.len != 20) return error.CreatedMiscounted;
        created.releaseAll();
        if (b.created_bytes != base) return error.CreatedLeaked;
        break;
    }
    if (part_way == 0) return error.CreatedNotExercised;
    std.debug.print("Created: {d} failed inits ({d} part way), every buffer released\n", .{ failures, part_way });
}

/// A discarded recording runs none of its dispatches, leaves the backend
/// able to record again, and drops its profile entries; a backend destroyed
/// mid-recording returns instead of waiting on a buffer never committed.
pub fn checkDiscard(alloc: std.mem.Allocator) !void {
    const count = 1024;
    for ([_]bool{ false, true }) |profiled| {
        var backend = try openBackend(alloc);
        defer backend.deinit();
        const b = &backend;
        if (profiled) {
            var diagnostic: [512]u8 = @splat(0);
            try b.enableProfiling(64, &diagnostic);
        }
        const x = try b.create(count * 4);
        const y = try b.create(count * 4);
        @memset(x.floats(), 1);
        @memset(y.floats(), 1);
        b.discard(); // idle: a no-op
        try b.begin();
        for (0..8) |_| try b.add(x, y, count);
        b.discard();
        if (b.recording) return error.DiscardStillRecording;
        for (x.floats()) |v| if (v != 1) return error.DiscardedWorkRan;
        try b.begin();
        try b.add(x, y, count);
        try b.commit();
        for (x.floats()) |v| if (v != 2) return error.MetalMismatch;
        if (b.profile) |p| {
            var dispatches: u64 = 0;
            var totals = p.totals.valueIterator();
            while (totals.next()) |t| dispatches += t.dispatches;
            if (dispatches + p.unsampled != 1 or p.command_buffers != 1) return error.DiscardLeakedProfile;
        }
    }
    var backend = try openBackend(alloc);
    const x = try backend.create(count * 4);
    try backend.begin();
    try backend.add(x, x, count);
    backend.deinit();
    std.debug.print("discard: recorded work dropped, plain and profiled; deinit while recording returns\n", .{});
}

/// The tick fires while a long command buffer runs and stays silent for a
/// short one: 600 back-to-back matvecs over a 200 MB Q4_0 matrix hold the GPU
/// about 600 ms, past several intervals; a single one completes before the first.
pub fn checkTick(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/simple.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var sample_bytes: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == 2) {
        sample_bytes = sample.bytes;
        break;
    };
    const rows: usize = 69632;
    const columns: usize = 5120;
    const region = try tiledMatrixRows(alloc, sample_bytes orelse return error.FixtureMissing, 2, rows, columns);
    defer alloc.free(region);
    const weights = try b.create(region.len);
    @memcpy(weights.host[0..region.len], region);
    const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = 2, .bytes = region };
    const input = try b.create(columns * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(rows * 4);
    const Counter = struct {
        calls: usize = 0,
        fn tick(context: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.calls += 1;
        }
    };
    var counter: Counter = .{};
    b.tick = .{ .context = &counter, .call = Counter.tick };
    try b.begin();
    for (0..600) |_| try b.matvec(weights, matrix, input, output);
    try b.commit();
    const long_calls = counter.calls;
    counter.calls = 0;
    try b.begin();
    try b.matvec(weights, matrix, input, output);
    try b.commit();
    b.tick = null;
    std.debug.print("tick: {d} calls over 600 matvecs ({d:.0} ms of GPU time), {d} over one\n", .{ long_calls, b.gpuSeconds() * 1e3, counter.calls });
    if (long_calls < 4) return error.TickDidNotFire;
    if (counter.calls != 0) return error.TickFiredOnShortWait;
}

/// Shared events (`MTLSharedEvent`): recording contract, GPU->CPU->GPU
/// handoff inside a single command buffer with overlapped GPU compute between
/// signal and wait, multi-round monotonic values, timeout, and clean destroy.
pub fn checkEvents(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;

    const ev = try b.eventCreate();
    // Outside a command buffer, encodeSignalEvent and encodeWaitEvent fail.
    if (b.encodeSignalEvent(ev, 1)) |_| return error.ExpectedNotRecording else |err| if (err != error.MetalNotRecording) return err;
    if (b.encodeWaitEvent(ev, 1)) |_| return error.ExpectedNotRecording else |err| if (err != error.MetalNotRecording) return err;
    // Unsignaled event times out cleanly on CPU wait.
    if (try b.eventWaitCpu(ev, 1, 15)) return error.UnexpectedEventSignal;

    const count = 256;
    const x = try b.create(count * 4);
    const y = try b.create(count * 4);
    const z = try b.create(count * 4);
    @memset(x.floats(), 1);
    @memset(y.floats(), 2);
    @memset(z.floats(), 5);

    const WorkerCtx = struct {
        b: *Backend,
        ev: inference.metal.Event,
        x: Buffer,
        failed: bool = false,

        fn run(ctx: *@This()) void {
            // Round 1: wait for GPU signal 1, verify x == 3, rewrite x = 10, signal 2.
            const ok1 = ctx.b.eventWaitCpu(ctx.ev, 1, 5000) catch {
                ctx.failed = true;
                ctx.b.eventSignalCpu(ctx.ev, 4) catch {};
                return;
            };
            if (!ok1) {
                ctx.failed = true;
                ctx.b.eventSignalCpu(ctx.ev, 4) catch {};
                return;
            }
            for (ctx.x.floats()) |v| if (v != 3) {
                ctx.failed = true;
            };
            @memset(ctx.x.floats(), 10);
            ctx.b.eventSignalCpu(ctx.ev, 2) catch {
                ctx.failed = true;
                return;
            };

            // Round 2: wait for GPU signal 3, verify x == 12, rewrite x = 20, signal 4.
            const ok2 = ctx.b.eventWaitCpu(ctx.ev, 3, 5000) catch {
                ctx.failed = true;
                ctx.b.eventSignalCpu(ctx.ev, 4) catch {};
                return;
            };
            if (!ok2) {
                ctx.failed = true;
                ctx.b.eventSignalCpu(ctx.ev, 4) catch {};
                return;
            }
            for (ctx.x.floats()) |v| if (v != 12) {
                ctx.failed = true;
            };
            @memset(ctx.x.floats(), 20);
            ctx.b.eventSignalCpu(ctx.ev, 4) catch {
                ctx.failed = true;
            };
        }
    };

    var ctx: WorkerCtx = .{ .b = b, .ev = ev, .x = x };
    const worker = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx});

    try b.begin();
    // Segment 1: GPU computes x = 1 + 2 = 3, signals 1, runs independent work on z, waits 2, computes x = 10 + 2 = 12.
    try b.add(x, y, count);
    try b.encodeSignalEvent(ev, 1);
    try b.add(z, y, count);
    try b.encodeWaitEvent(ev, 2);
    try b.add(x, y, count);
    // Segment 2: GPU signals 3, runs more work on z, waits 4, computes x = 20 + 2 = 22.
    try b.encodeSignalEvent(ev, 3);
    try b.add(z, y, count);
    try b.encodeWaitEvent(ev, 4);
    try b.add(x, y, count);
    try b.commit();
    worker.join();

    if (ctx.failed) return error.EventOrderMismatch;
    for (x.floats()) |v| if (v != 22) return error.MetalMismatch;
    for (z.floats()) |v| if (v != 9) return error.MetalMismatch;

    // Destroyed event is refused cleanly and releases any pending listener.
    b.eventDestroy(ev);
    if (b.eventSignalCpu(ev, 5)) |_| return error.DestroyedEventAccepted else |err| if (err != error.MetalExecutionFailed) return err;
    if (b.eventWaitCpu(ev, 5, 10)) |_| return error.DestroyedEventAccepted else |err| if (err != error.MetalExecutionFailed) return err;
    std.debug.print("events: single-CB GPU->CPU->GPU x2 overlap verified, timeout & destroy clean\n", .{});
}
