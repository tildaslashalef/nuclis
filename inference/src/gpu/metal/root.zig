//! Metal backend: a thin Zig layer over the recording bridge. `Backend` owns
//! the device handle and compiled pipelines, hands out `Buffer` handles, and
//! records typed kernel dispatches between `begin()` and `commit()`. It knows
//! kernel contracts and shapes, not model semantics: layer schedules belong to
//! model adapters that call these encoders.
//!
//! Ownership: created buffers live until `deinit`. Wrapped buffers borrow the
//! caller's page-backed memory, which must outlive the backend or its `unwrap`. `commit()`
//! waits for completion, so CPU access to any buffer after it is race-free;
//! `discard()` drops a recording on an error path without running it.
//!
//! Profiling (`enableProfiling`) times every dispatch with GPU timestamps and
//! accumulates them per kernel and shape in `Profile`. It is a diagnostic
//! mode: each dispatch then runs in its own encoder, which costs GPU time that
//! the report exposes rather than hides.
//!
//! Layout: `kernels.zig` assembles the Metal source and names the kernels,
//! `profile.zig` holds the timing types, and each `ops/<kind>.zig` encodes the
//! kernels of `kernels/<kind>.metal`; `Backend` aliases their functions, so a
//! new encoder is its function plus one alias line below.
const std = @import("std");
const cpu = @import("../../cpu/root.zig");
const quant = @import("../../core/quant/decode.zig");
/// Storage precision of an attention cache the attention encoders read.
pub const Precision = @import("../../core/runtime/session.zig").Precision;
pub const enabled = @import("build_options").metal;

const Binding = extern struct { buffer: u32, offset: usize };
extern fn nu_metal_create([*]const u8, usize, [*]u8, usize) ?*anyopaque;
extern fn nu_metal_destroy(*anyopaque) void;
extern fn nu_metal_pipeline(*anyopaque, [*:0]const u8, *u32, [*]u8, usize) c_int;
extern fn nu_metal_pipeline_stats(*anyopaque, u32, *[3]u32) c_int;
extern fn nu_metal_buffer_create(*anyopaque, usize, *u32) c_int;
extern fn nu_metal_buffer_wrap(*anyopaque, [*]const u8, usize, *u32, *usize) c_int;
extern fn nu_metal_buffer_contents(*anyopaque, u32) ?[*]u8;
extern fn nu_metal_buffer_release(*anyopaque, u32) c_int;
extern fn nu_metal_begin(*anyopaque, concurrent: c_int) c_int;
extern fn nu_metal_dispatch(*anyopaque, u32, [*]const Binding, u32, ?*const anyopaque, usize, u32, u32, u32, u32) c_int;
extern fn nu_metal_commit(*anyopaque, ?*const fn (?*anyopaque) callconv(.c) void, ?*anyopaque) c_int;
extern fn nu_metal_discard(*anyopaque) c_int;
extern fn nu_metal_gpu_seconds(*anyopaque) f64;
extern fn nu_metal_profile_enable(*anyopaque, u32, [*]u8, usize) c_int;
extern fn nu_metal_profile_read(*anyopaque, [*]f64, u32) u32;
extern fn nu_metal_capture_next(*anyopaque, [*:0]const u8, [*]u8, usize) c_int;
extern fn nu_metal_event_create(*anyopaque, *u32) c_int;
extern fn nu_metal_event_destroy(*anyopaque, u32) c_int;
extern fn nu_metal_encode_signal_event(*anyopaque, u32, u64) c_int;
extern fn nu_metal_encode_wait_event(*anyopaque, u32, u64) c_int;
extern fn nu_metal_event_signal_cpu(*anyopaque, u32, u64) c_int;
extern fn nu_metal_event_wait_cpu(*anyopaque, u32, u64, u64) c_int;

const kernels = @import("kernels.zig");
const source = kernels.source;
const kernel_names = kernels.kernel_names;
pub const Kernel = kernels.Kernel;
/// Whether this module instance compiles the benchmark-only kernels
/// (`kernels.bench_kernels`); only `metal-check`'s does.
pub const bench_kernels = kernels.bench_kernels;
const profile_mod = @import("profile.zig");
pub const Profile = profile_mod.Profile;
pub const Tick = profile_mod.Tick;
pub const PipelineStats = profile_mod.PipelineStats;
const Shape = profile_mod.Shape;

/// A GPU-visible byte range. `slice` derives sub-ranges without new bindings.
/// The init-local buffer recorder a plan's `init` releases on failure.
pub const Created = @import("created.zig").Created;
/// Opaque handle to a Metal shared event (`MTLSharedEvent`) for GPU<->CPU sync.
pub const Event = struct { id: u32 };
pub const Buffer = struct {
    id: u32,
    offset: usize,
    len: usize,
    /// CPU pointer for created buffers; wrapped buffers return the borrowed
    /// memory. Valid to read after `commit()` and to write before `begin()`.
    host: [*]u8,

    pub fn slice(self: Buffer, byte_offset: usize, len: usize) Buffer {
        std.debug.assert(byte_offset + len <= self.len);
        return .{ .id = self.id, .offset = self.offset + byte_offset, .len = len, .host = self.host + byte_offset };
    }
    pub fn floats(self: Buffer) []f32 {
        return @as([*]f32, @ptrCast(@alignCast(self.host)))[0 .. self.len / 4];
    }
    fn binding(self: Buffer) Binding {
        return .{ .buffer = self.id, .offset = self.offset };
    }
    /// Whether `a_len` bytes at `a` and `b_len` bytes at `b` share a byte.
    pub fn overlaps(a: Buffer, a_len: usize, b: Buffer, b_len: usize) bool {
        if (a.id != b.id) return false;
        // Subtraction avoids overflow when validating caller-provided offsets.
        return if (a.offset <= b.offset) b.offset - a.offset < a_len else a.offset - b.offset < b_len;
    }
};

pub const Backend = struct {
    alloc: std.mem.Allocator,
    handle: *anyopaque,
    /// Called from `commit` while a submitted buffer runs; null waits silently.
    tick: ?Tick = null,
    pipelines: [kernel_names.len]u32,
    wrapped: std.AutoHashMapUnmanaged(usize, Buffer) = .empty,
    /// Row-partial buffer of the split-K matvec, created on first use;
    /// benchmark builds only.
    split_scratch: if (bench_kernels) ?Buffer else void = if (bench_kernels) null else {},
    recording: bool = false,
    /// Diagnostic: record the generic `nu_matvec` / `nu_matmul` even when a
    /// specialized kernel applies. `metal-check` compares both paths;
    /// production leaves it off.
    generic_only: bool = false,
    /// Counts at or below this take the register-reuse chunk body on the
    /// 256-wide value geometry it was measured on: 11–16 % faster on the
    /// verify-shaped batches (1–8 rows, which the models send to
    /// `attentionVerify` instead) and 4–13 % at 64 rows, while the
    /// row-split body keeps the 256-row prefill chunks (0–5 % apart, either
    /// way). Zero forces the row-split body everywhere; other widths keep it
    /// because the column split leaves SIMD groups idle below 256.
    attention_reuse_max_rows: usize = 64,
    /// Whether the post-norm and q/k-norm fusions dispatch (`rmsNormAdd`,
    /// `addRmsNorm`, `rmsNormRope`). False makes each helper run the pair it
    /// replaces, so a benchmark can take the interleaved unfused control.
    fused_norms: bool = true,
    /// Present after `enableProfiling`; read it after `commit()`.
    profile: ?Profile = null,
    /// Bytes of the buffers `create` made and `release` has not freed: the
    /// device memory this backend owns, beside the wrapped (borrowed) ranges.
    created_bytes: u64 = 0,
    /// The adapters `attachLora` uploaded; null adds no work to any encoder.
    lora: ?lora_ops.LoraGpu = null,

    pub fn init(alloc: std.mem.Allocator, diagnostic: []u8) !Backend {
        if (!enabled) return error.MetalNotEnabled;
        const handle = nu_metal_create(source.ptr, source.len, diagnostic.ptr, diagnostic.len) orelse return error.MetalInitializationFailed;
        var self: Backend = .{ .alloc = alloc, .handle = handle, .pipelines = undefined };
        errdefer nu_metal_destroy(handle);
        for (kernel_names, &self.pipelines) |name, *id| {
            if (nu_metal_pipeline(handle, name.ptr, id, diagnostic.ptr, diagnostic.len) != 0) return error.MetalInitializationFailed;
        }
        return self;
    }
    pub fn deinit(self: *Backend) void {
        self.detachLora();
        if (enabled) nu_metal_destroy(self.handle);
        if (self.profile) |*p| p.deinit(self.alloc);
        self.wrapped.deinit(self.alloc);
        self.* = undefined;
    }
    pub fn gpuSeconds(self: *const Backend) f64 {
        if (!enabled) return 0;
        return nu_metal_gpu_seconds(self.handle);
    }
    /// Times every later dispatch; at most `max_dispatches` per command buffer
    /// are sampled (a Qwen token records about 1,240). Once, while not
    /// recording. `diagnostic` receives the device's reason on failure.
    pub fn enableProfiling(self: *Backend, max_dispatches: u32, diagnostic: []u8) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (self.recording or self.profile != null or max_dispatches == 0) return error.MetalAlreadyRecording;
        const durations = try self.alloc.alloc(f64, max_dispatches);
        errdefer self.alloc.free(durations);
        if (nu_metal_profile_enable(self.handle, max_dispatches, diagnostic.ptr, diagnostic.len) != 0) return error.MetalProfilingUnavailable;
        self.profile = .{ .durations = durations };
    }
    /// Records the next submitted command buffer into a new `.gputrace`
    /// document at `path` for Xcode's Metal debugger (counters, limiters,
    /// occupancy). Needs `MTL_CAPTURE_ENABLED=1`; the reason for a refusal is
    /// written to `diagnostic`. Idle only.
    pub fn captureNext(self: *Backend, path: [:0]const u8, diagnostic: []u8) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (self.recording) return error.MetalAlreadyRecording;
        if (nu_metal_capture_next(self.handle, path.ptr, diagnostic.ptr, diagnostic.len) != 0) return error.MetalCaptureUnavailable;
    }
    /// Pairs the bridge's per-dispatch durations with the recorded kernels.
    /// Runs after every commit while profiling, including failed ones, so the
    /// pending list never leaks into the next command buffer. Cannot fail a
    /// finished command buffer: a sample that finds no memory for its key is
    /// counted as unsampled.
    fn account(self: *Backend, gpu_before: f64, completed: bool) void {
        const p = &self.profile.?;
        defer p.pending.clearRetainingCapacity();
        if (!completed or p.paused or p.pending.items.len == 0) return;
        p.command_buffers += 1;
        p.gpu_seconds += nu_metal_gpu_seconds(self.handle) - gpu_before;
        const timed = nu_metal_profile_read(self.handle, p.durations.ptr, @intCast(p.durations.len));
        for (p.pending.items, 0..) |item, i| {
            if (i >= timed or p.durations[i] < 0) {
                p.unsampled += 1;
                continue;
            }
            const entry = p.totals.getOrPutValue(self.alloc, item.key, .{}) catch {
                p.unsampled += 1;
                continue;
            };
            entry.value_ptr.dispatches += 1;
            entry.value_ptr.seconds += p.durations[i];
            entry.value_ptr.bytes += item.bytes;
        }
    }
    pub const pipeline_count = kernel_names.len;
    /// The compiled pipeline `index` (0 ..< `pipeline_count`, the order the
    /// kernels are compiled in) as the Metal compiler sized it.
    pub fn pipelineStats(self: *const Backend, index: usize) PipelineStats {
        if (!enabled) unreachable; // no Backend exists without Metal
        var out: [3]u32 = undefined;
        if (nu_metal_pipeline_stats(self.handle, self.pipelines[index], &out) != 0) unreachable;
        return .{ .name = kernel_names[index], .max_threads = out[0], .execution_width = out[1], .threadgroup_memory = out[2] };
    }

    /// Zero-filled GPU buffer owned by the backend.
    pub fn create(self: *Backend, len: usize) !Buffer {
        if (!enabled) return error.MetalNotEnabled;
        if (len == 0) return error.InvalidShape;
        var id: u32 = undefined;
        if (nu_metal_buffer_create(self.handle, len, &id) != 0) return error.MetalBufferFailed;
        const host = nu_metal_buffer_contents(self.handle, id) orelse return error.MetalBufferFailed;
        self.created_bytes += len;
        return .{ .id = id, .offset = 0, .len = len, .host = host };
    }
    /// Frees a buffer `create` returned (whole, not a slice) while nothing is
    /// recording; every slice of it becomes invalid.
    pub fn release(self: *Backend, buffer: Buffer) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (self.recording or buffer.offset != 0) return error.InvalidShape;
        if (nu_metal_buffer_release(self.handle, buffer.id) != 0) return error.MetalBufferFailed;
        self.created_bytes -|= buffer.len;
    }
    /// Wraps borrowed page-backed memory; repeated wraps of the same start
    /// address reuse the buffer and must request the same length.
    pub fn wrap(self: *Backend, bytes: []const u8) !Buffer {
        if (!enabled) return error.MetalNotEnabled;
        if (bytes.len == 0) return error.InvalidShape;
        const entry = try self.wrapped.getOrPut(self.alloc, @intFromPtr(bytes.ptr));
        if (!entry.found_existing) {
            errdefer _ = self.wrapped.remove(@intFromPtr(bytes.ptr));
            var id: u32 = undefined;
            var offset: usize = undefined;
            if (nu_metal_buffer_wrap(self.handle, bytes.ptr, bytes.len, &id, &offset) != 0) return error.MetalBufferFailed;
            entry.value_ptr.* = .{ .id = id, .offset = offset, .len = bytes.len, .host = @constCast(bytes.ptr) };
        }
        if (entry.value_ptr.len != bytes.len) return error.InvalidShape;
        return entry.value_ptr.*;
    }
    /// Forgets a wrapped range so its memory can be freed and later wrapped
    /// again at another length (a plan's session on `deinit`), and releases
    /// the bridge's no-copy `MTLBuffer` for it. Only valid after the last
    /// `commit` that used it, which the synchronous backend guarantees; while
    /// recording, the bridge refuses the release and keeps the object until
    /// `deinit`. The released id is never reused, so a stale `Buffer` fails
    /// its dispatch instead of aliasing another range.
    pub fn unwrap(self: *Backend, bytes: []const u8) void {
        const entry = self.wrapped.fetchRemove(@intFromPtr(bytes.ptr)) orelse return;
        // `release` refuses offset views, and a wrapped range usually has one.
        if (enabled) _ = nu_metal_buffer_release(self.handle, entry.value.id);
    }

    /// Starts recording; each dispatch sees the writes of those before it.
    pub fn begin(self: *Backend) !void {
        return self.beginPass(false);
    }
    /// `begin` for dispatches of which none reads or writes what another
    /// writes: they may overlap, in any order.
    pub fn beginIndependent(self: *Backend) !void {
        return self.beginPass(true);
    }
    fn beginPass(self: *Backend, independent: bool) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (self.recording) return error.MetalAlreadyRecording;
        if (nu_metal_begin(self.handle, @intFromBool(independent)) != 0) return error.MetalExecutionFailed;
        self.recording = true;
    }
    /// Submits and waits. After it returns, all recorded writes are visible.
    pub fn commit(self: *Backend) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (!self.recording) return error.MetalNotRecording;
        self.recording = false;
        const gpu_before = nu_metal_gpu_seconds(self.handle);
        const completed = nu_metal_commit(self.handle, if (self.tick != null) tickTrampoline else null, self) == 0;
        if (self.profile != null) self.account(gpu_before, completed);
        if (!completed) return error.MetalExecutionFailed;
    }

    /// Drops the open command buffer unsubmitted, so none of its dispatches
    /// run; a no-op when idle. The error-path counterpart of `commit`: model
    /// plans `errdefer` it after `begin`, and the backend can `begin` again.
    pub fn discard(self: *Backend) void {
        if (!enabled or !self.recording) return;
        self.recording = false;
        _ = nu_metal_discard(self.handle);
        if (self.profile) |*p| p.pending.clearRetainingCapacity();
    }

    /// Creates a shared GPU<->CPU synchronization event (initial value 0).
    pub fn eventCreate(self: *Backend) !Event {
        if (!enabled) return error.MetalNotEnabled;
        var id: u32 = undefined;
        if (nu_metal_event_create(self.handle, &id) != 0) return error.MetalExecutionFailed;
        return .{ .id = id };
    }
    /// Destroys a shared event created by `eventCreate`, waking any waiter.
    pub fn eventDestroy(self: *Backend, event: Event) void {
        if (!enabled) return;
        _ = nu_metal_event_destroy(self.handle, event.id);
    }
    /// Records a GPU signal of `event` to `value` on the open command buffer.
    /// Ends the current compute encoder; the next dispatch re-opens it lazily.
    pub fn encodeSignalEvent(self: *Backend, event: Event, value: u64) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (!self.recording) return error.MetalNotRecording;
        if (nu_metal_encode_signal_event(self.handle, event.id, value) != 0) return error.MetalExecutionFailed;
    }
    /// Records a GPU wait on `event` reaching `value` on the open command buffer.
    /// Ends the current compute encoder; the next dispatch re-opens it lazily.
    pub fn encodeWaitEvent(self: *Backend, event: Event, value: u64) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (!self.recording) return error.MetalNotRecording;
        if (nu_metal_encode_wait_event(self.handle, event.id, value) != 0) return error.MetalExecutionFailed;
    }
    /// Signals `event` to `value` from the CPU (thread-safe).
    pub fn eventSignalCpu(self: *Backend, event: Event, value: u64) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (nu_metal_event_signal_cpu(self.handle, event.id, value) != 0) return error.MetalExecutionFailed;
    }
    /// Waits on the CPU until `event` reaches `value`. Returns `true` when
    /// signaled, `false` if `timeout_ms > 0` expired, or an error if destroyed.
    pub fn eventWaitCpu(self: *Backend, event: Event, value: u64, timeout_ms: u64) !bool {
        if (!enabled) return error.MetalNotEnabled;
        return switch (nu_metal_event_wait_cpu(self.handle, event.id, value, timeout_ms)) {
            0 => true,
            2 => false,
            else => error.MetalExecutionFailed,
        };
    }

    fn tickTrampoline(context: ?*anyopaque) callconv(.c) void {
        const self: *Backend = @ptrCast(@alignCast(context.?));
        if (self.tick) |t| t.call(t.context);
    }

    /// Records one dispatch of `kernel` over `groups` threadgroups of `threads`.
    /// Public for the encoders under `ops/`, not for model plans.
    pub fn dispatch(self: *Backend, kernel: Kernel, buffers: []const Buffer, params: anytype, groups: u32, threads: u32, shape: Shape) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (!self.recording) return error.MetalNotRecording;
        var bindings: [7]Binding = undefined;
        if (buffers.len > bindings.len) return error.InvalidShape;
        for (buffers, bindings[0..buffers.len]) |b, *out| out.* = b.binding();
        // Reserved before encoding, so no allocation failure can follow a
        // dispatch the GPU will run and time.
        if (self.profile) |*p| try p.pending.ensureUnusedCapacity(self.alloc, 1);
        if (nu_metal_dispatch(self.handle, self.pipelines[@backingInt(kernel)], &bindings, @intCast(buffers.len), @ptrCast(&params), @sizeOf(@TypeOf(params)), groups, 1, threads, 1) != 0) return error.MetalExecutionFailed;
        // Recorded only after the bridge accepted the dispatch, so pending[i]
        // is the i-th dispatch the GPU will time.
        if (self.profile) |*p| p.pending.appendAssumeCapacity(.{ .key = .{ .kernel = kernel, .encoding = shape.encoding, .rows = shape.rows, .columns = shape.columns }, .bytes = shape.bytes });
    }
    /// `dispatch` over a two-dimensional grid of threadgroups; for `ops/` too.
    pub fn dispatch2(self: *Backend, kernel: Kernel, buffers: []const Buffer, params: anytype, groups_x: u32, groups_y: u32, threads: u32) !void {
        if (!enabled) return error.MetalNotEnabled;
        if (!self.recording) return error.MetalNotRecording;
        var bindings: [7]Binding = undefined;
        if (buffers.len > bindings.len) return error.InvalidShape;
        for (buffers, bindings[0..buffers.len]) |b, *out| out.* = b.binding();
        if (self.profile) |*p| try p.pending.ensureUnusedCapacity(self.alloc, 1);
        if (nu_metal_dispatch(self.handle, self.pipelines[@backingInt(kernel)], &bindings, @intCast(buffers.len), @ptrCast(&params), @sizeOf(@TypeOf(params)), groups_x, groups_y, threads, 1) != 0) return error.MetalExecutionFailed;
        if (self.profile) |*p| p.pending.appendAssumeCapacity(.{ .key = .{ .kernel = kernel, .encoding = null, .rows = 0, .columns = 0 }, .bytes = 0 });
    }
    /// Threadgroups of 256 covering `count` elements.
    pub fn perElement(count: usize) u32 {
        return @intCast((count + 255) / 256);
    }

    // ----- Kernel encoders, one file per kind of operation under `ops/`. -----
    const matvec_ops = @import("ops/matvec.zig");
    const matmul_ops = @import("ops/matmul.zig");
    const experts_ops = @import("ops/experts.zig");
    const hyper_ops = @import("ops/hyper.zig");
    const sparse_ops = @import("ops/sparse.zig");
    const sparse_paged_ops = @import("ops/sparse_paged.zig");
    const rowwise_ops = @import("ops/rowwise.zig");
    const encoders_ops = @import("ops/encoders.zig");
    const audio_ops = @import("ops/audio.zig");
    const asr_ops = @import("ops/asr.zig");
    const cohere_ops = @import("ops/cohere.zig");
    const cohere_heads_ops = @import("ops/cohere_heads.zig");
    const recurrent_ops = @import("ops/recurrent.zig");
    const attention_ops = @import("ops/attention.zig");
    const sampling_ops = @import("ops/sampling.zig");
    const tts_ops = @import("ops/tts.zig");
    const depth_ops = @import("ops/depth.zig");
    const lora_ops = @import("ops/lora.zig");
    pub const LoraGpu = lora_ops.LoraGpu;
    pub const LoraEntry = lora_ops.GpuEntry;
    pub const LoraLinearSite = lora_ops.LinearSite;
    pub const ExpertLists = lora_ops.ExpertLists;
    pub const ExpertsLora = lora_ops.ExpertsLora;
    pub const attachLora = lora_ops.attachLora;
    pub const detachLora = lora_ops.detachLora;
    pub const hasLora = lora_ops.hasLora;
    pub const loraFor = lora_ops.loraFor;
    pub const hasLoraMatrix = lora_ops.hasLoraMatrix;
    pub const loraLinear = lora_ops.loraLinear;
    pub const applyLoraLinear = lora_ops.applyLoraLinear;
    pub const checkLoraEmbed = lora_ops.checkLoraEmbed;
    pub const applyLoraEmbed = lora_ops.applyLoraEmbed;
    pub const checkLoraExperts = lora_ops.checkLoraExperts;
    pub const applyLoraExperts = lora_ops.applyLoraExperts;
    pub const MatvecParams = matvec_ops.MatvecParams;
    pub const MatvecBlockParams = matvec_ops.MatvecBlockParams;
    pub const rows_per_simdgroup = matvec_ops.rows_per_simdgroup;
    pub const matvec = matvec_ops.matvec;
    pub const matvecSplits = matvec_ops.matvecSplits;
    pub const matvecRowsPerSimdgroup = matvec_ops.matvecRowsPerSimdgroup;
    pub const matvecSimdgroups = matvec_ops.matvecSimdgroups;
    pub const split_k_max = matvec_ops.split_k_max;
    pub const split_k_rows = matvec_ops.split_k_rows;
    pub const matvecSplitKernel = matvec_ops.matvecSplitKernel;
    pub const MatvecSplitParams = matvec_ops.MatvecSplitParams;
    pub const ReduceSplitsParams = matvec_ops.ReduceSplitsParams;
    pub const MatvecRowsParams = matvec_ops.MatvecRowsParams;
    pub const small_batch_rows = matvec_ops.small_batch_rows;
    pub const matvec_rows_max = matvec_ops.matvec_rows_max;
    pub const matvec_rows_per_simdgroup = matvec_ops.matvec_rows_per_simdgroup;
    pub const usesMatvecRows = matvec_ops.usesMatvecRows;
    pub const matvecRows = matvec_ops.matvecRows;
    pub const specializedMatvecRows = matvec_ops.specializedMatvecRows;
    pub const specializedMatvec = matvec_ops.specializedMatvec;
    pub const Segment = matvec_ops.Segment;
    pub const SegmentMode = matvec_ops.SegmentMode;
    pub const matvecSegments = matvec_ops.matvecSegments;
    pub const matvecSegmentsRows = matvec_ops.matvecSegmentsRows;
    pub const RowsSegment = matvec_ops.RowsSegment;
    pub const segment_rows_max = matvec_ops.segment_rows_max;
    pub const MultiMatvecSeg = matvec_ops.MultiMatvecSeg;
    pub const MultiMatvecParams = matvec_ops.MultiMatvecParams;
    pub const MultiSegment = matvec_ops.MultiSegment;
    pub const matvecMulti = matvec_ops.matvecMulti;
    pub const MultiMatvecRowsParams = matvec_ops.MultiMatvecRowsParams;
    pub const matvecMultiRows = matvec_ops.matvecMultiRows;
    pub const mergeDeclined = matvec_ops.mergeDeclined;
    pub const matvecSegmentsSplits = matvec_ops.matvecSegmentsSplits;
    pub const MatmulParams = matmul_ops.MatmulParams;
    pub const matmul_tile = matmul_ops.matmul_tile;
    pub const small_chunk_tokens = matmul_ops.small_chunk_tokens;
    pub const small_matrix_rows = matmul_ops.small_matrix_rows;
    pub const matmulPadded = matmul_ops.matmulPadded;
    pub const MatmulGeometry = matmul_ops.MatmulGeometry;
    pub const matmulGeometry = matmul_ops.matmulGeometry;
    pub const matmul = matmul_ops.matmul;
    pub const matmulTile = matmul_ops.matmulTile;
    pub const matmulKernel = matmul_ops.matmulKernel;
    pub const specializedTile = matmul_ops.specializedTile;
    pub const specializedMatmulFrag = matmul_ops.specializedMatmulFrag;
    pub const fragmentLayout = matmul_ops.fragmentLayout;
    pub const specializedMatmul = matmul_ops.specializedMatmul;
    pub const RouteParams = experts_ops.RouteParams;
    pub const route_max_experts = experts_ops.route_max_experts;
    pub const route_max_k = experts_ops.route_max_k;
    pub const route = experts_ops.route;
    pub const RouteBiasedParams = experts_ops.RouteBiasedParams;
    pub const routeBiased = experts_ops.routeBiased;
    pub const ExpertMatvecParams = experts_ops.ExpertMatvecParams;
    pub const matvecExperts = experts_ops.matvecExperts;
    pub const matvecExpertsScaled = experts_ops.matvecExpertsScaled;
    pub const matvecExpertsGrouped = experts_ops.matvecExpertsGrouped;
    pub const matvecExpertsGroupedScaled = experts_ops.matvecExpertsGroupedScaled;
    pub const expertMatvecKernel = experts_ops.expertMatvecKernel;
    pub const ExpertSituParams = experts_ops.ExpertSituParams;
    pub const matvecExpertsSitu = experts_ops.matvecExpertsSitu;
    pub const ExpertDistinctParams = experts_ops.ExpertDistinctParams;
    pub const matvecExpertsDistinctSitu = experts_ops.matvecExpertsDistinctSitu;
    pub const matvecExpertsDistinct = experts_ops.matvecExpertsDistinct;
    pub const CombineConvAddParams = experts_ops.CombineConvAddParams;
    pub const combineConvAdd = experts_ops.combineConvAdd;
    pub const CombineParams = experts_ops.CombineParams;
    pub const CombineShape = experts_ops.CombineShape;
    pub const combineExperts = experts_ops.combineExperts;
    pub const SharedExpertParams = experts_ops.SharedExpertParams;
    pub const sharedExpertAdd = experts_ops.sharedExpertAdd;
    pub const HyperNormParams = hyper_ops.HyperNormParams;
    pub const hyperNorm = hyper_ops.hyperNorm;
    pub const HyperGatesParams = hyper_ops.HyperGatesParams;
    pub const hyperGates = hyper_ops.hyperGates;
    pub const HyperMixParams = hyper_ops.HyperMixParams;
    pub const hyperMix = hyper_ops.hyperMix;
    pub const HyperWriteParams = hyper_ops.HyperWriteParams;
    pub const hyperWrite = hyper_ops.hyperWrite;
    pub const HyperExpandParams = hyper_ops.HyperExpandParams;
    pub const hyperExpand = hyper_ops.hyperExpand;
    pub const EngramGateParams = hyper_ops.EngramGateParams;
    pub const engramGate = hyper_ops.engramGate;
    pub const EngramConvParams = hyper_ops.EngramConvParams;
    pub const engramConv = hyper_ops.engramConv;
    pub const max_index_key_width = sparse_ops.max_key_width;
    pub const SparseRingParams = sparse_ops.SparseRingParams;
    pub const sparseRingWrite = sparse_ops.sparseRingWrite;
    pub const SparseKeysParams = sparse_ops.SparseKeysParams;
    pub const sparseBlockKeys = sparse_ops.sparseBlockKeys;
    pub const sparseBlockKeysCompact = sparse_ops.sparseBlockKeysCompact;
    pub const SparseScoresParams = sparse_ops.SparseScoresParams;
    pub const sparseScores = sparse_ops.sparseScores;
    pub const sparseScoresPrecision = sparse_ops.sparseScoresPrecision;
    pub const completeBlocks = sparse_ops.completeBlocks;
    pub const SparseSelectParams = sparse_ops.SparseSelectParams;
    pub const sparseSelect = sparse_ops.sparseSelect;
    pub const sparseMaskWords = sparse_ops.sparseMaskWords;
    pub const SparseMaskParams = sparse_ops.SparseMaskParams;
    pub const sparseMask = sparse_ops.sparseMask;
    pub const SparseBlendParams = sparse_paged_ops.SparseBlendParams;
    pub const sparseBlendQuery = sparse_paged_ops.sparseBlendQuery;
    pub const SparseScoresCachedParams = sparse_paged_ops.SparseScoresCachedParams;
    pub const sparseScoresCached = sparse_paged_ops.sparseScoresCached;
    pub const PagedTailPromoteParams = sparse_paged_ops.PagedTailPromoteParams;
    pub const pagedTailPromote = sparse_paged_ops.pagedTailPromote;
    pub const PagedKvWriteParams = sparse_paged_ops.PagedKvWriteParams;
    pub const pagedKvWrite = sparse_paged_ops.pagedKvWrite;
    pub const AttentionPagedShape = sparse_paged_ops.AttentionPagedShape;
    pub const AttentionPagedParams = sparse_paged_ops.AttentionPagedParams;
    pub const attentionPaged = sparse_paged_ops.attentionPaged;
    pub const PagedBlockMinMaxParams = sparse_paged_ops.PagedBlockMinMaxParams;
    pub const pagedBlockMinMax = sparse_paged_ops.pagedBlockMinMax;
    pub const InklingBlockScoresParams = sparse_paged_ops.InklingBlockScoresParams;
    pub const InklingBlockScoresShape = sparse_paged_ops.InklingBlockScoresShape;
    pub const inklingBlockScoresCached = sparse_paged_ops.inklingBlockScoresCached;
    pub const AttentionPagedRelShape = sparse_paged_ops.AttentionPagedRelShape;
    pub const AttentionPagedRelParams = sparse_paged_ops.AttentionPagedRelParams;
    pub const attentionPagedRel = sparse_paged_ops.attentionPagedRel;
    pub const GeluRowsParams = experts_ops.GeluRowsParams;
    pub const geluMulRows = experts_ops.geluMulRows;
    pub const SituRowsParams = experts_ops.SituRowsParams;
    pub const situMulRows = experts_ops.situMulRows;
    pub const situMulRowsHalf = experts_ops.situMulRowsHalf;
    pub const RowScales = experts_ops.RowScales;
    pub const ExpertListsParams = experts_ops.ExpertListsParams;
    pub const expert_tile = experts_ops.expert_tile;
    pub const expertTileBound = experts_ops.expertTileBound;
    pub const ExpertListsLayout = experts_ops.ExpertListsLayout;
    pub const expertListsLayout = experts_ops.expertListsLayout;
    pub const expertLists = experts_ops.expertLists;
    pub const MatmulExpertsParams = experts_ops.MatmulExpertsParams;
    pub const ExpertMatmulMode = experts_ops.ExpertMatmulMode;
    pub const matmulExpertsSpecialized = experts_ops.matmulExpertsSpecialized;
    pub const matmulExperts = experts_ops.matmulExperts;
    pub const matmulExpertsScaled = experts_ops.matmulExpertsScaled;
    pub const matmulExpertsMode = experts_ops.matmulExpertsMode;
    pub const EmbedParams = rowwise_ops.EmbedParams;
    pub const embed = rowwise_ops.embed;
    pub const NormParams = rowwise_ops.NormParams;
    pub const Norm = rowwise_ops.Norm;
    pub const rmsNorm = rowwise_ops.rmsNorm;
    pub const NormUnweightedParams = rowwise_ops.NormUnweightedParams;
    pub const rmsNormUnweighted = rowwise_ops.rmsNormUnweighted;
    pub const Norm3Params = rowwise_ops.Norm3Params;
    pub const rmsNorm3 = rowwise_ops.rmsNorm3;
    pub const NormAddParams = rowwise_ops.NormAddParams;
    pub const rmsNormAdd = rowwise_ops.rmsNormAdd;
    pub const AddNormParams = rowwise_ops.AddNormParams;
    pub const addRmsNorm = rowwise_ops.addRmsNorm;
    pub const NormRopeParams = rowwise_ops.NormRopeParams;
    pub const norm_rope_max_dims = rowwise_ops.norm_rope_max_dims;
    pub const rmsNormRope = rowwise_ops.rmsNormRope;
    pub const GatherParams = rowwise_ops.GatherParams;
    pub const gatherRows = rowwise_ops.gatherRows;
    pub const L2Params = rowwise_ops.L2Params;
    pub const l2Norm = rowwise_ops.l2Norm;
    pub const l2NormRows = rowwise_ops.l2NormRows;
    pub const Pairing = rowwise_ops.Pairing;
    pub const RopeParams = rowwise_ops.RopeParams;
    pub const rope = rowwise_ops.rope;
    pub const RopeRowsParams = rowwise_ops.RopeRowsParams;
    pub const ropeRows = rowwise_ops.ropeRows;
    pub const ropeTable = rowwise_ops.ropeTable;
    pub const CountParams = rowwise_ops.CountParams;
    pub const add = rowwise_ops.add;
    pub const copy = rowwise_ops.copy;
    pub const siluMul = rowwise_ops.siluMul;
    pub const DsparkMixParams = rowwise_ops.DsparkMixParams;
    pub const dsparkMix = rowwise_ops.dsparkMix;
    pub const DsparkMarkovParams = rowwise_ops.DsparkMarkovParams;
    pub const dsparkMarkov = rowwise_ops.dsparkMarkov;
    pub const silu = rowwise_ops.silu;
    pub const geluMul = rowwise_ops.geluMul;
    pub const geluQuickMul = rowwise_ops.geluQuickMul;
    pub const geluErf = rowwise_ops.geluErf;
    pub const geluErfMulRows = rowwise_ops.geluErfMulRows;
    pub const ScaleParams = rowwise_ops.ScaleParams;
    pub const scale = rowwise_ops.scale;
    pub const addScale = rowwise_ops.addScale;
    pub const softcap = rowwise_ops.softcap;
    pub const ClampParams = rowwise_ops.ClampParams;
    pub const clamp = rowwise_ops.clamp;
    pub const DeltaGatesParams = rowwise_ops.DeltaGatesParams;
    pub const deltaGates = rowwise_ops.deltaGates;
    pub const deltaGatesRows = rowwise_ops.deltaGatesRows;
    pub const GateParams = rowwise_ops.GateParams;
    pub const sigmoidGate = rowwise_ops.sigmoidGate;
    pub const ClipParams = rowwise_ops.ClipParams;
    pub const LogScale = rowwise_ops.LogScale;
    pub const l2ClipRows = rowwise_ops.l2ClipRows;
    pub const ClipRelBiasParams = rowwise_ops.ClipRelBiasParams;
    pub const clipRelativeBias = rowwise_ops.clipRelativeBias;
    pub const relativeBias = rowwise_ops.relativeBias;
    pub const LayerNormParams = encoders_ops.LayerNormParams;
    pub const layerNorm = encoders_ops.layerNorm;
    pub const BiasRowsParams = encoders_ops.BiasRowsParams;
    pub const addBiasRows = encoders_ops.addBiasRows;
    pub const mulRows = encoders_ops.mulRows;
    pub const gelu = encoders_ops.gelu;
    pub const AttentionFullParams = encoders_ops.AttentionFullParams;
    pub const AttentionFullShape = encoders_ops.AttentionFullShape;
    pub const attention_full_max_rows = encoders_ops.attention_full_max_rows;
    pub const attentionFull = encoders_ops.attentionFull;
    pub const AttentionSegmentsParams = encoders_ops.AttentionSegmentsParams;
    pub const AttentionSegmentsShape = encoders_ops.AttentionSegmentsShape;
    pub const attentionSegments = encoders_ops.attentionSegments;
    pub const AttentionGemmParams = encoders_ops.AttentionGemmParams;
    pub const AttentionSegmentsGroupedShape = encoders_ops.AttentionSegmentsGroupedShape;
    pub const AttentionTile = encoders_ops.AttentionTile;
    pub const attention_tile_rows = encoders_ops.attention_tile_rows;
    pub const AttentionChunk = encoders_ops.AttentionChunk;
    pub const attentionTiles = encoders_ops.attentionTiles;
    pub const chunkTiles = encoders_ops.chunkTiles;
    pub const attentionSegmentsGrouped = encoders_ops.attentionSegmentsGrouped;
    pub const AudioAttentionParams = audio_ops.AudioAttentionParams;
    pub const audioAttention = audio_ops.audioAttention;
    pub const GluConvParams = audio_ops.GluConvParams;
    pub const gluConv = audio_ops.gluConv;
    pub const AsrConvParams = asr_ops.AsrConvParams;
    pub const AsrConv = asr_ops.AsrConv;
    pub const asrConv2d = asr_ops.asrConv2d;
    pub const AsrRowsParams = asr_ops.AsrRowsParams;
    pub const asrBiasRelu = asr_ops.asrBiasRelu;
    pub const AsrShiftParams = asr_ops.AsrShiftParams;
    pub const asrShift = asr_ops.asrShift;
    pub const AsrAttentionParams = asr_ops.AsrAttentionParams;
    pub const AsrAttention = asr_ops.AsrAttention;
    pub const asrAttention = asr_ops.asrAttention;
    pub const asrGlu = asr_ops.asrGlu;
    pub const AsrDepthwiseParams = asr_ops.AsrDepthwiseParams;
    pub const asrDepthwise = asr_ops.asrDepthwise;
    pub const asrJoint = asr_ops.asrJoint;
    pub const AsrScaleParams = asr_ops.AsrScaleParams;
    pub const asrAddScaled = asr_ops.asrAddScaled;
    pub const AsrRowsMatmulParams = asr_ops.AsrRowsMatmulParams;
    pub const AsrEpilogue = asr_ops.AsrEpilogue;
    pub const asr_matmul_rows_max = asr_ops.asr_matmul_rows_max;
    pub const AsrProduct = asr_ops.AsrProduct;
    pub const asrMatmulRows = asr_ops.asrMatmulRows;
    pub const asrMatmulRowsTakes = asr_ops.asrMatmulRowsTakes;
    pub const asrFlatten = asr_ops.asrFlatten;
    pub const asrLayerNormSilu = asr_ops.asrLayerNormSilu;
    pub const CohereRowsParams = cohere_ops.CohereRowsParams;
    pub const cohereBiasSilu = cohere_ops.cohereBiasSilu;
    pub const CohereFlattenParams = cohere_ops.CohereFlattenParams;
    pub const cohereFlatten = cohere_ops.cohereFlatten;
    pub const cohereGateUp = cohere_ops.cohereGateUp;
    pub const cohereResidual = cohere_ops.cohereResidual;
    pub const CohereConvParams = cohere_ops.CohereConvParams;
    pub const cohereConv = cohere_ops.cohereConv;
    pub const CohereHeadsParams = cohere_ops.CohereHeadsParams;
    pub const cohereHeads = cohere_ops.cohereHeads;
    pub const cohere_streams_max = cohere_ops.cohere_streams_max;
    pub const CohereIds = cohere_ops.CohereIds;
    pub const CohereArgmaxParams = cohere_ops.CohereArgmaxParams;
    pub const cohereRows = cohere_ops.cohereRows;
    pub const cohereArgmax = cohere_ops.cohereArgmax;
    pub const CohereAttendParams = cohere_ops.CohereAttendParams;
    pub const CohereAttend = cohere_ops.CohereAttend;
    pub const cohereAttend = cohere_ops.cohereAttend;
    pub const CohereEmbedParams = cohere_ops.CohereEmbedParams;
    pub const cohereEmbed = cohere_ops.cohereEmbed;
    pub const CohereMomentsParams = cohere_heads_ops.CohereMomentsParams;
    pub const cohereMoments = cohere_heads_ops.cohereMoments;
    pub const CohereGatherParams = cohere_heads_ops.CohereGatherParams;
    pub const CohereGroupNorm = cohere_heads_ops.CohereGroupNorm;
    pub const cohereGather = cohere_heads_ops.cohereGather;
    pub const CohereSubframesParams = cohere_heads_ops.CohereSubframesParams;
    pub const cohereSubframes = cohere_heads_ops.cohereSubframes;
    pub const cohereBiasGelu = cohere_heads_ops.cohereBiasGelu;
    pub const CohereClassifyParams = cohere_heads_ops.CohereClassifyParams;
    pub const cohereClassify = cohere_heads_ops.cohereClassify;
    pub const DeltaParams = recurrent_ops.DeltaParams;
    pub const DeltaShape = recurrent_ops.DeltaShape;
    pub const delta = recurrent_ops.delta;
    pub const DeltaChunkParams = recurrent_ops.DeltaChunkParams;
    pub const DeltaChunkShape = recurrent_ops.DeltaChunkShape;
    pub const deltaChunkRows = recurrent_ops.deltaChunkRows;
    pub const deltaGramFloats = recurrent_ops.deltaGramFloats;
    pub const deltaChunk = recurrent_ops.deltaChunk;
    pub const DeltaRowsShape = recurrent_ops.DeltaRowsShape;
    pub const DeltaRowsParams = recurrent_ops.DeltaRowsParams;
    pub const DeltaReplayParams = recurrent_ops.DeltaReplayParams;
    pub const deltaTapeFloats = recurrent_ops.deltaTapeFloats;
    pub const deltaRows = recurrent_ops.deltaRows;
    pub const deltaReplay = recurrent_ops.deltaReplay;
    pub const ConvParams = recurrent_ops.ConvParams;
    pub const convolution = recurrent_ops.convolution;
    pub const ConvRowsParams = recurrent_ops.ConvRowsParams;
    pub const convolutionRows = recurrent_ops.convolutionRows;
    pub const convolutionSilu = recurrent_ops.convolutionSilu;
    pub const convolutionRowsSilu = recurrent_ops.convolutionRowsSilu;
    pub const convolutionHistory = recurrent_ops.convolutionHistory;
    pub const ConvHistoryBatchParams = recurrent_ops.ConvHistoryBatchParams;
    pub const convolutionHistoryBatch = recurrent_ops.convolutionHistoryBatch;
    pub const ShortConvParams = recurrent_ops.ShortConvParams;
    pub const DynamicTaps = recurrent_ops.DynamicTaps;
    pub const shortConvolution = recurrent_ops.shortConvolution;
    pub const shortConvolutionTaped = recurrent_ops.shortConvolutionTaped;
    pub const KvConvNormParams = recurrent_ops.KvConvNormParams;
    pub const kvConvNormStore = recurrent_ops.kvConvNormStore;
    pub const ShortConvStepResParams = recurrent_ops.ShortConvStepResParams;
    pub const shortConvStepRes = recurrent_ops.shortConvStepRes;
    pub const depth_max_states = depth_ops.depth_max_states;
    pub const DepthMixParams = depth_ops.DepthMixParams;
    pub const depthMix = depth_ops.depthMix;
    pub const DepthMixCurParams = depth_ops.DepthMixCurParams;
    pub const depthMixCur = depth_ops.depthMixCur;
    pub const DepthMixCurNormParams = depth_ops.DepthMixCurNormParams;
    pub const depthMixCurNorm = depth_ops.depthMixCurNorm;
    pub const DepthMixCurJoinParams = depth_ops.DepthMixCurJoinParams;
    pub const depthMixCurJoin = depth_ops.depthMixCurJoin;
    pub const ControlJoinParams = depth_ops.ControlJoinParams;
    pub const controlJoin = depth_ops.controlJoin;
    pub const ControlBlendParams = depth_ops.ControlBlendParams;
    pub const controlBlend = depth_ops.controlBlend;
    pub const control_max_rank = depth_ops.control_max_rank;
    pub const ControlApplyParams = depth_ops.ControlApplyParams;
    pub const controlApply = depth_ops.controlApply;
    pub const ControlJoin3Params = depth_ops.ControlJoin3Params;
    pub const controlJoin3 = depth_ops.controlJoin3;
    pub const ControlDown3Params = depth_ops.ControlDown3Params;
    pub const controlDown3 = depth_ops.controlDown3;
    pub const ControlApply3Params = depth_ops.ControlApply3Params;
    pub const controlApply3 = depth_ops.controlApply3;
    pub const AttentionParams = attention_ops.AttentionParams;
    pub const AttentionShape = attention_ops.AttentionShape;
    pub const Bias = attention_ops.Bias;
    pub const BlockIndex = attention_ops.BlockIndex;
    pub const BlockMask = attention_ops.BlockMask;
    pub const RelativeBias = attention_ops.RelativeBias;
    pub const FusedClip = attention_ops.FusedClip;
    pub const attention = attention_ops.attention;
    pub const AttentionDecodeParams = attention_ops.AttentionDecodeParams;
    pub const decode_splits_max = attention_ops.decode_splits_max;
    pub const decode_split_rows = attention_ops.decode_split_rows;
    pub const attentionDecodeSplits = attention_ops.attentionDecodeSplits;
    pub const attentionDecodePartials = attention_ops.attentionDecodePartials;
    pub const attentionDecodeHeadGroups = attention_ops.attentionDecodeHeadGroups;
    pub const attentionDecode = attention_ops.attentionDecode;
    pub const verify_max_rows = attention_ops.verify_max_rows;
    pub const attentionVerifyPartials = attention_ops.attentionVerifyPartials;
    pub const attentionVerify = attention_ops.attentionVerify;
    pub const PackParams = attention_ops.PackParams;
    pub const Pack = attention_ops.Pack;
    pub const packHalf = attention_ops.packHalf;
    pub const packQ8 = attention_ops.packQ8;
    pub const unpackQ8 = attention_ops.unpackQ8;
    pub const packFp8 = attention_ops.packFp8;
    pub const unpackFp8 = attention_ops.unpackFp8;
    pub const storeRows = attention_ops.storeRows;
    pub const AttentionChunkParams = attention_ops.AttentionChunkParams;
    pub const Span = attention_ops.Span;
    pub const AttentionChunkShape = attention_ops.AttentionChunkShape;
    pub const max_chunk_rows = attention_ops.max_chunk_rows;
    pub const attentionChunkRows = attention_ops.attentionChunkRows;
    pub const attentionChunk = attention_ops.attentionChunk;
    pub const attentionChunkReuse = attention_ops.attentionChunkReuse;
    pub const attentionChunkMaterialized = attention_ops.attentionChunkMaterialized;
    pub const attentionChunkStripFloats = attention_ops.attentionChunkStripFloats;
    pub const attentionStripScratch = attention_ops.attentionStripScratch;
    pub const attentionStripKeys = attention_ops.stripKeys;
    pub const materialized_min_rows = attention_ops.materialized_min_rows;
    pub const TopKParams = sampling_ops.TopKParams;
    pub const topk_partials = sampling_ops.topk_partials;
    pub const topk_max_count = sampling_ops.topk_max_count;
    pub const topkPartialValuesBytes = sampling_ops.topkPartialValuesBytes;
    pub const topkPartialIndicesBytes = sampling_ops.topkPartialIndicesBytes;
    pub const TopKBuffers = sampling_ops.TopKBuffers;
    pub const topkBuffers = sampling_ops.topkBuffers;
    pub const topkBatchBuffers = sampling_ops.topkBatchBuffers;
    pub const topk = sampling_ops.topk;
    pub const topkBatch = sampling_ops.topkBatch;
    pub const PenalizeParams = sampling_ops.PenalizeParams;
    pub const penalize = sampling_ops.penalize;
    pub const ArgmaxParams = sampling_ops.ArgmaxParams;
    pub const argmax_partials = sampling_ops.argmax_partials;
    pub const argmax_nonfinite = sampling_ops.argmax_nonfinite;
    pub const argmax = sampling_ops.argmax;
    pub const DsparkHeadParams = sampling_ops.DsparkHeadParams;
    pub const dspark_head_partials = sampling_ops.dspark_head_partials;
    pub const dsparkHeadBf16 = sampling_ops.dsparkHeadBf16;
    pub const TtsCodebookParams = tts_ops.TtsCodebookParams;
    pub const ttsCodebookSum = tts_ops.ttsCodebookSum;
    pub const TtsGatherParams = tts_ops.TtsGatherParams;
    pub const ttsGather = tts_ops.ttsGather;
    pub const TtsDepthwiseParams = tts_ops.TtsDepthwiseParams;
    pub const ttsDepthwise = tts_ops.ttsDepthwise;
    pub const TtsSnakeParams = tts_ops.TtsSnakeParams;
    pub const ttsSnake = tts_ops.ttsSnake;
    pub const TtsScaledAddParams = tts_ops.TtsScaledAddParams;
    pub const ttsScaledAdd = tts_ops.ttsScaledAdd;
    pub const TtsWindowParams = tts_ops.TtsWindowParams;
    pub const tts_window_max = tts_ops.tts_window_max;
    pub const ttsWindowAttention = tts_ops.ttsWindowAttention;
    pub const TtsConvOutParams = tts_ops.TtsConvOutParams;
    pub const ttsConvOut = tts_ops.ttsConvOut;
    pub const ttsConvOutTanh = tts_ops.ttsConvOutTanh;
    pub const TtsMatvecParams = tts_ops.TtsMatvecParams;
    pub const ttsMatvecBf16 = tts_ops.ttsMatvecBf16;
    pub const ttsMatmulBf16 = tts_ops.ttsMatmulBf16;
    pub const TtsEmbedRowParams = tts_ops.TtsEmbedRowParams;
    pub const ttsEmbedRow = tts_ops.ttsEmbedRow;
    pub const TtsSampleParams = tts_ops.TtsSampleParams;
    pub const tts_sample_max = tts_ops.tts_sample_max;
    pub const ttsSample = tts_ops.ttsSample;
    pub const TtsMatvec3Params = tts_ops.TtsMatvec3Params;
    pub const ttsMatvec3Bf16 = tts_ops.ttsMatvec3Bf16;
    pub const TtsGateUpParams = tts_ops.TtsGateUpParams;
    pub const ttsGateUpBf16 = tts_ops.ttsGateUpBf16;
};
