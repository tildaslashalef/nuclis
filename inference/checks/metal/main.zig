//! Explicit GPU fixture/lifecycle check. No full model needed, never a default test.
//!
//! Every GPU kernel is compared with the CPU reference or with the pinned
//! llama.cpp fixtures the CPU reference itself is tested against. Tolerances are
//! stated per section; they bound F32 GPU arithmetic against F64 CPU references
//! and are not claims of bitwise equality. Dequantization, however, must match
//! the CPU decoders exactly: both index the same bytes with the same equations.
//!
//! This file parses the flags and runs the checks in a fixed order; the checks
//! live in one file per op family, as `gpu/metal/ops/` splits the kernels. The
//! order matters: checks that share a seeded PRNG stream run back to back.
const std = @import("std");
const common = @import("common.zig");
const asr = @import("asr.zig");
const attention = @import("attention.zig");
const audio = @import("audio.zig");
const cohere = @import("cohere.zig");
const experts = @import("experts.zig");
const lifecycle = @import("lifecycle.zig");
const lora_check = @import("lora.zig");
const matmul = @import("matmul.zig");
const matvec = @import("matvec.zig");
const recurrent = @import("recurrent.zig");
const rowwise = @import("rowwise.zig");
const sampling = @import("sampling.zig");
const attention_modes = @import("attention_modes.zig");
const hyper = @import("hyper.zig");
const inkling2_rowwise = @import("inkling2_rowwise.zig");
const sparse = @import("sparse.zig");
const tts = @import("tts.zig");

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    common.capture_match = init.environ_map.get("NUCLIS_CAPTURE");
    common.inject_nan = if (init.environ_map.get("NUCLIS_CHECK_INJECT_NAN")) |v| std.mem.eql(u8, v, "1") else false;
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matvec-bench")) return matvec.matvecBench(alloc, if (args.len > 2) args[2] else null, if (args.len > 3) args[3] else null);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matvec-split")) return matvec.matvecSplitBench(alloc, if (args.len > 2) args[2] else null);
    if (args.len >= 4 and std.mem.eql(u8, args[1], "--matmul-bench") and std.mem.eql(u8, args[3], "cohere")) return matmul.cohereMatmulBench(alloc, try std.fmt.parseInt(usize, args[2], 10));
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matmul-bench")) return matmul.matmulBench(alloc, if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 256);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matvec-rows-bench")) {
        const max_rows = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 8;
        if (args.len > 3 and std.mem.eql(u8, args[3], "frag")) return matvec.fragBench(alloc, max_rows);
        if (args.len > 3 and std.mem.eql(u8, args[3], "gemma")) return matvec.denseRowsBench(alloc, max_rows, false);
        if (args.len > 3 and std.mem.eql(u8, args[3], "inkling")) return matvec.denseRowsBench(alloc, max_rows, true);
        const with_head = args.len > 3 and std.mem.eql(u8, args[3], "head");
        return matvec.matvecRowsBench(alloc, max_rows, with_head);
    }
    if (args.len >= 3 and std.mem.eql(u8, args[1], "--attention-bench") and std.mem.eql(u8, args[2], "gemma")) return attention.gemmaAttentionBench(alloc, if (args.len > 3) args[3] else null);
    if (args.len >= 3 and std.mem.eql(u8, args[1], "--attention-bench") and std.mem.eql(u8, args[2], "materialized")) return attention.materializedAttentionBench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--attention-bench")) return attention.attentionBench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--decode-bench")) return attention.decodeBench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--check-materialized")) {
        var backend = try common.openBackend(alloc);
        defer backend.deinit();
        return attention.checkChunkAttentionMaterialized(alloc, &backend);
    }
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--tts-bench")) return tts.bench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--experts-bench")) return experts.expertsBench(alloc, if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 256, if (args.len > 3) args[3] else null);
    if (args.len >= 3 and std.mem.eql(u8, args[1], "--wide-rows")) {
        var backend = try common.openBackend(alloc);
        defer backend.deinit();
        var prng = std.Random.DefaultPrng.init(0x5eed);
        return matvec.checkWideRows(alloc, io, &backend, prng.random(), try std.fmt.parseInt(u32, args[2], 10));
    }
    if (args.len != 1) return error.UnknownOption;

    // Each of these opens and destroys its own backend.
    try matvec.checkFragmentLayout(alloc);
    try lifecycle.checkUnwrap(alloc);
    try lifecycle.checkCreated(alloc);
    try matvec.checkQ8FragmentTile(alloc);
    try matvec.checkDspark(alloc);
    try lifecycle.checkDiscard(alloc);
    try lifecycle.checkTick(alloc);
    try lifecycle.checkEvents(alloc);
    try matvec.checkSegments(alloc);
    try matvec.checkGatherRows(alloc);
    try matvec.checkFixtureColumns(alloc);

    var backend = try common.openBackend(alloc);
    defer backend.deinit();
    const b = &backend;

    // Randomized rows: tile fixture blocks into matrices of 1,280, 5,120, and
    // 17,408 columns (5, 20, and 68 blocks: a partial and two whole final
    // iterations of the specialized kernels), plus 704 columns for Q4_0 alone
    // (22 of its 32-value blocks, the expert down projection's row: not a
    // whole 256-value stride), by 35 rows (two full threadgroups plus a SIMD
    // group with only three valid rows), and compare F32 GPU accumulation
    // against the F64 CPU reference through both the specialized and the
    // generic kernel. The tolerance is relative to the L1 mass of the
    // products: sum|w*x| * 4e-6 plus a floor. One PRNG stream runs through
    // all six, in this order.
    {
        var prng = std.Random.DefaultPrng.init(0x5eed);
        const random = prng.random();
        try matvec.checkWideRows(alloc, io, b, random, null);
        try matvec.checkSplitK(alloc, io, b, random);
        try matmul.checkBatchedTiles(alloc, io, b, random);
        try matvec.checkKernelSelection();
        try matvec.checkMisalignedFallback(alloc, io, b, random);
        try matvec.checkMultiRow(alloc, io, b, random);
    }
    try matvec.checkSubnormalQ4K(b);
    try matvec.checkDenseMatvec(alloc, io, b);

    try recurrent.checkPinnedRecurrent(alloc, b);
    try recurrent.checkMultihead(b);
    try recurrent.checkGroupedHeads(b);

    try attention.checkPinnedAttention(alloc, b);
    try attention.checkLongAttention(alloc, b);
    try attention.checkChunkAttention(alloc, b);
    try attention.checkHalfCache(alloc, b);
    try attention.checkDecodeAttention(alloc, b);
    try attention.checkQ8Cache(alloc, b);
    try attention.checkFp8Cache(alloc, b);
    // The Gemma 4 attention geometry, both chunk bodies.
    try attention.checkWindowedAndWideAttention(alloc, b, false);
    try attention.checkWindowedAndWideAttention(alloc, b, true);
    try attention.checkChunkAttentionReuse(alloc, b);
    try attention.checkChunkAttentionMaterialized(alloc, b);
    try attention_modes.check(alloc, b);
    try inkling2_rowwise.check(alloc, io, b);
    try hyper.check(alloc, io, b);
    try sparse.check(alloc, b);
    try attention.checkAttentionVerify(alloc, b);
    try attention.checkWindowAttention(alloc, b);
    try attention.checkSegmentAttention(alloc, b);
    try attention.checkGroupedSegmentAttention(alloc, b);
    try attention.checkVisionSpanAttention(alloc, b);
    try rowwise.checkGeluErfRows(alloc, b);
    try rowwise.checkFusedNorms(alloc, b);
    try matvec.checkDenseEncodings(alloc, io, b);
    try rowwise.checkVisionNorms(alloc, b);
    try audio.checkAudioKernels(alloc, b);
    try asr.checkAsrKernels(alloc, b);
    try cohere.checkCohereKernels(alloc, b);
    try cohere.checkCohereHeads(alloc, io, b);
    try tts.check(alloc, b);

    try recurrent.checkChunkDelta(alloc, b);
    // One PRNG stream through the elementwise kernels, then argmax and top-k.
    {
        var prng = std.Random.DefaultPrng.init(0x0e1e);
        const random = prng.random();
        try rowwise.checkElementwise(alloc, b, random);
        try sampling.checkArgmaxTopK(alloc, b, random);
    }
    try sampling.checkPenalties(alloc, b);
    // Chunk kernels equal their sequential single-token forms bit for bit,
    // on one PRNG stream: rope over rows, convolution over rows plus history
    // update, Q8_0's small tile and merged rows, grouped L2 norm, repeated
    // delta gates, and copy.
    {
        var prng = std.Random.DefaultPrng.init(0xc4);
        const random = prng.random();
        try rowwise.checkRopeRows(b, random);
        try recurrent.checkConvolutionRows(alloc, b, random);
        try matmul.checkQ8SmallTiles(alloc, b, random);
        try rowwise.checkRowForms(b, random);
    }

    // Mixture-of-experts kernels against the CPU references.
    try experts.checkExperts(alloc, io, b);
    try experts.checkKQuantExperts(alloc, io, b);
    try matvec.checkNvfp4(alloc, io, b);
    try matvec.checkQ8_0(alloc, io, b);

    // Adapter deltas on every hooked encoder; before profiling, which stays on.
    try lora_check.check(alloc, io, b);

    try lifecycle.checkRecordingContract(b);
    try lifecycle.checkProfiling(alloc, io, b);

    std.debug.print("Metal fixtures passed: exact quantized decode for all encodings, randomized 1,280/5,120/17,408-column rows through specialized and generic matvec kernels with alignment fallback, subnormal Q4_K, dense F32/F16/BF16 through matvec and every matmul tile, LayerNorm and per-row bias, pinned DeltaNet/convolution steps, multihead state, grouped value heads through the step and the chunk, the gated shared-expert add, pinned and long attention, causal chunk attention against F64 per row with poisoned future rows, the F16 KV cache (exact half packing, half decode and chunk attention against the CPU over the rounded operands), flash-decoding attention on the pinned fixtures and up to 32,000 visible rows in both precisions, chunkwise DeltaNet against the F64 chunk reference and sequential steps with NaN past the chunk, the verify rows and their tape replay bit-identical to decode steps, the convolution history after every prefix, windowed and wide chunk attention with the wide decode instantiation and bidirectional image spans up to 9,900 rows, the windowed image attention on a slice with NaN outside it, attention over packed sequences with and without windows, norms, RoPE at 32767 with and without factors and in both pairings, activations (the quick GELU gate, the exact erf GELU, and its gate over fused rows among them) and the epilogues, buffer release, wrap/unwrap releasing the bridge's buffers, gates, argmax reporting non-finite logits, partial top-k with exp-sum, the history penalties on the device against the CPU sampler for every logit sign, the split-K matvec at 6,656 rows and the four-segment merge at 2 and 4 splits against the F64 reference, batched matmul tiles for every encoding (half tiles against the generic F32 tile), chunk kernels equal to their sequential forms, the expert router with ties, the gathered expert matvec on both paths with NaN in the unselected experts and the decode chain against the F64 reference, the prefill lists and gathered tiles over a skewed chunk against the F64 reference and the decode path, repeated bridge lifetimes, Gemma 4's audio attention and light convolution against the CPU, Nemotron ASR's kernels against the CPU functions, LoRA deltas on the linear, row-window, embedding, tied-head and gathered expert paths against the CPU reference, and per-dispatch profiling with capacity overflow.\n", .{});
}
