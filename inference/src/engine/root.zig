//! The engine seam: what every consumer of the library (the `generate` and
//! `bench` commands, the chat playground and its agent, a future server)
//! composes the same way. `Engine` owns the mapped artifact, vocabulary,
//! encoder, and the executing `Model`; `runLoop` is the prefill/decode loop
//! over it. Model semantics stay in the adapters and backends; presentation,
//! files, terminals, and signals stay with the caller, which reaches in only
//! through `Hooks` and the layer `Observer`.
//!
//! This file only re-exports: `model.zig` (executors and `Model`),
//! `open.zig` (`Engine`), `media.zig` (vision and audio companions),
//! `speculative.zig` (draft settings and the verify batch), `loop.zig`
//! (`runLoop`, `complete`), and `bench.zig` (forced batch measurements).
//! Per-token work dispatches on an enum tag, never on a string.
const inference = @import("../root.zig");
const model = @import("model.zig");
const media = @import("media.zig");
const open = @import("open.zig");
const speculative = @import("speculative.zig");
const loop = @import("loop.zig");
const bench = @import("bench.zig");

pub const Observer = inference.observer.Observer;

pub const Backend = model.Backend;
pub const DraftRequest = model.DraftRequest;
pub const KvPrecision = model.KvPrecision;
pub const KvPaging = model.KvPaging;
pub const VerifyOutput = model.VerifyOutput;
pub const Executor = model.Executor;
pub const Executors = model.Executors;
pub const Model = model.Model;

pub const max_draft_length = speculative.max_draft_length;
pub const draft_p_min = speculative.draft_p_min;
pub const draft_stop = speculative.draft_stop;
pub const Speculative = speculative.Speculative;

pub const prefill_chunk = open.prefill_chunk;
pub const max_stop_tokens = open.max_stop_tokens;
pub const OpenOptions = open.Engine.OpenOptions;
pub const Engine = open.Engine;

pub const Vision = media.Vision;
pub const Audio = media.Audio;
pub const max_audio_seconds = media.max_audio_seconds;
pub const PreparedAudio = media.PreparedAudio;
pub const PreparedImage = media.PreparedImage;
pub const ImagePrefill = media.ImagePrefill;
pub const MediaPrefill = media.MediaPrefill;

pub const StopReason = loop.StopReason;
pub const RecoverCall = loop.RecoverCall;
pub const Timing = loop.Timing;
pub const Outcome = loop.Outcome;
pub const Hooks = loop.Hooks;
pub const Saves = loop.Saves;
pub const CompletionBuffers = loop.CompletionBuffers;
pub const complete = loop.complete;
pub const rewindSession = loop.rewindSession;
pub const commitPrompt = loop.commitPrompt;
pub const runLoop = loop.runLoop;

pub const Capture = bench.Capture;
pub const BatchCost = bench.BatchCost;
pub const forcedBatch = bench.forcedBatch;
pub const forwardBatch = bench.forwardBatch;

test {
    _ = model;
    _ = media;
    _ = open;
    _ = speculative;
    _ = loop;
    _ = bench;
}
