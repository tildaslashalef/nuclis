//! The executing model: one family's executor (the CPU reference runtime or
//! the GPU-resident plan) behind the adapter tag, and the load-time choices
//! that shape it (backend, draft source, cache precision). Every `Model`
//! method is an `inline else` switch over `Executors`, so the per-token path
//! never compares a string.
//!
//! `Model.deinit` and `Model.promptChunk` stay private to keep the public
//! surface unchanged; the engine reaches them through `deinitModel` and
//! `modelPromptChunk`.
const std = @import("std");
const inference = @import("../root.zig");
const models = inference.models;
const Observer = inference.observer.Observer;
const prefill_chunk = @import("open.zig").prefill_chunk;

pub const Backend = inference.Backend;

/// What draft source to load with the artifact. A load-time decision: the
/// drafter's weights and the checkpoints its recovery fills belong to the
/// memory plan (docs/spec.md § Speculative decoding).
pub const DraftRequest = union(enum) {
    none,
    /// The artifact's own embedded prediction block (the Qwen4 release);
    /// a family without one is `DraftSourceMissing`.
    embedded,
    /// The embedded block when the family has one, otherwise no drafter:
    /// `bench` measures what is available rather than failing.
    optional_embedded,
    /// A separate companion file, mapped by `open`.
    file: []const u8,
    /// The entry's preference when the switch is on: the artifact's own
    /// block when the family binds one, otherwise the companion at this
    /// path (null when the entry names none). Neither is
    /// `DraftSourceMissing`.
    preferred: ?[]const u8,
};
/// Whether a family's own file carries a prediction block (`models`
/// registry). Families with a companion-only source declare `bindDraft`
/// and `draft_architecture` instead.
pub fn hasEmbeddedDraft(comptime Family: type) bool {
    return @hasDecl(Family, "embedded_draft") and Family.embedded_draft;
}
/// Whether this file's own binding carries the family's embedded block.
pub fn embeddedBlock(comptime Family: type, binding: *const Family.Binding) bool {
    if (comptime !hasEmbeddedDraft(Family)) return false;
    return binding.draft != null;
}
/// What `.embedded` asks the executor for: unchanged on a family without an
/// embedded block, whose executor answers it; on one with, only a file that
/// carries it.
pub fn wantsEmbedded(comptime Family: type, binding: *const Family.Binding) bool {
    if (comptime !hasEmbeddedDraft(Family)) return true;
    return binding.draft != null;
}
/// The file's own `<arch>.context_length`, when it declares one.
pub fn declaredContext(doc: *const inference.gguf.Document) ?u64 {
    const architecture = doc.string("general.architecture") orelse return null;
    var buffer: [128]u8 = undefined;
    const key = std.fmt.bufPrint(&buffer, "{s}.context_length", .{architecture}) catch return null;
    return switch (doc.get(key) orelse return null) {
        .unsigned => |value| value,
        else => null,
    };
}

/// The `tokenizer.ggml.tokens` count of a document, or null when absent;
/// the companion's vocabulary must be the target's.
pub fn vocabularyCount(doc: *const inference.gguf.Document) ?u64 {
    return switch (doc.get("tokenizer.ggml.tokens") orelse return null) {
        .array => |a| a.count,
        else => null,
    };
}
/// Attention cache precision. A GPU option: the CPU reference runtime
/// keeps F32, except one that can round each row as such a cache stores it
/// (`cache_rounding`, for the lossy caches' checks); `Engine.kv_precision`
/// reports what the session actually uses.
pub const KvPrecision = inference.session.Precision;
/// Shared paged KV cache settings (no-op when `mode == .off`; families opt in
/// through their `paged` hook).
pub const KvPaging = inference.kv_paging.Config;

/// What one `verify` batch computes per row: the full logits (`rows`,
/// `tokens.len × vocabulary`) or the device partial top-k readback (`topk`,
/// one `sampling.TopK` per row, the logits left resident for
/// `readVerifyRow`). The CPU reference has only `rows`.
pub const VerifyOutput = union(enum) {
    rows: []f32,
    topk: []inference.sampling.TopK,
};

/// One family's executors: the CPU reference runtime or the GPU-resident
/// plan. Both own a `session.Session` and expose the same step/reset
/// contract; the engine's `Model` wraps one `Executor` per registered family.
pub fn Executor(comptime Family: type) type {
    return union(enum) {
        const Self = @This();
        cpu: Family.Runtime,
        metal: struct { backend: *inference.metal.Backend, plan: Family.Plan },

        /// One token step. `greedy` selects the argmax on the GPU and `topk`
        /// reads back the partial top-k for sampling when available; the CPU
        /// runtime ignores both and callers sample from `logits`. `penalties`,
        /// when given, are applied by the GPU plan before its argmax/top-k so
        /// the readback is the vector the sampler would sort; the CPU runtime
        /// ignores them (the caller's sampler applies them to `logits`).
        pub fn step(self: *Self, token: u32, logits: ?[]f32, greedy: ?*u32, topk: ?*inference.sampling.TopK, penalties: ?inference.sampling.Penalties, observer: ?Observer) !void {
            switch (self.*) {
                .cpu => |*runtime| try runtime.step(token, logits, observer),
                .metal => |*m| try m.plan.step(token, logits, greedy, topk, penalties, observer),
            }
        }
        /// Consumes a prompt. The GPU plan batches it in chunks unless the
        /// observer wants per-layer activations, which are per token by contract;
        /// the CPU reference steps token by token. Readbacks refer to the last token.
        /// The whole batch must fit: it is admitted before the first write, so a
        /// refused batch leaves the position unchanged on both executors.
        ///
        /// `hidden`, when given (`tokens.len × hidden`), receives every row's
        /// post-`output_norm` hidden on both executors; a family with no such
        /// hidden refuses it (`error.HiddenUnsupported`).
        /// Prefills a prompt whose `spans` place projector `features` in place
        /// of placeholder token embeddings (`inference.vision.Span`). Only a
        /// family with a `prefillVision` refuses otherwise (`VisionUnsupported`);
        /// the GPU selection shortcuts are off, as for a chunked prefill.
        pub fn prefillVision(self: *Self, tokens: []const u32, spans: []const inference.vision.Span, features: []const f32, logits: ?[]f32, greedy: ?*u32, topk: ?*inference.sampling.TopK, penalties: ?inference.sampling.Penalties, observer: ?Observer) !void {
            if (tokens.len == 0) return error.InvalidShape;
            switch (self.*) {
                .cpu => |*runtime| if (comptime @hasDecl(Family.Runtime, "prefillVision"))
                    try runtime.prefillVision(tokens, spans, features, logits, observer)
                else
                    return error.VisionUnsupported,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "prefillVision"))
                    try m.plan.prefillVision(tokens, spans, features, logits, greedy, topk, penalties, observer)
                else
                    return error.VisionUnsupported,
            }
        }
        fn promptChunk(self: *const Self) usize {
            return switch (self.*) {
                .cpu => prefill_chunk,
                .metal => |*m| if (comptime @hasField(Family.Plan, "chunk")) m.plan.chunk else prefill_chunk,
            };
        }
        pub fn prefill(self: *Self, tokens: []const u32, logits: ?[]f32, greedy: ?*u32, topk: ?*inference.sampling.TopK, penalties: ?inference.sampling.Penalties, hidden: ?[]f32, observer: ?Observer) !void {
            if (tokens.len == 0) return error.InvalidShape;
            switch (self.*) {
                .cpu => |*runtime| {
                    if (tokens.len > runtime.state.capacity - runtime.state.position) return error.ContextFull;
                    if (comptime @hasDecl(Family.Runtime, "prefill")) {
                        try runtime.prefill(tokens, logits, hidden, observer);
                    } else if (hidden) |out| {
                        if (comptime @hasField(Family.Runtime, "h")) {
                            const width = runtime.h.len;
                            if (out.len != tokens.len * width) return error.InvalidShape;
                            for (tokens, 0..) |token, i| {
                                try runtime.step(token, if (i + 1 == tokens.len) logits else null, observer);
                                @memcpy(out[i * width ..][0..width], runtime.h);
                            }
                        } else return error.HiddenUnsupported;
                    } else for (tokens, 0..) |token, i| try runtime.step(token, if (i + 1 == tokens.len) logits else null, observer);
                },
                .metal => |*m| {
                    if (observer != null and observer.?.layer != null) {
                        if (hidden != null) return error.HiddenUnsupported;
                        for (tokens, 0..) |token, i| {
                            const last = i + 1 == tokens.len;
                            try m.plan.step(token, if (last) logits else null, if (last) greedy else null, if (last) topk else null, if (last) penalties else null, observer);
                        }
                    } else try m.plan.prefill(tokens, logits, greedy, topk, penalties, hidden, observer);
                },
            }
        }
        /// Consumes `tokens` as a prefill and writes every row's logits to
        /// `rows` (`tokens.len × vocabulary`), for teacher-forced evaluation.
        /// A GPU plan that declares `prefillRows` runs its chunks with the
        /// output head over every row; otherwise the executor steps token by
        /// token. The whole batch must fit, as for `prefill`.
        pub fn prefillRows(self: *Self, tokens: []const u32, vocabulary: usize, rows: []f32, observer: ?Observer) !void {
            if (tokens.len == 0 or rows.len != tokens.len * vocabulary) return error.InvalidShape;
            const state = self.session();
            if (tokens.len > state.capacity - state.position) return error.ContextFull;
            switch (self.*) {
                .cpu => |*runtime| for (tokens, 0..) |token, i| try runtime.step(token, rows[i * vocabulary ..][0..vocabulary], observer),
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "prefillRows")) {
                    try m.plan.prefillRows(tokens, rows, observer);
                } else for (tokens, 0..) |token, i| try m.plan.step(token, rows[i * vocabulary ..][0..vocabulary], null, null, null, observer),
            }
        }
        /// Every row of a verify batch. The family's `verify` runs a chunk and
        /// the output head over all rows when it has one; otherwise the
        /// runtime steps token by token with full `rows` (a `.topk` request is
        /// refused). `h_rows`, when given, receives the post-`output_norm`
        /// hidden per row (`tokens.len × Family` hidden), which the drafter's
        /// `commit` consumes; a family without a specialized verify refuses it.
        pub fn verify(self: *Self, tokens: []const u32, vocabulary: usize, out: VerifyOutput, h_rows: ?[]f32, observer: ?Observer) !void {
            switch (self.*) {
                .cpu => |*runtime| {
                    const rows = switch (out) {
                        .rows => |rows| rows,
                        .topk => return error.UnsupportedVerify,
                    };
                    if (comptime @hasDecl(Family.Runtime, "verify")) {
                        try runtime.verify(tokens, rows, h_rows, observer);
                    } else {
                        if (h_rows != null) return error.HiddenUnsupported;
                        for (tokens, 0..) |token, i| try runtime.step(token, rows[i * vocabulary ..][0..vocabulary], observer);
                    }
                },
                .metal => |*m| blk: {
                    if (comptime @hasDecl(Family.Plan, "verify")) {
                        switch (out) {
                            .rows => |rows| try m.plan.verify(tokens, rows, null, h_rows, observer),
                            .topk => |tops| try m.plan.verify(tokens, null, tops, h_rows, observer),
                        }
                        break :blk;
                    }
                    const rows = switch (out) {
                        .rows => |rows| rows,
                        .topk => return error.UnsupportedVerify,
                    };
                    if (h_rows != null) return error.HiddenUnsupported;
                    for (tokens, 0..) |token, i| try m.plan.step(token, rows[i * vocabulary ..][0..vocabulary], null, null, null, observer);
                },
            }
        }
        /// One row of a verify batch's resident logits, for the readback
        /// fallback. Only a GPU plan that keeps them resident serves it.
        pub fn readVerifyRow(self: *Self, row: usize, out: []f32) !void {
            switch (self.*) {
                .cpu => return error.UnsupportedVerify,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "readVerifyRow")) {
                    try m.plan.readVerifyRow(row, out);
                } else return error.UnsupportedVerify,
            }
        }
        /// Whether `verify` serves the per-row top-k readback: the GPU plan
        /// of a family whose plan has a batched `verify`.
        pub fn supportsVerifyTopK(self: *const Self) bool {
            return switch (self.*) {
                .cpu => false,
                .metal => @hasDecl(Family.Plan, "verify"),
            };
        }
        /// Whether `verifyGreedy` runs with no drafter loaded.
        pub fn verifiesAlone(self: *const Self) bool {
            return switch (self.*) {
                .cpu => false,
                .metal => @hasDecl(Family.Plan, "verifies_alone"),
            };
        }
        /// `verify`'s greedy sibling: per-row argmax only, no logit readback
        /// where the family implements it.
        pub fn verifyGreedy(self: *Self, tokens: []const u32, out: []u32, h_rows: ?[]f32, observer: ?Observer) !void {
            switch (self.*) {
                .cpu => |*runtime| if (comptime @hasDecl(Family.Runtime, "verifyGreedy")) {
                    try runtime.verifyGreedy(tokens, out, h_rows, observer);
                } else return error.UnsupportedVerify,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "verifyGreedy")) {
                    try m.plan.verifyGreedy(tokens, out, h_rows, observer);
                } else {
                    if (h_rows != null) return error.HiddenUnsupported;
                    for (tokens, 0..) |token, i| try m.plan.step(token, null, &out[i], null, null, observer);
                },
            }
        }
        pub fn readLogits(self: *Self, out: []f32) !void {
            switch (self.*) {
                .cpu => return error.LogitsNotRetained,
                .metal => |*m| try m.plan.readLogits(out),
            }
        }
        pub fn reset(self: *Self) void {
            switch (self.*) {
                .cpu => |*runtime| runtime.reset(),
                .metal => |*m| m.plan.reset(),
            }
        }
        pub fn session(self: *const Self) *const inference.session.Session {
            return switch (self.*) {
                .cpu => |*runtime| &runtime.state,
                .metal => |*m| &m.plan.state,
            };
        }
        pub fn sessionMut(self: *Self) *inference.session.Session {
            return switch (self.*) {
                .cpu => |*runtime| &runtime.state,
                .metal => |*m| &m.plan.state,
            };
        }
        /// Whether any layer's state is recurrent, which `recover` must replay
        /// rather than rewind by position.
        pub fn hasRecurrentState(self: *const Self) bool {
            return self.session().hasRecurrent();
        }
        /// Whether the executor applies the sampler's history penalties to its
        /// logits before selecting. The CPU reference leaves them to the
        /// sampler; the GPU plan applies them on the device so its readback is
        /// the penalized vector.
        pub fn supportsGpuPenalties(self: *const Self) bool {
            return switch (self.*) {
                .cpu => false,
                .metal => true,
            };
        }
        /// The adapter's drafter when one is loaded and the backend runs it;
        /// null when the family or backend has none. The contract value's host
        /// is this live executor, so it never outlives a move.
        pub fn drafter(self: *Self) ?inference.draft.Drafter {
            return switch (self.*) {
                .cpu => |*r| if (comptime @hasDecl(@TypeOf(r.*), "drafter")) r.drafter() else null,
                .metal => |*m| if (comptime @hasDecl(@TypeOf(m.plan), "drafter")) m.plan.drafter() else null,
            };
        }
        /// The cache precision the session stores (the CPU reference's
        /// F32, or the rows it rounds) for a request of `kv`.
        pub fn kvPrecision(self: *const Self, kv: KvPrecision) KvPrecision {
            return switch (self.*) {
                .cpu => |*r| if (comptime @hasField(Family.Runtime, "cache_rounding")) r.cache_rounding else .f32,
                .metal => kv,
            };
        }
        pub fn checkpoint(self: *Self) !void {
            try self.sessionMut().checkpoint();
            switch (self.*) {
                .cpu => |*r| if (comptime @hasDecl(Family.Runtime, "checkpointPaged")) r.checkpointPaged(),
                .metal => {},
            }
        }
        /// Position-only checkpoint when the plan verifies onto a tape without
        /// mutating recurrent state; full recurrent checkpoint otherwise.
        pub fn checkpointForVerify(self: *Self) !void {
            switch (self.*) {
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "verify_uses_tape") and Family.Plan.verify_uses_tape) {
                    return m.plan.state.checkpointPositionOnly();
                },
                .cpu => {},
            }
            return self.checkpoint();
        }
        pub fn supportsRecoverCommitPropose(self: *const Self) bool {
            return switch (self.*) {
                .cpu => false,
                .metal => @hasDecl(Family.Plan, "recoverCommitPropose"),
            };
        }
        pub fn recoverCommitPropose(self: *Self, kept: usize, seed: u32, out: []u32, stop: inference.draft.Stop) !usize {
            switch (self.*) {
                .cpu => return error.InvalidShape,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "recoverCommitPropose")) {
                    return m.plan.recoverCommitPropose(kept, seed, out, stop);
                } else return error.InvalidShape,
            }
        }
        /// Applies the first `kept` pending rows of the last verify (see
        /// `Session.pending_rows`); only a plan that keeps a tape has them.
        pub fn replayRows(self: *Self, kept: usize) !void {
            switch (self.*) {
                .cpu => return error.InvalidShape,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "replayRows")) try m.plan.replayRows(kept) else return error.InvalidShape,
            }
        }
        pub fn rewind(self: *Self) !void {
            try self.sessionMut().rewind();
            switch (self.*) {
                .cpu => |*r| if (comptime @hasDecl(Family.Runtime, "rewindPaged")) r.rewindPaged(self.session().position),
                .metal => {},
            }
        }
        pub fn truncate(self: *Self, position: usize) !void {
            return self.sessionMut().truncate(position);
        }
        pub fn rewindTo(self: *Self, position: usize) !void {
            return self.sessionMut().rewindTo(position);
        }
        pub fn hold(self: *Self, position: usize) void {
            self.sessionMut().hold(position);
        }
        pub fn release(self: *Self) void {
            self.sessionMut().release();
        }
        pub fn gpu(self: *const Self) ?*inference.metal.Backend {
            return switch (self.*) {
                .cpu => null,
                .metal => |*m| m.backend,
            };
        }
        pub fn pagedBytes(self: *const Self) u64 {
            return switch (self.*) {
                .cpu => |*r| if (comptime @hasDecl(Family.Runtime, "pagedBytes")) r.pagedBytes() else 0,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "pagedBytes")) m.plan.pagedBytes() else 0,
            };
        }
        pub fn pagedStats(self: *const Self) ?inference.kv_paging.Stats {
            return switch (self.*) {
                .cpu => |*r| if (comptime @hasDecl(Family.Runtime, "pagedStats")) r.pagedStats() else null,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "pagedStats")) m.plan.pagedStats() else null,
            };
        }
        pub fn indexOverlayDigest(self: *const Self) ?[32]u8 {
            return switch (self.*) {
                .cpu => |*r| if (comptime @hasDecl(Family.Runtime, "indexOverlayDigest")) r.indexOverlayDigest() else null,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "indexOverlayDigest")) m.plan.indexOverlayDigest() else null,
            };
        }
        pub fn canCommitPromptGrouped(self: *const Self, tokens_len: usize, observer: ?Observer) bool {
            return switch (self.*) {
                .cpu => false,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "canCommitPromptGrouped")) m.plan.canCommitPromptGrouped(tokens_len, observer) else false,
            };
        }
        pub fn prefillCommitDraft(self: *Self, tokens: []const u32, logits: ?[]f32, h_scratch: []f32, observer: ?Observer) !void {
            switch (self.*) {
                .cpu => return error.UnsupportedConfiguration,
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "prefillCommitDraft")) try m.plan.prefillCommitDraft(tokens, logits, h_scratch, observer) else return error.UnsupportedConfiguration,
            }
        }
        /// Readies the plan for image spans of up to `rows` rows that must
        /// each be one chunk (a family whose plan declares `reserveRows`).
        pub fn reserveVisionRows(self: *Self, rows: usize) !void {
            switch (self.*) {
                .cpu => {},
                .metal => |*m| if (comptime @hasDecl(Family.Plan, "reserveRows")) try m.plan.reserveRows(rows),
            }
        }
        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            switch (self.*) {
                .cpu => |*runtime| runtime.deinit(),
                .metal => |*m| {
                    // The plan's session memory is wrapped by the backend: release
                    // the plan (session) only after GPU work is complete, which the
                    // synchronous backend guarantees, then the backend itself.
                    m.plan.deinit();
                    m.backend.deinit();
                    alloc.destroy(m.backend);
                },
            }
        }
    };
}

/// The executor union over the registry's table, tagged by `models.Adapter`:
/// one field per family, holding that family's `Executor`. Built with
/// `@Union` from the same table as the tag, so a family cannot be registered
/// without an executor or the other way round.
pub const Executors = blk: {
    const families = models.table;
    var names: [families.len][]const u8 = undefined;
    var types: [families.len]type = undefined;
    for (families, 0..) |Family, i| {
        names[i] = Family.architecture;
        types[i] = Executor(Family);
    }
    break :blk @Union(.auto, models.Adapter, &names, &types, &@splat(.{}));
};

/// The executing model: one family's executor behind the adapter tag. Every
/// method is an `inline else` switch, so the per-token path is a jump on
/// the tag with no string comparison (the spec's loading-time dispatch rule).
pub const Model = struct {
    exec: Executors,

    pub fn adapter(self: *const Model) models.Adapter {
        return self.exec;
    }
    pub fn step(self: *Model, token: u32, logits: ?[]f32, greedy: ?*u32, topk: ?*inference.sampling.TopK, penalties: ?inference.sampling.Penalties, observer: ?Observer) !void {
        switch (self.exec) {
            inline else => |*e| try e.step(token, logits, greedy, topk, penalties, observer),
        }
    }
    pub fn prefill(self: *Model, tokens: []const u32, logits: ?[]f32, greedy: ?*u32, topk: ?*inference.sampling.TopK, penalties: ?inference.sampling.Penalties, hidden: ?[]f32, observer: ?Observer) !void {
        switch (self.exec) {
            inline else => |*e| try e.prefill(tokens, logits, greedy, topk, penalties, hidden, observer),
        }
    }
    pub fn prefillVision(self: *Model, tokens: []const u32, spans: []const inference.vision.Span, features: []const f32, logits: ?[]f32, greedy: ?*u32, topk: ?*inference.sampling.TopK, penalties: ?inference.sampling.Penalties, observer: ?Observer) !void {
        switch (self.exec) {
            inline else => |*e| try e.prefillVision(tokens, spans, features, logits, greedy, topk, penalties, observer),
        }
    }
    pub fn prefillRows(self: *Model, tokens: []const u32, vocabulary: usize, rows: []f32, observer: ?Observer) !void {
        switch (self.exec) {
            inline else => |*e| try e.prefillRows(tokens, vocabulary, rows, observer),
        }
    }
    pub fn verify(self: *Model, tokens: []const u32, vocabulary: usize, out: VerifyOutput, h_rows: ?[]f32, observer: ?Observer) !void {
        switch (self.exec) {
            inline else => |*e| try e.verify(tokens, vocabulary, out, h_rows, observer),
        }
    }
    pub fn readVerifyRow(self: *Model, row: usize, out: []f32) !void {
        switch (self.exec) {
            inline else => |*e| try e.readVerifyRow(row, out),
        }
    }
    pub fn supportsVerifyTopK(self: *const Model) bool {
        return switch (self.exec) {
            inline else => |*e| e.supportsVerifyTopK(),
        };
    }
    /// Whether `verifyGreedy` runs with no drafter loaded (`forwardBatch`).
    pub fn verifiesAlone(self: *const Model) bool {
        return switch (self.exec) {
            inline else => |*e| e.verifiesAlone(),
        };
    }
    pub fn verifyGreedy(self: *Model, tokens: []const u32, out: []u32, h_rows: ?[]f32, observer: ?Observer) !void {
        switch (self.exec) {
            inline else => |*e| try e.verifyGreedy(tokens, out, h_rows, observer),
        }
    }
    /// Rows one prompt command buffer takes: the plan's own chunk.
    fn promptChunk(self: *const Model) usize {
        switch (self.exec) {
            inline else => |*e| return e.promptChunk(),
        }
    }
    /// Whether `prefill` processes the prompt as chunks rather than per-token
    /// steps for this observer (the per-token hooks then run once per prompt).
    pub fn chunkedPrefill(self: *const Model, observer: ?Observer) bool {
        return self.gpu() != null and (observer == null or observer.?.layer == null);
    }
    /// The last step's full logits, for the sampler's fallback from `topk`.
    /// Only the GPU plan keeps them on the device; the CPU runtime returns
    /// them from `step` directly.
    pub fn readLogits(self: *Model, out: []f32) !void {
        switch (self.exec) {
            inline else => |*e| try e.readLogits(out),
        }
    }
    pub fn reset(self: *Model) void {
        switch (self.exec) {
            inline else => |*e| e.reset(),
        }
    }
    pub fn session(self: *const Model) *const inference.session.Session {
        return switch (self.exec) {
            inline else => |*e| e.session(),
        };
    }
    fn sessionMut(self: *Model) *inference.session.Session {
        return switch (self.exec) {
            inline else => |*e| e.sessionMut(),
        };
    }
    pub fn reserveVisionRows(self: *Model, rows: usize) !void {
        switch (self.exec) {
            inline else => |*e| try e.reserveVisionRows(rows),
        }
    }
    /// The Metal backend when the model executes on it, for profiling and
    /// GPU time; null on the CPU reference.
    pub fn gpu(self: *const Model) ?*inference.metal.Backend {
        return switch (self.exec) {
            inline else => |*e| e.gpu(),
        };
    }
    pub fn pagedBytes(self: *const Model) u64 {
        return switch (self.exec) {
            inline else => |*e| e.pagedBytes(),
        };
    }
    pub fn pagedStats(self: *const Model) ?inference.kv_paging.Stats {
        return switch (self.exec) {
            inline else => |*e| e.pagedStats(),
        };
    }
    pub fn indexOverlayDigest(self: *const Model) ?[32]u8 {
        return switch (self.exec) {
            inline else => |*e| e.indexOverlayDigest(),
        };
    }
    /// A caller-owned checkpoint of the committed state, the drafter's
    /// carried row included. Valid between steps: the synchronous GPU
    /// backend has waited for every command buffer, so the session memory is
    /// quiescent. A step that failed since the last reset is refused
    /// (`SessionNotReady`).
    pub fn snapshot(self: *Model, gpa: std.mem.Allocator) !inference.session.Snapshot {
        if (self.pagedStats() != null) return error.UnsupportedConfiguration;
        try self.settle();
        var snap = try self.session().snapshot(gpa);
        errdefer snap.deinit();
        if (self.drafter()) |d| snap.carried = try gpa.dupe(f32, d.carried());
        return snap;
    }
    /// Returns the model to a snapshot taken from a session of the same
    /// capacity and layout with the same drafter; the next step continues
    /// from its position. A mismatch is `SnapshotMismatch` and leaves the
    /// session untouched.
    pub fn restore(self: *Model, snap: *const inference.session.Snapshot) !void {
        if (self.pagedStats() != null) return error.UnsupportedConfiguration;
        const carried: []f32 = if (self.drafter()) |d| d.carried() else &.{};
        if (carried.len != snap.carried.len) return error.SnapshotMismatch;
        try self.sessionMut().restore(snap);
        @memcpy(carried, snap.carried);
    }
    /// Ends a cancelled step without a reset (`Session.abandon`): an
    /// attention-only session stands at its committed position, a recurrent
    /// one stays failed until a restore or a reset.
    pub fn abandon(self: *Model) void {
        self.sessionMut().abandon();
    }
    /// A caller-owned copy of the recurrent layers and the drafter's carried
    /// row at the current position (`Session.saveRecurrent`): a hybrid
    /// model's way back to this point while its attention rows stand.
    pub fn saveRecurrent(self: *Model, gpa: std.mem.Allocator) !inference.session.Recurrent {
        if (self.pagedStats() != null) return error.UnsupportedConfiguration;
        try self.settle();
        var copy = try self.sessionMut().saveRecurrent(gpa);
        errdefer copy.deinit();
        if (self.drafter()) |d| copy.carried = try gpa.dupe(f32, d.carried());
        return copy;
    }
    /// Returns to a `saveRecurrent` copy; refusals leave the model as it was
    /// (`Session.restoreRecurrent`).
    pub fn restoreRecurrent(self: *Model, copy: *const inference.session.Recurrent) !void {
        if (self.pagedStats() != null) return error.UnsupportedConfiguration;
        const carried: []f32 = if (self.drafter()) |d| d.carried() else &.{};
        if (carried.len != copy.carried.len) return error.SnapshotMismatch;
        try self.sessionMut().restoreRecurrent(copy);
        @memcpy(carried, copy.carried);
    }
    /// Records the committed recurrent state so a verify batch can be undone;
    /// see `recover`. Valid between steps and on both executors, as `snapshot`
    /// is. Nothing reads the region until `rewind`.
    pub fn checkpoint(self: *Model) !void {
        try self.settle();
        switch (self.exec) {
            inline else => |*e| try e.checkpoint(),
        }
    }
    pub fn checkpointForVerify(self: *Model) !void {
        try self.settle();
        switch (self.exec) {
            inline else => |*e| try e.checkpointForVerify(),
        }
    }
    pub fn supportsRecoverCommitPropose(self: *const Model) bool {
        return switch (self.exec) {
            inline else => |*e| e.supportsRecoverCommitPropose(),
        };
    }
    pub fn recoverCommitPropose(self: *Model, kept: usize, seed: u32, out: []u32, stop: inference.draft.Stop) !usize {
        switch (self.exec) {
            inline else => |*e| return e.recoverCommitPropose(kept, seed, out, stop),
        }
    }
    /// Replays a verify's pending rows in full (a no-op without them), for a
    /// caller that reads the state without a `recover` first.
    fn settle(self: *Model) !void {
        const pending = self.session().pending_rows;
        if (pending > 0) try self.replayRows(pending);
    }
    fn replayRows(self: *Model, kept: usize) !void {
        switch (self.exec) {
            inline else => |*e| try e.replayRows(kept),
        }
    }
    pub fn rewind(self: *Model) !void {
        switch (self.exec) {
            inline else => |*e| try e.rewind(),
        }
    }
    pub fn truncate(self: *Model, position: usize) !void {
        switch (self.exec) {
            inline else => |*e| try e.truncate(position),
        }
    }
    /// Moves an attention-only session back to `position` (`Session.rewindTo`);
    /// a loaded drafter's pending row is left stale: see `rewindSession`.
    pub fn rewindTo(self: *Model, position: usize) !void {
        try self.settle();
        switch (self.exec) {
            inline else => |*e| try e.rewindTo(position),
        }
    }
    /// Asks the session to keep `position` in reach of `rewindTo` while a
    /// windowed layer's region can (`Session.hold`); `release` lets it go.
    pub fn hold(self: *Model, position: usize) void {
        switch (self.exec) {
            inline else => |*e| e.hold(position),
        }
    }
    pub fn release(self: *Model) void {
        switch (self.exec) {
            inline else => |*e| e.release(),
        }
    }
    /// Whether the model's state cannot be rewound by position alone.
    pub fn hasRecurrentState(self: *const Model) bool {
        return self.session().hasRecurrent();
    }
    /// The loaded drafter, or null. `propose`/`commitDraft` are the loop's
    /// only calls: propose chained candidates, commit advances the drafter
    /// over the accepted prefix after `recover`. The drafter's cache is one
    /// more layout in the session, so `checkpoint`/`rewind` cover it.
    pub fn kvPrecision(self: *const Model, kv: KvPrecision) KvPrecision {
        switch (self.exec) {
            inline else => |*e| return e.kvPrecision(kv),
        }
    }
    pub fn drafter(self: *Model) ?inference.draft.Drafter {
        switch (self.exec) {
            inline else => |*e| return e.drafter(),
        }
    }
    pub fn propose(self: *Model, token: u32, out: []u32, stop: inference.draft.Stop) !usize {
        const d = self.drafter() orelse return error.NoDrafter;
        return d.propose(token, out, stop);
    }
    pub fn commitDraft(self: *Model, tokens: []const u32, h_rows: []const f32) !void {
        const d = self.drafter() orelse return error.NoDrafter;
        try d.commit(tokens, h_rows);
    }
    pub fn canCommitPromptGrouped(self: *const Model, tokens_len: usize, observer: ?Observer) bool {
        return switch (self.exec) {
            inline else => |*e| e.canCommitPromptGrouped(tokens_len, observer),
        };
    }
    pub fn prefillCommitDraft(self: *Model, tokens: []const u32, logits: ?[]f32, h_scratch: []f32, observer: ?Observer) !void {
        switch (self.exec) {
            inline else => |*e| try e.prefillCommitDraft(tokens, logits, h_scratch, observer),
        }
    }
    /// How one `recover` call spent its time: the checkpoint copy and the
    /// forward (or tape replay) over the accepted prefix.
    pub const Recovery = struct {
        rewind: std.Io.Duration = .zero,
        replay: std.Io.Duration = .zero,
    };
    /// Returns the session to the state after the accepted prefix of a
    /// speculative verify batch. `accepted` is the tokens the main model
    /// committed, starting with the token fed before the batch; the position
    /// ends at the checkpoint plus `accepted.len`. Recurrent state is replayed:
    /// from the plan's tape when the batch kept one, else a rewind then a
    /// forward; attention alone is truncated (rows past the position are
    /// ignored by contract). Returns the copy and replay times.
    /// A missing checkpoint is `NoCheckpoint`; a batch larger than the context
    /// is `ContextFull` for recurrent state (nothing is written past the
    /// capacity).
    pub fn recover(self: *Model, io: std.Io, accepted: []const u32) !Recovery {
        const at = self.session().checkpoint_position orelse return error.NoCheckpoint;
        var stats: Recovery = .{};
        if (self.hasRecurrentState()) {
            // The verify batch fed exactly the accepted prefix when every
            // draft was accepted (accepted is the whole batch): the recurrent
            // state is already a function of those tokens, so nothing is
            // rewound or replayed.
            // A batch that kept a tape left the recurrent state at its start:
            // replaying the accepted rows is the whole recovery. The CPU
            // reference and a batch past the tape rewind and replay below.
            const pending = self.session().pending_rows;
            if (pending > 0 and accepted.len <= pending and self.session().position - pending == at) {
                const replay_start = std.Io.Clock.awake.now(io);
                try self.replayRows(accepted.len);
                stats.replay = replay_start.durationTo(std.Io.Clock.awake.now(io));
                return stats;
            }
            if (accepted.len == self.session().position - at) return stats;
            const rewind_start = std.Io.Clock.awake.now(io);
            try self.rewind();
            stats.rewind = rewind_start.durationTo(std.Io.Clock.awake.now(io));
            if (accepted.len > 0) {
                const replay_start = std.Io.Clock.awake.now(io);
                // A single-token replay takes the per-token matvec path; a
                // chunked prefill for one row reaches the small-batch tile,
                // which measured 2.3x slower on the prose replay.
                if (accepted.len == 1) {
                    try self.step(accepted[0], null, null, null, null, null);
                } else {
                    try self.prefill(accepted, null, null, null, null, null, null);
                }
                stats.replay = replay_start.durationTo(std.Io.Clock.awake.now(io));
            }
        } else {
            try self.truncate(at + accepted.len);
        }
        return stats;
    }
    pub fn supportsGpuArgmax(self: *const Model) bool {
        return self.gpu() != null;
    }
    pub fn supportsGpuTopK(self: *const Model) bool {
        return self.gpu() != null;
    }
    pub fn supportsGpuPenalties(self: *const Model) bool {
        return switch (self.exec) {
            inline else => |*e| e.supportsGpuPenalties(),
        };
    }
    fn deinit(self: *Model, alloc: std.mem.Allocator) void {
        switch (self.exec) {
            inline else => |*e| e.deinit(alloc),
        }
    }
};

/// Releases the model's executor; the owning `Engine` calls it.
pub fn deinitModel(model: *Model, alloc: std.mem.Allocator) void {
    model.deinit(alloc);
}

/// Rows one prompt command buffer takes on this model (`Model.promptChunk`).
pub fn modelPromptChunk(model: *const Model) usize {
    return model.promptChunk();
}

test "a binding with its own block is asked for it; one without is not" {
    const qwen = models.registry.family(.qwen4exp);
    var own = try models.qwen4.inventoryDocument(std.testing.allocator);
    defer own.deinit();
    const with = try qwen.bind(std.testing.allocator, &own);
    var without = with;
    without.draft = null;
    try std.testing.expect(embeddedBlock(qwen, &with) and wantsEmbedded(qwen, &with));
    try std.testing.expect(!embeddedBlock(qwen, &without) and !wantsEmbedded(qwen, &without));
    // A companion-only family is left to its executor, as before.
    try std.testing.expect(!hasEmbeddedDraft(models.registry.family(.gemma4)));
}

test "a file's declared context length is read under its architecture" {
    const writer = @import("../core/formats/gguf_writer.zig");
    const head = try writer.directory(std.testing.allocator, &.{
        .{ .key = "general.architecture", .value = .{ .string = "gemma4" } },
        .{ .key = "gemma4.context_length", .value = .{ .uint32 = 131072 } },
    }, &.{});
    defer std.testing.allocator.free(head.bytes);
    var reader: std.Io.Reader = .fixed(head.bytes);
    var doc = try inference.gguf.parse(std.testing.allocator, &reader, head.file_bytes, .{});
    defer doc.deinit();
    try std.testing.expectEqual(@as(?u64, 131072), declaredContext(&doc));

    const bare = try writer.directory(std.testing.allocator, &.{
        .{ .key = "general.architecture", .value = .{ .string = "gemma4" } },
    }, &.{});
    defer std.testing.allocator.free(bare.bytes);
    var bare_reader: std.Io.Reader = .fixed(bare.bytes);
    var bare_doc = try inference.gguf.parse(std.testing.allocator, &bare_reader, bare.file_bytes, .{});
    defer bare_doc.deinit();
    try std.testing.expectEqual(@as(?u64, null), declaredContext(&bare_doc));
}
