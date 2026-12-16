//! The engine seam: what every consumer of the library (the `generate` and
//! `bench` commands, the chat playground and its agent, a future server)
//! composes the same way. `Engine` owns the mapped artifact, vocabulary,
//! encoder, and the executing `Model`; `runLoop` is the prefill/decode loop
//! over it. Model semantics stay in the adapters and backends; presentation,
//! files, terminals, and signals stay with the caller, which reaches in only
//! through `Hooks` and the layer `Observer`.
//!
//! The adapter is chosen once, in `open`, from `general.architecture`
//! through the registry (`models.select`); the prompt profile is
//! chosen from the template digest (`profiles.forDocument`). Per-token work
//! dispatches on an enum tag, never on a string.
//!
//! Ownership: `Engine.open` returns a value that owns everything it holds
//! until `deinit`; `prompt`/`render`/`encode` return caller-owned slices.
//! `runLoop` borrows the engine, the sampler, and caller-provided scratch
//! (`logits`, `candidates`, `generated`) and never allocates. `complete` adds
//! per-piece decoding scratch, borrowed events, and final metrics for agents.
const std = @import("std");
const inference = @import("root.zig");
const models = inference.models;
const profiles = inference.profiles;
pub const Observer = inference.observer.Observer;

pub const Backend = enum { cpu, metal };

/// What draft source to load with the artifact. A load-time decision: the
/// drafter's weights and the checkpoints its recovery fills belong to the
/// memory plan (docs/spec.md § Speculative decoding).
pub const DraftRequest = union(enum) {
    none,
    /// The artifact's own embedded prediction block (the Qwen3.8 release);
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
fn hasEmbeddedDraft(comptime Family: type) bool {
    return @hasDecl(Family, "embedded_draft") and Family.embedded_draft;
}
/// Whether this file's own binding carries the family's embedded block.
fn embeddedBlock(comptime Family: type, binding: *const Family.Binding) bool {
    if (comptime !hasEmbeddedDraft(Family)) return false;
    return binding.draft != null;
}
/// What `.embedded` asks the executor for: unchanged on a family without an
/// embedded block, whose executor answers it; on one with, only a file that
/// carries it.
fn wantsEmbedded(comptime Family: type, binding: *const Family.Binding) bool {
    if (comptime !hasEmbeddedDraft(Family)) return true;
    return binding.draft != null;
}
/// The `tokenizer.ggml.tokens` count of a document, or null when absent;
/// the companion's vocabulary must be the target's.
/// The file's own `<arch>.context_length`, when it declares one.
fn declaredContext(doc: *const inference.gguf.Document) ?u64 {
    const architecture = doc.string("general.architecture") orelse return null;
    var buffer: [128]u8 = undefined;
    const key = std.fmt.bufPrint(&buffer, "{s}.context_length", .{architecture}) catch return null;
    return switch (doc.get(key) orelse return null) {
        .unsigned => |value| value,
        else => null,
    };
}

fn vocabularyCount(doc: *const inference.gguf.Document) ?u64 {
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

pub const StopReason = enum {
    eos,
    token_budget,
    context_limit,
    cancelled,
    failure,
};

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
            return self.sessionMut().checkpoint();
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
            return self.sessionMut().checkpoint();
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
            return self.sessionMut().rewind();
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
    /// A caller-owned checkpoint of the committed state, the drafter's
    /// carried row included. Valid between steps: the synchronous GPU
    /// backend has waited for every command buffer, so the session memory is
    /// quiescent. A step that failed since the last reset is refused
    /// (`SessionNotReady`).
    pub fn snapshot(self: *Model, gpa: std.mem.Allocator) !inference.session.Snapshot {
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
        try self.settle();
        var copy = try self.sessionMut().saveRecurrent(gpa);
        errdefer copy.deinit();
        if (self.drafter()) |d| copy.carried = try gpa.dupe(f32, d.carried());
        return copy;
    }
    /// Returns to a `saveRecurrent` copy; refusals leave the model as it was
    /// (`Session.restoreRecurrent`).
    pub fn restoreRecurrent(self: *Model, copy: *const inference.session.Recurrent) !void {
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

/// The host bound on a draft block: the largest proposal count any shipped
/// family declares (Muse's DFlash block proposes 15 in one forward; the MTP
/// heads declare 7). The static configuration and flag validation use it;
/// the effective bound of a loaded drafter is its own `max_proposals`, which
/// `runLoop` enforces (docs/spec.md § Speculative decoding).
pub const max_draft_length = 15;

/// The drafter's proposal threshold: a position whose top candidate's
/// probability falls below it stops the chain (the position itself is still
/// proposed). 0 proposes every requested position. Chosen from the
/// `--draft-stats` p_max bins: below 0.7 the drafts' acceptance measured
/// 14–22 %, while stopping there trims ~38 % of prose's proposed positions
/// and improves its decode rate; the adaptive-length half of the policy
/// closed negative and is not shipped. Not exposed, like the acceptance rule
/// and the recovery scheme.
pub const draft_p_min: f32 = 0.7;

/// The chain's stop when the draft file's verdict names none.
pub const draft_stop: inference.draft.Stop = .{ .p_min = draft_p_min };

/// Runtime speculative settings, resolved by the caller from the
/// configuration file and flags. `enabled` alone does nothing without a
/// loaded drafter.
pub const Speculative = struct {
    enabled: bool = false,
    draft_length: usize = 0,
    /// Where the drafter's chain stops: the draft file's verdict, else
    /// `draft_stop`; `bench --draft-p-min` and `--draft-chain-min` override it.
    stop: inference.draft.Stop = draft_stop,
    /// The session position drafting stops at: a run whose prompt reaches it
    /// decodes plainly; one that starts below drafts to its end. Null drafts
    /// at any depth.
    max_position: ?usize = null,
};

/// Engine-owned scratch for the speculative step, sized once when a drafter is
/// loaded: the proposed drafts, the target rows and hidden of a verify batch,
/// and the candidate buffer `distribution` writes. `runLoop` borrows it; it is
/// freed with the engine.
const SpeculativeScratch = struct {
    drafts: []u32,
    rows: []f32,
    tops: []inference.sampling.TopK,
    hidden: []f32,
    tokens: []u32,
    choices: []u32,
    p: []inference.sampling.Candidate,

    fn init(alloc: std.mem.Allocator, vocabulary: usize, hidden_width: usize, proposals: usize, chunk: usize) !SpeculativeScratch {
        const rows = proposals + 1;
        const drafts = try alloc.alloc(u32, proposals);
        errdefer alloc.free(drafts);
        const logits = try alloc.alloc(f32, rows * vocabulary);
        errdefer alloc.free(logits);
        const tops = try alloc.alloc(inference.sampling.TopK, rows);
        errdefer alloc.free(tops);
        // The prompt commit harvests a full prefill chunk's hidden rows at
        // once; the verify batch uses only the first `rows` of it.
        const hidden = try alloc.alloc(f32, @max(chunk, rows) * hidden_width);
        errdefer alloc.free(hidden);
        const tokens = try alloc.alloc(u32, rows);
        errdefer alloc.free(tokens);
        const choices = try alloc.alloc(u32, rows);
        errdefer alloc.free(choices);
        const p = try alloc.alloc(inference.sampling.Candidate, vocabulary);
        errdefer alloc.free(p);
        return .{ .drafts = drafts, .rows = logits, .tops = tops, .hidden = hidden, .tokens = tokens, .choices = choices, .p = p };
    }
    fn deinit(self: *SpeculativeScratch, alloc: std.mem.Allocator) void {
        alloc.free(self.drafts);
        alloc.free(self.rows);
        alloc.free(self.tops);
        alloc.free(self.hidden);
        alloc.free(self.tokens);
        alloc.free(self.choices);
        alloc.free(self.p);
        self.* = undefined;
    }
};

/// Prompt tokens per prefill command buffer on the GPU plan. Bounds the
/// chunk activation buffers (~0.4 MB per token) and the work between
/// cancellation checks; the plan clamps it to the session capacity. A
/// family whose plan declares `preferredChunk` chooses per binding (the
/// expert configuration fills its gathered tiles better with longer chunks).
pub const prefill_chunk = 256;
fn chunkFor(comptime Family: type, binding: Family.Binding) usize {
    return if (@hasDecl(Family.Plan, "preferredChunk")) Family.Plan.preferredChunk(binding, prefill_chunk) else prefill_chunk;
}

/// Builds one family's executor for the backend. Heap-allocates the Metal
/// backend so the plan's pointer stays valid when the Engine value is
/// returned by value; its diagnostic text is logged on failure.
fn openExecutor(comptime Family: type, alloc: std.mem.Allocator, io: std.Io, view: inference.weights.View, binding: Family.Binding, backend: Backend, capacity: usize, kv: KvPrecision, want_draft: bool) !Executor(Family) {
    // A checkpoint region is sized only when a caller needs to undo a verify
    // batch, which is exactly when a drafter is loaded.
    return switch (backend) {
        .cpu => blk: {
            var runtime = try Family.Runtime.init(alloc, io, view, binding, capacity, want_draft, want_draft);
            // A runtime that can round its cache rows as a GPU cache of that
            // precision stores them does so on request; the others keep F32.
            if (comptime @hasField(Family.Runtime, "cache_rounding")) runtime.cache_rounding = kv;
            break :blk .{ .cpu = runtime };
        },
        .metal => blk: {
            const gpu = try alloc.create(inference.metal.Backend);
            errdefer alloc.destroy(gpu);
            var diagnostic: [8192]u8 = @splat(0);
            gpu.* = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
                // A build without the backend fails before it can say
                // anything; logging an empty line would only add noise above
                // the error the caller reports.
                const reason = std.mem.sliceTo(&diagnostic, 0);
                if (reason.len > 0) std.log.err("{s}", .{reason});
                return err;
            };
            errdefer gpu.deinit();
            const plan = try Family.Plan.init(alloc, gpu, view, binding, capacity, @min(chunkFor(Family, binding), capacity), kv, want_draft, want_draft);
            break :blk .{ .metal = .{ .backend = gpu, .plan = plan } };
        },
    };
}

/// The most stop tokens any profile lists, so the load's table always holds
/// them (one, the file's EOS, without a profile).
pub const max_stop_tokens = blk: {
    var most: usize = 1;
    for (std.enums.values(profiles.Profile)) |p| most = @max(most, p.stopTokens().len);
    break :blk most;
};

/// A loaded companion projector on the engine's backend. Heap-allocated so
/// the projector's binding has a stable address for its executor to borrow.
pub const Vision = struct {
    mapped: inference.weights.Mapped,
    projector: inference.vision.Projector,
    pub fn deinit(self: *Vision, alloc: std.mem.Allocator, io: std.Io) void {
        self.projector.deinit();
        self.mapped.deinit(io);
        alloc.destroy(self);
    }
};

/// A companion file's `gemma4a` audio encoder on the engine's backend, with
/// its mel bank. Heap-allocated: the executor borrows `binding`.
pub const Audio = struct {
    mapped: inference.weights.Mapped,
    binding: gemma4a.Binding,
    bank: inference.audio.mel.Bank,
    executor: union(Backend) {
        cpu: gemma4a.Runtime,
        metal: gemma4a.Plan,
    },
    pub fn deinit(self: *Audio, alloc: std.mem.Allocator, io: std.Io) void {
        switch (self.executor) {
            inline else => |*e| e.deinit(),
        }
        self.mapped.deinit(io);
        alloc.destroy(self);
    }
};
const gemma4a = inference.audio.gemma4a;
const mel = inference.audio.mel;

/// The longest clip a prompt takes (`gemma4a.max_seconds`). A longer one is
/// `AudioTooLong`, never cut.
pub const max_audio_seconds = gemma4a.max_seconds;

/// One clip after the encoder: its rows (`tokens ×` the model width,
/// caller-owned) and its length at 16 kHz.
pub const PreparedAudio = struct {
    tokens: u32,
    features: []f32,
    samples: u64,
};

/// One image after preprocessing and the projector: its token grid and the
/// feature rows (`width_tokens · height_tokens ×` the model width), caller-owned,
/// with the decoded pixel size for the caller's display.
pub const PreparedImage = struct {
    width_tokens: u32,
    height_tokens: u32,
    features: []f32,
    width: u32 = 0,
    height: u32 = 0,
    pub fn tokens(self: PreparedImage) usize {
        return @as(usize, self.width_tokens) * self.height_tokens;
    }
};

pub const Engine = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    backend: Backend,
    mapped: inference.weights.Mapped,
    /// On the heap: `encoder` keeps its address, which must survive the
    /// Engine being returned and moved by value.
    vocab: *inference.vocabulary.Vocabulary,
    encoder: inference.tokenizer.Encoder,
    model: Model,
    /// The profile pinned to the artifact's chat template, or null when no
    /// profile implements that exact template (`render` then refuses; raw
    /// prompts still run). A caller may force one instead (`open`'s
    /// `forced`), which `profile_forced` records.
    profile: ?profiles.Profile,
    /// The profile was the caller's choice, not the template digest's: the
    /// file's own template is not the pinned one, so what the profile renders
    /// is the pinned protocol, not necessarily what this file's template says.
    profile_forced: bool,
    /// The ids that end generation: the profile's stop tokens resolved in
    /// this vocabulary, or the file's `eos_token_id` alone without a profile.
    stop_ids: [max_stop_tokens]u32,
    stop_count: usize,
    /// The attention cache precision the session was built with: the
    /// request on the GPU plan, always `f32` on the CPU reference.
    kv_precision: KvPrecision,
    /// Speculative-step scratch, allocated exactly when a drafter is loaded.
    spec: ?SpeculativeScratch,
    /// The companion draft file's mapping, owned here so the drafter's tensor
    /// references stay valid; null when the family's own file carries the block.
    draft_mapped: ?inference.weights.Mapped,
    /// `general.name` from the artifact metadata, borrowed from the mapping.
    name: []const u8,
    /// Wall time spent in `open`, including directory parsing and mapping.
    load: std.Io.Duration,
    /// A companion vision projector, loaded on demand (`loadVision`).
    vision: ?*Vision = null,
    /// A companion audio encoder, loaded on demand (`loadAudio`).
    audio: ?*Audio = null,

    /// Opens the artifact, selects its adapter and binds it, loads the
    /// vocabulary, and prepares a session of `capacity` tokens with an
    /// attention cache of `kv` precision (GPU only; the CPU reference stays
    /// F32). An architecture without an adapter is `UnknownArchitecture`;
    /// `models.known` names the ones the tree has. `forced` selects the
    /// prompt profile regardless of the file's template digest.
    pub fn open(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, backend: Backend, capacity: usize, kv: KvPrecision, forced: ?profiles.Profile, draft: DraftRequest) !Engine {
        const started = std.Io.Clock.awake.now(io);
        if (capacity == 0 or capacity > inference.max_capacity) return error.InvalidGenerationBudget;
        var mapped = try inference.weights.Mapped.open(alloc, io, model_path);
        errdefer mapped.deinit(io);
        var draft_mapped: ?inference.weights.Mapped = null;
        errdefer if (draft_mapped) |*m| m.deinit(io);
        const adapter = try models.select(mapped.document.string("general.architecture") orelse "");
        // A window past what the file was trained for is refused, not run.
        if (declaredContext(&mapped.document)) |declared| if (capacity > declared) return error.ContextBeyondModel;
        const vocab = try alloc.create(inference.vocabulary.Vocabulary);
        errdefer alloc.destroy(vocab);
        vocab.* = try inference.vocabulary.load(alloc, mapped.document, mapped.directory(), .{});
        errdefer vocab.deinit();
        const detected = profiles.forDocument(mapped.document);
        const profile = forced orelse detected;
        var stop_ids: [max_stop_tokens]u32 = undefined;
        var stop_count: usize = 0;
        if (profile) |p| {
            // A profile whose stop token is missing from the vocabulary is
            // a mismatch between template and tokenizer: refuse, never guess.
            for (p.stopTokens()) |text| {
                stop_ids[stop_count] = vocab.tokenId(text) orelse return error.MissingStopToken;
                stop_count += 1;
            }
        } else if (vocab.eos) |eos| {
            stop_ids[0] = eos;
            stop_count = 1;
        }
        var model: Model = switch (adapter) {
            inline else => |a| blk: {
                const Family = models.registry.family(a);
                var binding = try Family.bind(alloc, &mapped.document);
                // A companion draft source is a second GGUF; it is mapped
                // here and must outlive the model. A family that declares
                // `attachDraft` reads the companion and decides itself whether
                // it overrides the file's own block (Qwen: a DFlash2 drafter
                // does, its MTP companion does not under `preferred`);
                // otherwise `preferred` keeps a file's own block and takes the
                // companion only for a file without one.
                const attaches = comptime @hasDecl(Family, "attachDraft");
                const companion_path: ?[]const u8 = switch (draft) {
                    .file => |path| path,
                    .preferred => |path| if (!attaches and embeddedBlock(Family, &binding)) null else path,
                    else => null,
                };
                var attached = false;
                if (companion_path) |path| {
                    if (comptime attaches or @hasDecl(Family, "bindDraft")) {
                        const companion = inference.weights.Mapped.open(alloc, io, path) catch |err| switch (err) {
                            error.FileNotFound => return error.DraftSourceMissing,
                            else => return err,
                        };
                        draft_mapped = companion;
                        const target_tokens = vocabularyCount(&mapped.document) orelse return error.DraftSourceMismatch;
                        if (vocabularyCount(&companion.document) != target_tokens) return error.DraftSourceMismatch;
                        if (comptime attaches) {
                            attached = try Family.attachDraft(alloc, &companion.document, companion.view(), mapped.view(), &binding, draft == .file);
                        } else {
                            const arch = companion.document.string("general.architecture") orelse "";
                            if (!std.mem.eql(u8, arch, Family.draft_architecture)) return error.DraftSourceMismatch;
                            binding.draft = try Family.bindDraft(alloc, &companion.document, companion.view(), mapped.view(), &binding);
                            attached = true;
                        }
                    } else return error.DraftSourceUnsupported;
                }
                // A file whose family embeds a block may still lack one
                // (Bonsai, Saluki): ask the executor only for a bound block,
                // so the refusal below is the typed one.
                const want_draft = switch (draft) {
                    .none => false,
                    .embedded, .optional_embedded => wantsEmbedded(Family, &binding),
                    .file => true,
                    .preferred => embeddedBlock(Family, &binding) or attached,
                };
                break :blk .{ .exec = @unionInit(Executors, @tagName(a), try openExecutor(Family, alloc, io, mapped.view(), binding, backend, capacity, kv, want_draft)) };
            },
        };
        errdefer model.deinit(alloc);
        // A required draft source that the family does not bind is a typed
        // load error, never a silent non-speculative run.
        const required = switch (draft) {
            .none, .optional_embedded => false,
            else => true,
        };
        if (required and model.drafter() == null) return error.DraftSourceMissing;
        // The verify scratch is part of the load plan: it exists exactly when a
        // drafter was requested, so a plain run pays nothing.
        var spec: ?SpeculativeScratch = null;
        errdefer if (spec) |*s| s.deinit(alloc);
        if (model.drafter()) |drafter| spec = try SpeculativeScratch.init(alloc, vocab.tokens.len, drafter.hidden, drafter.max_proposals, model.promptChunk());
        var encoder = try inference.tokenizer.Encoder.init(alloc, vocab);
        errdefer encoder.deinit();
        return .{
            .alloc = alloc,
            .io = io,
            .backend = backend,
            .mapped = mapped,
            .vocab = vocab,
            .encoder = encoder,
            .model = model,
            .profile = profile,
            .profile_forced = forced != null and forced != detected,
            .stop_ids = stop_ids,
            .stop_count = stop_count,
            .kv_precision = model.kvPrecision(kv),
            .spec = spec,
            .draft_mapped = draft_mapped,
            .name = mapped.document.string("general.name") orelse "unnamed model",
            .load = started.durationTo(std.Io.Clock.awake.now(io)),
            .vision = null,
            .audio = null,
        };
    }

    pub fn deinit(self: *Engine) void {
        if (self.vision) |v| v.deinit(self.alloc, self.io);
        if (self.audio) |a| a.deinit(self.alloc, self.io);
        self.model.deinit(self.alloc);
        if (self.spec) |*s| s.deinit(self.alloc);
        if (self.draft_mapped) |*m| m.deinit(self.io);
        self.encoder.deinit();
        self.vocab.deinit();
        self.alloc.destroy(self.vocab);
        self.mapped.deinit(self.io);
        self.* = undefined;
    }

    /// Renders one user turn with the artifact's profile, or returns the raw
    /// text unchanged. Caller owns the result.
    pub fn prompt(self: *const Engine, user: []const u8, raw: bool, effort: profiles.Effort) ![]u8 {
        if (raw) return self.alloc.dupe(u8, user);
        return self.render(&.{.{ .role = .user, .content = user }}, &.{}, effort);
    }

    /// Renders a completion-ready conversation (a user message or a completed
    /// tool-result group last) with the artifact's profile and optional tool
    /// definitions. Caller owns the result. Content is framed in the
    /// tokenizer's literal marks, which `encode` drops (prompt-profile.md
    /// § Content is data).
    pub fn render(self: *const Engine, messages: []const profiles.Message, tools: []const profiles.ToolDefinition, effort: profiles.Effort) ![]u8 {
        const profile = self.profile orelse return error.UnsupportedPromptTemplate;
        return profile.render(self.alloc, messages, tools, effort, .{ .literal_marks = true });
    }

    /// Loads a companion projector (`models.<name>.mmproj`) on the engine's
    /// backend: the Qwen3-VL projector or either of Gemma 4's. A projector
    /// whose output width differs from the model's is `VisionSourceMismatch`.
    /// `max_image_tokens` caps the tokens one image becomes (null: the
    /// family's maximum; a number is clamped to the family's range). One
    /// whose spans attend bidirectionally has the plan reserve rows for its
    /// largest image at that cap (or the whole context, if shorter), so a
    /// span is always one prefill chunk.
    pub fn loadVision(self: *Engine, path: []const u8, max_image_tokens: ?usize) !void {
        if (self.vision != null) return error.VisionAlreadyLoaded;
        const v = try self.alloc.create(Vision);
        errdefer self.alloc.destroy(v);
        v.mapped = try inference.weights.Mapped.open(self.alloc, self.io, path);
        errdefer v.mapped.deinit(self.io);
        const gpu = switch (self.backend) {
            .cpu => null,
            .metal => self.model.gpu() orelse return error.MetalNotEnabled,
        };
        try v.projector.init(self.alloc, self.io, &v.mapped.document, v.mapped.view(), gpu);
        errdefer v.projector.deinit();
        v.projector.limitTokens(max_image_tokens);
        if (v.projector.outputWidth() != try self.embeddingWidth()) return error.VisionSourceMismatch;
        if (v.projector.bidirectional()) try self.model.reserveVisionRows(@min(v.projector.maxTokens(), self.model.session().capacity));
        self.vision = v;
    }
    /// The language model's embedding width, the width a projector must
    /// output: the artifact's `<architecture>.embedding_length`.
    fn embeddingWidth(self: *const Engine) !usize {
        const architecture = self.mapped.document.string("general.architecture") orelse return error.MissingMetadata;
        var key: [96]u8 = undefined;
        const name = std.fmt.bufPrint(&key, "{s}.embedding_length", .{architecture}) catch return error.MissingMetadata;
        return switch (self.mapped.document.get(name) orelse return error.MissingMetadata) {
            .unsigned => |n| @intCast(n),
            else => error.MissingMetadata,
        };
    }
    /// Preprocesses and encodes an image's bytes through the loaded projector.
    /// Caller owns `PreparedImage.features`.
    pub fn encodeImage(self: *Engine, data: []const u8) !PreparedImage {
        const v = self.vision orelse return error.NoVision;
        var decoded = try inference.vision.image.decode(self.alloc, data);
        defer decoded.deinit(self.alloc);
        const grid = v.projector.grid(.{ .width = decoded.width, .height = decoded.height });
        var patches = try v.projector.prepare(self.alloc, decoded, grid);
        defer patches.deinit(self.alloc);
        const features = try self.alloc.alloc(f32, grid.tokens() * v.projector.outputWidth());
        errdefer self.alloc.free(features);
        try v.projector.encode(patches, grid, features);
        return .{ .width_tokens = grid.width_tokens, .height_tokens = grid.height_tokens, .features = features, .width = decoded.width, .height = decoded.height };
    }
    /// Loads the `gemma4a` audio encoder of a companion file (Gemma 4 E4B's
    /// mmproj) on the engine's backend. `AudioUnsupported` when the profile
    /// renders no audio or the file has no such encoder;
    /// `VisionSourceMismatch` when its projection is not the model's width.
    pub fn loadAudio(self: *Engine, path: []const u8) !void {
        if (self.audio != null) return error.AudioAlreadyLoaded;
        if (self.audioPadId() == null) return error.AudioUnsupported;
        const a = try self.alloc.create(Audio);
        errdefer self.alloc.destroy(a);
        a.mapped = try inference.weights.Mapped.open(self.alloc, self.io, path);
        errdefer a.mapped.deinit(self.io);
        if (!gemma4a.present(&a.mapped.document)) return error.AudioUnsupported;
        a.binding = try gemma4a.bind(self.alloc, &a.mapped.document);
        if (a.binding.output_width != try self.embeddingWidth()) return error.VisionSourceMismatch;
        a.bank.init(.gemma);
        a.executor = switch (self.backend) {
            .cpu => .{ .cpu = try .init(self.alloc, self.io, a.mapped.view(), &a.binding) },
            .metal => .{ .metal = try .init(self.alloc, self.io, self.model.gpu() orelse return error.MetalNotEnabled, a.mapped.view(), &a.binding) },
        };
        self.audio = a;
    }
    /// Decodes a clip (any format `inference.audio.audio.decode` reads) and
    /// encodes it through the loaded audio encoder. `AudioTooLong` over
    /// `max_audio_seconds`, `AudioTooShort` under one mel frame. Caller owns
    /// `PreparedAudio.features`.
    pub fn encodeAudio(self: *Engine, data: []const u8) !PreparedAudio {
        const a = self.audio orelse return error.NoAudio;
        var pcm = try inference.audio.audio.decode(self.alloc, data, max_audio_seconds * mel.sample_rate);
        defer pcm.deinit(self.alloc);
        if (pcm.total > pcm.samples.len) return error.AudioTooLong;
        const frames = mel.Spec.gemma.frameCount(pcm.samples.len);
        if (frames == 0) return error.AudioTooShort;
        const spectrum = try self.alloc.alloc(f32, frames * mel.filters);
        defer self.alloc.free(spectrum);
        try a.bank.features(pcm.samples, spectrum);
        const tokens = gemma4a.tokensFor(frames);
        const features = try self.alloc.alloc(f32, tokens * a.binding.output_width);
        errdefer self.alloc.free(features);
        switch (a.executor) {
            inline else => |*e| try e.encode(spectrum, frames, features),
        }
        return .{ .tokens = @intCast(tokens), .features = features, .samples = pcm.samples.len };
    }
    /// The audio placeholder id the profile renders (`<|audio|>` for Gemma
    /// 4), or null without a profile, a placeholder, or its token.
    pub fn audioPadId(self: *const Engine) ?u32 {
        const profile = self.profile orelse return null;
        return self.vocab.tokenId(profile.audioPlaceholder() orelse return null);
    }
    /// The image placeholder id the profile renders (`<|image_pad|>` for
    /// Qwen3.8, `<|image|>` for Gemma 4), or null without a profile, a
    /// placeholder, or its token.
    pub fn imagePadId(self: *const Engine) ?u32 {
        const profile = self.profile orelse return null;
        return self.vocab.tokenId(profile.imagePlaceholder() orelse return null);
    }
    /// The id a raw text starts with, which the encoder never adds: the
    /// profile's opening token when a profile is loaded, else the file's BOS
    /// when its `tokenizer.ggml.add_bos_token` says so; null for neither.
    pub fn textBos(self: *const Engine) ?u32 {
        if (self.profile) |profile| return self.vocab.tokenId(profile.bosToken() orelse return null);
        const adds = switch (self.mapped.document.get("tokenizer.ggml.add_bos_token") orelse return null) {
            .boolean => |b| b,
            else => false,
        };
        return if (adds) self.vocab.bos else null;
    }
    /// Pairs the runs of the image placeholder in `tokens` with `prepared`, in order,
    /// into spans (`inference.vision.Span`); the run lengths must equal the
    /// prepared token counts. Caller owns the returned slice.
    pub fn locateImageSpans(self: *const Engine, tokens: []const u32, prepared: []const PreparedImage) ![]inference.vision.Span {
        const pad = self.imagePadId() orelse return error.MissingImageToken;
        var spans = try self.alloc.alloc(inference.vision.Span, prepared.len);
        errdefer self.alloc.free(spans);
        var found: usize = 0;
        var i: usize = 0;
        while (i < tokens.len) {
            if (tokens[i] != pad) {
                i += 1;
                continue;
            }
            var run: usize = 0;
            while (i + run < tokens.len and tokens[i + run] == pad) run += 1;
            if (found >= prepared.len) return error.ImageSpanMismatch;
            if (run != prepared[found].tokens()) return error.ImageSpanMismatch;
            spans[found] = .{ .start = i, .count = run, .width_tokens = prepared[found].width_tokens, .height_tokens = prepared[found].height_tokens };
            found += 1;
            i += run;
        }
        if (found != prepared.len) return error.ImageSpanMismatch;
        return spans;
    }

    /// The spans and concatenated rows of a prompt's media, in token order:
    /// the image placeholder's runs paired in order with `images`, the
    /// audio placeholder's with `clips` (a clip's grid is its rows by 1).
    /// Every run must match its item's row count and every item a run
    /// (`ImageSpanMismatch`). Caller owns the result.
    pub fn mediaSpans(self: *const Engine, alloc: std.mem.Allocator, tokens: []const u32, images: []const PreparedImage, clips: []const PreparedImage) !MediaPrefill {
        const pads = [2]?u32{ self.imagePadId(), self.audioPadId() };
        const lists = [2][]const PreparedImage{ images, clips };
        if (images.len > 0 and pads[0] == null) return error.MissingImageToken;
        if (clips.len > 0 and pads[1] == null) return error.AudioUnsupported;
        var spans: std.ArrayList(inference.vision.Span) = .empty;
        errdefer spans.deinit(alloc);
        var total: usize = 0;
        for (lists) |list| for (list) |p| {
            total += p.features.len;
        };
        const features = try alloc.alloc(f32, total);
        errdefer alloc.free(features);
        var next = [2]usize{ 0, 0 };
        var at: usize = 0;
        var i: usize = 0;
        while (i < tokens.len) {
            const kind: usize = for (pads, 0..) |pad, k| {
                if (pad != null and tokens[i] == pad.?) break k;
            } else {
                i += 1;
                continue;
            };
            var run: usize = 0;
            while (i + run < tokens.len and tokens[i + run] == tokens[i]) run += 1;
            if (next[kind] >= lists[kind].len) return error.ImageSpanMismatch;
            const item = lists[kind][next[kind]];
            if (run != item.tokens()) return error.ImageSpanMismatch;
            try spans.append(alloc, .{ .start = i, .count = run, .width_tokens = item.width_tokens, .height_tokens = item.height_tokens });
            @memcpy(features[at..][0..item.features.len], item.features);
            at += item.features.len;
            next[kind] += 1;
            i += run;
        }
        if (next[0] != images.len or next[1] != clips.len) return error.ImageSpanMismatch;
        return .{ .spans = try spans.toOwnedSlice(alloc), .features = features };
    }

    /// The system block every rendering of these leading messages and tools
    /// starts with (`profiles.Profile.prefix`). Caller owns the result.
    pub fn prefix(self: *const Engine, messages: []const profiles.Message, tools: []const profiles.ToolDefinition, effort: profiles.Effort) ![]u8 {
        const profile = self.profile orelse return error.UnsupportedPromptTemplate;
        return profile.prefix(self.alloc, messages, tools, effort, .{ .literal_marks = true });
    }

    /// Encodes text with special-token markers recognized outside its literal
    /// spans. Caller owns the IDs.
    pub fn encode(self: *Engine, text: []const u8) ![]u32 {
        const tokens = try self.encoder.encode(self.alloc, text, true, .{});
        if (tokens.len == 0) {
            self.alloc.free(tokens);
            return error.EmptyPrompt;
        }
        return tokens;
    }

    /// Whether `token` ends the turn: one of the profile's stop tokens (for
    /// Qwen3.8 `<|im_end|>` and `<|endoftext|>`, for Gemma 4 `<turn|>` and
    /// `<eos>`), or the file's EOS when no profile matched.
    pub fn isStop(self: *const Engine, token: u32) bool {
        return std.mem.indexOfScalar(u32, self.stop_ids[0..self.stop_count], token) != null;
    }

    /// The reasoning markers of the artifact's profile, for splitting
    /// generated text; null without a profile.
    pub fn reasoning(self: *const Engine) ?profiles.Reasoning {
        return if (self.profile) |p| p.reasoning() else null;
    }

    pub fn gpuSeconds(self: *const Engine) ?f64 {
        return if (self.model.gpu()) |gpu| gpu.gpuSeconds() else null;
    }

    /// Resident bytes held by the open engine: shard 1 of the model weights
    /// (never off-GPU shards), the active session, and any loaded draft
    /// companion's shard 1.
    pub fn bytes(self: *const Engine) u64 {
        var total: u64 = self.mapped.shardBytes(0) + self.model.session().bytes();
        if (self.draft_mapped) |*m| {
            total += m.shardBytes(0);
        }
        return total;
    }
};

/// One accepted length's recovery calls in a `Timing`: the accepted prefix
/// length is 1 (the seed alone) through `max_draft_length + 1` (every draft).
/// Full acceptance is counted too, with a zero replay.
pub const RecoverCall = struct {
    calls: usize = 0,
    rewind: std.Io.Duration = .zero,
    replay: std.Io.Duration = .zero,
};

/// Timings for one prefill+decode pass. Durations are wall clock from the
/// injected Io; GPU busy time comes from Metal timestamps when available.
pub const Timing = struct {
    prompt_tokens: usize = 0,
    generated_tokens: usize = 0,
    prefill: std.Io.Duration = .zero,
    /// Time to first token: from the first prompt step to the first sampled
    /// token, so it includes prefill.
    first_token: std.Io.Duration = .zero,
    /// From the first sampled token to the last: covers `generated_tokens - 1`
    /// model steps plus sampling.
    decode: std.Io.Duration = .zero,
    gpu_seconds: ?f64 = null,
    /// Present when the GPU partial top-k path sampled this run: how many
    /// tokens needed the full-logit fallback (see docs/engine/sampling.md).
    topk_fallbacks: ?usize = null,
    /// Speculative decoding: verify batches run, drafts accepted and
    /// proposed across them, and time spent in the model's `propose`,
    /// `verify`, the acceptance decision on the host (`accept`: the shaped
    /// distributions and draws of the sampled path), `recover`, and the
    /// drafter `commit` of the accepted prefix.
    speculative_steps: usize = 0,
    accepted_drafts: usize = 0,
    proposed_drafts: usize = 0,
    propose: std.Io.Duration = .zero,
    verify: std.Io.Duration = .zero,
    accept: std.Io.Duration = .zero,
    /// Every `recover` call, including the final one to the emitted count when
    /// a batch crosses the token budget; `recover_rewind` and `recover_replay`
    /// split it and `recover_by_length` attributes it.
    recover: std.Io.Duration = .zero,
    recover_rewind: std.Io.Duration = .zero,
    recover_replay: std.Io.Duration = .zero,
    recover_by_length: [max_draft_length + 2]RecoverCall = @splat(.{}),
    /// The verify batch's checkpoint copy, timed in `speculativeBatch`; no
    /// other field covers it.
    checkpoint: std.Io.Duration = .zero,
    commit: std.Io.Duration = .zero,
};

pub const Outcome = struct {
    stop: StopReason,
    timing: Timing,
    /// `complete` closed the reasoning at the budget (`CompletionBuffers.thinking_budget`).
    reasoning_cut: bool = false,
    /// Generated tokens `complete` decoded as reasoning.
    reasoning_tokens: usize = 0,
};

/// Callbacks observed by the loop. `prefill` runs once with the final prompt
/// logits before decoding; `token` runs for each generated token, including
/// the stop token, before the next step.
pub const Hooks = struct {
    context: *anyopaque,
    prefill: ?*const fn (*anyopaque, []const f32) anyerror!void = null,
    token: ?*const fn (*anyopaque, u32) anyerror!void = null,
    /// Runs after every completed model step (prompt and generated tokens)
    /// with the session position; interactive callers poll input and redraw here.
    step: ?*const fn (*anyopaque, usize) anyerror!void = null,
    /// Runs before every model step with the session position the step will
    /// occupy; trace writers name their per-layer files by it.
    before_step: ?*const fn (*anyopaque, usize) anyerror!void = null,
    /// Asked before each token the loop would sample, and before a
    /// speculative batch's correction (the one token of a batch not yet in
    /// the session): a token to emit in its place, or null to keep it.
    force: ?*const fn (*anyopaque) ?u32 = null,
    /// Points inside the prompt where the caller keeps the session's state.
    saves: ?Saves = null,
    /// A cancel abandons the step (`Model.abandon`) instead of resetting the
    /// session, for a caller that moves back to a state it kept.
    keep_cancelled: bool = false,
    /// Extra tokens past `limit` the decode loop may grant while `extend_budget`
    /// returns true (for example while an open tool call is still streaming).
    grace: usize = 0,
    extend_budget: ?*const fn (context: *anyopaque) bool = null,
};

/// Prompt offsets at which `runLoop` stops feeding and calls `save(context,
/// i)` with the session standing after `offsets[i]` prompt tokens, the
/// penalty history holding exactly those. Offsets ascend inside
/// `(0, tokens.len]`; an offset at `tokens.len` fires after the whole prompt
/// prefills and before the first generated token is fed. Refused with images
/// (`InvalidSaves`). A saved inner segment is fed by `prefill` (`commitPrompt`
/// when speculating), so the per-step hooks do not see its steps. A save
/// cannot fail the run: it keeps what it can.
pub const Saves = struct {
    offsets: []const usize,
    context: *anyopaque,
    save: *const fn (*anyopaque, usize) void,

    const Split = struct { inner: []const usize, end: ?usize };

    /// Validates `offsets` against `prompt_len` and separates an optional
    /// trailing save at `prompt_len` from inner segments that split prefill.
    fn split(self: Saves, prompt_len: usize) error{InvalidSaves}!Split {
        var prev: usize = 0;
        for (self.offsets, 0..) |offset, i| {
            if (offset <= prev or offset > prompt_len) return error.InvalidSaves;
            if (offset == prompt_len) {
                if (i + 1 != self.offsets.len) return error.InvalidSaves;
                return .{ .inner = self.offsets[0..i], .end = i };
            }
            prev = offset;
        }
        return .{ .inner = self.offsets, .end = null };
    }
};

test "Saves.split accepts ascending offsets in (0, prompt_len] and separates a prompt-end save" {
    const noop = struct {
        fn call(_: *anyopaque, _: usize) void {}
    }.call;
    var dummy: u8 = 0;
    const end_only = try (Saves{ .offsets = &.{10}, .context = &dummy, .save = noop }).split(10);
    try std.testing.expectEqual(@as(usize, 0), end_only.inner.len);
    try std.testing.expectEqual(@as(?usize, 0), end_only.end);

    const both = try (Saves{ .offsets = &.{ 4, 10 }, .context = &dummy, .save = noop }).split(10);
    try std.testing.expectEqualSlices(usize, &.{4}, both.inner);
    try std.testing.expectEqual(@as(?usize, 1), both.end);

    const inner_only = try (Saves{ .offsets = &.{ 4, 7 }, .context = &dummy, .save = noop }).split(10);
    try std.testing.expectEqualSlices(usize, &.{ 4, 7 }, inner_only.inner);
    try std.testing.expectEqual(@as(?usize, null), inner_only.end);

    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{0}, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{11}, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{ 5, 5 }, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{ 10, 10 }, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{ 7, 4 }, .context = &dummy, .save = noop }).split(10));
}

fn forcedToken(hooks: ?Hooks) ?u32 {
    const h = hooks orelse return null;
    const call = h.force orelse return null;
    return call(h.context);
}

/// Extends `ceiling` by `step` (capped at `hard_cap`) when `count` reached it
/// and the caller's `extend_budget` hook asks to keep going (for an open tool
/// call). Returns true while decoding may continue past `count`.
fn extendLimit(count: usize, ceiling: *usize, hard_cap: usize, step: usize, hooks: ?Hooks) bool {
    if (count < ceiling.*) return true;
    if (ceiling.* >= hard_cap) return false;
    const h = hooks orelse return false;
    const ask = h.extend_budget orelse return false;
    if (!ask(h.context)) return false;
    ceiling.* = @min(hard_cap, ceiling.* + @max(step, 1));
    return count < ceiling.*;
}

test "extendLimit extends up to hard_cap while the hook asks and stops once it declines" {
    const State = struct {
        open: bool = true,
        tail: usize = 0,
        fn ask(ctx: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.open) {
                self.tail = 2;
                return true;
            }
            if (self.tail > 0) {
                self.tail -= 1;
                return true;
            }
            return false;
        }
    };
    var st: State = .{};
    const hooks: Hooks = .{ .context = &st, .grace = 10, .extend_budget = State.ask };
    var ceiling: usize = 8;
    try std.testing.expect(extendLimit(7, &ceiling, 18, 1, hooks));
    try std.testing.expectEqual(@as(usize, 8), ceiling);
    // Open call at limit extends ceiling.
    try std.testing.expect(extendLimit(8, &ceiling, 18, 4, hooks));
    try std.testing.expectEqual(@as(usize, 12), ceiling);
    // Call closes: allows the short EOS tail, then stops.
    st.open = false;
    try std.testing.expect(extendLimit(12, &ceiling, 18, 1, hooks));
    try std.testing.expect(extendLimit(13, &ceiling, 18, 1, hooks));
    try std.testing.expect(!extendLimit(14, &ceiling, 18, 1, hooks));
    // Hard cap always stops.
    st.open = true;
    ceiling = 18;
    try std.testing.expect(!extendLimit(18, &ceiling, 18, 4, hooks));
}

/// Caller-owned sampling scratch and request mode. The effort must match
/// the prompt's render: off, the completion never starts in reasoning;
/// otherwise the prompt's tail decides whether the channel is open.
pub const CompletionBuffers = struct {
    logits: []f32,
    candidates: []inference.sampling.Candidate,
    generated: []u32,
    effort: profiles.Effort,
    /// The most reasoning tokens the completion may spend before `complete`
    /// ends the reasoning itself: the bracket grammar's close token, or the
    /// channel grammar's end of message inside a `to=self` body. Null for no cap.
    thinking_budget: ?usize = null,
    /// States the caller keeps inside the prompt (`Saves`).
    saves: ?Saves = null,
    /// See `Hooks.keep_cancelled`.
    keep_cancelled: bool = false,
    /// Extra tokens past `limit` granted while an open tool call is streaming
    /// (plus a short tail so the stop token can follow the closing marker).
    tool_grace: usize = 0,
};

/// Completes a rendered prompt as semantic events. `sink.send(Event)` is a
/// synchronous, fallible call; borrowed text expires when it returns. The
/// observer retains cancellation/progress without introducing logit readback.
/// A successful call emits exactly one final stop, including cancellation;
/// an inference or sink error propagates without a fabricated successful stop.
/// `runLoop` remains the raw-token primitive used by generate and benchmarks.
pub fn complete(
    eng: *Engine,
    tokens: []const u32,
    limit: usize,
    sampler: *inference.sampling.Sampler,
    history: ?*inference.sampling.History,
    settings: Speculative,
    buffers: CompletionBuffers,
    images: ?ImagePrefill,
    observer: ?Observer,
    sink: anytype,
) !Outcome {
    if (limit > buffers.generated.len) return error.InvalidGenerationBudget;
    const profile = eng.profile orelse return error.UnsupportedPromptTemplate;
    const Bridge = struct {
        eng: *Engine,
        decoder: profiles.stream.Decoder,
        sink: @TypeOf(sink),
        budget: ?usize,
        reasoning: usize = 0,
        cut: bool = false,
        /// The token due right after a forced close (`Markers.close_trail`).
        trail: ?u32 = null,
        /// Tokens still granted after an in-tool grace call closes so EOS can emit.
        tool_grace_tail: usize = 0,

        fn extendBudget(context: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (self.decoder.in_tool) {
                self.tool_grace_tail = 8;
                return true;
            }
            if (self.tool_grace_tail > 0) {
                self.tool_grace_tail -= 1;
                return true;
            }
            return false;
        }

        fn token(context: *anyopaque, id: u32) !void {
            const self: *@This() = @ptrCast(@alignCast(context));
            // The trail is due only at the position right after the close;
            // a speculative batch may have written past it.
            if (id != self.decoder.markers.close) self.trail = null;
            if (self.eng.isStop(id)) return;
            if (self.decoder.thinking and !self.decoder.in_header) self.reasoning += 1;
            const piece = try inference.bpe.decode(self.eng.alloc, self.eng.vocab, &.{id}, true, .{});
            defer self.eng.alloc.free(piece);
            try self.decoder.feed(id, piece, self.sink);
        }

        /// The reasoning's own ending once it has spent its budget, never
        /// inside a call or a header being written; again each time the
        /// model reopens its reasoning, so a reopen past the budget is an
        /// empty block rather than unbounded thought. A channel message
        /// ends with `eom`, which is not a stop token.
        fn force(context: *anyopaque) ?u32 {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (self.trail) |t| {
                self.trail = null;
                return t;
            }
            const forced = self.decoder.cutToken(self.reasoning, self.budget orelse return null) orelse return null;
            self.cut = true;
            if (forced == self.decoder.markers.close) self.trail = self.decoder.markers.close_trail;
            return forced;
        }
    };
    var bridge: Bridge = .{ .eng = eng, .decoder = try profile.decoder(eng.alloc, eng.vocab, buffers.effort, tokens), .sink = sink, .budget = buffers.thinking_budget };
    defer bridge.decoder.deinit();
    var outcome = try runLoop(eng, tokens, limit, sampler, history, settings, images, buffers.logits, buffers.candidates, buffers.generated, observer, .{
        .context = &bridge,
        .token = Bridge.token,
        .force = Bridge.force,
        .saves = buffers.saves,
        .keep_cancelled = buffers.keep_cancelled,
        .grace = buffers.tool_grace,
        .extend_budget = if (buffers.tool_grace > 0) Bridge.extendBudget else null,
    });
    outcome.reasoning_cut = bridge.cut;
    outcome.reasoning_tokens = bridge.reasoning;
    try bridge.decoder.end(outcome, sink);
    return outcome;
}

/// Returns an attention-only model to the state after `position` tokens,
/// `last` being the one fed at `position - 1`. A loaded drafter keeps its
/// pending row outside the session, so the session moves back one more and
/// `last` is re-fed through `commitPrompt` (one step).
/// `RecurrentStateNotRewindable` on a recurrent model.
pub fn rewindSession(eng: *Engine, position: usize, last: u32) !void {
    if (position == 0) return error.RewindOutOfRange;
    if (eng.model.drafter() == null) return eng.model.rewindTo(position);
    try eng.model.rewindTo(position - 1);
    try commitPrompt(eng, &.{last}, null, null);
}

/// Commits a prompt to the loaded drafter: the target consumes it in
/// the plan's chunks and the block's cache is filled from the target
/// hidden of every committed position, so the drafter can `propose` from
/// after the last token. `logits`, when given, receives the last chunk's
/// last-token logits. Requires a loaded drafter and its scratch.
pub fn commitPrompt(eng: *Engine, tokens: []const u32, logits: ?[]f32, observer: ?Observer) !void {
    const drafter = eng.model.drafter() orelse return error.NoDrafter;
    const s = &(eng.spec orelse return error.NoSpeculativeScratch);
    // `prefill` reports progress per internal chunk; strip it here so the
    // caller sees one cumulative position for the whole prompt.
    const inner: ?Observer = if (observer) |o| .{ .context = o.context, .check = o.check, .layer = o.layer } else null;
    var offset: usize = 0;
    while (offset < tokens.len) {
        const count = @min(tokens.len - offset, s.hidden.len / drafter.hidden);
        const chunk = tokens[offset..][0..count];
        const hidden = s.hidden[0 .. count * drafter.hidden];
        try eng.model.prefill(chunk, if (offset + count == tokens.len) logits else null, null, null, null, hidden, inner);
        try eng.model.commitDraft(chunk, hidden);
        offset += count;
        if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .prefill, .position = offset, .target = tokens.len });
    }
}

/// Whether a run whose prompt ends at `prompt_end` drafts under the cap. The
/// decision is the run's: a mid-run switch would sample every later token
/// from full logits, slower than a plain run, so a run that starts below the
/// cap drafts to its end.
fn draftsAt(max_position: ?usize, prompt_end: usize) bool {
    return if (max_position) |cap| prompt_end < cap else true;
}

test "a run drafts only when its prompt ends below the cap" {
    try std.testing.expect(draftsAt(null, 1 << 20));
    try std.testing.expect(draftsAt(32768, 32767));
    try std.testing.expect(!draftsAt(32768, 32768));
    try std.testing.expect(!draftsAt(32768, 65407));
}

/// Shared prefill/decode loop. Prompt token IDs must fit the session; the
/// loop stops at EOS, the token budget, the context limit, or cancellation.
/// A cancelled step poisons the session; the loop resets it so the engine is
/// immediately reusable (or abandons the step, `Hooks.keep_cancelled`), and
/// reports `cancelled` with the tokens completed.
///
/// `history` mirrors the session for the sampler's penalties: the loop
/// observes every prompt token once the prefill completes and every
/// generated token as it is chosen, and resets it whenever it resets the
/// session. Required when a penalty is active; a caller that never uses
/// penalties may pass null.
/// Image spans and their projector features for a vision prompt, consumed at
/// prefill. Speculation is off on this path; the decode loop is unchanged.
pub const ImagePrefill = struct { spans: []const inference.vision.Span, features: []const f32 };
/// `Engine.mediaSpans`'s owned result; `value` is what `runLoop` takes.
pub const MediaPrefill = struct {
    spans: []inference.vision.Span,
    features: []f32,
    pub fn value(self: MediaPrefill) ImagePrefill {
        return .{ .spans = self.spans, .features = self.features };
    }
    pub fn deinit(self: *MediaPrefill, alloc: std.mem.Allocator) void {
        alloc.free(self.spans);
        alloc.free(self.features);
        self.* = undefined;
    }
};

pub fn runLoop(
    eng: *Engine,
    prompt: []const u32,
    limit: usize,
    sampler: *inference.sampling.Sampler,
    history: ?*inference.sampling.History,
    settings: Speculative,
    images: ?ImagePrefill,
    logits: []f32,
    candidates: []inference.sampling.Candidate,
    generated: []u32,
    observer: ?Observer,
    hooks: ?Hooks,
) !Outcome {
    const io = eng.io;
    if (sampler.options.penaltiesActive() and history == null) return error.HistoryRequired;
    if (settings.draft_length > max_draft_length) return error.InvalidDraftLength;
    const drafter = eng.model.drafter();
    // Speculation batches the step, so the per-token GPU greedy/top-k
    // shortcuts are off while it runs and the loop materializes every seed's
    // logits. A per-layer observer is a per-token contract and disables it.
    const can_speculate = settings.enabled and draftsAt(settings.max_position, eng.model.session().position + prompt.len) and drafter != null and (observer == null or observer.?.layer == null);
    // The loaded family's block, not the host maximum, is the effective cap.
    if (can_speculate and settings.draft_length > drafter.?.max_proposals) return error.InvalidDraftLength;
    // Greedy acceptance compares the target's argmax without penalties, so a
    // penalized greedy run takes the sampled path (its point masses).
    const greedy_verify = sampler.options.temperature == 0 and !sampler.options.penaltiesActive();
    var timing: Timing = .{ .prompt_tokens = prompt.len };
    const gpu_before = eng.gpuSeconds();
    const prefill_start = std.Io.Clock.awake.now(io);
    // Active penalties are the executor's on the GPU (one `nu_penalize`
    // dispatch before selection, so the readback is the vector the sampler
    // would sort); the CPU reference leaves them to the sampler. An executor
    // that cannot apply them keeps both GPU selection paths off, exactly as
    // before (see docs/engine/sampling.md).
    const penalties: ?inference.sampling.Penalties = if (sampler.options.penaltiesActive()) .{
        .history = history orelse return error.HistoryRequired,
        .repetition = sampler.options.repetition_penalty,
        .presence = sampler.options.presence_penalty,
    } else null;
    // Greedy decoding on the GPU selects the token without reading back
    // logits, and eligible sampling reads back only the partial top-k;
    // callers that need logits still receive them.
    const gpu_greedy = !can_speculate and sampler.options.temperature == 0 and eng.model.supportsGpuArgmax() and
        (penalties == null or eng.model.supportsGpuPenalties()) and !hooks_need_logits(hooks);
    const gpu_topk = !can_speculate and !gpu_greedy and sampler.gpuEligible() and eng.model.supportsGpuTopK() and
        (penalties == null or eng.model.supportsGpuPenalties()) and !hooks_need_logits(hooks);
    if (gpu_topk) timing.topk_fallbacks = 0;
    const spec: ?*SpeculativeScratch = if (can_speculate and images == null) &(eng.spec orelse return error.NoSpeculativeScratch) else null;
    // The saved segments first; the rest is the prompt the paths below feed.
    var tokens = prompt;
    var end_save: ?usize = null;
    if (hooks) |h| if (h.saves) |saves| {
        if (images != null and saves.offsets.len != 0) return error.InvalidSaves;
        const plan = try saves.split(prompt.len);
        end_save = plan.end;
        var start: usize = 0;
        for (plan.inner, 0..) |offset, i| {
            const segment = prompt[start..offset];
            if (history) |hist| for (segment) |token| try hist.observe(token);
            const fed = if (spec != null) commitPrompt(eng, segment, null, observer) else eng.model.prefill(segment, null, null, null, null, null, observer);
            fed catch |err| switch (err) {
                error.Cancelled => {
                    cancelAll(eng, history, hooks);
                    timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                    return .{ .stop = .cancelled, .timing = timing };
                },
                else => return err,
            };
            saves.save(saves.context, i);
            start = offset;
        }
        tokens = prompt[start..];
    };
    // The history is what the penalties read, so it must already hold the
    // whole prompt when the prefill computes the GPU's first selection; on
    // the CPU paths the sampler reads it only after the prefill completes.
    if (history) |h| for (tokens) |token| try h.observe(token);
    var chosen: u32 = 0;
    var top: inference.sampling.TopK = .{ .temperature = sampler.options.temperature };
    const want_logits = !gpu_greedy and !gpu_topk;
    const vocabulary = logits.len;
    if (images) |img| {
        // The vision prefill substitutes the projector's rows for the span's
        // placeholders and gives every row its M-RoPE position; speculation is
        // off on this path.
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        eng.model.prefillVision(tokens, img.spans, img.features, if (want_logits) logits else null, if (gpu_greedy) &chosen else null, if (gpu_topk) &top else null, penalties, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    } else if (spec != null) {
        // Speculation commits the prompt to the drafter too: the block's cache
        // is filled from the target hidden of every committed position, not
        // just the accepted drafts. The last chunk's logits seed decoding.
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        commitPrompt(eng, tokens, if (want_logits) logits else null, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    } else if (eng.model.chunkedPrefill(observer)) {
        // One prefill call for the whole prompt; the per-token hooks fire once.
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        eng.model.prefill(tokens, if (want_logits) logits else null, if (gpu_greedy) &chosen else null, if (gpu_topk) &top else null, penalties, null, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    } else for (tokens, 0..) |token, i| {
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        const last = i + 1 == tokens.len;
        eng.model.step(token, if (last and want_logits) logits else null, if (last and gpu_greedy) &chosen else null, if (last and gpu_topk) &top else null, penalties, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
        // Token by token here (the CPU reference, or a GPU run with a layer
        // observer); the chunked path reports from inside the plan.
        if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .prefill, .position = i + 1, .target = tokens.len });
    }
    timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
    if (end_save) |i| if (hooks) |h| if (h.saves) |saves| saves.save(saves.context, i);
    if (hooks) |h| if (h.prefill) |call| try call(h.context, logits);
    var decode_start = std.Io.Clock.awake.now(io);
    var count: usize = 0;
    var ceiling = limit;
    const hard_cap = @min(generated.len, limit +| (if (hooks) |h| h.grace else 0));
    const grace_step: usize = if (spec != null) @max(settings.draft_length, 1) else 1;
    var stop: StopReason = .token_budget;
    // A batch's correction: already chosen and emitted, it seeds the next
    // batch without being sampled or emitted again. `next_proposed` carries
    // the count already proposed into `s.drafts` when the previous batch used
    // the fused `recoverCommitPropose` command buffer.
    var seed: ?u32 = null;
    var next_proposed: ?usize = null;
    while (count < ceiling) {
        var token: u32 = undefined;
        if (seed) |carried| {
            token = carried;
            seed = null;
        } else {
            next_proposed = null;
            token = if (forcedToken(hooks)) |f| f else if (gpu_greedy) chosen else if (gpu_topk) (try sampler.selectFrom(&top, candidates)) orelse blk: {
                // The readback could not decide exactly (nucleus beyond the
                // readback, a borderline denominator, or a non-finite logit):
                // read the full logits and take the reference path. With
                // penalties active the retained vector is already penalized
                // (it fed the readback), so the sampler must not apply them
                // again.
                timing.topk_fallbacks.? += 1;
                try eng.model.readLogits(logits);
                break :blk try sampler.select(logits, candidates, if (penalties != null) null else history);
            } else try sampler.select(logits, candidates, history);
            generated[count] = token;
            count += 1;
            if (history) |h| try h.observe(token);
            if (count == 1) {
                decode_start = std.Io.Clock.awake.now(io);
                timing.first_token = prefill_start.durationTo(decode_start);
            }
            if (hooks) |h| if (h.token) |call| try call(h.context, token);
            if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .decode, .position = count, .target = ceiling });
            if (eng.isStop(token)) {
                stop = .eos;
                break;
            }
            if (!extendLimit(count, &ceiling, hard_cap, grace_step, hooks)) break;
            if (eng.model.session().position >= eng.model.session().capacity) {
                stop = .context_limit;
                break;
            }
        }
        const position = eng.model.session().position;
        if (spec) |s| if (position + 1 < eng.model.session().capacity) {
            const room = eng.model.session().capacity - position - 1;
            const k = @min(settings.draft_length, @min(room, ceiling - count));
            const pre_proposed = next_proposed;
            next_proposed = null;
            if (hooks) |h| if (h.before_step) |call| try call(h.context, position);
            var result = speculativeBatch(eng, sampler, history, observer, s, token, k, pre_proposed, settings.stop, greedy_verify, vocabulary, drafter.?) catch |err| switch (err) {
                // A cancelled batch poisons the session exactly as a cancelled
                // step does; the loop resets it and reports cancellation.
                error.Cancelled => {
                    cancelAll(eng, history, hooks);
                    stop = .cancelled;
                    break;
                },
                else => return err,
            };
            timing.speculative_steps += 1;
            timing.accepted_drafts += result.accepted;
            timing.proposed_drafts += result.proposed;
            timing.topk_fallbacks = (timing.topk_fallbacks orelse 0) + result.fallbacks;
            timing.propose = .{ .nanoseconds = timing.propose.nanoseconds + result.propose.nanoseconds };
            timing.verify = .{ .nanoseconds = timing.verify.nanoseconds + result.verify.nanoseconds };
            timing.accept = .{ .nanoseconds = timing.accept.nanoseconds + result.accept.nanoseconds };
            timing.checkpoint = .{ .nanoseconds = timing.checkpoint.nanoseconds + result.checkpoint.nanoseconds };
            // The accepted drafts and the correction go through the ordinary
            // per-token checks in order; the correction is the next batch's
            // seed, so it is not sampled again. Recovery is deferred until
            // after this cut so a stop/budget/force cut still replays directly
            // from the verify tape without a rewind + full prefill.
            @memcpy(s.choices[0..result.accepted], s.drafts[0..result.accepted]);
            s.choices[result.accepted] = result.correction;
            const extras = s.choices[0 .. result.accepted + 1];
            var kept: usize = extras.len;
            var broke = false;
            // A forced token may replace an accepted draft as well as the
            // correction: it then ends the batch and seeds the next one.
            var forced_at: ?usize = null;
            for (extras, 0..) |*slot, i| {
                if (forcedToken(hooks)) |f| {
                    slot.* = f;
                    result.correction = f;
                    if (i < result.accepted) forced_at = i;
                }
                const extra = slot.*;
                generated[count] = extra;
                count += 1;
                if (history) |h| try h.observe(extra);
                if (hooks) |h| if (h.token) |call| try call(h.context, extra);
                if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .decode, .position = count, .target = ceiling });
                if (eng.isStop(extra)) {
                    stop = .eos;
                    kept = i;
                    broke = true;
                    break;
                }
                if (!extendLimit(count, &ceiling, hard_cap, grace_step, hooks)) {
                    stop = .token_budget;
                    kept = i;
                    broke = true;
                    break;
                }
                if (forced_at != null) break;
            }
            const kept_rows = 1 + ((if (broke) (if (kept < result.accepted) kept else null) else forced_at) orelse result.accepted);
            const next_pos = position + kept_rows;
            const can_fuse_next = !broke and next_pos + 1 < eng.model.session().capacity and
                eng.model.supportsRecoverCommitPropose() and eng.model.session().pending_rows > 0;
            const next_k: usize = if (can_fuse_next) @min(settings.draft_length, @min(eng.model.session().capacity - next_pos - 1, ceiling - count)) else 0;
            if (can_fuse_next and next_k > 0) {
                const rcp_start = std.Io.Clock.awake.now(eng.io);
                next_proposed = try eng.model.recoverCommitPropose(kept_rows, result.correction, s.drafts[0..next_k], settings.stop);
                const rcp_dur = rcp_start.durationTo(std.Io.Clock.awake.now(eng.io));
                timing.propose = .{ .nanoseconds = timing.propose.nanoseconds + rcp_dur.nanoseconds };
                recordRecovery(&timing, kept_rows, .zero, .{});
                if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
            } else {
                const recover_start = std.Io.Clock.awake.now(eng.io);
                const split = try eng.model.recover(eng.io, s.tokens[0..kept_rows]);
                recordRecovery(&timing, kept_rows, recover_start.durationTo(std.Io.Clock.awake.now(eng.io)), split);
                if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
                const committed = try commitKept(eng, s, kept_rows, drafter.?.hidden);
                timing.commit = .{ .nanoseconds = timing.commit.nanoseconds + committed.nanoseconds };
            }
            if (broke) break;
            if (eng.model.session().position >= eng.model.session().capacity) {
                stop = .context_limit;
                break;
            }
            seed = result.correction;
            continue;
        };
        if (hooks) |h| if (h.before_step) |call| try call(h.context, position);
        eng.model.step(token, if (want_logits) logits else null, if (gpu_greedy) &chosen else null, if (gpu_topk) &top else null, penalties, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                stop = .cancelled;
                break;
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    }
    timing.decode = decode_start.durationTo(std.Io.Clock.awake.now(io));
    timing.generated_tokens = count;
    if (eng.gpuSeconds()) |after| timing.gpu_seconds = after - (gpu_before orelse 0);
    return .{ .stop = stop, .timing = timing };
}

/// The accepted length, the model's next token, and the timings of one verify
/// batch: `recover_split` carries the copy/replay split of `recover`, and
/// `fallbacks` counts sampled rows whose readback could not decide.
const BatchResult = struct { accepted: usize, correction: u32, proposed: usize, fallbacks: usize, propose: std.Io.Duration, verify: std.Io.Duration, accept: std.Io.Duration, recover: std.Io.Duration, recover_split: Model.Recovery, checkpoint: std.Io.Duration };

/// Proposes `k` drafts from `seed_token`, checkpoints, verifies `[seed] ++
/// drafts` on the main model, accepts the longest prefix (greedy: the row's
/// argmax equals the draft; sampled: the row's own draw equals the draft),
/// and recovers the session to the accepted prefix. The caller emits the
/// accepted drafts and the correction, cuts the batch at a stop or a forced
/// token, and then advances the drafter over what it kept (`commitKept`). A
/// `k` of 0 still runs the single-token batch so the drafter's cache stays
/// aligned with the committed token.
fn speculativeBatch(
    eng: *Engine,
    sampler: *inference.sampling.Sampler,
    history: ?*inference.sampling.History,
    observer: ?Observer,
    s: *SpeculativeScratch,
    seed_token: u32,
    k: usize,
    pre_proposed: ?usize,
    stop: inference.draft.Stop,
    greedy: bool,
    vocabulary: usize,
    drafter: inference.draft.Drafter,
) !BatchResult {
    var propose: std.Io.Duration = .zero;
    const n: usize = if (pre_proposed) |p| @min(p, k) else blk: {
        const propose_start = std.Io.Clock.awake.now(eng.io);
        const count = try eng.model.propose(seed_token, s.drafts[0..k], stop);
        propose = propose_start.durationTo(std.Io.Clock.awake.now(eng.io));
        break :blk count;
    };
    const checkpoint_start = std.Io.Clock.awake.now(eng.io);
    try eng.model.checkpointForVerify();
    const checkpoint = checkpoint_start.durationTo(std.Io.Clock.awake.now(eng.io));
    s.tokens[0] = seed_token;
    @memcpy(s.tokens[1 .. 1 + n], s.drafts[0..n]);
    const batch = s.tokens[0 .. 1 + n];
    const hidden = s.hidden[0 .. (1 + n) * drafter.hidden];
    var result: BatchResult = .{ .accepted = 0, .correction = 0, .proposed = n, .fallbacks = 0, .propose = propose, .verify = .zero, .accept = .zero, .recover = .zero, .recover_split = .{}, .checkpoint = checkpoint };
    const verify_start = std.Io.Clock.awake.now(eng.io);
    if (greedy) {
        try eng.model.verifyGreedy(batch, s.choices[0 .. 1 + n], hidden, observer);
        const accept_start = std.Io.Clock.awake.now(eng.io);
        result.verify = verify_start.durationTo(accept_start);
        while (result.accepted < n and s.choices[result.accepted] == s.drafts[result.accepted]) result.accepted += 1;
        result.correction = s.choices[result.accepted];
        result.accept = accept_start.durationTo(std.Io.Clock.awake.now(eng.io));
    } else {
        // A sampled batch whose options are eligible reads back each row's
        // partial top-k instead of the full vocabulary; the penalties, when
        // active, are applied by the sampler on those candidates with the
        // live history (which the accepted drafts advance), and a row the
        // readback cannot decide falls back to its full logits below.
        const use_topk = sampler.gpuEligible() and eng.model.supportsVerifyTopK();
        const out: VerifyOutput = if (use_topk) .{ .topk = s.tops[0 .. 1 + n] } else .{ .rows = s.rows[0 .. (1 + n) * vocabulary] };
        if (use_topk) {
            for (s.tops[0 .. 1 + n]) |*top| top.* = .{ .temperature = sampler.options.temperature };
        }
        try eng.model.verify(batch, vocabulary, out, hidden, observer);
        const accept_start = std.Io.Clock.awake.now(eng.io);
        result.verify = verify_start.durationTo(accept_start);
        // Row `i`'s shaped distribution sees the accepted drafts before it
        // through the history; its own draw is the draft when they agree and
        // the correction otherwise, so every emitted token is a target draw.
        var rejected = false;
        while (result.accepted < n) {
            const i = result.accepted;
            const row = s.rows[i * vocabulary ..][0..vocabulary];
            const drawn: ?u32 = if (use_topk) try sampler.selectFromHistory(&s.tops[i], s.p, history) else null;
            var verdict: inference.speculative.Verdict = undefined;
            if (drawn) |token| {
                verdict = if (token == s.drafts[i]) .accepted else .{ .correction = token };
            } else {
                if (use_topk) {
                    result.fallbacks += 1;
                    try eng.model.readVerifyRow(i, row);
                }
                const p = try sampler.distribution(row, s.p, history);
                verdict = inference.speculative.decide(sampler, p, s.drafts[i]);
            }
            switch (verdict) {
                .accepted => {
                    if (history) |h| try h.observe(s.drafts[i]);
                    result.accepted += 1;
                },
                .correction => |token| {
                    result.correction = token;
                    rejected = true;
                    break;
                },
            }
        }
        if (!rejected) {
            const row = s.rows[n * vocabulary ..][0..vocabulary];
            const drawn: ?u32 = if (use_topk) try sampler.selectFromHistory(&s.tops[n], s.p, history) else null;
            if (drawn) |token| {
                result.correction = token;
            } else {
                if (use_topk) {
                    result.fallbacks += 1;
                    try eng.model.readVerifyRow(n, row);
                }
                const p = try sampler.distribution(row, s.p, history);
                result.correction = inference.speculative.draw(sampler, p);
            }
        }
        result.accept = accept_start.durationTo(std.Io.Clock.awake.now(eng.io));
    }
    return result;
}

/// Advances the drafter over the batch's first `kept` rows, the seed and the
/// drafts the loop emitted, once a stop or a forced token has cut the batch
/// where it will: committing rows the session then drops would leave the
/// drafter's carried row ahead of it. Returns the time spent.
fn commitKept(eng: *Engine, s: *SpeculativeScratch, kept: usize, hidden: usize) !std.Io.Duration {
    const commit_start = std.Io.Clock.awake.now(eng.io);
    try eng.model.commitDraft(s.tokens[0..kept], s.hidden[0 .. kept * hidden]);
    return commit_start.durationTo(std.Io.Clock.awake.now(eng.io));
}

/// A `.gputrace` to record one command buffer into, and where the device's
/// reason for a refusal is written.
pub const Capture = struct { path: [:0]const u8, diagnostic: []u8 };

/// The timed components of one `forcedBatch`, each wall clock.
pub const BatchCost = struct {
    propose: std.Io.Duration = .zero,
    checkpoint: std.Io.Duration = .zero,
    verify: std.Io.Duration = .zero,
    recover: std.Io.Duration = .zero,
    commit: std.Io.Duration = .zero,
    /// The whole batch, the components and the bookkeeping between them.
    total: std.Io.Duration = .zero,
    /// A seed for the next batch: the target's greedy choice at row
    /// `accepted`, or the batch's own seed when the rows were sampled.
    next: u32 = 0,
};

/// One verify batch with fixed drafts and a forced accepted count: the calls
/// `speculativeBatch` makes, in its order (propose, checkpoint, verify,
/// recover to `[seed] ++ drafts[0..accepted]`, commit), without the
/// acceptance decision, so the batch cost is measured at any depth free of
/// acceptance noise. The proposal runs over `drafts.len` positions with no
/// threshold and its output is discarded. `temperature` 0 verifies greedily
/// (per-row argmax); otherwise rows read back their partial top-k, the
/// sampled path's route. While a GPU profile is live, only the verify
/// command buffer is accounted in it; `capture`, when given, records that
/// command buffer into a new `.gputrace` (Metal only).
pub fn forcedBatch(eng: *Engine, seed: u32, drafts: []const u32, accepted: usize, temperature: f32, capture: ?Capture) !BatchCost {
    const drafter = eng.model.drafter() orelse return error.NoDrafter;
    const s = &(eng.spec orelse return error.NoSpeculativeScratch);
    const n = drafts.len;
    if (n > drafter.max_proposals or n > s.drafts.len or accepted > n) return error.InvalidDraftLength;
    const vocabulary = eng.vocab.tokens.len;
    const profile: ?*inference.metal.Profile = if (eng.model.gpu()) |b| (if (b.profile) |*p| p else null) else null;
    if (profile) |p| p.paused = true;
    defer if (profile) |p| {
        p.paused = false;
    };
    const io = eng.io;
    var cost: BatchCost = .{ .next = seed };
    const start = std.Io.Clock.awake.now(io);
    var mark = start;
    _ = try eng.model.propose(seed, s.drafts[0..n], .{});
    cost.propose = lap(io, &mark);
    try eng.model.checkpointForVerify();
    cost.checkpoint = lap(io, &mark);
    s.tokens[0] = seed;
    @memcpy(s.tokens[1 .. 1 + n], drafts);
    const batch = s.tokens[0 .. 1 + n];
    const hidden = s.hidden[0 .. (1 + n) * drafter.hidden];
    if (profile) |p| p.paused = false;
    if (capture) |c| try (eng.model.gpu() orelse return error.CaptureRequiresMetal).captureNext(c.path, c.diagnostic);
    if (temperature == 0) {
        try eng.model.verifyGreedy(batch, s.choices[0 .. 1 + n], hidden, null);
        cost.next = s.choices[accepted];
    } else if (eng.model.supportsVerifyTopK()) {
        for (s.tops[0 .. 1 + n]) |*top| top.* = .{ .temperature = temperature };
        try eng.model.verify(batch, vocabulary, .{ .topk = s.tops[0 .. 1 + n] }, hidden, null);
    } else {
        try eng.model.verify(batch, vocabulary, .{ .rows = s.rows[0 .. (1 + n) * vocabulary] }, hidden, null);
    }
    if (profile) |p| p.paused = true;
    cost.verify = lap(io, &mark);
    _ = try eng.model.recover(io, batch[0 .. 1 + accepted]);
    cost.recover = lap(io, &mark);
    try eng.model.commitDraft(batch[0 .. 1 + accepted], hidden[0 .. (1 + accepted) * drafter.hidden]);
    cost.commit = lap(io, &mark);
    cost.total = start.durationTo(mark);
    return cost;
}

/// `forcedBatch` without a drafter (`Model.verifiesAlone`): the batch's
/// greedy forward alone, every row kept, so a family's batch can be priced
/// before it has a draft source. `cost.verify` is the whole cost; what a
/// partial acceptance would add is not in it.
pub fn forwardBatch(eng: *Engine, seed: u32, drafts: []const u32, capture: ?Capture) !BatchCost {
    if (!eng.model.verifiesAlone()) return error.NoDrafter;
    if (drafts.len > max_draft_length) return error.InvalidDraftLength;
    var tokens: [max_draft_length + 1]u32 = undefined;
    var choices: [max_draft_length + 1]u32 = undefined;
    const count = drafts.len + 1;
    tokens[0] = seed;
    @memcpy(tokens[1..count], drafts);
    if (capture) |c| try (eng.model.gpu() orelse return error.CaptureRequiresMetal).captureNext(c.path, c.diagnostic);
    var cost: BatchCost = .{};
    const start = std.Io.Clock.awake.now(eng.io);
    try eng.model.verifyGreedy(tokens[0..count], choices[0..count], null, null);
    cost.verify = start.durationTo(std.Io.Clock.awake.now(eng.io));
    cost.total = cost.verify;
    cost.next = choices[count - 1];
    return cost;
}

/// The time since `mark`, which moves to now.
fn lap(io: std.Io, mark: *std.Io.Timestamp) std.Io.Duration {
    const now = std.Io.Clock.awake.now(io);
    defer mark.* = now;
    return mark.durationTo(now);
}

/// Attributes one `recover` call to the run's timing: the aggregate, the
/// copy/replay split, and the accepted length's cell.
fn recordRecovery(timing: *Timing, accepted_len: usize, total: std.Io.Duration, split: Model.Recovery) void {
    std.debug.assert(accepted_len > 0 and accepted_len < timing.recover_by_length.len);
    timing.recover = .{ .nanoseconds = timing.recover.nanoseconds + total.nanoseconds };
    timing.recover_rewind = .{ .nanoseconds = timing.recover_rewind.nanoseconds + split.rewind.nanoseconds };
    timing.recover_replay = .{ .nanoseconds = timing.recover_replay.nanoseconds + split.replay.nanoseconds };
    const cell = &timing.recover_by_length[accepted_len];
    cell.calls += 1;
    cell.rewind = .{ .nanoseconds = cell.rewind.nanoseconds + split.rewind.nanoseconds };
    cell.replay = .{ .nanoseconds = cell.replay.nanoseconds + split.replay.nanoseconds };
}

/// The session and its token history are reset together: the history is
/// meaningful only as a mirror of what the session has consumed.
/// A cancelled step's cleanup: the reset, or `Model.abandon` when the
/// caller keeps a state to move back to (`Hooks.keep_cancelled`).
fn cancelAll(eng: *Engine, history: ?*inference.sampling.History, hooks: ?Hooks) void {
    if (hooks) |h| if (h.keep_cancelled) {
        eng.model.abandon();
        if (history) |hist| hist.reset();
        return;
    };
    resetAll(eng, history);
}

fn resetAll(eng: *Engine, history: ?*inference.sampling.History) void {
    eng.model.reset();
    if (eng.model.drafter()) |d| d.reset();
    if (history) |h| h.reset();
}

fn hooks_need_logits(hooks: ?Hooks) bool {
    return if (hooks) |h| h.prefill != null else false;
}

test "a Qwen file without its own block takes the companion; one with keeps its own" {
    const qwen = models.registry.family(.qwen35);
    const inventory = @import("models/inventory.zig");
    var own = try models.qwen35.inventoryDocument(std.testing.allocator);
    defer own.deinit();
    var saluki = try inventory.document(std.testing.allocator, @embedFile("models/fixtures/saluki-27b.json"));
    defer saluki.deinit();
    const with = try qwen.bind(std.testing.allocator, &own);
    const without = try qwen.bind(std.testing.allocator, &saluki);
    try std.testing.expect(embeddedBlock(qwen, &with) and wantsEmbedded(qwen, &with));
    try std.testing.expect(!embeddedBlock(qwen, &without) and !wantsEmbedded(qwen, &without));
    // A companion-only family is left to its executor, as before.
    const muse = models.registry.family(.@"muse-glimmer");
    try std.testing.expect(!hasEmbeddedDraft(muse));
}

test "a file's declared context length is read under its architecture" {
    const writer = @import("formats/gguf_writer.zig");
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
