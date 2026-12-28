//! `Engine`: an opened artifact with its vocabulary, encoder, prompt profile,
//! executing `Model`, and optional draft and media companions. `open` picks
//! the adapter from `general.architecture` and the profile from the template
//! digest, and builds the family's executor for the backend.
//!
//! Ownership: `Engine.open` returns a value that owns everything it holds
//! until `deinit`; `prompt`/`render`/`encode` and the media encoders return
//! caller-owned slices.
const std = @import("std");
const inference = @import("../root.zig");
const models = inference.models;
const profiles = inference.profiles;
const model_file = @import("model.zig");
const Backend = model_file.Backend;
const DraftRequest = model_file.DraftRequest;
const KvPrecision = model_file.KvPrecision;
const KvPaging = model_file.KvPaging;
const Executor = model_file.Executor;
const Executors = model_file.Executors;
const Model = model_file.Model;
const media = @import("media.zig");
const Vision = media.Vision;
const Audio = media.Audio;
const max_audio_seconds = media.max_audio_seconds;
const PreparedAudio = media.PreparedAudio;
const PreparedImage = media.PreparedImage;
const MediaPrefill = media.MediaPrefill;
const SpeculativeScratch = @import("speculative.zig").SpeculativeScratch;
const gemma4a = inference.audio.gemma4a;
const mel = inference.audio.mel;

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
fn openExecutor(comptime Family: type, alloc: std.mem.Allocator, io: std.Io, view: inference.weights.View, binding: Family.Binding, backend: Backend, capacity: usize, kv: KvPrecision, want_draft: bool, kv_paging: KvPaging, kv_cache_dir: ?[]const u8) !Executor(Family) {
    // A checkpoint region is sized only when a caller needs to undo a verify
    // batch, which is exactly when a drafter is loaded.
    return switch (backend) {
        .cpu => blk: {
            var runtime = if (kv_paging.isEnabled())
                if (comptime @hasDecl(Family.Runtime, "initPaged"))
                    try Family.Runtime.initPaged(alloc, io, view, binding, capacity, kv, want_draft, want_draft, kv_paging, null, kv_cache_dir)
                else
                    return error.UnsupportedConfiguration
            else
                try Family.Runtime.init(alloc, io, view, binding, capacity, want_draft, want_draft);
            // A runtime that can round its cache rows as a GPU cache of that
            // precision stores them does so on request; the others keep F32.
            if (!kv_paging.isEnabled()) {
                if (comptime @hasField(Family.Runtime, "cache_rounding")) runtime.cache_rounding = kv;
            }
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
            // The plan's encoders find the adapters by base address on the backend.
            if (view.lora) |set| try gpu.attachLora(set);
            var plan = if (kv_paging.isEnabled())
                if (comptime @hasDecl(Family.Plan, "initPaged"))
                    try Family.Plan.initPaged(alloc, io, gpu, view, binding, capacity, @min(chunkFor(Family, binding), capacity), kv, want_draft, want_draft, kv_paging, null, kv_cache_dir)
                else
                    return error.UnsupportedConfiguration
            else
                try Family.Plan.init(alloc, gpu, view, binding, capacity, @min(chunkFor(Family, binding), capacity), kv, want_draft, want_draft);
            // A plan with host-side helper tasks (Qwen4's engram readers) runs them on this Io.
            if (comptime @hasField(Family.Plan, "io")) plan.io = io else _ = &plan;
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
    /// Paged KV cache settings in effect (`.off` by default). Any
    /// `index_overlay` path passed in `OpenOptions` is consumed during `open`
    /// and never retained here, so `Engine` holds no borrowed path pointers.
    kv_paging: KvPaging = .{},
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
    /// The LoRA adapters `openWithLoras` loaded, on the heap so the
    /// mapping's pointer to them survives the Engine being moved; null
    /// without adapters. Freed after the model and before the mapping.
    lora_set: ?*inference.lora.Set = null,

    /// Optional load-time modifiers for `openWithOptions`.
    pub const OpenOptions = struct {
        loras: []const inference.lora.Spec = &.{},
        kv_paging: KvPaging = .{},
        /// Directory for ephemeral SSD-paged KV backing files (typically
        /// `$NUCLIS_HOME/cache/kv`); falls back to `/tmp` when null.
        kv_cache_dir: ?[]const u8 = null,
    };

    /// Opens the artifact, selects its adapter and binds it, loads the
    /// vocabulary, and prepares a session of `capacity` tokens with an
    /// attention cache of `kv` precision (GPU only; the CPU reference stays
    /// F32). An architecture without an adapter is `UnknownArchitecture`;
    /// `models.known` names the ones the tree has. `forced` selects the
    /// prompt profile regardless of the file's template digest.
    pub fn open(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, backend: Backend, capacity: usize, kv: KvPrecision, forced: ?profiles.Profile, draft: DraftRequest) !Engine {
        return openWithOptions(alloc, io, model_path, backend, capacity, kv, forced, draft, .{});
    }

    /// `open` with LoRA adapters applied over the base weights, in the
    /// order given (`inference.lora`): the CPU reference adds their deltas
    /// through the mapping's views, the Metal plan through the backend.
    /// An adapter that does not fit the file is refused with its typed error.
    pub fn openWithLoras(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, backend: Backend, capacity: usize, kv: KvPrecision, forced: ?profiles.Profile, draft: DraftRequest, loras: []const inference.lora.Spec) !Engine {
        return openWithOptions(alloc, io, model_path, backend, capacity, kv, forced, draft, .{ .loras = loras });
    }

    /// `open` with optional LoRA adapters and isolated KV paging settings.
    /// When `options.kv_paging.mode == .off` (the default), takes the exact
    /// contiguous KV cache path untouched.
    pub fn openWithOptions(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, backend: Backend, capacity: usize, kv: KvPrecision, forced: ?profiles.Profile, draft: DraftRequest, options: OpenOptions) !Engine {
        const started = std.Io.Clock.awake.now(io);
        if (capacity == 0 or capacity > inference.max_capacity) return error.InvalidGenerationBudget;
        const loras = options.loras;
        const kv_paging = options.kv_paging;
        if (kv_paging.isEnabled()) {
            kv_paging.validate() catch return error.UnsupportedConfiguration;
        }
        var mapped = try inference.weights.Mapped.open(alloc, io, model_path);
        errdefer mapped.deinit(io);
        var draft_mapped: ?inference.weights.Mapped = null;
        errdefer if (draft_mapped) |*m| m.deinit(io);
        const adapter = try models.select(mapped.document.string("general.architecture") orelse "");
        try validateKvPaging(adapter, kv_paging);
        // A window past what the file was trained for is refused, not run.
        if (model_file.declaredContext(&mapped.document)) |declared| if (capacity > declared) return error.ContextBeyondModel;
        var lora_set: ?*inference.lora.Set = null;
        errdefer if (lora_set) |set| {
            set.deinit();
            alloc.destroy(set);
        };
        if (loras.len > 0) {
            const set = try alloc.create(inference.lora.Set);
            errdefer alloc.destroy(set);
            set.* = try inference.lora.Set.load(alloc, io, &mapped, loras);
            lora_set = set;
            mapped.setLora(set);
        }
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
                // it takes it; otherwise `preferred` keeps a file's own block
                // and takes the companion only for a file without one.
                const attaches = comptime @hasDecl(Family, "attachDraft");
                const companion_path: ?[]const u8 = switch (draft) {
                    .file => |path| path,
                    .preferred => |path| if (!attaches and model_file.embeddedBlock(Family, &binding)) null else path,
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
                        const target_tokens = model_file.vocabularyCount(&mapped.document) orelse return error.DraftSourceMismatch;
                        if (model_file.vocabularyCount(&companion.document) != target_tokens) return error.DraftSourceMismatch;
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
                // A file whose family embeds a block may still lack one: ask
                // the executor only for a bound block, so the refusal below
                // is the typed one.
                const want_draft = switch (draft) {
                    .none => false,
                    .embedded, .optional_embedded => model_file.wantsEmbedded(Family, &binding),
                    .file => true,
                    .preferred => model_file.embeddedBlock(Family, &binding) or attached,
                };
                break :blk .{ .exec = @unionInit(Executors, @tagName(a), try openExecutor(Family, alloc, io, mapped.view(), binding, backend, capacity, kv, want_draft, kv_paging, options.kv_cache_dir)) };
            },
        };
        errdefer model_file.deinitModel(&model, alloc);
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
        if (model.drafter()) |drafter| spec = try SpeculativeScratch.init(alloc, vocab.tokens.len, drafter.hidden, drafter.max_proposals, model_file.modelPromptChunk(&model));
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
            .kv_paging = .{
                .mode = kv_paging.mode,
                .cache_mb = kv_paging.cache_mb,
                .read_target = kv_paging.read_target,
                .index_overlay = null,
                .layer_grouped_prefill = kv_paging.layer_grouped_prefill,
            },
            .spec = spec,
            .draft_mapped = draft_mapped,
            .name = mapped.document.string("general.name") orelse "unnamed model",
            .load = started.durationTo(std.Io.Clock.awake.now(io)),
            .vision = null,
            .audio = null,
            .lora_set = lora_set,
        };
    }

    pub fn deinit(self: *Engine) void {
        if (self.vision) |v| v.deinit(self.alloc, self.io);
        if (self.audio) |a| a.deinit(self.alloc, self.io);
        model_file.deinitModel(&self.model, self.alloc);
        if (self.lora_set) |set| {
            set.deinit();
            self.alloc.destroy(set);
        }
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
    /// Qwen4, `<|image|>` for Gemma 4), or null without a profile, a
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
    /// Qwen4 `<|im_end|>` and `<|endoftext|>`, for Gemma 4 `<turn|>` and
    /// `<eos>`), or the file's EOS when no profile matched.
    pub fn isStop(self: *const Engine, token: u32) bool {
        return std.mem.indexOfScalar(u32, self.stop_ids[0..self.stop_count], token) != null;
    }

    /// The reasoning markers of the artifact's profile, for splitting
    /// generated text; null without a profile.
    pub fn reasoning(self: *const Engine) ?profiles.Reasoning {
        return if (self.profile) |p| p.reasoning() else null;
    }

    /// What identifies the loaded adapters, their order, and their scales
    /// (`lora.Set.digest`); null without adapters.
    pub fn loraDigest(self: *const Engine) ?[32]u8 {
        return if (self.lora_set) |set| set.digest else null;
    }

    /// SHA-256 digest of the loaded `kv_paging.index_overlay` weights; null
    /// when no index overlay is active.
    pub fn indexOverlayDigest(self: *const Engine) ?[32]u8 {
        return self.model.indexOverlayDigest();
    }

    pub fn gpuSeconds(self: *const Engine) ?f64 {
        return if (self.model.gpu()) |gpu| gpu.gpuSeconds() else null;
    }

    /// Resident bytes held by the open engine: shard 1 of the model weights
    /// (never off-GPU shards), the active session (including any paged pool),
    /// and any loaded draft companion's shard 1.
    pub fn bytes(self: *const Engine) u64 {
        var total: u64 = self.mapped.shardBytes(0) + self.model.session().bytes() + self.model.pagedBytes();
        if (self.draft_mapped) |*m| {
            total += m.shardBytes(0);
        }
        return total;
    }

    /// Paging telemetry when paged KV is active, else null.
    pub fn pagedStats(self: *const Engine) ?inference.kv_paging.Stats {
        return self.model.pagedStats();
    }
};

/// Enforces that paged KV modes only target families whose isolated `paged`
/// hook supports the requested mode; `mode == .off` is always a no-op.
fn validateKvPaging(adapter: models.Adapter, kv_paging: KvPaging) error{UnsupportedConfiguration}!void {
    if (!kv_paging.isEnabled()) return;
    kv_paging.validate() catch return error.UnsupportedConfiguration;
    const ok = switch (adapter) {
        inline else => |a| blk: {
            const Family = models.registry.family(a);
            break :blk if (comptime @hasDecl(Family, "paged")) Family.paged.supportsMode(kv_paging.mode) else false;
        },
    };
    if (!ok) return error.UnsupportedConfiguration;
}

test "kv_paging mode off is a no-op across families; enabled modes refuse unsupported configs" {
    const off: KvPaging = .{};
    for (std.enums.values(models.Adapter)) |adapter| {
        try validateKvPaging(adapter, off);
    }
    const mem: KvPaging = .{ .mode = .memory };
    const ssd: KvPaging = .{ .mode = .ssd };
    try validateKvPaging(.qwen4exp, mem);
    try validateKvPaging(.qwen4exp, ssd);
    try validateKvPaging(.inkling2_loop, mem);
    try validateKvPaging(.inkling2_loop, ssd);
    for (std.enums.values(models.Adapter)) |adapter| {
        if (adapter == .qwen4exp or adapter == .inkling2_loop) continue;
        try std.testing.expectError(error.UnsupportedConfiguration, validateKvPaging(adapter, mem));
        try std.testing.expectError(error.UnsupportedConfiguration, validateKvPaging(adapter, ssd));
    }
    const invalid: KvPaging = .{ .mode = .memory, .cache_mb = 0 };
    try std.testing.expectError(error.UnsupportedConfiguration, validateKvPaging(.qwen4exp, invalid));
}
