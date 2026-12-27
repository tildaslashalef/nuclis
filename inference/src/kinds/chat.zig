//! The chat kind's adapter registry: a table of families in, an enum of
//! adapters and the dispatch over it out. `models/root.zig` instantiates it
//! over `families.chat`; the tests here instantiate it over stubs, which is
//! why it is a function of the table rather than a fixed namespace.
//!
//! A family is a namespace (a Zig `type` used as a struct of declarations)
//! with:
//!
//! - `architecture`: the `general.architecture` id it binds;
//! - `executableEncoding(id) bool`: the storage layouts its kernels execute;
//! - `Binding` and `bind(alloc, doc) BindError!Binding`: metadata validation
//!   and named tensor binding; `Binding.summary` is a `Summary`;
//! - `Runtime` (the CPU reference) and `Plan` (the Metal executor), both
//!   with the step/prefill/reset/session contract the engine's `Executor`
//!   calls.
//!
//! The optional hooks `engine/` probes with `@hasDecl`/`@hasField`, which
//! `checkFamily` holds consistent:
//!
//! - `unusedTensor(doc, name) bool`: a tensor the file may store that the
//!   forward never reads, so its encoding is not judged;
//! - `embedded_draft: bool`: the family's own file may carry a prediction
//!   block, bound into `Binding.draft`;
//! - `attachDraft(...)`: the family reads a companion file and decides itself
//!   whether it takes it;
//! - `bindDraft(...)` with `draft_architecture`: a companion whose
//!   `general.architecture` must equal it, bound into `Binding.draft`;
//! - `Runtime.cache_rounding` (a field) and `Plan.preferredChunk(binding,
//!   default) usize`: the KV rounding the engine sets and the prefill chunk;
//! - `paged`: isolated paged-KV namespace (`families/<name>/paged/root.zig`)
//!   exposing `supportsMode(kv_paging.Config.Mode) bool`.
const std = @import("std");
const gguf = @import("../core/formats/gguf.zig");
const kv_paging = @import("../core/runtime/kv_paging.zig");

/// What `bind` may report. Shared so `validate` has one typed error set
/// whatever the family; each adapter narrows what it actually returns.
pub const BindError = std.mem.Allocator.Error || error{
    UnsupportedArchitecture,
    MissingMetadata,
    InvalidMetadata,
    UnsupportedConfiguration,
    MissingTensor,
    UnexpectedTensor,
    DuplicateTensor,
    InvalidTensorShape,
    UnsupportedTensorEncoding,
    Overflow,
};

/// One kind of decoder layer and how many the architecture has, named by
/// the adapter (`full_attention`, `delta_net`, ...): `nuclis validate`
/// prints the composition without knowing the families.
pub const LayerKind = struct { kind: []const u8, count: u32 };

/// What a successful binding says about the artifact, rendered by
/// `nuclis validate`. Adapter-neutral: the composition is a list of
/// `LayerKind`, not fields named after one architecture's layers.
pub const Summary = struct {
    /// The adapter's name for the exact configuration it binds.
    profile: []const u8,
    validation: []const u8 = "structure_only",
    decoder_layers: u32,
    layer_kinds: []const LayerKind,
    /// Layers bound only to be excluded from the text schedule (a draft
    /// head embedded in the main file); zero when the file has none.
    auxiliary_prediction_layers: u32 = 0,
    /// Whether a runtime drafts with those layers; false while they are
    /// bound and validated but no executor runs them.
    draft_executable: bool = true,
    text_tensors: u32,
    auxiliary_tensors: u32,
    text_tensor_bytes: u64,
    auxiliary_tensor_bytes: u64,
    /// A successful binding is exactly the schedule the runtimes execute;
    /// this does not claim numerical or coding-quality acceptance.
    inference_available: bool = true,
    /// Whether a Metal plan executes it too; false for a family only the
    /// CPU reference runs, which the Metal backend refuses.
    metal_available: bool = true,
};

/// Compile-time check that a family exposes the registry's surface and that
/// its optional hooks agree with each other, so one cannot drift silently;
/// the error names the declaration rather than failing at a use site.
fn checkFamily(comptime Family: type) void {
    const family_name = @typeName(Family);
    inline for (.{ "architecture", "executableEncoding", "Binding", "bind", "Runtime", "Plan" }) |name| {
        if (!@hasDecl(Family, name)) @compileError("adapter family " ++ family_name ++ " lacks `" ++ name ++ "`");
    }
    inline for (.{ "unusedTensor", "attachDraft", "bindDraft" }) |name| {
        if (@hasDecl(Family, name) and @typeInfo(@TypeOf(@field(Family, name))) != .@"fn") {
            @compileError("adapter family " ++ family_name ++ ": `" ++ name ++ "` must be a function");
        }
    }
    if (@hasDecl(Family, "embedded_draft")) {
        if (@TypeOf(Family.embedded_draft) != bool) @compileError("adapter family " ++ family_name ++ ": `embedded_draft` must be a bool");
        if (Family.embedded_draft and !@hasField(Family.Binding, "draft")) {
            @compileError("adapter family " ++ family_name ++ " declares `embedded_draft` but its `Binding` has no `draft` field");
        }
    }
    if (@hasDecl(Family, "draft_architecture")) {
        if (!@hasDecl(Family, "bindDraft")) @compileError("adapter family " ++ family_name ++ " declares `draft_architecture` without `bindDraft`");
        _ = @as([]const u8, Family.draft_architecture);
    }
    if (@hasDecl(Family, "bindDraft")) {
        if (!@hasDecl(Family, "draft_architecture")) @compileError("adapter family " ++ family_name ++ " declares `bindDraft` without `draft_architecture`");
        if (!@hasField(Family.Binding, "draft")) @compileError("adapter family " ++ family_name ++ " declares `bindDraft` but its `Binding` has no `draft` field");
    }
    if (@hasDecl(Family.Plan, "preferredChunk") and @typeInfo(@TypeOf(Family.Plan.preferredChunk)) != .@"fn") {
        @compileError("adapter family " ++ family_name ++ ": `Plan.preferredChunk` must be a function");
    }
    if (@hasDecl(Family, "paged")) {
        if (!@hasDecl(Family.paged, "supportsMode") or @TypeOf(Family.paged.supportsMode) != fn (kv_paging.Config.Mode) bool) {
            @compileError("adapter family " ++ family_name ++ ": `paged` must declare `pub fn supportsMode(kv_paging.Config.Mode) bool`");
        }
    }
}

/// The registry over a table of families. `families` must be comptime-known
/// and non-empty; every family's `architecture` becomes a tag of `Adapter`,
/// so the ids must be distinct Zig identifiers.
pub fn Registry(comptime families: []const type) type {
    comptime {
        if (families.len == 0) @compileError("the adapter registry needs at least one family");
        for (families) |Family| checkFamily(Family);
    }
    return struct {
        const Self = @This();

        /// The adapter for a `general.architecture` id: what makes a GGUF
        /// *runnable* as opposed to merely parseable. Built from the table
        /// with `@Enum`, so a tag exists exactly when a family does.
        pub const Adapter = blk: {
            var values: [families.len]u8 = undefined;
            for (0..families.len) |i| values[i] = i;
            break :blk @Enum(u8, .exhaustive, known, &values);
        };

        /// The architecture ids in table order, for messages that name the
        /// known ones.
        pub const known: []const []const u8 = blk: {
            var names: [families.len][]const u8 = undefined;
            for (families, 0..) |Family, i| names[i] = Family.architecture;
            const final = names;
            break :blk &final;
        };

        /// The family behind a tag, for `inline` dispatch.
        pub fn family(comptime adapter: Adapter) type {
            return families[@backingInt(adapter)];
        }

        pub fn adapterFor(architecture: []const u8) ?Adapter {
            inline for (families, 0..) |Family, i| {
                if (std.mem.eql(u8, architecture, Family.architecture)) return @fromBackingInt(@intCast(i));
            }
            return null;
        }

        /// `adapterFor` as a typed failure for loaders: the caller names
        /// `known` in its diagnostic.
        pub fn select(architecture: []const u8) error{UnknownArchitecture}!Adapter {
            return adapterFor(architecture) orelse error.UnknownArchitecture;
        }

        pub fn executableEncoding(adapter: Adapter, encoding_id: u32) bool {
            return switch (adapter) {
                inline else => |a| family(a).executableEncoding(encoding_id),
            };
        }

        /// Whether the family never reads `name` in this file (a stored but
        /// unread tensor); false for a family without `unusedTensor`.
        pub fn unusedTensor(adapter: Adapter, doc: *const gguf.Document, name: []const u8) bool {
            return switch (adapter) {
                inline else => |a| if (@hasDecl(family(a), "unusedTensor")) family(a).unusedTensor(doc, name) else false,
            };
        }

        /// Binds the directory with the family and returns what the binding
        /// says about it. No weights are read; the binding itself is
        /// discarded, so callers that will execute bind again through the
        /// engine.
        pub fn validate(adapter: Adapter, alloc: std.mem.Allocator, doc: *const gguf.Document) BindError!Summary {
            return switch (adapter) {
                inline else => |a| (try family(a).bind(alloc, doc)).summary,
            };
        }
    };
}

// A registry over stub families: the table is the only thing that decides
// the tags, the lookup, the known list, and the dispatch.
const StubBinding = struct { summary: Summary };
const StubRuntime = struct {};
const StubPlan = struct {};
const stub_kinds = [_]LayerKind{.{ .kind = "dense_attention", .count = 2 }};
const StubAlpha = struct {
    pub const architecture = "alpha";
    pub const Binding = StubBinding;
    pub const Runtime = StubRuntime;
    pub const Plan = StubPlan;
    pub fn executableEncoding(id: u32) bool {
        return id == 0;
    }
    pub fn bind(alloc: std.mem.Allocator, doc: *const gguf.Document) BindError!Binding {
        _ = alloc;
        if (doc.tensors.len != 0) return error.UnexpectedTensor;
        return .{ .summary = .{ .profile = "alpha_test", .decoder_layers = 2, .layer_kinds = &stub_kinds, .text_tensors = 0, .auxiliary_tensors = 0, .text_tensor_bytes = 0, .auxiliary_tensor_bytes = 0 } };
    }
};
const StubBeta = struct {
    pub const architecture = "beta";
    pub const Binding = StubBinding;
    pub const Runtime = StubRuntime;
    pub const Plan = StubPlan;
    pub fn executableEncoding(id: u32) bool {
        return id == 8;
    }
    pub fn bind(alloc: std.mem.Allocator, doc: *const gguf.Document) BindError!Binding {
        _ = alloc;
        _ = doc;
        return error.MissingTensor;
    }
};

// A stub with every optional hook, consistently declared.
const StubGamma = struct {
    pub const architecture = "gamma";
    pub const Binding = struct { summary: Summary, draft: ?u8 = null };
    pub const Runtime = StubRuntime;
    pub const Plan = struct {
        pub fn preferredChunk(binding: Binding, default: usize) usize {
            _ = binding;
            return default;
        }
    };
    pub const embedded_draft = true;
    pub const paged = struct {
        pub fn supportsMode(mode: kv_paging.Config.Mode) bool {
            return mode == .memory;
        }
    };
    pub fn executableEncoding(id: u32) bool {
        return id == 0;
    }
    pub fn unusedTensor(doc: *const gguf.Document, name: []const u8) bool {
        _ = doc;
        return std.mem.eql(u8, name, "unused.weight");
    }
    pub fn bind(alloc: std.mem.Allocator, doc: *const gguf.Document) BindError!Binding {
        _ = alloc;
        _ = doc;
        return error.MissingTensor;
    }
};

test "optional hooks pass the family check and dispatch only where declared" {
    const Stub = Registry(&.{ StubAlpha, StubGamma });
    const doc: gguf.Document = undefined;
    try std.testing.expect(Stub.unusedTensor(.gamma, &doc, "unused.weight"));
    try std.testing.expect(!Stub.unusedTensor(.gamma, &doc, "used.weight"));
    try std.testing.expect(!Stub.unusedTensor(.alpha, &doc, "unused.weight"));
}

test "a registry over stub families derives its tags and dispatch from the table" {
    const Stub = Registry(&.{ StubAlpha, StubBeta });
    try std.testing.expectEqual(2, @typeInfo(Stub.Adapter).@"enum".field_names.len);
    try std.testing.expectEqualStrings("alpha", @tagName(Stub.adapterFor("alpha").?));
    try std.testing.expectEqualStrings("beta", @tagName(Stub.adapterFor("beta").?));
    try std.testing.expect(Stub.adapterFor("gamma") == null);
    try std.testing.expectError(error.UnknownArchitecture, Stub.select("gamma"));
    try std.testing.expectEqualStrings("alpha", Stub.known[0]);
    try std.testing.expectEqualStrings("beta", Stub.known[1]);
    const alpha = Stub.adapterFor("alpha").?;
    const beta = Stub.adapterFor("beta").?;
    try std.testing.expect(Stub.executableEncoding(alpha, 0) and !Stub.executableEncoding(alpha, 8));
    try std.testing.expect(Stub.executableEncoding(beta, 8) and !Stub.executableEncoding(beta, 0));
    // `family` takes a comptime tag: the lookup result is runtime, the
    // literal is not.
    try std.testing.expectEqual(StubRuntime, Stub.family(.alpha).Runtime);
    try std.testing.expectEqual(StubPlan, Stub.family(.beta).Plan);
    var doc: gguf.Document = .{ .storage = .init(std.testing.allocator), .version = 3, .file_bytes = 0, .directory_bytes = 0, .data_offset = 0, .alignment = 32, .metadata = &.{}, .tensors = &.{} };
    defer doc.deinit();
    const summary = try Stub.validate(alpha, std.testing.allocator, &doc);
    try std.testing.expectEqualStrings("alpha_test", summary.profile);
    try std.testing.expectEqual(@as(u32, 2), summary.layer_kinds[0].count);
    try std.testing.expectError(error.MissingTensor, Stub.validate(beta, std.testing.allocator, &doc));
}
