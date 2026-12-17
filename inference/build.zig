const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const mod = b.addModule("inference", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const metal = b.option(bool, "metal", "Build the Metal backend (the root build sets it)") orelse false;
    const max_context = b.option(u32, "max-context", "The session ceiling in tokens (the root build sets it)") orelse default_max_context;
    configure(b, mod, metal, .{ .max_context = max_context });
    const tests = b.addTest(.{ .root_module = mod });
    const test_step = b.step("test", "Test inference library without GPU or model weights");
    test_step.dependOn(&b.addRunArtifact(tests).step);

    // The same sources with the adapters' pinned shapes swapped for tiny ones
    // (docs/models/README.md § Tiny models). Only tiny-check imports this
    // module: nothing the application links can see those shapes.
    const tiny_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    configure(b, tiny_mod, metal, .{ .tiny_models = true, .max_context = max_context });
    const tiny_root = b.createModule(.{
        .root_source_file = b.path("tiny-check.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "inference", .module = tiny_mod }},
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tiny_root })).step);
    const tiny_check = b.addExecutable(.{ .name = "tiny-check", .root_module = tiny_root });
    b.installArtifact(tiny_check);

    // The same sources with the benchmark-only Metal kernels (split-K, the
    // fragment layout pin) compiled in. Only metal-check imports it, so the
    // application's library neither embeds nor compiles them.
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    configure(b, bench_mod, metal, .{ .bench_kernels = true, .max_context = max_context });

    const tensor_dump_root = b.createModule(.{
        .root_source_file = b.path("tensor-dump.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "inference", .module = mod }},
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tensor_dump_root })).step);
    b.installArtifact(b.addExecutable(.{ .name = "tensor-dump", .root_module = tensor_dump_root }));

    // The check executables. The root declares every step that runs them
    // (AGENTS.md § Repository architecture); this file only builds them.
    const checks = [_][]const u8{
        "vocabulary-check",        "laya-check",
        "embeddinggemma-check",    "qwen3-tts-check",
        "nemotron-asr-check",      "generation-check",
        "cross-encoding-check",    "qwen4-modules-check",
        "cohere-transcribe-check", "metal-check",
        "verify-harness",
    };
    for (checks) |name| {
        b.installArtifact(b.addExecutable(.{
            .name = name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(b.fmt("{s}.zig", .{name})),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "inference", .module = if (std.mem.eql(u8, name, "metal-check")) bench_mod else mod }},
            }),
        }));
    }
    // The verification harness's pure parts (flags, windows, the verdict)
    // are tested without a model.
    const harness_tests = b.createModule(.{
        .root_source_file = b.path("checks/harness.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "inference", .module = mod }},
    });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = harness_tests })).step);
}

/// What one instance of the module swaps in: the adapters' tiny shapes, or
/// the benchmark-only Metal kernels.
const Variant = struct { tiny_models: bool = false, bench_kernels: bool = false, max_context: u32 = default_max_context };

/// The release build's session ceiling, and the supported one (docs/spec.md
/// § 8). A larger `-Dmax-context` accepts longer contexts the gates do not cover.
pub const default_max_context: u32 = 131072;

/// The build options and platform bridges of one instance of the module.
fn configure(b: *std.Build, mod: *std.Build.Module, metal: bool, variant: Variant) void {
    const options = b.addOptions();
    options.addOption(bool, "metal", metal);
    options.addOption(bool, "tiny_models", variant.tiny_models);
    options.addOption(bool, "bench_kernels", variant.bench_kernels);
    options.addOption(u32, "max_context", variant.max_context);
    mod.addOptions("build_options", options);
    if (metal) {
        mod.addCSourceFile(.{ .file = b.path("src/gpu/metal/bridge.m"), .flags = &.{"-fno-objc-arc"} });
        mod.linkFramework("Foundation", .{});
        mod.linkFramework("Metal", .{});
        // The image decoder is the other macOS bridge (media/image.zig).
        mod.addCSourceFile(.{ .file = b.path("src/media/image_bridge.m"), .flags = &.{"-fno-objc-arc"} });
        mod.linkFramework("CoreGraphics", .{});
        mod.linkFramework("ImageIO", .{});
        // And the audio decoder (media/audio.zig).
        mod.addCSourceFile(.{ .file = b.path("src/media/audio_bridge.m"), .flags = &.{"-fno-objc-arc"} });
        mod.linkFramework("AudioToolbox", .{});
        mod.link_libc = true;
    }
}
