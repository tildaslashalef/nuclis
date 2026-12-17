const std = @import("std");
const version_tag = @import("cli/version_tag.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // Metal is the reason this engine exists on Apple Silicon, so it is on
    // by default wherever it can be built and off everywhere else; a CPU-only
    // build is `-Dmetal=false`. The default configuration's `backend: metal`
    // needs it.
    const metal_default = target.result.os.tag == .macos and target.result.cpu.arch == .aarch64;
    const metal = b.option(bool, "metal", "Build the Metal backend (default: on for macOS aarch64)") orelse metal_default;

    // Git state drives both the build revision (prefix cache key) and the
    // reported version (`git describe` against annotated `v*` release tags).
    // Git state is not a file the configure cache can track, so configure
    // re-runs on every build; otherwise a cached version or revision outlives
    // the commit or tag it names.
    b.graph.poisonCache();
    const root_path = b.root.root_dir.path orelse ".";
    const revision = blk: {
        var code: u8 = 0;
        const out = b.runAllowFail(&.{ "git", "-C", root_path, "rev-parse", "--short=12", "HEAD" }, &code, .ignore) catch break :blk "unknown";
        break :blk std.mem.trim(u8, out, " \n");
    };
    const dirty = blk: {
        var code: u8 = 0;
        const out = b.runAllowFail(&.{ "git", "-C", root_path, "status", "--porcelain" }, &code, .ignore) catch break :blk true;
        break :blk out.len != 0;
    };
    const version = reportedVersion(b, root_path, dirty);
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", version);
    build_options.addOption([]const u8, "revision", revision);
    build_options.addOption(bool, "dirty", dirty);
    build_options.addOption(bool, "panic_hook", b.option(bool, "panic-hook", "Test builds: NUCLIS_PANIC_HOOK=serve|terminal panics on purpose") orelse false);

    // Inference's `default_max_context`; past 32,768 (`supported_context`)
    // the gates do not cover it (docs/spec.md § 8).
    const max_context = b.option(u32, "max-context", "Session ceiling in tokens, accepted by the configuration (default 131072)") orelse 131072;
    const inference = b.dependency("inference", .{ .target = target, .optimize = optimize, .metal = metal, .@"max-context" = max_context });
    // The Hub downloader is imported by the executable only (`nuclis model`);
    // the inference library never depends on it (AGENTS.md § Repository
    // architecture).
    const huggingface = b.dependency("huggingface", .{ .target = target, .optimize = optimize });
    const inference_mod = inference.module("inference");

    // The shared test fixtures: any package's unit tests may import them;
    // they import nothing of ours.
    const fixtures_mod = b.createModule(.{
        .root_source_file = b.path("fixtures/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    inference_mod.addImport("fixtures", fixtures_mod);

    // Every application package is created once, here, and imports exactly
    // what the layering allows (AGENTS.md § Repository architecture): term
    // nothing of ours; app inference; agent app and inference; server app,
    // inference, and term. Only the executable imports everything. Each may
    // also import `fixtures` for its tests.
    const build_options_mod = build_options.createModule();
    const term_mod = b.createModule(.{
        .root_source_file = b.path("term/root.zig"),
        .target = target,
        .optimize = optimize,
        // `terminal.zig` calls `std.c`; Linux links no libc unless asked.
        .link_libc = true,
        .imports = &.{
            .{ .name = "fixtures", .module = fixtures_mod },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    const app_mod = b.createModule(.{
        .root_source_file = b.path("app/root.zig"),
        .target = target,
        .optimize = optimize,
        // `memory.zig` calls `std.c`; Linux links no libc unless asked.
        .link_libc = true,
        .imports = &.{
            .{ .name = "inference", .module = inference_mod },
            .{ .name = "fixtures", .module = fixtures_mod },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    const agent_mod = b.createModule(.{
        .root_source_file = b.path("agent/root.zig"),
        .target = target,
        .optimize = optimize,
        // `tools/bash.zig` calls `waitid` via `std.c`; Linux links no libc unless asked.
        .link_libc = true,
        .imports = &.{
            .{ .name = "app", .module = app_mod },
            .{ .name = "inference", .module = inference_mod },
            .{ .name = "fixtures", .module = fixtures_mod },
        },
    });
    const server_mod = b.createModule(.{
        .root_source_file = b.path("server/root.zig"),
        .target = target,
        .optimize = optimize,
        // `http.zig`, `deadline.zig`, `memory.zig`, `request_log.zig` call `std.c`.
        .link_libc = true,
        .imports = &.{
            .{ .name = "app", .module = app_mod },
            .{ .name = "inference", .module = inference_mod },
            .{ .name = "term", .module = term_mod },
            .{ .name = "fixtures", .module = fixtures_mod },
        },
    });
    const packages = [_]*std.Build.Module{ term_mod, app_mod, agent_mod, server_mod };

    const exe = b.addExecutable(.{
        .name = "nuclis",
        .root_module = b.createModule(.{
            .root_source_file = b.path("cli/main.zig"),
            .target = target,
            .optimize = optimize,
            // `cli/` calls `std.c`; Linux links no libc unless asked.
            .link_libc = true,
            .imports = &.{
                .{ .name = "inference", .module = inference_mod },
                .{ .name = "huggingface", .module = huggingface.module("huggingface") },
                .{ .name = "term", .module = term_mod },
                .{ .name = "app", .module = app_mod },
                .{ .name = "agent", .module = agent_mod },
                .{ .name = "server", .module = server_mod },
                .{ .name = "fixtures", .module = fixtures_mod },
                .{ .name = "build_options", .module = build_options_mod },
            },
        }),
    });
    b.installArtifact(exe);

    const tests = b.addTest(.{ .root_module = exe.root_module });
    const test_step = b.step("test", "Run all CPU-only unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    // Each package is its own test compilation unit, so a package's tests
    // run without the executable's.
    for (packages) |module|
        test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module })).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = fixtures_mod })).step);
    test_step.dependOn(&inference.builder.top_level_steps.get("test").?.step);
    const hf_tests = &huggingface.builder.top_level_steps.get("test").?.step;
    test_step.dependOn(hf_tests);
    b.step("test-hf", "Offline tests of the huggingface package only").dependOn(hf_tests);
    // One fuzz test, `test "fuzz <target>: …"`, from any package that
    // holds them; `--fuzz` runs it under the fuzzer (`make fuzz`,
    // docs/guide/code.md § Hostile input).
    const fuzz_target = b.option([]const u8, "fuzz-target", "The fuzz test to build, by target name (make fuzz)") orelse "";
    const fuzz_step = b.step("fuzz", "One fuzz test over its corpus, or under the fuzzer with --fuzz (-Dfuzz-target=NAME)");
    const fuzz_filters: []const []const u8 = &.{b.fmt("fuzz {s}:", .{fuzz_target})};
    for ([_]*std.Build.Module{ exe.root_module, inference_mod, term_mod, agent_mod, server_mod }) |module| {
        fuzz_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module, .filters = fuzz_filters })).step);
    }
    // Compile errors only: artifacts nothing installs or runs, so the build
    // runner passes -fno-emit-bin and `-fincremental --watch` recompiles in
    // a fraction of a second (`make watch`, docs/guide/code.md § Toolchain).
    const check_step = b.step("check", "Compile errors only, no binary (use with -fincremental --watch)");
    check_step.dependOn(&b.addExecutable(.{ .name = "nuclis", .root_module = exe.root_module }).step);
    for ([_]*std.Build.Module{ exe.root_module, inference_mod, huggingface.module("huggingface") }) |module|
        check_step.dependOn(&b.addTest(.{ .root_module = module }).step);
    for (packages) |module|
        check_step.dependOn(&b.addTest(.{ .root_module = module }).step);
    check_step.dependOn(&b.addTest(.{ .root_module = fixtures_mod }).step);
    // The package's standalone binary, installed on request only (`make hf-downloader`).
    b.step("hf-downloader", "Install the standalone Hugging Face downloader (zig-out/bin/hf-downloader)").dependOn(&b.addInstallArtifact(huggingface.artifact("hf-downloader"), .{}).step);

    // The gate runner stands apart from the engine: it imports nothing of
    // `inference`, and it calls `zig build` itself, so nothing here runs it.
    const gates_tool = b.addExecutable(.{
        .name = "nuclis-gates",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/gates/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.step("gates-tool", "Install the gate runner (zig-out/bin/nuclis-gates)").dependOn(&b.addInstallArtifact(gates_tool, .{}).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = gates_tool.root_module })).step);

    // The manifest gate runner and trace tools: no imports of ours at all
    // (verify/ stands apart from every package), and like the gate runner it
    // calls `zig build` and the gates itself, so nothing here runs it.
    const verify_tool = b.addExecutable(.{
        .name = "nuclis-verify",
        .root_module = b.createModule(.{
            .root_source_file = b.path("verify/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.step("verify-tool", "Install the manifest gate runner and trace tools (zig-out/bin/nuclis-verify)").dependOn(&b.addInstallArtifact(verify_tool, .{}).step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = verify_tool.root_module })).step);
    check_step.dependOn(&b.addTest(.{ .root_module = verify_tool.root_module }).step);

    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    b.step("run", "Run nuclis").dependOn(&run.step);

    const vocabulary_check = b.addRunArtifact(inference.artifact("vocabulary-check"));
    vocabulary_check.addPassthruArgs();
    b.step("test-vocabulary", "Check the pinned vocabulary and tokenizer (-- MODEL_PATH)").dependOn(&vocabulary_check.step);
    const laya_check = b.addRunArtifact(inference.artifact("laya-check"));
    laya_check.addPassthruArgs();
    b.step("test-laya", "Check Laya's forward against the oracle's fixtures (-- LAYA_DIR [--backend cpu|metal] [--profile])").dependOn(&laya_check.step);
    const embeddinggemma_check = b.addRunArtifact(inference.artifact("embeddinggemma-check"));
    embeddinggemma_check.addPassthruArgs();
    b.step("test-embeddinggemma", "Check EmbeddingGemma 2 against the oracles, or time it (-- MODEL traces|vectors|google|images|audio|bench [--backend cpu|metal] [--mmproj MMPROJ] [--only CASE])").dependOn(&embeddinggemma_check.step);
    const qwen3_tts_check = b.addRunArtifact(inference.artifact("qwen3-tts-check"));
    qwen3_tts_check.addPassthruArgs();
    b.step("test-qwen3-tts", "Check Qwen3-TTS against the authors' trace (-- MODEL_DIR codec|codec-metal|talker|talker-metal|clone)").dependOn(&qwen3_tts_check.step);
    const nemotron_asr_check = b.addRunArtifact(inference.artifact("nemotron-asr-check"));
    nemotron_asr_check.addPassthruArgs();
    b.step("test-nemotron-asr", "Check Nemotron ASR against the pinned trace, or time it (-- MODEL.gguf [FIXTURES] [--metal] [--bench] [--clip FILE]... [--agree] [--pin])").dependOn(&nemotron_asr_check.step);
    const cohere_transcribe_check = b.addRunArtifact(inference.artifact("cohere-transcribe-check"));
    cohere_transcribe_check.addPassthruArgs();
    b.step("test-cohere-transcribe", "Check Cohere Transcribe against the pinned trace and the Q8_0 file's pinned CPU run, or time it (-- MODEL.gguf [FIXTURES] [--metal] [--part encoder|decoder|times] [--bench] [--compare] [--batch] [--pin])").dependOn(&cohere_transcribe_check.step);
    const generation_check = b.addRunArtifact(inference.artifact("generation-check"));
    generation_check.addPassthruArgs();
    b.step("test-generation", "Check a model's sessions, drafts, vision, and audio on the CPU or Metal (-- MODEL_PATH [--metal] [--draft-model F] [--vision-check MMPROJ] ...)").dependOn(&generation_check.step);
    const qwen4_modules_check = b.addRunArtifact(inference.artifact("qwen4-modules-check"));
    qwen4_modules_check.addPassthruArgs();
    b.step("test-qwen4-modules", "Check Qwen4's new modules against the fixtures pinned from the authors' code (-- MODEL_SHARD_1 [FIXTURES_DIR])").dependOn(&qwen4_modules_check.step);
    const cross_encoding_check = b.addRunArtifact(inference.artifact("cross-encoding-check"));
    cross_encoding_check.addPassthruArgs();
    b.step("test-cross-encoding", "Compare one model's matrices across two files' encodings (-- NEW VALIDATED [--rows n] [--min-mean ENC=x])").dependOn(&cross_encoding_check.step);
    const dump_tensor = b.addRunArtifact(inference.artifact("tensor-dump"));
    dump_tensor.addPassthruArgs();
    b.step("dump-tensor", "Decode GGUF tensors (or selected rows) to little-endian F32 (-- MODEL.gguf --tensor NAME --out FILE [--rows ...]|--manifest FILE)").dependOn(&dump_tensor.step);
    // Compiles the check tools without running them, so the gate runner
    // can time the build apart from the checks.
    const check_tools = b.step("check-tools", "Install the vocabulary, Laya, EmbeddingGemma, Qwen3-TTS, Nemotron ASR, generation, cross-encoding, and Qwen4 module check tools, and the verification harness");
    for ([_][]const u8{ "vocabulary-check", "laya-check", "embeddinggemma-check", "qwen3-tts-check", "nemotron-asr-check", "cohere-transcribe-check", "generation-check", "cross-encoding-check", "qwen4-modules-check", "verify-harness" }) |name|
        check_tools.dependOn(&b.addInstallArtifact(inference.artifact(name), .{}).step);
    // The engine side of the chat gate templates, which nuclis-verify runs.
    b.step("verify-harness", "Install the verification harness, the chat gates' trace and perplexity runner (zig-out/bin/verify-harness)").dependOn(&b.addInstallArtifact(inference.artifact("verify-harness"), .{}).step);
    const metal_check = b.addRunArtifact(inference.artifact("metal-check"));
    metal_check.addPassthruArgs();
    b.step("test-metal", "Explicit Metal fixture checks (-Dmetal=true; -- --wide-rows ID: one encoding's matvec rows)").dependOn(&metal_check.step);
    const tiny_check = b.addRunArtifact(inference.artifact("tiny-check"));
    tiny_check.addPassthruArgs();
    b.step("test-tiny", "Metal against the CPU reference on active generated models (-Dmetal=true; -- [variant|all] [seed])").dependOn(&tiny_check.step);
    const matvec_bench = b.addRunArtifact(inference.artifact("metal-check"));
    matvec_bench.addArg("--matvec-bench");
    matvec_bench.addPassthruArgs();
    b.step("bench-kernels", "Achieved weight bandwidth of the matvec kernels (-Dmetal=true)").dependOn(&matvec_bench.step);
    const matvec_split_bench = b.addRunArtifact(inference.artifact("metal-check"));
    matvec_split_bench.addArg("--matvec-split");
    matvec_split_bench.addPassthruArgs();
    b.step("bench-matvec-split", "Split-K matvec bandwidth on the row-poor shapes at 1/2/4/8 splits (-Dmetal=true)").dependOn(&matvec_split_bench.step);
    const matmul_bench = b.addRunArtifact(inference.artifact("metal-check"));
    matmul_bench.addArg("--matmul-bench");
    matmul_bench.addPassthruArgs();
    b.step("bench-matmul", "Throughput of the batched prefill matmul on model shapes (-Dmetal=true)").dependOn(&matmul_bench.step);
    const matvec_rows_bench = b.addRunArtifact(inference.artifact("metal-check"));
    matvec_rows_bench.addArg("--matvec-rows-bench");
    matvec_rows_bench.addPassthruArgs();
    b.step("bench-matvec-rows", "Multi-row matvec vs the 16x8 tile at 1-8 rows (-Dmetal=true)").dependOn(&matvec_rows_bench.step);
    const experts_bench = b.addRunArtifact(inference.artifact("metal-check"));
    experts_bench.addArg("--experts-bench");
    experts_bench.addPassthruArgs();
    b.step("bench-experts", "Bandwidth of the gathered expert kernels on model shapes (-Dmetal=true)").dependOn(&experts_bench.step);
    const attention_bench = b.addRunArtifact(inference.artifact("metal-check"));
    attention_bench.addArg("--attention-bench");
    attention_bench.addPassthruArgs();
    b.step("bench-attention", "Prefill chunk attention, row-split vs register-reuse at 4K-32K visible (-Dmetal=true)").dependOn(&attention_bench.step);
}

/// The version `--version` reports: derived from the nearest annotated release
/// tag via `git describe` (`cli/version_tag.zig`) — the plain tag on a clean
/// checkout of it, otherwise the next minor as a prerelease with commit count
/// and hash (`0.16.0-dev.5+48e8e1e[.dirty]`). `-Dversion` overrides it for a
/// source archive built outside Git.
fn reportedVersion(b: *std.Build, root_path: []const u8, dirty: bool) []const u8 {
    if (b.option([]const u8, "version", "Version to report instead of the one derived from Git tags")) |v| return v;
    var code: u8 = 0;
    const out = b.runAllowFail(&.{ "git", "-C", root_path, "describe", "--match", "v[0-9]*", "--long", "--abbrev=7", "HEAD" }, &code, .ignore) catch return version_tag.unknown;
    if (code != 0) return version_tag.unknown;
    return (version_tag.fromDescribe(b.allocator, out, dirty) catch null) orelse version_tag.unknown;
}
