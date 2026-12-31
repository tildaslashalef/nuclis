//! Shell completion: the command table, `nuclis __complete`, and the shims
//! `nuclis completion <shell>` prints.
//!
//! The shims are thin: on every Tab they run `nuclis __complete <words…>`
//! (the words after `nuclis`, the last one the word being completed, maybe
//! empty) and show what it prints: `candidate<TAB>description` lines, or
//! one directive line, `:file` or `:dir`, handing the word to the shell's
//! own path completion. So a new flag or a newly pulled model completes
//! without regenerating any script.
//!
//! `resolve` (words → what is being completed) and `candidates` (that and a
//! `State` snapshot → lines) are pure; `run` reads only the state the
//! position needs. The tests hold the table to `cli.parseArgs` and to each
//! command's `--help` page. A failure completes nothing: stdout is the
//! user's prompt line, never an error message.
const std = @import("std");
const inference = @import("inference");
const config = @import("app").config;
const catalog = @import("app").catalog;
const paths = @import("app").paths;
const model = @import("model/root.zig");
const engine = @import("app").engine;
const resume_mod = @import("agent").resume_mod;
const voices = @import("app").audio.voices;
const Allocator = std.mem.Allocator;

/// What a flag's value or a positional argument is, and so where its
/// candidates come from.
pub const Value = union(enum) {
    /// A switch: the flag takes no value.
    none,
    text,
    number,
    file,
    dir,
    choice: []const []const u8,
    /// Fixed choices with short per-value descriptions.
    described: []const Candidate,
    /// A registry entry, a catalogue name, or a path.
    model,
    /// A model of any kind `serve` opens: decision, chat, or embedding.
    served,
    /// A LoRA adapter: a saved one under `<root>/loras`, a path, or a Hub URL.
    lora,
    /// What `model pull`/`inspect` name: a catalogue or registry name, or
    /// an `owner/repo` typed out.
    repo,
    /// A catalogue or registry name with files in the models directory:
    /// what `model rm` removes.
    present,
    /// A saved session of the working directory.
    session,
    /// What `speak --voice` takes: a catalogue speaker or a saved voice.
    voice,
    /// A saved voice alone: what `voice rm` removes.
    saved_voice,
    config_key,
    /// The value of the `config_key` before it.
    config_value,
    /// A comma-separated list of companion roles.
    roles,
};

pub const Flag = struct {
    name: []const u8,
    short: ?[]const u8 = null,
    value: Value = .none,
    /// The value may be left out (`--resume` alone opens the session picker).
    optional: bool = false,
    repeat: bool = false,
    summary: []const u8,
};

/// A command's subcommand, or its only form (`name` empty).
pub const Action = struct {
    name: []const u8 = "",
    summary: []const u8 = "",
    flags: []const Flag = &.{},
    positionals: []const Value = &.{},

    fn flag(self: *const Action, word: []const u8) ?*const Flag {
        for (self.flags) |*f| {
            if (std.mem.eql(u8, f.name, word)) return f;
            if (f.short) |s| if (std.mem.eql(u8, s, word)) return f;
        }
        return null;
    }
};

pub const Command = struct {
    name: []const u8,
    summary: []const u8,
    /// The first action is the default when it is unnamed (`agent` runs,
    /// `agent ls` lists); a command whose actions are all named needs one.
    actions: []const Action,

    fn named(self: *const Command) bool {
        return self.actions[0].name.len > 0;
    }
};

pub const Shell = enum { fish, bash, zsh };

/// The most lines one answer prints: a shell shows the rest as noise.
pub const max_candidates = 200;
/// Sessions offered after `--resume`, newest first.
pub const max_sessions = 50;

// ----- the table -----

fn names(comptime E: type) []const []const u8 {
    const list = comptime blk: {
        var list: []const []const u8 = &.{};
        for (@typeInfo(E).@"enum".field_names) |name| list = list ++ &[_][]const u8{name};
        break :blk list;
    };
    return list;
}

const think_choices = [_]Candidate{
    .{ .text = "off", .description = "No reasoning tokens" },
    .{ .text = "low", .description = "Brief reasoning (agent default)" },
    .{ .text = "medium", .description = "Balanced reasoning" },
    .{ .text = "high", .description = "Deep reasoning" },
    .{ .text = "xhigh", .description = "Maximum reasoning effort" },
};
const backend_choices = [_]Candidate{
    .{ .text = "metal", .description = "Apple Silicon GPU (default on macOS)" },
    .{ .text = "cpu", .description = "Zig CPU reference executor" },
};
const ctx_size_choices = [_]Candidate{
    .{ .text = "32k", .description = "32,768 tokens" },
    .{ .text = "64k", .description = "65,536 tokens (default)" },
    .{ .text = "128k", .description = "131,072 tokens" },
    .{ .text = "256k", .description = "262,144 tokens" },
    .{ .text = "512k", .description = "524,288 tokens (max)" },
};
const kv_precision_choices = [_]Candidate{
    .{ .text = "f16", .description = "16-bit half precision (default)" },
    .{ .text = "fp8_e4m3", .description = "8-bit FP8, halves KV RAM for long context" },
    .{ .text = "q8_0", .description = "8-bit block-quantized (Inkling 2, Gemma 4)" },
    .{ .text = "f32", .description = "32-bit full precision (reference)" },
};
const kv_paging_mode_choices = [_]Candidate{
    .{ .text = "off", .description = "Contiguous KV in RAM, snapshots enabled (default)" },
    .{ .text = "ssd", .description = "Bounded GPU pool + NVMe paging (Qwen4, Inkling 2)" },
    .{ .text = "memory", .description = "Bounded GPU pool + in-RAM backing store" },
};
const kv_cache_mb_choices = [_]Candidate{
    .{ .text = "256", .description = "256 MiB pool (good for 32K-64K)" },
    .{ .text = "512", .description = "512 MiB pool" },
    .{ .text = "1024", .description = "1 GiB pool (default, 128K-512K)" },
    .{ .text = "2048", .description = "2 GiB pool" },
    .{ .text = "4096", .description = "4 GiB pool" },
};
const kv_read_target_choices = [_]Candidate{
    .{ .text = "16", .description = "16 misses/layer/step (stricter residency)" },
    .{ .text = "24", .description = "24 misses/layer/step (default)" },
    .{ .text = "32", .description = "32 misses/layer/step" },
    .{ .text = "48", .description = "48 misses/layer/step" },
    .{ .text = "64", .description = "64 misses/layer/step" },
};
const max_tokens_choices = [_]Candidate{
    .{ .text = "1k", .description = "1,024 tokens" },
    .{ .text = "2k", .description = "2,048 tokens" },
    .{ .text = "4k", .description = "4,096 tokens" },
    .{ .text = "8k", .description = "8,192 tokens (default)" },
    .{ .text = "16k", .description = "16,384 tokens (max)" },
};
const thinking_budget_choices = [_]Candidate{
    .{ .text = "0", .description = "Uncapped reasoning tokens" },
    .{ .text = "1k", .description = "1,024 reasoning tokens" },
    .{ .text = "2k", .description = "2,048 reasoning tokens (default)" },
    .{ .text = "4k", .description = "4,096 reasoning tokens" },
    .{ .text = "8k", .description = "8,192 reasoning tokens" },
    .{ .text = "16k", .description = "16,384 reasoning tokens (max)" },
};
const max_steps_choices = [_]Candidate{
    .{ .text = "8", .description = "8 model steps per turn" },
    .{ .text = "16", .description = "16 model steps per turn" },
    .{ .text = "32", .description = "32 model steps per turn" },
    .{ .text = "64", .description = "64 model steps per turn (default)" },
    .{ .text = "128", .description = "128 model steps per turn (max)" },
};
const bash_timeout_choices = [_]Candidate{
    .{ .text = "60", .description = "60 seconds per bash command" },
    .{ .text = "120", .description = "120 seconds per bash command" },
    .{ .text = "300", .description = "300 seconds per bash command (default)" },
    .{ .text = "600", .description = "600 seconds per bash command" },
    .{ .text = "900", .description = "900 seconds per bash command (max)" },
};
const draft_length_choices = [_]Candidate{
    .{ .text = "2", .description = "2 draft tokens per verify step (Qwen4 default)" },
    .{ .text = "3", .description = "3 draft tokens per verify step (Inkling 2 default)" },
    .{ .text = "4", .description = "4 draft tokens per verify step (default)" },
    .{ .text = "6", .description = "6 draft tokens per verify step" },
    .{ .text = "7", .description = "7 draft tokens per verify step (max)" },
};
const draft_max_depth_choices = [_]Candidate{
    .{ .text = "0", .description = "Never stop drafting by depth" },
    .{ .text = "32k", .description = "Stop drafting past 32,768 tokens" },
    .{ .text = "64k", .description = "Stop drafting past 65,536 tokens" },
    .{ .text = "128k", .description = "Stop drafting past 131,072 tokens" },
    .{ .text = "256k", .description = "Stop drafting past 262,144 tokens" },
};
const image_max_tokens_choices = [_]Candidate{
    .{ .text = "auto", .description = "Projector maximum (default)" },
    .{ .text = "256", .description = "At most 256 visual tokens per image" },
    .{ .text = "512", .description = "At most 512 visual tokens per image" },
    .{ .text = "1024", .description = "At most 1,024 visual tokens per image" },
    .{ .text = "2048", .description = "At most 2,048 visual tokens per image" },
    .{ .text = "4096", .description = "At most 4,096 visual tokens per image (max)" },
};
const speculative_flag_choices = [_]Candidate{
    .{ .text = "on", .description = "Enable speculative decoding" },
    .{ .text = "off", .description = "Disable speculative decoding" },
};
const profile_choices = [_]Candidate{
    .{ .text = "qwen4", .description = "Qwen4 chat and tool-call template" },
    .{ .text = "gemma4", .description = "Gemma 4 chat template" },
    .{ .text = "gemma4_e", .description = "Gemma 4 E-series multimodal template" },
    .{ .text = "inkling2", .description = "Inkling 2 segment and effort template" },
};

const json: Flag = .{ .name = "--json", .summary = "machine-readable output" };
const model_flag: Flag = .{ .name = "--model", .value = .model, .summary = "registry entry, catalogue name, or path" };
const prompt: Flag = .{ .name = "--prompt", .value = .text, .summary = "the prompt text" };
const prompt_file: Flag = .{ .name = "--prompt-file", .value = .file, .summary = "the prompt, read from a file" };
const prompt_tokens: Flag = .{ .name = "--prompt-tokens", .value = .text, .summary = "a JSON array of token ids" };
const raw: Flag = .{ .name = "--raw", .summary = "skip the chat template" };
const think: Flag = .{ .name = "--think", .value = .{ .described = &think_choices }, .summary = "reasoning effort" };
const image_max_tokens: Flag = .{ .name = "--image-max-tokens", .value = .{ .described = &image_max_tokens_choices }, .summary = "most tokens one image becomes" };
const backend: Flag = .{ .name = "--backend", .value = .{ .described = &backend_choices }, .summary = "where the model runs" };
const ctx_size: Flag = .{ .name = "--ctx-size", .value = .{ .described = &ctx_size_choices }, .summary = "context window in tokens (e.g. 64k, 256k, 512k)" };
const kv: Flag = .{ .name = "--kv", .value = .{ .described = &kv_precision_choices }, .summary = "attention cache precision" };
const kv_paging: Flag = .{ .name = "--kv-paging", .value = .{ .described = &kv_paging_mode_choices }, .summary = "paged KV cache mode" };
const kv_cache_mb: Flag = .{ .name = "--kv-cache-mb", .value = .{ .described = &kv_cache_mb_choices }, .summary = "paged KV pool budget in MiB" };
const kv_read_target: Flag = .{ .name = "--kv-read-target", .value = .{ .described = &kv_read_target_choices }, .summary = "paged KV target misses per layer/step" };
const kv_index_overlay: Flag = .{ .name = "--kv-index-overlay", .value = .file, .summary = "optional indexer query overlay (.safetensors)" };
const prompt_profile: Flag = .{ .name = "--prompt-profile", .value = .{ .described = &profile_choices }, .summary = "force a prompt profile" };
const lora_flag: Flag = .{ .name = "--lora", .value = .lora, .repeat = true, .summary = "LoRA path, name under ~/.nuclis/loras, or Hub URL (optional :scale)" };

/// Every draft variant the index names, once each.
const draft_variants: []const []const u8 = blk: {
    var list: []const []const u8 = &.{};
    for (&catalog.artifacts) |*a| for (a.files) |f| if (f.role == .draft) if (f.variant) |v| {
        const seen = for (list) |l| {
            if (std.mem.eql(u8, l, v)) break true;
        } else false;
        if (!seen) list = list ++ &[_][]const u8{v};
    };
    break :blk list;
};

/// The engine and sampling options `generate`, `bench`, and `agent` share.
const engine_flags = [_]Flag{
    model_flag,
    backend,
    ctx_size,
    kv,
    kv_paging,
    kv_cache_mb,
    kv_read_target,
    kv_index_overlay,
    .{ .name = "--max-tokens", .value = .{ .described = &max_tokens_choices }, .summary = "output budget" },
    .{ .name = "--speculative", .value = .{ .described = &speculative_flag_choices }, .summary = "verify drafts from the draft source" },
    .{ .name = "--draft", .value = .{ .choice = draft_variants }, .summary = "an index model's draft variant" },
    .{ .name = "--draft-length", .value = .{ .described = &draft_length_choices }, .summary = "drafts per verify batch" },
    .{ .name = "--draft-max-depth", .value = .{ .described = &draft_max_depth_choices }, .summary = "context depth drafting stops at; 0 never" },
    prompt_profile,
    lora_flag,
    .{ .name = "--seed", .value = .number, .summary = "sampler seed" },
    .{ .name = "--temperature", .value = .number, .summary = "0 is greedy" },
    .{ .name = "--top-k", .value = .number, .summary = "sampling override" },
    .{ .name = "--top-p", .value = .number, .summary = "sampling override" },
    .{ .name = "--min-p", .value = .number, .summary = "sampling override" },
    .{ .name = "--presence-penalty", .value = .number, .summary = "sampling override" },
    .{ .name = "--repetition-penalty", .value = .number, .summary = "sampling override" },
};

pub const commands = [_]Command{
    .{ .name = "agent", .summary = "the interactive chat", .actions = &.{
        .{ .flags = &([_]Flag{
            .{ .name = "--prompt", .short = "-p", .value = .text, .summary = "run one turn without a terminal" },
            .{ .name = "--print", .summary = "one turn, the prompt from --prompt-file" },
            prompt_file,
            .{ .name = "--json", .summary = "print mode: one event per line" },
            .{ .name = "--session", .value = .file, .summary = "record a printed turn to this file" },
            .{ .name = "--resume", .value = .session, .optional = true, .summary = "replay a saved session first" },
            .{ .name = "--continue", .short = "-c", .summary = "continue the newest session with its model and settings" },
            .{ .name = "--system-prompt", .value = .file, .summary = "replace the built system prompt" },
            .{ .name = "--skill", .value = .text, .summary = "preload a named skill for a printed turn" },
            .{ .name = "--yolo", .summary = "disposable VMs only: lift all safety guards after confirmation" },
            think,
            .{ .name = "--thinking-budget", .value = .{ .described = &thinking_budget_choices }, .summary = "most reasoning tokens per step" },
            .{ .name = "--max-steps", .value = .{ .described = &max_steps_choices }, .summary = "most model steps per turn" },
            image_max_tokens,
        } ++ engine_flags) },
        .{ .name = "ls", .summary = "this workspace's saved sessions", .flags = &.{json} },
        .{ .name = "rm", .summary = "delete a saved session and its cached states", .positionals = &.{.session} },
        .{ .name = "export", .summary = "write a saved session as markdown", .positionals = &.{ .session, .file } },
    } },
    .{ .name = "cache", .summary = "the agent's saved model states", .actions = &.{
        .{ .name = "ls", .summary = "each state, newest first, and the budget", .flags = &.{json} },
        .{ .name = "clear", .summary = "delete every saved state" },
    } },
    .{ .name = "generate", .summary = "one completion from a prompt", .actions = &.{.{ .flags = &([_]Flag{
        prompt,
        prompt_file,
        prompt_tokens,
        raw,
        .{ .name = "--image", .value = .file, .repeat = true, .summary = "attach an image" },
        .{ .name = "--audio", .value = .file, .repeat = true, .summary = "attach a clip (Gemma 4 E4B)" },
        image_max_tokens,
        think,
        .{ .name = "--logits", .value = .file, .summary = "write the final prompt logits" },
        .{ .name = "--trace-dir", .value = .dir, .summary = "write every layer's output" },
        json,
    } ++ engine_flags) }} },
    .{ .name = "bench", .summary = "repeated prefill and decode measurements", .actions = &.{.{ .flags = &([_]Flag{
        prompt,
        prompt_file,
        prompt_tokens,
        raw,
        .{ .name = "--repeat", .value = .number, .summary = "measured runs" },
        .{ .name = "--warmup", .value = .number, .summary = "unmeasured runs first" },
        .{ .name = "--profile", .summary = "per-kernel GPU time" },
        .{ .name = "--unfused-norms", .summary = "run the norm pairs unfused" },
        .{ .name = "--profile-prefill", .summary = "profile the prompt too" },
        .{ .name = "--expert-counts", .summary = "count the experts each batch routes to" },
        .{ .name = "--kernel-stats", .summary = "each Metal pipeline's limits, no model" },
        .{ .name = "--capture", .value = .file, .summary = "one decode step into a .gputrace" },
        .{ .name = "--prefix-cache", .value = .dir, .summary = "save and restore the prefilled prompt" },
        .{ .name = "--verify-rows", .value = .number, .summary = "time verify batches of R rows" },
        .{ .name = "--accept", .value = .number, .summary = "drafts each verify batch accepts" },
        .{ .name = "--draft-p-min", .value = .number, .summary = "the drafter's proposal threshold" },
        .{ .name = "--draft-chain-min", .value = .number, .summary = "the drafter's chain-product floor" },
        json,
    } ++ engine_flags) }} },
    .{ .name = "tokenize", .summary = "the prompt's token ids, no model run", .actions = &.{.{ .flags = &.{
        prompt,
        prompt_file,
        raw,
        think,
        prompt_profile,
        model_flag,
        json,
    } }} },
    .{ .name = "eval", .summary = "perplexity of a text file", .actions = &.{.{ .flags = &.{
        .{ .name = "--file", .value = .file, .summary = "the text, read raw" },
        ctx_size,
        .{ .name = "--chunks", .value = .number, .summary = "windows from the start" },
        .{ .name = "--reference", .value = .file, .summary = "a pinned reference run" },
        .{ .name = "--write-reference", .value = .file, .summary = "write this run as a reference" },
        model_flag,
        backend,
        kv,
        kv_paging,
        kv_cache_mb,
        kv_read_target,
        kv_index_overlay,
        prompt_profile,
        lora_flag,
        json,
    } }} },
    .{ .name = "inspect", .summary = "an artifact's identity and encodings", .actions = &.{.{ .flags = &.{
        model_flag,
        .{ .name = "--metadata", .summary = "every metadata key and value" },
        .{ .name = "--tensors", .summary = "every tensor: encoding, shape, offset" },
        .{ .name = "--tensor", .value = .text, .summary = "one tensor and its first values" },
        .{ .name = "--against", .value = .text, .summary = "compare with an index name, Hub URL, or file" },
        .{ .name = "--layout", .summary = "the block templates and their schedule" },
        .{ .name = "--context", .value = .text, .summary = "memory at these context lengths (n,…|max)" },
        .{ .name = "--pull", .summary = "with a Hub URL: fetch it when it runs" },
        json,
    } }} },
    .{ .name = "validate", .summary = "whether a file binds to its adapter", .actions = &.{.{ .flags = &.{ model_flag, json } }} },
    .{ .name = "model", .summary = "pull, list, judge, and remove Hub artifacts", .actions = &.{
        .{ .name = "ls", .summary = "what is installed, by kind", .flags = &.{
            .{ .name = "--long", .short = "-l", .summary = "each file's commit, digest, and path" },
            .{ .name = "--available", .summary = "the index instead, by kind, defaults first" },
            .{ .name = "--all", .summary = "with --available: archived artifacts too" },
            json,
        } },
        .{ .name = "pull", .summary = "fetch a model, verified by digest", .positionals = &.{.repo}, .flags = &.{
            .{ .name = "--with", .value = .roles, .summary = "also fetch these companions" },
            .{ .name = "--all", .summary = "every companion the entry names" },
            .{ .name = "--variants", .summary = "with --all: every draft variant" },
            .{ .name = "--catalogue", .summary = "each kind's default entry, with --all" },
            .{ .name = "--extra", .summary = "with --catalogue: every extra not archived too" },
            .{ .name = "--full-catalogue", .summary = "tick catalogue entries in a checklist" },
            .{ .name = "--file", .value = .text, .summary = "which file of the repository" },
            .{ .name = "--revision", .value = .text, .summary = "a branch, tag, or commit" },
            .{ .name = "--role", .value = .{ .choice = names(model.Role) }, .summary = "the file's role" },
            .{ .name = "--register", .value = .text, .summary = "record the pull as a registry entry" },
            .{ .name = "--profile", .value = .{ .choice = names(config.Profile) }, .summary = "with --register: force a profile" },
            .{ .name = "--force", .summary = "replace a file with other content" },
            json,
        } },
        .{ .name = "inspect", .summary = "judge a remote file before the download", .positionals = &.{.repo}, .flags = &.{
            .{ .name = "--file", .value = .text, .summary = "which file of the repository" },
            .{ .name = "--revision", .value = .text, .summary = "a branch, tag, or commit" },
            .{ .name = "--metadata", .summary = "every metadata key and value" },
            .{ .name = "--tensors", .summary = "every tensor: encoding, shape, offset" },
            .{ .name = "--tensor", .value = .text, .summary = "one tensor and its first values (one row read)" },
            .{ .name = "--against", .value = .text, .summary = "compare with an index name, Hub URL, or file" },
            .{ .name = "--layout", .summary = "the block templates and their schedule" },
            .{ .name = "--context", .value = .text, .summary = "memory at these context lengths (n,…|max)" },
            .{ .name = "--pull", .summary = "fetch the judged files when they run" },
            .{ .name = "--with", .value = .roles, .summary = "with --pull: also fetch these companions" },
            .{ .name = "--all", .summary = "with --pull: every companion the entry names" },
            .{ .name = "--variants", .summary = "with --pull --all: every draft variant" },
            .{ .name = "--role", .value = .{ .choice = names(model.Role) }, .summary = "with --pull: the file's role" },
            .{ .name = "--register", .value = .text, .summary = "with --pull: record it as a registry entry" },
            .{ .name = "--profile", .value = .{ .choice = names(config.Profile) }, .summary = "with --register: force a profile" },
            .{ .name = "--force", .summary = "with --pull: replace a file with other content" },
            json,
        } },
        .{ .name = "rm", .summary = "delete a model's files", .positionals = &.{.present}, .flags = &.{
            .{ .name = "--with", .value = .roles, .summary = "also delete these companions" },
            .{ .name = "--all", .summary = "every companion the entry names" },
            json,
        } },
        .{ .name = "adopt", .summary = "verify a file placed by hand and write its sidecar", .positionals = &.{.file}, .flags = &.{
            .{ .name = "--force", .summary = "replace a sidecar already there" },
            json,
        } },
    } },
    .{ .name = "decide", .summary = "typed questions about states, by Laya", .actions = &.{.{ .flags = &.{
        .{ .name = "--request", .value = .file, .summary = "a Jev request file, - for stdin" },
        .{ .name = "--questions", .value = .file, .summary = "the questions object alone" },
        .{ .name = "--state", .value = .text, .repeat = true, .summary = "a state as text" },
        .{ .name = "--state-file", .value = .file, .repeat = true, .summary = "a state read from a file" },
        .{ .name = "--choice", .value = .text, .repeat = true, .summary = "an inline choice question" },
        .{ .name = "--option", .value = .text, .repeat = true, .summary = "a choice option, key[=description]" },
        .{ .name = "--score", .value = .text, .repeat = true, .summary = "an inline score question" },
        .{ .name = "--level", .value = .text, .repeat = true, .summary = "a score level, 0 first" },
        .{ .name = "--noul", .value = .text, .repeat = true, .summary = "an inline yes/no question" },
        .{ .name = "--id", .value = .text, .repeat = true, .summary = "names the question before it" },
        .{ .name = "--model", .value = .dir, .summary = "the checkpoint directory" },
        .{ .name = "--truncate", .value = .{ .choice = &.{ "head", "tail" } }, .summary = "the end of a long state cut" },
        backend,
        .{ .name = "--uncalibrated", .summary = "no temperature" },
        .{ .name = "--explain", .summary = "the sequences, budgets, and logits" },
        json,
    } }} },
    .{ .name = "embed", .summary = "text, images, audio into vectors, by an embedding model", .actions = &.{.{ .flags = &.{
        .{ .name = "--input-file", .value = .file, .repeat = true, .summary = "one JSON input per line, - for stdin" },
        .{ .name = "--image", .value = .file, .repeat = true, .summary = "an image as one input" },
        .{ .name = "--image-tokens", .value = .{ .choice = &.{ "70", "140", "280", "560", "1120" } }, .summary = "soft tokens per image" },
        .{ .name = "--audio", .value = .file, .repeat = true, .summary = "a clip as one input" },
        .{ .name = "--task", .value = .{ .choice = names(@import("app").embedding.request.Task) }, .summary = "the prefix for a use" },
        .{ .name = "--title", .value = .text, .summary = "a document's title" },
        .{ .name = "--dimensions", .value = .{ .choice = &.{ "768", "512", "256", "128" } }, .summary = "the vector's width" },
        .{ .name = "--truncate", .summary = "cut a long input instead of refusing it" },
        .{ .name = "--model", .value = .text, .summary = "an embedding entry or GGUF file" },
        backend,
        json,
    } }} },
    .{ .name = "transcribe", .summary = "speech to text, by Nemotron 3.5 ASR or Cohere Transcribe", .actions = &.{.{ .positionals = &.{.file}, .flags = &.{
        .{ .name = "--stream", .summary = "80 ms pieces, partials as they change" },
        .{ .name = "--lookahead", .value = .{ .choice = &.{ "0", "3", "6", "13" } }, .summary = "rows of 80 ms the encoder waits for" },
        .{ .name = "--beam", .value = .{ .choice = &.{ "1", "2", "4", "8" } }, .summary = "RNN-T beam width (1 greedy, up to 8)" },
        .{ .name = "--language", .value = .text, .summary = "a locale, auto, or a list (ar,en-US,auto)" },
        .{ .name = "--clean", .summary = "Cohere Transcribe: no fillers or repetitions" },
        .{ .name = "--model", .value = .file, .summary = "a transcription model's name or path" },
        .{ .name = "--format", .value = .{ .choice = &.{ "text", "json", "srt", "vtt" } }, .summary = "the transcript, JSON, or subtitles" },
        .{ .name = "--segments", .summary = "the segments with their times" },
        backend,
        json,
    } }} },
    .{ .name = "speak", .summary = "text into a WAV of speech, by Qwen3-TTS", .actions = &.{.{ .flags = &.{
        .{ .name = "--output", .short = "-o", .value = .file, .summary = "the WAV to write" },
        .{ .name = "--voice", .value = .voice, .summary = "a speaker, or a saved voice on a Base" },
        .{ .name = "--language", .value = .{ .choice = &.{ "auto", "english", "chinese", "german", "spanish", "french", "italian", "portuguese", "russian", "japanese", "korean" } }, .summary = "the language, or auto" },
        .{ .name = "--instruct", .value = .text, .summary = "how to say it, or VoiceDesign's voice" },
        .{ .name = "--model", .value = .dir, .summary = "the speech model name or path" },
        .{ .name = "--seed", .value = .number, .summary = "the sampler's seed" },
        backend,
    } }} },
    .{ .name = "voice", .summary = "save a clip as a voice for cloning speech models", .actions = &.{
        .{ .name = "add", .summary = "save a clip under a name", .positionals = &.{ .text, .file }, .flags = &.{
            .{ .name = "--text", .value = .text, .summary = "what the clip says" },
            json,
        } },
        .{ .name = "list", .summary = "every saved voice", .flags = &.{json} },
        .{ .name = "rm", .summary = "delete a saved voice", .positionals = &.{.saved_voice}, .flags = &.{json} },
    } },
    .{ .name = "serve", .summary = "the nuclis API over HTTP", .actions = &.{.{ .flags = &.{
        .{ .name = "--host", .value = .text, .summary = "the address to listen on" },
        .{ .name = "--port", .value = .number, .summary = "default serve.port, 9000" },
        .{ .name = "--model", .value = .served, .repeat = true, .summary = "a model opened at start, any kind" },
        .{ .name = "--pin", .value = .served, .repeat = true, .summary = "opened at start, never closed for room" },
        .{ .name = "--memory", .value = .number, .summary = "GiB every open model may hold together" },
        backend,
        .{ .name = "--timeout", .value = .number, .summary = "seconds a request may wait for the GPU" },
        .{ .name = "--web-url", .value = .text, .summary = "hosted web tools against this service" },
        .{ .name = "--no-web", .summary = "hosted web tools off, whatever the file says" },
        .{ .name = "--quiet", .summary = "no line per request" },
    } }} },
    .{ .name = "config", .summary = "show the settings, or set a key of the config file", .actions = &.{
        .{ .name = "show", .summary = "every key's value and its source", .flags = &.{json} },
        .{ .name = "set", .summary = "change one key", .positionals = &.{ .config_key, .config_value } },
    } },
    .{ .name = "completion", .summary = "the shell completion script", .actions = &.{.{ .positionals = &.{.{ .choice = names(Shell) }} }} },
    .{ .name = "help", .summary = "show help for a command", .actions = &.{.{ .positionals = &.{.{ .choice = names(help.Topic) }} }} },
};

const globals = [_]Flag{
    .{ .name = "--help", .short = "-h", .summary = "the overview, or a command's page" },
    .{ .name = "--version", .summary = "the version of this binary" },
};

pub fn find(name: []const u8) ?*const Command {
    for (&commands) |*c| if (std.mem.eql(u8, c.name, name)) return c;
    return null;
}

// ----- where the cursor is -----

/// What the last word completes to.
pub const Target = union(enum) {
    none,
    commands,
    /// A command's actions, and the default action's flags when it has one.
    actions: *const Command,
    /// The action's flags, less the ones in `used` (the words so far).
    flags: struct { action: *const Action, used: []const []const u8 },
    /// A value; `key` is the `config set` key a `config_value` belongs to.
    value: struct { kind: Value, key: []const u8 = "" },
};

/// `words` as the shell passed them: every word after `nuclis`, the last
/// one being completed.
pub fn resolve(words: []const []const u8) Target {
    if (words.len == 0) return .commands;
    const done = words[0 .. words.len - 1];
    const current = words[words.len - 1];
    if (done.len == 0) return .commands;
    const command = find(done[0]) orelse return .none;
    if (done.len == 1 and command.actions.len > 1) return .{ .actions = command };
    var action = &command.actions[0];
    var i: usize = 1;
    if (command.named()) {
        action = for (command.actions) |*a| {
            if (std.mem.eql(u8, a.name, done[1])) break a;
        } else return .none;
        i = 2;
    } else if (command.actions.len > 1) {
        for (command.actions[1..]) |*a| if (std.mem.eql(u8, a.name, done[1])) {
            action = a;
            i = 2;
        };
    }
    const start = i;
    var positional: usize = 0;
    var last_positional: []const u8 = "";
    while (i < done.len) : (i += 1) {
        const word = done[i];
        if (action.flag(word)) |f| {
            if (f.value == .none) continue;
            if (i + 1 == done.len) {
                // The word being completed is this flag's value, unless the
                // value is optional and a flag is being typed instead.
                if (!(f.optional and std.mem.startsWith(u8, current, "-"))) return .{ .value = .{ .kind = f.value } };
            } else if (!(f.optional and std.mem.startsWith(u8, done[i + 1], "-"))) i += 1;
        } else if (!std.mem.startsWith(u8, word, "-")) {
            positional += 1;
            last_positional = word;
        }
    }
    if (!std.mem.startsWith(u8, current, "-") and positional < action.positionals.len)
        return .{ .value = .{ .kind = action.positionals[positional], .key = last_positional } };
    return .{ .flags = .{ .action = action, .used = done[start..] } };
}

// ----- what it completes to -----

pub const Candidate = struct { text: []const u8, description: []const u8 = "" };

/// The user's state a value may need, read by `gather`; empty in a test
/// that does not name it.
pub const State = struct {
    /// Registry entries, then catalogue names.
    models: []const Candidate = &.{},
    served: []const Candidate = &.{},
    /// Catalogue and registry names whose files are present.
    present: []const Candidate = &.{},
    /// The registry's names alone, for `models.<name>.` keys.
    registry: []const []const u8 = &.{},
    /// Newest first.
    sessions: []const Candidate = &.{},
    /// Saved voices, by name.
    voices: []const Candidate = &.{},
    /// Saved adapters, as paths relative to `<root>/loras`, sorted.
    loras: []const Candidate = &.{},
};

pub const Answer = union(enum) {
    lines: []const Candidate,
    /// Hand the word to the shell's path completion.
    file,
    dir,
};

/// The candidates for `target` that start with `current`, at most
/// `max_candidates`. Slices borrow the table, `state`, and `arena`.
pub fn candidates(arena: Allocator, target: Target, current: []const u8, state: State) !Answer {
    var list: std.ArrayList(Candidate) = .empty;
    switch (target) {
        .none => {},
        .commands => {
            for (&commands) |*c| try list.append(arena, .{ .text = c.name, .description = c.summary });
            for (&globals) |*f| try list.append(arena, .{ .text = f.name, .description = f.summary });
        },
        .actions => |command| {
            for (command.actions) |*a| if (a.name.len > 0) try list.append(arena, .{ .text = a.name, .description = a.summary });
            if (!command.named()) try appendFlags(arena, &list, &command.actions[0], &.{});
        },
        .flags => |f| try appendFlags(arena, &list, f.action, f.used),
        .value => |v| switch (v.kind) {
            .none, .text, .number => {},
            .file => return .file,
            .dir => return .dir,
            .choice => |choices| for (choices) |c| try list.append(arena, .{ .text = c }),
            .described => |choices| try list.appendSlice(arena, choices),
            .model, .repo => {
                // A path is the shell's to complete; `owner/repo` has no
                // local list to offer.
                if (v.kind == .model and isPathLike(current)) return .file;
                try list.appendSlice(arena, state.models);
            },
            .served => {
                // A checkpoint directory or a GGUF file: file completion
                // offers both.
                if (isPathLike(current)) return .file;
                try list.appendSlice(arena, state.served);
            },
            .lora => {
                // Saved adapters are named relative to `<root>/loras`, so a
                // `/` alone is not a path: only a word no saved one extends.
                if (std.mem.startsWith(u8, current, ".") or std.mem.startsWith(u8, current, "/") or std.mem.startsWith(u8, current, "~")) return .file;
                const saved = for (state.loras) |c| {
                    if (std.mem.startsWith(u8, c.text, current)) break true;
                } else false;
                if (!saved and std.mem.indexOfScalar(u8, current, '/') != null) return .file;
                try list.appendSlice(arena, state.loras);
            },
            .present => try list.appendSlice(arena, state.present),
            .session => try list.appendSlice(arena, state.sessions),
            .voice => {
                // Both CustomVoice sizes name the same speakers: each once.
                for (catalog.artifacts) |e| for (e.traits.speakers) |speaker| {
                    const seen = for (list.items) |c| {
                        if (std.mem.eql(u8, c.text, speaker)) break true;
                    } else false;
                    if (!seen) try list.append(arena, .{ .text = speaker, .description = "CustomVoice speaker" });
                };
                try list.appendSlice(arena, state.voices);
            },
            .saved_voice => try list.appendSlice(arena, state.voices),
            .config_key => {
                for (config.global_keys) |k| try list.append(arena, .{ .text = k.path, .description = keyDescription(k.path) });
                if (std.mem.startsWith(u8, current, "models.")) {
                    const after = current["models.".len..];
                    if (std.mem.indexOfScalar(u8, after, '.')) |dot| {
                        const name = after[0..dot];
                        for (config.entry_keys) |k| {
                            try list.append(arena, .{
                                .text = try arena.print("models.{s}.{s}", .{ name, k.path }),
                                .description = keyDescription(k.path),
                            });
                        }
                    } else {
                        for (state.registry) |name| {
                            try list.append(arena, .{
                                .text = try arena.print("models.{s}.", .{name}),
                                .description = "Per-model overrides for registry entry",
                            });
                        }
                        for (&catalog.artifacts) |*e| {
                            if (contains(state.registry, e.name)) continue;
                            try list.append(arena, .{
                                .text = try arena.print("models.{s}.", .{e.name}),
                                .description = try arena.print("Per-model overrides ({s})", .{servedKind(e.kind)}),
                            });
                        }
                    }
                } else {
                    try list.append(arena, .{ .text = "models.", .description = "Per-model overrides (models.<name>.<key>)" });
                }
            },
            .config_value => {
                if (configValueNeedsFile(v.key, current)) return .file;
                try appendConfigValueCandidates(arena, &list, v.key, state);
            },
            .roles => {
                // Complete the item after the last comma, keeping the ones
                // already typed.
                const cut = if (std.mem.lastIndexOfScalar(u8, current, ',')) |c| c + 1 else 0;
                const typed = current[0..cut];
                for (names(model.Role)) |role| {
                    if (std.mem.eql(u8, role, "main") or std.mem.eql(u8, role, "support") or std.mem.eql(u8, role, "codec")) continue;
                    if (listed(typed, role)) continue;
                    try list.append(arena, .{ .text = try std.mem.concat(arena, u8, &.{ typed, role }) });
                    if (std.mem.eql(u8, role, "draft")) for (draft_variants) |variant| try list.append(arena, .{ .text = try std.mem.concat(arena, u8, &.{ typed, "draft=", variant }) });
                }
            },
        },
    }
    var kept: std.ArrayList(Candidate) = .empty;
    for (list.items) |c| {
        if (!std.mem.startsWith(u8, c.text, current)) continue;
        if (kept.items.len == max_candidates) break;
        try kept.append(arena, c);
    }
    return .{ .lines = kept.items };
}

fn appendFlags(arena: Allocator, list: *std.ArrayList(Candidate), action: *const Action, used: []const []const u8) !void {
    for (action.flags) |*f| {
        if (!f.repeat and (contains(used, f.name) or (f.short != null and contains(used, f.short.?)))) continue;
        try list.append(arena, .{ .text = f.name, .description = f.summary });
    }
}

fn contains(words: []const []const u8, word: []const u8) bool {
    for (words) |w| if (std.mem.eql(u8, w, word)) return true;
    return false;
}

fn listed(typed: []const u8, role: []const u8) bool {
    var it = std.mem.splitScalar(u8, typed, ',');
    while (it.next()) |item| if (std.mem.eql(u8, item, role)) return true;
    return false;
}

fn isPathLike(word: []const u8) bool {
    return std.mem.indexOfScalar(u8, word, '/') != null or std.mem.startsWith(u8, word, ".") or std.mem.startsWith(u8, word, "~");
}

/// Short meaningful description for every `config set` key (global or `models.<name>.`).
fn keyDescription(path: []const u8) []const u8 {
    const table = [_]struct { key: []const u8, desc: []const u8 }{
        // Engine
        .{ .key = "engine.model", .desc = "Default chat model" },
        .{ .key = "engine.backend", .desc = "Compute backend (metal or cpu)" },
        .{ .key = "engine.ctx_size", .desc = "Context window in tokens (e.g. 64k, 256k, 512k)" },
        .{ .key = "engine.kv_precision", .desc = "Attention KV cache precision (f16, fp8_e4m3, q8_0, f32)" },
        .{ .key = "engine.kv_paging.mode", .desc = "Paged KV mode (off, ssd, memory)" },
        .{ .key = "engine.kv_paging.cache_mb", .desc = "Paged KV GPU LRU pool size in MiB" },
        .{ .key = "engine.kv_paging.read_target", .desc = "Target NVMe misses per layer per step" },
        .{ .key = "engine.kv_paging.index_overlay", .desc = "Optional Qwen4 indexer overlay (.safetensors)" },
        .{ .key = "engine.kv_paging.layer_grouped_prefill", .desc = "Stream long prompts one layer group at a time" },
        // Generation
        .{ .key = "generation.max_tokens", .desc = "Maximum output tokens per completion" },
        .{ .key = "generation.think", .desc = "Default reasoning effort for generate" },
        .{ .key = "generation.speculative", .desc = "Speculative decoding with the model's drafter" },
        .{ .key = "generation.draft", .desc = "Catalogue model draft variant (e.g. dspark)" },
        .{ .key = "generation.draft_length", .desc = "Draft tokens proposed per verify step" },
        .{ .key = "generation.draft_max_depth", .desc = "Context depth where drafting stops (0 never)" },
        .{ .key = "generation.image_max_tokens", .desc = "Maximum visual tokens per image (auto or count)" },
        .{ .key = "generation.sampling.temperature", .desc = "Sampling temperature (0 is greedy)" },
        .{ .key = "generation.sampling.top_k", .desc = "Keep top-K token candidates (0 disables)" },
        .{ .key = "generation.sampling.top_p", .desc = "Nucleus probability mass cutoff" },
        .{ .key = "generation.sampling.min_p", .desc = "Minimum token probability relative to top logit" },
        .{ .key = "generation.sampling.presence_penalty", .desc = "Flat penalty on tokens already seen" },
        .{ .key = "generation.sampling.repetition_penalty", .desc = "Multiplicative penalty on repeated tokens" },
        // Agent
        .{ .key = "agent.think", .desc = "Default reasoning effort for nuclis agent" },
        .{ .key = "agent.fold_thinking", .desc = "Fold reasoning blocks after each answer" },
        .{ .key = "agent.theme", .desc = "Terminal color palette" },
        .{ .key = "agent.instructions", .desc = "Project instructions file (auto, off, or path)" },
        .{ .key = "agent.skills", .desc = "Skill discovery (auto, global, project, off, or path)" },
        .{ .key = "agent.skills_ignore", .desc = "Skill names excluded from discovery (comma-separated)" },
        .{ .key = "agent.thinking_budget", .desc = "Max reasoning tokens at low effort (0 uncapped)" },
        .{ .key = "agent.max_steps", .desc = "Max tool/model steps per agent turn" },
        .{ .key = "agent.bash_timeout", .desc = "Max seconds per bash command (1..900)" },
        .{ .key = "agent.sandbox", .desc = "Safe Auto OS bash sandbox (auto or off)" },
        .{ .key = "agent.web", .desc = "Enable opt-in web tools via web.url" },
        // Per-kind model defaults
        .{ .key = "decide.model", .desc = "Default decision model for nuclis decide" },
        .{ .key = "embed.model", .desc = "Default embedding model for nuclis embed" },
        .{ .key = "speech.model", .desc = "Default speech model for nuclis speak" },
        .{ .key = "speech.voice", .desc = "Default speaker or saved voice for speech" },
        .{ .key = "transcribe.model", .desc = "Default transcription model for nuclis transcribe" },
        // Server
        .{ .key = "serve.host", .desc = "Address nuclis serve binds to" },
        .{ .key = "serve.port", .desc = "TCP port nuclis serve listens on" },
        .{ .key = "serve.log", .desc = "Print one request summary line per call" },
        .{ .key = "serve.request_log", .desc = "Write daily JSONL request logs under logs/" },
        .{ .key = "serve.timeout", .desc = "Seconds a request may wait for the GPU" },
        .{ .key = "serve.memory_bytes", .desc = "Memory budget for open models (e.g. 24g, null auto)" },
        .{ .key = "serve.web", .desc = "Allow hosted web tools on nuclis serve" },
        .{ .key = "serve.pin", .desc = "Models kept open permanently in nuclis serve" },
        .{ .key = "serve.transcription_bytes", .desc = "Max audio upload size for /v1/audio/transcriptions" },
        // Web & cache
        .{ .key = "web.url", .desc = "HTTPS search gateway URL for opt-in web tools" },
        .{ .key = "cache.memory_bytes", .desc = "In-memory prefix cache budget (e.g. 4g, 0 off)" },
        .{ .key = "cache.disk_bytes", .desc = "On-disk prefix cache budget (e.g. 8g, 0 off)" },
        // Per-model entry keys
        .{ .key = "kind", .desc = "Model kind (generation, decision, embedding, speech, transcription)" },
        .{ .key = "path", .desc = "Local model file or checkpoint directory path" },
        .{ .key = "repo", .desc = "Hugging Face repository (owner/repo)" },
        .{ .key = "file", .desc = "Main model filename in repo" },
        .{ .key = "revision", .desc = "Pinned Hub commit, tag, or branch" },
        .{ .key = "mmproj", .desc = "Companion vision/audio projector filename or path" },
        .{ .key = "draft", .desc = "Companion draft model filename or path" },
        .{ .key = "profile", .desc = "Force prompt profile for this model" },
        .{ .key = "ctx_size", .desc = "Context window override in tokens (e.g. 64k, 256k, 512k)" },
        .{ .key = "kv_paging.mode", .desc = "Paged KV mode override (off, ssd, memory)" },
        .{ .key = "kv_paging.cache_mb", .desc = "Paged KV GPU LRU pool size override in MiB" },
        .{ .key = "kv_paging.read_target", .desc = "Paged KV target misses per layer per step" },
        .{ .key = "kv_paging.index_overlay", .desc = "Optional Qwen4 indexer overlay (.safetensors)" },
        .{ .key = "kv_paging.layer_grouped_prefill", .desc = "Stream long prompts one layer group at a time" },
        .{ .key = "loras", .desc = "Default LoRA adapters (path[:scale],...)" },
    };
    for (table) |row| if (std.mem.eql(u8, row.key, path)) return row.desc;
    return "";
}

fn configLeaf(key: []const u8) []const u8 {
    if (std.mem.startsWith(u8, key, "models.")) {
        const rest = key["models.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return "";
        return rest[dot + 1 ..];
    }
    return key;
}

fn configModelKind(key: []const u8) ?catalog.ModelKind {
    if (std.mem.eql(u8, key, "engine.model")) return .generation;
    if (std.mem.eql(u8, key, "decide.model")) return .decision;
    if (std.mem.eql(u8, key, "embed.model")) return .embedding;
    if (std.mem.eql(u8, key, "speech.model")) return .speech;
    if (std.mem.eql(u8, key, "transcribe.model")) return .transcription;
    return null;
}

fn configValueNeedsFile(key: []const u8, current: []const u8) bool {
    const leaf = configLeaf(key);
    const is_file_key = std.mem.eql(u8, leaf, "engine.kv_paging.index_overlay") or
        std.mem.eql(u8, leaf, "kv_paging.index_overlay") or
        std.mem.eql(u8, leaf, "path") or
        std.mem.eql(u8, leaf, "mmproj") or
        std.mem.eql(u8, leaf, "draft");
    if (!is_file_key) return false;
    return !std.mem.startsWith(u8, "null", current) or current.len == 0;
}

fn keyAcceptsNull(key: []const u8) bool {
    if (std.mem.startsWith(u8, key, "models.")) return true;
    return contains(valueChoices(key), "null");
}

fn appendWithOptionalReset(arena: Allocator, list: *std.ArrayList(Candidate), key: []const u8, choices: []const Candidate) !void {
    try list.appendSlice(arena, choices);
    if (!keyAcceptsNull(key)) return;
    for (choices) |c| if (std.mem.eql(u8, c.text, "null")) return;
    try list.append(arena, .{ .text = "null", .description = "Clear override and use default" });
}

fn appendConfigValueCandidates(arena: Allocator, list: *std.ArrayList(Candidate), key: []const u8, state: State) !void {
    const leaf = configLeaf(key);
    if (configModelKind(key) != null) {
        try list.appendSlice(arena, state.models);
        if (keyAcceptsNull(key)) try list.append(arena, .{ .text = "null", .description = "Reset to catalogue default" });
        return;
    }
    if (std.mem.eql(u8, key, "speech.voice")) {
        for (catalog.artifacts) |e| for (e.traits.speakers) |speaker| {
            const seen = for (list.items) |c| {
                if (std.mem.eql(u8, c.text, speaker)) break true;
            } else false;
            if (!seen) try list.append(arena, .{ .text = speaker, .description = "CustomVoice speaker" });
        };
        try list.appendSlice(arena, state.voices);
        return;
    }
    if (std.mem.eql(u8, key, "serve.pin")) {
        try list.appendSlice(arena, state.served);
        return;
    }
    if (std.mem.eql(u8, leaf, "loras")) {
        try list.appendSlice(arena, state.loras);
        try list.append(arena, .{ .text = "null", .description = "Clear LoRA adapters" });
        return;
    }
    if (std.mem.eql(u8, leaf, "generation.draft")) {
        for (draft_variants) |v| try list.append(arena, .{ .text = v, .description = "Catalogue draft variant" });
        try list.append(arena, .{ .text = "null", .description = "Use model's default draft source" });
        return;
    }
    if (std.mem.eql(u8, leaf, "engine.ctx_size") or std.mem.eql(u8, leaf, "ctx_size"))
        return appendWithOptionalReset(arena, list, key, &ctx_size_choices);
    if (std.mem.eql(u8, leaf, "engine.kv_precision"))
        return appendWithOptionalReset(arena, list, key, &kv_precision_choices);
    if (std.mem.eql(u8, leaf, "engine.kv_paging.mode") or std.mem.eql(u8, leaf, "kv_paging.mode"))
        return appendWithOptionalReset(arena, list, key, &kv_paging_mode_choices);
    if (std.mem.eql(u8, leaf, "engine.kv_paging.cache_mb") or std.mem.eql(u8, leaf, "kv_paging.cache_mb"))
        return appendWithOptionalReset(arena, list, key, &kv_cache_mb_choices);
    if (std.mem.eql(u8, leaf, "engine.kv_paging.read_target") or std.mem.eql(u8, leaf, "kv_paging.read_target"))
        return appendWithOptionalReset(arena, list, key, &kv_read_target_choices);
    if (std.mem.eql(u8, leaf, "engine.backend"))
        return appendWithOptionalReset(arena, list, key, &backend_choices);
    if (std.mem.eql(u8, leaf, "generation.think") or std.mem.eql(u8, leaf, "agent.think"))
        return appendWithOptionalReset(arena, list, key, &think_choices);
    if (std.mem.eql(u8, leaf, "generation.max_tokens"))
        return appendWithOptionalReset(arena, list, key, &max_tokens_choices);
    if (std.mem.eql(u8, leaf, "agent.thinking_budget"))
        return appendWithOptionalReset(arena, list, key, &thinking_budget_choices);
    if (std.mem.eql(u8, leaf, "agent.max_steps"))
        return appendWithOptionalReset(arena, list, key, &max_steps_choices);
    if (std.mem.eql(u8, leaf, "agent.bash_timeout"))
        return appendWithOptionalReset(arena, list, key, &bash_timeout_choices);
    if (std.mem.eql(u8, leaf, "agent.sandbox")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "auto", .description = "OS-enforced Safe Auto bash sandbox (default)" },
            .{ .text = "off", .description = "Disable OS bash sandbox (for disposable VMs)" },
        });
    }
    if (std.mem.eql(u8, leaf, "generation.draft_length"))
        return appendWithOptionalReset(arena, list, key, &draft_length_choices);
    if (std.mem.eql(u8, leaf, "generation.draft_max_depth"))
        return appendWithOptionalReset(arena, list, key, &draft_max_depth_choices);
    if (std.mem.eql(u8, leaf, "generation.image_max_tokens"))
        return appendWithOptionalReset(arena, list, key, &image_max_tokens_choices);
    if (std.mem.eql(u8, leaf, "profile"))
        return appendWithOptionalReset(arena, list, key, &profile_choices);
    if (std.mem.eql(u8, leaf, "agent.instructions")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "auto", .description = "Read AGENTS.md, then CLAUDE.md (default)" },
            .{ .text = "off", .description = "Do not load project instructions" },
        });
    }
    if (std.mem.eql(u8, leaf, "agent.skills")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "auto", .description = "Read .agents/skills then ~/.agents/skills (default)" },
            .{ .text = "global", .description = "Read ~/.agents/skills only" },
            .{ .text = "project", .description = "Read .agents/skills in the workspace only" },
            .{ .text = "off", .description = "Do not load skills" },
        });
    }
    if (std.mem.eql(u8, leaf, "agent.theme")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "gruvbox-dark", .description = "Default terminal palette" },
        });
    }
    if (std.mem.eql(u8, leaf, "cache.memory_bytes")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "0", .description = "Disable in-memory prefix cache" },
            .{ .text = "2g", .description = "2 GiB in-memory prefix cache" },
            .{ .text = "4g", .description = "4 GiB in-memory prefix cache (default)" },
            .{ .text = "8g", .description = "8 GiB in-memory prefix cache" },
            .{ .text = "16g", .description = "16 GiB in-memory prefix cache" },
        });
    }
    if (std.mem.eql(u8, leaf, "cache.disk_bytes")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "0", .description = "Disable on-disk prefix cache" },
            .{ .text = "4g", .description = "4 GiB on-disk prefix cache" },
            .{ .text = "8g", .description = "8 GiB on-disk prefix cache (default)" },
            .{ .text = "16g", .description = "16 GiB on-disk prefix cache" },
            .{ .text = "32g", .description = "32 GiB on-disk prefix cache" },
        });
    }
    if (std.mem.eql(u8, leaf, "serve.memory_bytes")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "null", .description = "Auto: RAM minus 1/3, max 16 GiB kept back (default)" },
            .{ .text = "16g", .description = "Cap open models at 16 GiB" },
            .{ .text = "24g", .description = "Cap open models at 24 GiB" },
            .{ .text = "32g", .description = "Cap open models at 32 GiB" },
            .{ .text = "40g", .description = "Cap open models at 40 GiB" },
        });
    }
    if (std.mem.eql(u8, leaf, "serve.transcription_bytes")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "64m", .description = "64 MiB max audio upload" },
            .{ .text = "128m", .description = "128 MiB max audio upload" },
            .{ .text = "256m", .description = "256 MiB max audio upload (default)" },
            .{ .text = "512m", .description = "512 MiB max audio upload" },
        });
    }
    if (std.mem.eql(u8, leaf, "serve.host")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "127.0.0.1", .description = "Loopback only (default)" },
            .{ .text = "localhost", .description = "Loopback hostname" },
            .{ .text = "0.0.0.0", .description = "All interfaces (no authentication)" },
        });
    }
    if (std.mem.eql(u8, leaf, "serve.port")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "9000", .description = "Default nuclis API port" },
            .{ .text = "8080", .description = "Alternate HTTP port" },
        });
    }
    if (std.mem.eql(u8, leaf, "serve.timeout")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "60", .description = "1 minute queue timeout" },
            .{ .text = "300", .description = "5 minute queue timeout (default)" },
            .{ .text = "600", .description = "10 minute queue timeout" },
        });
    }
    if (std.mem.eql(u8, leaf, "generation.sampling.temperature")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "0", .description = "Greedy (deterministic)" },
            .{ .text = "0.6", .description = "Focused sampling" },
            .{ .text = "0.7", .description = "Balanced sampling" },
            .{ .text = "1.0", .description = "Creative / thinking default" },
        });
    }
    if (std.mem.eql(u8, leaf, "generation.sampling.top_k")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "0", .description = "Disable top-K filtering" },
            .{ .text = "20", .description = "Keep top 20 tokens" },
            .{ .text = "40", .description = "Keep top 40 tokens" },
            .{ .text = "64", .description = "Keep top 64 tokens" },
        });
    }
    if (std.mem.eql(u8, leaf, "generation.sampling.top_p")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "0.8", .description = "80% probability mass" },
            .{ .text = "0.9", .description = "90% probability mass" },
            .{ .text = "0.95", .description = "95% probability mass" },
            .{ .text = "1.0", .description = "Disable nucleus filtering" },
        });
    }
    if (std.mem.eql(u8, leaf, "generation.sampling.min_p")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "0", .description = "Disable min-P filtering" },
            .{ .text = "0.05", .description = "5% of top token probability" },
            .{ .text = "0.1", .description = "10% of top token probability" },
        });
    }
    if (std.mem.eql(u8, leaf, "generation.sampling.presence_penalty")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "0", .description = "No presence penalty" },
            .{ .text = "0.5", .description = "Light presence penalty" },
            .{ .text = "1.0", .description = "Moderate presence penalty" },
            .{ .text = "1.5", .description = "Strong presence penalty" },
        });
    }
    if (std.mem.eql(u8, leaf, "generation.sampling.repetition_penalty")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "1.0", .description = "No repetition penalty" },
            .{ .text = "1.05", .description = "Light repetition penalty" },
            .{ .text = "1.1", .description = "Moderate repetition penalty" },
        });
    }
    if (std.mem.eql(u8, leaf, "kind")) {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "generation", .description = "Chat / language model" },
            .{ .text = "decision", .description = "Typed decision model (Laya)" },
            .{ .text = "embedding", .description = "Embedding model" },
            .{ .text = "speech", .description = "Text-to-speech model" },
            .{ .text = "transcription", .description = "Speech-to-text model" },
        });
    }
    const choices = valueChoices(key);
    if (choices.len == 2 and std.mem.eql(u8, choices[0], "true") and std.mem.eql(u8, choices[1], "false") or
        (choices.len == 3 and std.mem.eql(u8, choices[0], "true") and std.mem.eql(u8, choices[1], "false")))
    {
        return appendWithOptionalReset(arena, list, key, &.{
            .{ .text = "true", .description = "Enable" },
            .{ .text = "false", .description = "Disable" },
        });
    }
    for (choices) |c| {
        const desc: []const u8 = if (std.mem.eql(u8, c, "null")) "Clear override and use default" else "";
        try list.append(arena, .{ .text = c, .description = desc });
    }
    if (choices.len == 0 and keyAcceptsNull(key)) {
        try list.append(arena, .{ .text = "null", .description = "Clear override and use default" });
    }
}

/// The spelled-out values of a `config set` key, global or `models.<n>.`.
fn valueChoices(key: []const u8) []const []const u8 {
    var path = key;
    var keys: []const config.KeyInfo = config.global_keys;
    if (std.mem.startsWith(u8, key, "models.")) {
        const rest = key["models.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return &.{};
        path = rest[dot + 1 ..];
        keys = config.entry_keys;
    }
    for (keys) |k| if (std.mem.eql(u8, k.path, path)) return k.choices;
    return &.{};
}

// ----- the command -----

/// `nuclis __complete <words…>`: prints the answer. Never fails: a broken
/// configuration or an unreadable directory completes less, silently.
pub fn run(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, words: []const []const u8, out: *std.Io.Writer) void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const current = if (words.len > 0) words[words.len - 1] else "";
    const target = resolve(words);
    const state = gather(arena, io, environ, target, current);
    const answer = candidates(arena, target, current, state) catch return;
    write(out, answer) catch {};
}

/// The lines as the shims read them: `text<TAB>description`, control
/// characters in a description made spaces.
pub fn write(out: *std.Io.Writer, answer: Answer) !void {
    switch (answer) {
        .file => try out.writeAll(":file\n"),
        .dir => try out.writeAll(":dir\n"),
        .lines => |lines| for (lines) |c| {
            try out.writeAll(c.text);
            try out.writeByte('\t');
            for (c.description) |b| try out.writeByte(if (b < 0x20 or b == 0x7f) ' ' else b);
            try out.writeByte('\n');
        },
    }
}

/// Reads only what `target` needs; each part that fails is left empty.
fn gather(arena: Allocator, io: std.Io, environ: *const std.process.Environ.Map, target: Target, current: []const u8) State {
    const kind = switch (target) {
        .value => |v| v,
        else => return .{},
    };
    const model_kind: ?catalog.ModelKind = switch (kind.kind) {
        .model, .repo => .generation,
        .config_value => configModelKind(kind.key),
        else => null,
    };
    const wants_models = model_kind != null;
    const wants_served = kind.kind == .served or (kind.kind == .config_value and std.mem.eql(u8, kind.key, "serve.pin"));
    const wants_present = kind.kind == .present;
    const wants_registry = kind.kind == .config_key and std.mem.startsWith(u8, "models.", current[0..@min(current.len, "models.".len)]);
    const wants_voices = kind.kind == .voice or kind.kind == .saved_voice or (kind.kind == .config_value and std.mem.eql(u8, kind.key, "speech.voice"));
    const wants_loras = kind.kind == .lora or (kind.kind == .config_value and std.mem.eql(u8, configLeaf(kind.key), "loras"));
    if (!wants_models and !wants_served and !wants_present and !wants_registry and !wants_voices and !wants_loras and kind.kind != .session) return .{};
    const root = (paths.root(arena, environ.get("NUCLIS_HOME"), environ.get("HOME")) catch null) orelse return .{};
    var state: State = .{};
    if (kind.kind == .session) {
        state.sessions = sessions(arena, io, root) catch &.{};
        return state;
    }
    if (wants_loras) {
        state.loras = savedLoras(arena, io, root) catch &.{};
        return state;
    }
    if (wants_voices) {
        state.voices = savedVoices(arena, io, root) catch &.{};
        return state;
    }
    const registry = loadRegistry(arena, io, root);
    if (wants_registry) {
        var list: std.ArrayList([]const u8) = .empty;
        for (registry.entries) |named| list.append(arena, named.name) catch break;
        state.registry = list.items;
    }
    if (wants_models) state.models = modelsOfKind(arena, io, root, registry, model_kind.?) catch &.{};
    if (wants_served) state.served = served(arena, io, root, registry) catch &.{};
    if (kind.kind == .present) state.present = onDisk(arena, io, root, registry) catch &.{};
    return state;
}

fn savedVoices(arena: Allocator, io: std.Io, root: []const u8) ![]const Candidate {
    const store: voices.Store = .{ .io = io, .path = try paths.voicesPath(arena, root) };
    var list: std.ArrayList(Candidate) = .empty;
    for (try store.list(arena)) |v| try list.append(arena, .{ .text = v.name, .description = try arena.print("saved voice · {d:.1} s", .{v.seconds}) });
    return list.items;
}

/// Bytes of an adapter's start read for its architecture: its directory is
/// a few kilobytes, and a longer one is described by its size alone.
const lora_head_bytes = 64 * 1024;

/// The `*.gguf` files below `<root>/loras` (at most `paths.max_lora_depth`
/// levels and `max_candidates` files), as `/`-joined paths relative to it,
/// sorted, each described by its architecture and size.
fn savedLoras(arena: Allocator, io: std.Io, root: []const u8) ![]const Candidate {
    const base = try paths.lorasPath(arena, root);
    var dir = try std.Io.Dir.cwd().openDir(io, base, .{ .iterate = true });
    defer dir.close(io);
    var list: std.ArrayList(Candidate) = .empty;
    try walkLoras(arena, io, dir, "", 0, &list);
    std.mem.sort(Candidate, list.items, {}, struct {
        fn less(_: void, a: Candidate, b: Candidate) bool {
            return std.mem.lessThan(u8, a.text, b.text);
        }
    }.less);
    return list.items;
}

fn walkLoras(arena: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, depth: usize, list: *std.ArrayList(Candidate)) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (list.items.len == max_candidates) return;
        if (!paths.isListedLoraEntry(entry.name)) continue;
        const text = if (prefix.len == 0) try arena.dupe(u8, entry.name) else try std.mem.concat(arena, u8, &.{ prefix, "/", entry.name });
        switch (entry.kind) {
            .directory => {
                if (depth + 1 > paths.max_lora_depth) continue;
                var child = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                defer child.close(io);
                try walkLoras(arena, io, child, text, depth + 1, list);
            },
            .file, .sym_link => {
                if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;
                try list.append(arena, .{ .text = text, .description = loraDescription(arena, io, dir, entry.name) });
            },
            else => {},
        }
    }
}

/// "qwen4exp · 107.3 MB", the size alone when the header does not say, or
/// nothing when the file cannot be read.
fn loraDescription(arena: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) []const u8 {
    const file = dir.openFile(io, name, .{}) catch return "";
    defer file.close(io);
    const size = (file.stat(io) catch return "").size;
    const megabytes = @as(f64, @floatFromInt(size)) / 1e6;
    const sized = arena.print("{d:.1} MB", .{megabytes}) catch return "";
    const head = arena.alloc(u8, @intCast(@min(size, lora_head_bytes))) catch return sized;
    const got = file.readPositionalAll(io, head, 0) catch return sized;
    var reader: std.Io.Reader = .fixed(head[0..got]);
    const doc = inference.gguf.parse(arena, &reader, size, .{}) catch return sized;
    const arch = doc.string("general.architecture") orelse return sized;
    return arena.print("{s} · {s}", .{ arch, sized }) catch sized;
}

fn loadRegistry(arena: Allocator, io: std.Io, root: []const u8) config.Models {
    const path = paths.configPath(arena, root) catch return .{};
    var diag: config.Diagnostic = .{};
    // The arena owns the loaded file; it is never deinitialized on its own.
    const loaded = config.load(arena, io, .cwd(), path, &diag) catch return .{};
    return loaded.config.models;
}

/// Registry entries (where each lives), then the catalogue's names of `kind`
/// not shadowed by one (architecture, quantization, local status).
fn modelsOfKind(arena: Allocator, io: std.Io, root: []const u8, registry: config.Models, kind: catalog.ModelKind) ![]const Candidate {
    var list: std.ArrayList(Candidate) = .empty;
    for (registry.entries) |named| {
        if ((named.entry.kind orelse .generation) != kind) continue;
        const where = (try located(arena, named.entry)) orelse continue;
        try list.append(arena, .{ .text = named.name, .description = where });
    }
    const dir = try model.modelsDir(arena, root);
    for (&catalog.artifacts) |*e| {
        if (e.kind != kind or registry.locator(e.name) != null) continue;
        const path = try catalog.localPath(arena, dir, e, e.main());
        const status = catalog.status(arena, io, path, e.main().sha256, e.main().size) catch .absent;
        try list.append(arena, .{ .text = e.name, .description = try arena.print("{s} · {s} · {s}", .{ e.architecture, e.quantization, @tagName(status) }) });
    }
    return list.items;
}

/// Every model `serve --model` takes: registry entries, then each
/// catalogue's names not shadowed by one, each described by its kind first.
fn served(arena: Allocator, io: std.Io, root: []const u8, registry: config.Models) ![]const Candidate {
    var list: std.ArrayList(Candidate) = .empty;
    for (registry.entries) |named| {
        const e = named.entry;
        const where = (try located(arena, e)) orelse continue;
        try list.append(arena, .{ .text = named.name, .description = try arena.print("{s} · {s}", .{ servedKind(e.kind orelse .generation), where }) });
    }
    const dir = try model.modelsDir(arena, root);
    for ([_]catalog.ModelKind{ .decision, .generation, .embedding }) |kind| for (&catalog.artifacts) |*e| {
        if (e.kind != kind or registry.locator(e.name) != null) continue;
        const path = try catalog.localPath(arena, dir, e, e.main());
        const status = catalog.status(arena, io, path, e.main().sha256, e.main().size) catch .absent;
        const description = switch (kind) {
            .decision => try arena.print("decision · {s} · {s}", .{ e.architecture, if (status == .absent) "absent" else "present" }),
            .generation => try arena.print("chat · {s} · {s} · {s}", .{ e.architecture, e.quantization, @tagName(status) }),
            else => try arena.print("embedding · {s} · {s}", .{ e.quantization, @tagName(status) }),
        };
        try list.append(arena, .{ .text = e.name, .description = description });
    };
    return list.items;
}

/// What `model rm` can remove, as `model ls` finds it: catalogue entries
/// whose main file is there, then registry entries whose file is.
fn onDisk(arena: Allocator, io: std.Io, root: []const u8, registry: config.Models) ![]const Candidate {
    const listing = try model.list(arena, io, root, registry, null);
    var list: std.ArrayList(Candidate) = .empty;
    for (listing.installed) |row| {
        const name = row.artifact orelse continue;
        try list.append(arena, .{ .text = name, .description = try arena.print("{s} · {s}", .{ servedKind(row.kind orelse .generation), row.files[0].path }) });
    }
    entries: for (registry.entries) |named| {
        // Overrides on a catalogue model locate nothing of their own.
        const where = (try located(arena, named.entry)) orelse continue;
        for (listing.missing) |m| if (std.mem.eql(u8, m.name, named.name)) continue :entries;
        for (list.items) |c| if (std.mem.eql(u8, c.text, named.name)) continue :entries;
        const e = named.entry;
        try list.append(arena, .{ .text = named.name, .description = try arena.print("{s} · {s}", .{ servedKind(e.kind orelse .generation), where }) });
    }
    return list.items;
}

/// Where a registry entry's file lives (`path`, or `repo/file`), or null
/// for an entry of overrides on a catalogue model, which locates nothing.
fn located(arena: Allocator, e: config.ModelEntry) !?[]const u8 {
    if (e.path) |p| return p;
    const repo = e.repo orelse return null;
    return try arena.print("{s}/{s}", .{ repo, e.file orelse return null });
}

fn servedKind(kind: catalog.ModelKind) []const u8 {
    return switch (kind) {
        .generation => "chat",
        .decision => "decision",
        .embedding => "embedding",
        .speech => "speech",
        .transcription => "transcription",
    };
}

fn sessions(arena: Allocator, io: std.Io, root: []const u8) ![]const Candidate {
    const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", arena);
    const summaries = try resume_mod.list(arena, io, root, cwd);
    const list = try arena.alloc(Candidate, @min(summaries.len, max_sessions));
    for (list, summaries[0..list.len]) |*c, s| c.* = .{
        .text = s.id,
        .description = try arena.print("{s} · {s}", .{ s.time, s.first_prompt }),
    };
    return list;
}

// ----- the shims -----

/// The script `nuclis completion <shell>` prints.
pub fn script(shell: Shell) []const u8 {
    return switch (shell) {
        .fish => fish_script,
        .bash => bash_script,
        .zsh => zsh_script,
    };
}

const fish_script =
    \\# nuclis completion for fish: every Tab asks the binary.
    \\function __nuclis_complete
    \\    set -l tokens (commandline -xpc 2>/dev/null; or commandline -opc)
    \\    set -l current (commandline -ct)
    \\    set -l lines (command nuclis __complete $tokens[2..-1] "$current" 2>/dev/null)
    \\    switch "$lines[1]"
    \\        case :file
    \\            __fish_complete_path "$current"
    \\        case :dir
    \\            __fish_complete_directories "$current"
    \\        case '*'
    \\            printf '%s\n' $lines
    \\    end
    \\end
    \\complete -c nuclis -f -k -a '(__nuclis_complete)'
    \\
;

const bash_script =
    \\# nuclis completion for bash (3.2 and later): every Tab asks the binary.
    \\_nuclis() {
    \\    local cur="${COMP_WORDS[COMP_CWORD]}" out line i
    \\    local -a args
    \\    # A loop, not a slice: bash 3.2 joins a quoted slice under another IFS.
    \\    for ((i = 1; i <= COMP_CWORD; i++)); do args[i-1]="${COMP_WORDS[i]}"; done
    \\    out=$(command nuclis __complete "${args[@]}" 2>/dev/null)
    \\    local IFS=$'\n'
    \\    COMPREPLY=()
    \\    case "$out" in
    \\        :file) COMPREPLY=($(compgen -f -- "$cur")); compopt -o filenames 2>/dev/null ;;
    \\        :dir) COMPREPLY=($(compgen -d -- "$cur")); compopt -o filenames 2>/dev/null ;;
    \\        *) for line in $out; do COMPREPLY+=("${line%%$'\t'*}"); done ;;
    \\    esac
    \\}
    \\complete -F _nuclis nuclis
    \\
;

const zsh_script =
    \\#compdef nuclis
    \\# nuclis completion for zsh: every Tab asks the binary.
    \\_nuclis() {
    \\    local -a lines described plain
    \\    local line
    \\    lines=("${(@f)$(command nuclis __complete "${(@)words[2,CURRENT]}" 2>/dev/null)}")
    \\    case "$lines[1]" in
    \\        :file) _files; return ;;
    \\        :dir) _files -/; return ;;
    \\    esac
    \\    for line in $lines; do
    \\        [[ -n $line ]] || continue
    \\        if [[ -n ${line#*$'\t'} ]]; then
    \\            described+=("${${line%%$'\t'*}//:/\\:}:${line#*$'\t'}")
    \\        else
    \\            plain+=("${line%%$'\t'*}")
    \\        fi
    \\    done
    \\    (( $#described )) && _describe -t values nuclis described
    \\    (( $#plain )) && compadd -a plain
    \\}
    \\if [[ "$funcstack[1]" = "_nuclis" ]]; then
    \\    _nuclis "$@"
    \\else
    \\    compdef _nuclis nuclis
    \\fi
    \\
;

// ----- tests -----

const testing = std.testing;
const cli = @import("cli.zig");
const help = @import("help.zig");

fn answerFor(arena: Allocator, words: []const []const u8, state: State) !Answer {
    return candidates(arena, resolve(words), words[words.len - 1], state);
}

fn texts(arena: Allocator, answer: Answer) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    for (answer.lines) |c| try list.append(arena, c.text);
    return list.items;
}

fn expectTexts(arena: Allocator, words: []const []const u8, state: State, expected: []const []const u8) !void {
    const got = try texts(arena, try answerFor(arena, words, state));
    if (got.len != expected.len) {
        std.debug.print("{s}: {d} candidates, expected {d}\n", .{ words[words.len - 1], got.len, expected.len });
        for (got) |g| std.debug.print("  {s}\n", .{g});
        return error.TestUnexpectedResult;
    }
    for (got, expected) |g, e| try testing.expectEqualStrings(e, g);
}

test "commands, actions, flags, and fixed values complete from the table" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try expectTexts(a, &.{"ag"}, .{}, &.{"agent"});
    try expectTexts(a, &.{"--v"}, .{}, &.{"--version"});
    try expectTexts(a, &.{ "config", "" }, .{}, &.{ "show", "set" });
    try expectTexts(a, &.{ "model", "p" }, .{}, &.{"pull"});
    // An optional action comes with the default action's flags.
    try expectTexts(a, &.{ "agent", "l" }, .{}, &.{"ls"});
    try expectTexts(a, &.{ "agent", "--th" }, .{}, &.{ "--think", "--thinking-budget" });
    try expectTexts(a, &.{ "agent", "--think", "" }, .{}, &.{ "off", "low", "medium", "high", "xhigh" });
    try expectTexts(a, &.{ "agent", "--think", "low", "--backend", "m" }, .{}, &.{"metal"});
    // A flag given once is not offered again; a repeatable one is.
    try expectTexts(a, &.{ "agent", "--think", "low", "--thi" }, .{}, &.{"--thinking-budget"});
    try expectTexts(a, &.{ "generate", "--image", "a.png", "--ima" }, .{}, &.{ "--image", "--image-max-tokens" });
    try expectTexts(a, &.{ "agent", "-p", "hi", "--prompt" }, .{}, &.{ "--prompt-file", "--prompt-profile" });
    // Flags are per action.
    try expectTexts(a, &.{ "agent", "ls", "--" }, .{}, &.{"--json"});
    try expectTexts(a, &.{ "model", "inspect", "x", "--" }, .{}, &.{ "--file", "--revision", "--metadata", "--tensors", "--tensor", "--against", "--layout", "--context", "--pull", "--with", "--all", "--variants", "--role", "--register", "--profile", "--force", "--json" });
    try expectTexts(a, &.{ "completion", "" }, .{}, &.{ "fish", "bash", "zsh" });
    // Free text, free numbers, and unknown commands complete to nothing.
    try expectTexts(a, &.{ "agent", "--prompt", "" }, .{}, &.{});
    try expectTexts(a, &.{ "agent", "--seed", "" }, .{}, &.{});
    try expectTexts(a, &.{ "agent", "--ctx-size", "" }, .{}, &.{ "32k", "64k", "128k", "256k", "512k" });
    try expectTexts(a, &.{ "agent", "--kv", "" }, .{}, &.{ "f16", "fp8_e4m3", "q8_0", "f32" });
    try expectTexts(a, &.{ "nope", "" }, .{}, &.{});
    try expectTexts(a, &.{ "model", "nope", "" }, .{}, &.{});
}

test "every config key has a description and rich values complete with descriptions" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    for (config.global_keys) |k| try testing.expect(keyDescription(k.path).len > 0);
    for (config.entry_keys) |k| try testing.expect(keyDescription(k.path).len > 0);

    const ctx_ans = try answerFor(a, &.{ "config", "set", "engine.ctx_size", "" }, .{});
    try expectTexts(a, &.{ "config", "set", "engine.ctx_size", "" }, .{}, &.{ "32k", "64k", "128k", "256k", "512k" });
    for (ctx_ans.lines) |c| try testing.expect(c.description.len > 0);

    const kv_ans = try answerFor(a, &.{ "config", "set", "engine.kv_precision", "" }, .{});
    try expectTexts(a, &.{ "config", "set", "engine.kv_precision", "" }, .{}, &.{ "f16", "fp8_e4m3", "q8_0", "f32" });
    for (kv_ans.lines) |c| try testing.expect(c.description.len > 0);

    try expectTexts(a, &.{ "config", "set", "engine.kv_paging.mode", "" }, .{}, &.{ "off", "ssd", "memory" });
    try expectTexts(a, &.{ "config", "set", "models.inkling-2-mini.ctx_size", "" }, .{}, &.{ "32k", "64k", "128k", "256k", "512k", "null" });
    try expectTexts(a, &.{ "config", "set", "cache.memory_bytes", "" }, .{}, &.{ "0", "2g", "4g", "8g", "16g" });
    try expectTexts(a, &.{ "config", "set", "serve.memory_bytes", "" }, .{}, &.{ "null", "16g", "24g", "32g", "40g" });
    // Two-level `models.` key completion offers catalogue names without registry entries.
    const model_keys = try answerFor(a, &.{ "config", "set", "models.inkling" }, .{});
    try testing.expectEqual(@as(usize, 1), model_keys.lines.len);
    try testing.expectEqualStrings("models.inkling-2-mini.", model_keys.lines[0].text);
    try testing.expect(model_keys.lines[0].description.len > 0);
    // File-backed config keys hand off to path completion unless typing `null`.
    try testing.expect(try answerFor(a, &.{ "config", "set", "engine.kv_paging.index_overlay", "" }, .{}) == .file);
    try expectTexts(a, &.{ "config", "set", "engine.kv_paging.index_overlay", "n" }, .{}, &.{"null"});
}

test "paths go to the shell, and the user's state fills models, sessions, and keys" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try testing.expect(try answerFor(a, &.{ "agent", "--prompt-file", "" }, .{}) == .file);
    try testing.expect(try answerFor(a, &.{ "generate", "--trace-dir", "o" }, .{}) == .dir);
    try testing.expect(try answerFor(a, &.{ "agent", "--model", "./m" }, .{}) == .file);
    try testing.expect(try answerFor(a, &.{ "serve", "--model", "./m" }, .{}) == .file);
    const state: State = .{
        .models = &.{ .{ .text = "mine", .description = "o/r/f.gguf" }, .{ .text = "qwen3.8-27b" } },
        .registry = &.{"mine"},
        .sessions = &.{ .{ .text = "abc123" }, .{ .text = "def456" } },
    };
    try expectTexts(a, &.{ "agent", "--model", "" }, state, &.{ "mine", "qwen3.8-27b" });
    try expectTexts(a, &.{ "model", "pull", "q" }, state, &.{"qwen3.8-27b"});
    // `rm` offers only what is on disk, not the whole catalogue.
    const pulled: State = .{ .models = state.models, .present = &.{.{ .text = "laya", .description = "decision · convaiinnovations/laya/model.safetensors" }} };
    try expectTexts(a, &.{ "model", "rm", "" }, pulled, &.{"laya"});
    try expectTexts(a, &.{ "model", "rm", "laya", "--" }, pulled, &.{ "--with", "--all", "--json" });
    try expectTexts(a, &.{ "model", "rm", "laya", "--with", "m" }, pulled, &.{"mmproj"});
    try expectTexts(a, &.{ "model", "pull", "qwen3.8-27b", "--with", "d" }, pulled, &.{ "draft", "draft=dspark" });
    try expectTexts(a, &.{ "agent", "--resume", "" }, state, &.{ "abc123", "def456" });
    try expectTexts(a, &.{ "agent", "export", "a" }, state, &.{"abc123"});
    try testing.expect(try answerFor(a, &.{ "agent", "export", "abc123", "" }, state) == .file);
    // `--resume` alone is complete: a dash starts a flag, not an id.
    try expectTexts(a, &.{ "agent", "--resume", "--thinking" }, state, &.{"--thinking-budget"});
    try expectTexts(a, &.{ "agent", "--resume", "--think", "o" }, state, &.{"off"});
    try expectTexts(a, &.{ "config", "set", "agent.th" }, state, &.{ "agent.think", "agent.theme", "agent.thinking_budget" });
    try expectTexts(a, &.{ "config", "set", "models.mine.pro" }, state, &.{"models.mine.profile"});
    try expectTexts(a, &.{ "config", "set", "agent.think", "h" }, state, &.{"high"});
    try expectTexts(a, &.{ "config", "set", "engine.model", "m" }, state, &.{"mine"});
    try expectTexts(a, &.{ "config", "set", "models.mine.profile", "gemma4_" }, state, &.{"gemma4_e"});
    try expectTexts(a, &.{ "model", "pull", "x", "--with", "mmproj," }, state, &.{ "mmproj,draft", "mmproj,draft=dspark", "mmproj,imatrix" });
    // `speak --voice` offers each speaker once and the saved voices; `voice rm` the saved alone.
    const saved: State = .{ .voices = &.{ .{ .text = "anna" }, .{ .text = "sam" } } };
    try expectTexts(a, &.{ "speak", "--voice", "s" }, saved, &.{ "serena", "sohee", "sam" });
    try expectTexts(a, &.{ "voice", "rm", "" }, saved, &.{ "anna", "sam" });
    try expectTexts(a, &.{ "voice", "" }, saved, &.{ "add", "list", "rm" });
    try testing.expect(try answerFor(a, &.{ "voice", "add", "anna", "" }, .{}) == .file);
}

test "--lora offers the saved adapters, and hands a path to the shell" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const state: State = .{ .loras = &.{ .{ .text = "owner/style-lora/style.gguf", .description = "qwen4exp · 1.0 MB" }, .{ .text = "tone.gguf" } } };
    try testing.expect(try answerFor(a, &.{ "agent", "--lora", "./f" }, state) == .file);
    try testing.expect(try answerFor(a, &.{ "generate", "--lora", "/abs" }, state) == .file);
    try testing.expect(try answerFor(a, &.{ "eval", "--lora", "adapters/x" }, state) == .file);
    try expectTexts(a, &.{ "agent", "--lora", "" }, state, &.{ "owner/style-lora/style.gguf", "tone.gguf" });
    try expectTexts(a, &.{ "bench", "--lora", "owner/" }, state, &.{"owner/style-lora/style.gguf"});
    // Repeatable: a second adapter is offered after the first.
    try expectTexts(a, &.{ "agent", "--lora", "tone.gguf", "--lo" }, state, &.{"--lora"});
}

test "the saved adapters are the gguf files below loras, nested or not" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try tmp.dir.createDirPath(io, "loras/owner/repo/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/owner/repo/sub/deep.gguf", .data = "not a gguf" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/owner/repo/sub/deep.gguf.nuclis.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/top.gguf", .data = try @import("model/inspect.zig").writeTestLora(a, "qwen4exp", false) });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/half.gguf.partial", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/.hidden.gguf", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/notes.txt", .data = "x" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const found = try savedLoras(a, io, root);
    try testing.expectEqual(@as(usize, 2), found.len);
    try testing.expectEqualStrings("owner/repo/sub/deep.gguf", found[0].text);
    try testing.expectEqualStrings("0.0 MB", found[0].description);
    try testing.expectEqualStrings("top.gguf", found[1].text);
    try testing.expect(std.mem.startsWith(u8, found[1].description, "qwen4exp · "));
}

test "the answer is one line per candidate, a description never breaks one" {
    var buffer: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buffer.deinit();
    try write(&buffer.writer, .{ .lines = &.{ .{ .text = "a", .description = "one\ttwo\nthree" }, .{ .text = "b" } } });
    try testing.expectEqualStrings("a\tone two three\nb\t\n", buffer.written());
    buffer.clearRetainingCapacity();
    try write(&buffer.writer, .file);
    try testing.expectEqualStrings(":file\n", buffer.written());
}

/// A value `parseArgs` accepts for a flag or positional of this kind.
fn sample(value: Value) []const u8 {
    return switch (value) {
        .none => unreachable,
        .text, .file, .dir, .session, .model, .served, .lora, .present, .voice, .saved_voice => "x",
        .number => "1",
        .choice => |c| c[0],
        .described => |c| c[0].text,
        .repo => "owner/repo",
        .config_key => "agent.think",
        .config_value => "low",
        .roles => "mmproj",
    };
}

test "every flag in the table is one the parser takes for that command" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    for (&commands) |*command| for (command.actions) |*action| for (action.flags) |f| {
        var args: std.ArrayList([]const u8) = .empty;
        try args.append(a, command.name);
        if (action.name.len > 0) try args.append(a, action.name);
        for (action.positionals) |p| try args.append(a, sample(p));
        // `--catalogue` and `--full-catalogue` stand in for pull's name;
        // `--extra` follows the first.
        if (std.mem.eql(u8, f.name, "--catalogue") or std.mem.eql(u8, f.name, "--full-catalogue")) _ = args.pop();
        if (std.mem.eql(u8, f.name, "--extra")) args.items[args.items.len - 1] = "--catalogue";
        try args.append(a, f.name);
        if (f.value != .none) try args.append(a, if (std.mem.eql(u8, f.name, "--kv-cache-mb")) "64" else sample(f.value));
        // What the command needs besides the flag under test.
        const sources = [_][]const u8{ "--prompt", "--prompt-file", "--prompt-tokens" };
        if (contains(&.{ "generate", "bench", "tokenize" }, command.name) and !contains(&sources, f.name) and !std.mem.eql(u8, f.name, "--kernel-stats")) try args.appendSlice(a, &.{ "--prompt", "x" });
        if (std.mem.eql(u8, command.name, "eval") and !std.mem.eql(u8, f.name, "--file")) try args.appendSlice(a, &.{ "--file", "x" });
        if (std.mem.eql(u8, command.name, "agent") and action.name.len == 0 and contains(&.{ "--json", "--session", "--print", "--skill" }, f.name)) try args.appendSlice(a, &.{ "-p", "x" });
        if (std.mem.eql(u8, f.name, "--profile") and std.mem.eql(u8, action.name, "pull")) try args.appendSlice(a, &.{ "--register", "x" });
        if (std.mem.eql(u8, f.name, "--variants") and std.mem.eql(u8, action.name, "pull")) try args.append(a, "--all");
        if (std.mem.eql(u8, f.name, "--all") and std.mem.eql(u8, action.name, "ls")) try args.append(a, "--available");
        // `model inspect` takes pull's flags only with `--pull`.
        if (std.mem.eql(u8, action.name, "inspect") and contains(&.{ "--with", "--all", "--variants", "--role", "--register", "--profile", "--force" }, f.name)) try args.append(a, "--pull");
        if (std.mem.eql(u8, f.name, "--profile") and std.mem.eql(u8, action.name, "inspect")) try args.appendSlice(a, &.{ "--register", "x" });
        if (std.mem.eql(u8, f.name, "--variants") and std.mem.eql(u8, action.name, "inspect")) try args.append(a, "--all");
        _ = cli.parseArgs(args.items) catch |err| {
            std.debug.print("{s}: {s}\n", .{ try std.mem.join(a, " ", args.items), @errorName(err) });
            return err;
        };
        if (f.short) |s| {
            for (args.items) |*arg| if (std.mem.eql(u8, arg.*, f.name)) {
                arg.* = s;
            };
            _ = try cli.parseArgs(args.items);
        }
    };
    _ = try cli.parseArgs(&.{ "config", "set", "agent.think", "low" });
    _ = try cli.parseArgs(&.{ "completion", "zsh" });
}

fn inTable(word: []const u8) bool {
    for (&commands) |*c| for (c.actions) |*act| if (act.flag(word) != null) return true;
    for (&globals) |*g| if (std.mem.eql(u8, g.name, word) or std.mem.eql(u8, g.short orelse "", word)) return true;
    return false;
}

test "every flag the parser spells is in the table" {
    // The parser's own source, up to its tests: a flag literal added there
    // and not here fails this.
    const source = @embedFile("cli.zig");
    const code = source[0 .. std.mem.indexOf(u8, source, "\ntest \"") orelse source.len];
    var i: usize = 0;
    while (std.mem.indexOfPos(u8, code, i, "\"-")) |at| : (i = at + 2) {
        const end = std.mem.indexOfScalarPos(u8, code, at + 1, '"') orelse break;
        const literal = code[at + 1 .. end];
        if (literal.len < 2 or !std.ascii.isAlphabetic(literal[literal.len - 1])) continue;
        if (!inTable(literal)) {
            std.debug.print("the parser takes {s}; the completion table does not have it\n", .{literal});
            return error.TestUnexpectedResult;
        }
    }
}

test "every flag in the table is on its command's help page" {
    for (&commands) |*command| {
        if (std.mem.eql(u8, command.name, "help")) continue;
        const topic = std.meta.stringToEnum(help.Topic, command.name) orelse return error.TestUnexpectedResult;
        var buffer: std.Io.Writer.Allocating = .init(testing.allocator);
        defer buffer.deinit();
        try help.write(&buffer.writer, .plain, topic, "0.0.0-test");
        for (command.actions) |action| {
            if (action.name.len > 0) try testing.expect(std.mem.indexOf(u8, buffer.written(), action.name) != null);
            for (action.flags) |f| if (std.mem.indexOf(u8, buffer.written(), f.name) == null) {
                std.debug.print("the {s} page lacks {s}\n", .{ command.name, f.name });
                return error.TestUnexpectedResult;
            };
        }
    }
}

test "the scripts call the hidden command and handle both directives" {
    inline for (comptime std.enums.values(Shell)) |shell| {
        const text = script(shell);
        try testing.expect(std.mem.indexOf(u8, text, "nuclis __complete") != null);
        try testing.expect(std.mem.indexOf(u8, text, ":file") != null and std.mem.indexOf(u8, text, ":dir") != null);
        try testing.expect(std.mem.count(u8, text, "\n") <= 40);
    }
}
