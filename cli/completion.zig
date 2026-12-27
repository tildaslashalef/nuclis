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

const json: Flag = .{ .name = "--json", .summary = "machine-readable output" };
const model_flag: Flag = .{ .name = "--model", .value = .model, .summary = "registry entry, catalogue name, or path" };
const prompt: Flag = .{ .name = "--prompt", .value = .text, .summary = "the prompt text" };
const prompt_file: Flag = .{ .name = "--prompt-file", .value = .file, .summary = "the prompt, read from a file" };
const prompt_tokens: Flag = .{ .name = "--prompt-tokens", .value = .text, .summary = "a JSON array of token ids" };
const raw: Flag = .{ .name = "--raw", .summary = "skip the chat template" };
const think: Flag = .{ .name = "--think", .value = .{ .choice = names(inference.profiles.Effort) }, .summary = "reasoning effort" };
const image_max_tokens: Flag = .{ .name = "--image-max-tokens", .value = .{ .choice = &.{"auto"} }, .summary = "most tokens one image becomes" };
const backend: Flag = .{ .name = "--backend", .value = .{ .choice = names(engine.Backend) }, .summary = "where the model runs" };
const ctx_size: Flag = .{ .name = "--ctx-size", .value = .number, .summary = "context window in tokens" };
const kv: Flag = .{ .name = "--kv", .value = .{ .choice = names(config.KvPrecision) }, .summary = "attention cache precision" };
const kv_paging: Flag = .{ .name = "--kv-paging", .value = .{ .choice = names(config.KvPaging.Mode) }, .summary = "paged KV cache mode" };
const kv_cache_mb: Flag = .{ .name = "--kv-cache-mb", .value = .number, .summary = "paged KV pool budget in MiB" };
const kv_read_target: Flag = .{ .name = "--kv-read-target", .value = .number, .summary = "paged KV target misses per layer/step" };
const kv_index_overlay: Flag = .{ .name = "--kv-index-overlay", .value = .file, .summary = "optional indexer query overlay (.safetensors)" };
const prompt_profile: Flag = .{ .name = "--prompt-profile", .value = .{ .choice = names(inference.profiles.Profile) }, .summary = "force a prompt profile" };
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
    .{ .name = "--max-tokens", .value = .number, .summary = "output budget" },
    .{ .name = "--speculative", .value = .{ .choice = &.{ "on", "off" } }, .summary = "verify drafts from the draft source" },
    .{ .name = "--draft", .value = .{ .choice = draft_variants }, .summary = "an index model's draft variant" },
    .{ .name = "--draft-length", .value = .number, .summary = "drafts per verify batch" },
    .{ .name = "--draft-max-depth", .value = .number, .summary = "context depth drafting stops at; 0 never" },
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
            think,
            .{ .name = "--thinking-budget", .value = .number, .summary = "most reasoning tokens per step" },
            .{ .name = "--max-steps", .value = .number, .summary = "most model steps per turn" },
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
                for (config.global_keys) |k| try list.append(arena, .{ .text = k.path });
                if (std.mem.startsWith(u8, current, "models.")) {
                    for (state.registry) |name| for (config.entry_keys) |k| {
                        try list.append(arena, .{ .text = try arena.print("models.{s}.{s}", .{ name, k.path }) });
                    };
                } else if (state.registry.len > 0) try list.append(arena, .{ .text = "models.", .description = "a registry entry's key" });
            },
            .config_value => {
                if (std.mem.eql(u8, v.key, "engine.model")) try list.appendSlice(arena, state.models);
                for (valueChoices(v.key)) |c| try list.append(arena, .{ .text = c });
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
    const wants_models = switch (kind.kind) {
        .model, .repo => true,
        .config_value => std.mem.eql(u8, kind.key, "engine.model"),
        else => false,
    };
    const wants_served = kind.kind == .served;
    const wants_present = kind.kind == .present;
    const wants_registry = kind.kind == .config_key and std.mem.startsWith(u8, "models.", current[0..@min(current.len, "models.".len)]);
    const wants_voices = kind.kind == .voice or kind.kind == .saved_voice;
    if (!wants_models and !wants_served and !wants_present and !wants_registry and !wants_voices and kind.kind != .session and kind.kind != .lora) return .{};
    const root = (paths.root(arena, environ.get("NUCLIS_HOME"), environ.get("HOME")) catch null) orelse return .{};
    var state: State = .{};
    if (kind.kind == .session) {
        state.sessions = sessions(arena, io, root) catch &.{};
        return state;
    }
    if (kind.kind == .lora) {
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
    if (wants_models) state.models = models(arena, io, root, registry) catch &.{};
    if (kind.kind == .served) state.served = served(arena, io, root, registry) catch &.{};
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

/// Registry entries (where each lives), then the catalogue's names not
/// shadowed by one (architecture, quantization, local status).
fn models(arena: Allocator, io: std.Io, root: []const u8, registry: config.Models) ![]const Candidate {
    var list: std.ArrayList(Candidate) = .empty;
    for (registry.entries) |named| {
        const where = (try located(arena, named.entry)) orelse continue;
        try list.append(arena, .{ .text = named.name, .description = where });
    }
    const dir = try model.modelsDir(arena, root);
    for (&catalog.artifacts) |*e| {
        if (e.kind != .generation or registry.locator(e.name) != null) continue;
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
    // Free text, numbers, and unknown commands complete to nothing.
    try expectTexts(a, &.{ "agent", "--prompt", "" }, .{}, &.{});
    try expectTexts(a, &.{ "agent", "--ctx-size", "" }, .{}, &.{});
    try expectTexts(a, &.{ "nope", "" }, .{}, &.{});
    try expectTexts(a, &.{ "model", "nope", "" }, .{}, &.{});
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
        if (std.mem.eql(u8, command.name, "agent") and action.name.len == 0 and contains(&.{ "--json", "--session", "--print" }, f.name)) try args.appendSlice(a, &.{ "-p", "x" });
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
