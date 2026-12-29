//! CLI parsing and command dispatch. The reusable library owns GGUF validation;
//! this module supplies file paths, an allocator, Io, and an output writer.
const std = @import("std");
const inference = @import("inference");
const app = @import("app");
const paths = app.paths;
const inspection = @import("inspect.zig");
const compare = app.inventory;
const validation = @import("validate.zig");
const generate = @import("generate.zig");
const bench = @import("bench.zig");
const tokenize = @import("tokenize.zig");
const eval = @import("eval.zig");
const engine = app.engine;
const config = app.config;
const config_cli = @import("config_cli.zig");
const cache_cli = @import("cache_cli.zig");
const agent = @import("chat/root.zig");
const model = @import("model/root.zig");
const kit = @import("term").ui;
const catalog = app.catalog;
const help_text = @import("help.zig");
const errors = app.errors;
const completion = @import("completion.zig");
const decide = @import("decide.zig");
const decision_catalog = app.decision.catalog;
const embed = @import("embed.zig");
const speak = @import("speak.zig");
const voice_cli = @import("voice_cli.zig");
const embedding_catalog = app.embedding.catalog;
const transcribe = @import("transcribe.zig");
const audio_catalog = app.audio.catalog;
const api = @import("server");
const lora_cli = @import("lora.zig");

// Derived from the Git release tags in build.zig through build_options;
// never edit a version string here.
pub const version = @import("build_options").version;
pub const Diagnostic = config.Diagnostic;
pub const Options = struct {
    command: enum { help, version, inspect, validate, generate, bench, tokenize, eval, agent, config, model, cache, decide, embed, transcribe, speak, voice, serve, completion, complete, index },
    /// `completion <shell>`: which script to print.
    shell: completion.Shell = .fish,
    /// `__complete <words…>`: the words after `nuclis`, the last one being
    /// completed (the shims' hidden call); `decide`'s and `embed`'s own
    /// words, which their modules parse.
    words: []const []const u8 = &.{},
    /// Which command's page `--help` asked for; null is the overview.
    help_topic: ?help_text.Topic = null,
    config_action: enum { show, set } = .show,
    /// An old spelling was used (`mtp` for the `draft` role): the command
    /// runs and a notice names the new one.
    old_spelling: ?[]const u8 = null,
    /// `config set <key> <value>`.
    set_key: []const u8 = "",
    set_value: []const u8 = "",
    model_action: enum { pull, ls, inspect, rm, adopt } = .ls,
    pull: model.PullOptions = .{},
    ls: model.LsOptions = .{},
    /// The command-line layer of the configuration: only what was stated,
    /// so `config.resolve` can put it above the file.
    flags: config.Flags = .{},
    generation: generate.Options = .{},
    benchmark: bench.Options = .{},
    evaluation: eval.Options = .{},
    /// `agent --print`: one turn without a terminal.
    print: agent.print_mode.Options = .{},
    printing: bool = false,
    /// `agent --resume [<id>]`: replay a saved session before the first turn;
    /// `resume.pick` when no id followed the flag (print mode: `resume.latest`).
    /// `-c`/`--continue` sets `resume.latest` and `continuing`.
    resume_id: ?[]const u8 = null,
    /// `agent -c`: a workspace with no session starts a new one instead of
    /// failing (print mode).
    continuing: bool = false,
    /// `agent ls` lists the workspace's sessions instead of running one;
    /// `agent rm <id>` deletes the one `session_id` names; `agent export
    /// <id> [path]` writes it as markdown to `export_path` (or the default).
    agent_action: enum { run, ls, rm, @"export" } = .run,
    session_id: []const u8 = "",
    export_path: ?[]const u8 = null,
    /// `cache ls` (the default) or `cache clear`: the agent's token cache.
    cache_action: enum { ls, clear } = .ls,
    /// `agent --system-prompt <path>`: the file's text replaces the built
    /// prompt sections (a tuning aid; the instructions file still follows).
    system_prompt_file: ?[]const u8 = null,
    /// `agent --yolo`: disposable VMs only; after explicit interactive
    /// confirmation, disables OS sandbox, static guard, git discard guard,
    /// workspace jail, and env filter.
    yolo: bool = false,
    model: ?[]const u8 = null,
    /// `inspect` and `model inspect`: `--metadata`, `--tensors`, and
    /// `--tensor <name>` (one tensor and its first values).
    detail: inspection.Detail = .{},
    /// `--pull` on `model inspect` (or `inspect` of a Hub URL): fetch the
    /// judged files when the verdict says they run.
    inspect_pull: bool = false,
    json: bool = false,
    /// `--lora <path|name|hub-url>[:<scale>]` on `generate`, `bench`,
    /// `eval`, and `agent`, in order (`lora.zig` resolves them).
    loras: [inference.lora.max_adapters][]const u8 = undefined,
    lora_count: usize = 0,

    /// The `--lora` values given, borrowing this `Options`.
    pub fn loraArgs(self: *const Options) []const []const u8 {
        return self.loras[0..self.lora_count];
    }

    fn addLora(self: *Options, value: []const u8) !void {
        if (value.len == 0 or std.mem.startsWith(u8, value, "--")) return error.MissingOptionValue;
        if (self.lora_count == self.loras.len) return error.TooManyLoras;
        self.loras[self.lora_count] = value;
        self.lora_count += 1;
    }
};

/// The flags `generate`, `bench`, `agent`, and `tokenize` read with a value;
/// which command accepts which is decided where the value is read.
const value_flags = [_][]const u8{ "--accept", "--audio", "--backend", "--capture", "--ctx-size", "--draft", "--draft-length", "--draft-max-depth", "--draft-p-min", "--draft-chain-min", "--image", "--image-max-tokens", "--kv", "--kv-cache-mb", "--kv-index-overlay", "--kv-paging", "--kv-read-target", "--logits", "--lora", "--max-tokens", "--min-p", "--prefix-cache", "--presence-penalty", "--prompt", "--prompt-file", "--prompt-profile", "--prompt-tokens", "--repeat", "--repetition-penalty", "--seed", "--speculative", "--temperature", "--think", "--thinking-budget", "--max-steps", "--top-k", "--top-p", "--trace-dir", "--verify-rows", "--warmup" };

fn isValueFlag(flag: []const u8) bool {
    for (value_flags) |known| if (std.mem.eql(u8, flag, known)) return true;
    return false;
}

/// The command line as `Options`, and on failure `diag` saying which
/// argument went wrong and how (`errors.explainParse`), with the hint
/// that makes it a usage error.
pub fn parse(args: []const []const u8, diag: *Diagnostic) !Options {
    var at: usize = 0;
    return parseAt(args, &at) catch |err| {
        errors.explainParse(diag, err, .{ .args = args, .at = at });
        return err;
    };
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
}

/// `parse` without the explanation, for the tests that pin error names.
pub fn parseArgs(args: []const []const u8) !Options {
    var at: usize = 0;
    return parseAt(args, &at);
}

/// `at` follows the argument being read, so a failure can name it.
fn parseAt(args: []const []const u8, at: *usize) !Options {
    if (args.len == 0) return .{ .command = .help };
    if (args.len == 1 and (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")))
        return .{ .command = .help };
    if (args.len == 1 and std.mem.eql(u8, args[0], "--version"))
        return .{ .command = .version };
    // `nuclis help [<command> [<action>]]`: the overview, or the command's
    // page, which covers its actions.
    if (std.mem.eql(u8, args[0], "help")) {
        if (args.len == 1) return .{ .command = .help };
        at.* = 1;
        const topic = std.meta.stringToEnum(help_text.Topic, args[1]) orelse return error.UnknownCommand;
        if (args.len > 3) {
            at.* = 3;
            return error.UnknownOption;
        }
        return .{ .command = .help, .help_topic = topic };
    }
    if (std.mem.eql(u8, args[0], "__complete")) return .{ .command = .complete, .words = args[1..] };
    // `__index`: the index as JSON, for `make index` (app/catalog.json).
    if (args.len == 1 and std.mem.eql(u8, args[0], "__index")) return .{ .command = .index };
    const command: @FieldType(Options, "command") = if (std.mem.eql(u8, args[0], "inspect"))
        .inspect
    else if (std.mem.eql(u8, args[0], "validate"))
        .validate
    else if (std.mem.eql(u8, args[0], "generate"))
        .generate
    else if (std.mem.eql(u8, args[0], "bench"))
        .bench
    else if (std.mem.eql(u8, args[0], "tokenize"))
        .tokenize
    else if (std.mem.eql(u8, args[0], "eval"))
        .eval
    else if (std.mem.eql(u8, args[0], "agent"))
        .agent
    else if (std.mem.eql(u8, args[0], "config"))
        .config
    else if (std.mem.eql(u8, args[0], "model"))
        .model
    else if (std.mem.eql(u8, args[0], "cache"))
        .cache
    else if (std.mem.eql(u8, args[0], "decide"))
        .decide
    else if (std.mem.eql(u8, args[0], "embed"))
        .embed
    else if (std.mem.eql(u8, args[0], "transcribe"))
        .transcribe
    else if (std.mem.eql(u8, args[0], "speak"))
        .speak
    else if (std.mem.eql(u8, args[0], "voice"))
        .voice
    else if (std.mem.eql(u8, args[0], "serve"))
        .serve
    else if (std.mem.eql(u8, args[0], "completion"))
        .completion
    else
        return error.UnknownCommand;
    // `nuclis <command> --help` is that command's page; the bare `--help`
    // above is the overview.
    if ((args.len == 2 and isHelp(args[1])) or (args.len == 3 and isHelp(args[2]) and !std.mem.startsWith(u8, args[1], "-"))) {
        return .{ .command = .help, .help_topic = std.meta.stringToEnum(help_text.Topic, args[0]) };
    }
    at.* = 1;
    if (command == .model) return parseModelArgs(args[1..], at);
    if (command == .decide) return .{ .command = .decide, .words = args[1..] };
    if (command == .embed) return .{ .command = .embed, .words = args[1..] };
    if (command == .transcribe) return .{ .command = .transcribe, .words = args[1..] };
    if (command == .speak) return .{ .command = .speak, .words = args[1..] };
    if (command == .voice) return .{ .command = .voice, .words = args[1..] };
    if (command == .serve) return .{ .command = .serve, .words = args[1..] };
    if (command == .completion) {
        if (args.len < 2) return error.MissingShell;
        if (args.len > 2) {
            at.* = 2;
            return error.UnknownOption;
        }
        return .{ .command = .completion, .shell = std.meta.stringToEnum(completion.Shell, args[1]) orelse return error.UnknownShell };
    }
    if (command == .cache) {
        var options: Options = .{ .command = .cache };
        var rest = args[1..];
        if (rest.len > 0 and !std.mem.startsWith(u8, rest[0], "-")) {
            options.cache_action = std.meta.stringToEnum(@FieldType(Options, "cache_action"), rest[0]) orelse return error.UnknownCacheAction;
            rest = rest[1..];
        }
        for (rest, args.len - rest.len..) |arg, k| {
            at.* = k;
            if (std.mem.eql(u8, arg, "--json") and options.cache_action == .ls and !options.json) options.json = true else return error.UnknownOption;
        }
        return options;
    }
    if (command == .agent and args.len >= 2 and std.mem.eql(u8, args[1], "export")) {
        if (args.len < 3) return error.MissingSessionId;
        at.* = 4;
        if (args.len > 4) return error.UnknownOption;
        return .{ .command = .agent, .agent_action = .@"export", .session_id = args[2], .export_path = if (args.len == 4) args[3] else null };
    }
    if (command == .agent and args.len >= 2 and std.mem.eql(u8, args[1], "rm")) {
        if (args.len < 3) return error.MissingSessionId;
        at.* = 3;
        if (args.len > 3) return error.UnknownOption;
        return .{ .command = .agent, .agent_action = .rm, .session_id = args[2] };
    }
    var options: Options = .{ .command = command };
    var i: usize = 1;
    if (command == .agent and args.len >= 2 and std.mem.eql(u8, args[1], "ls")) {
        options.agent_action = .ls;
        i = 2;
    }
    if (command == .config) {
        // The action is positional and required: `config show` or `set`.
        if (args.len < 2) return error.MissingConfigAction;
        options.config_action = std.meta.stringToEnum(@FieldType(Options, "config_action"), args[1]) orelse return error.UnknownConfigAction;
        i = 2;
        if (options.config_action == .set) {
            // Two positionals, the key and its value; a value may look like
            // anything, so it is never mistaken for a flag.
            if (args.len < 4) return error.MissingSetArguments;
            options.set_key = args[2];
            options.set_value = args[3];
            i = 4;
        }
    }
    const generates = command == .generate or command == .bench or command == .agent;
    const samples = command == .generate or command == .agent;
    const prompts = command == .generate or command == .bench or command == .tokenize;
    while (i < args.len) : (i += 1) {
        at.* = i;
        if (std.mem.eql(u8, args[i], "--json")) {
            if (options.json) return error.DuplicateOption;
            if (command == .config and options.config_action == .set) return error.UnknownOption;
            options.json = true;
        } else if (command != .config and std.mem.eql(u8, args[i], "--model")) {
            if (options.model != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len or args[i].len == 0 or std.mem.startsWith(u8, args[i], "--"))
                return error.MissingModelPath;
            options.model = args[i];
        } else if (command == .inspect and std.mem.eql(u8, args[i], "--tensor")) {
            if (options.detail.tensor != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len or args[i].len == 0) return error.MissingOptionValue;
            options.detail.tensor = args[i];
        } else if (command == .inspect and std.mem.eql(u8, args[i], "--against")) {
            if (options.detail.against != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len or args[i].len == 0 or std.mem.startsWith(u8, args[i], "--")) return error.MissingOptionValue;
            options.detail.against = args[i];
        } else if (command == .inspect and std.mem.eql(u8, args[i], "--context")) {
            if (options.detail.context != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len or args[i].len == 0 or std.mem.startsWith(u8, args[i], "--")) return error.MissingOptionValue;
            options.detail.context = args[i];
        } else if (command == .inspect and std.mem.eql(u8, args[i], "--layout")) {
            if (options.detail.layout) return error.DuplicateOption;
            options.detail.layout = true;
        } else if (command == .inspect and std.mem.eql(u8, args[i], "--pull")) {
            if (options.inspect_pull) return error.DuplicateOption;
            options.inspect_pull = true;
        } else if (command == .inspect and std.mem.eql(u8, args[i], "--metadata")) {
            if (options.detail.metadata) return error.DuplicateOption;
            options.detail.metadata = true;
        } else if (command == .inspect and std.mem.eql(u8, args[i], "--tensors")) {
            if (options.detail.tensors) return error.DuplicateOption;
            options.detail.tensors = true;
        } else if (command == .agent and std.mem.eql(u8, args[i], "--print")) {
            if (options.printing) return error.DuplicateOption;
            options.printing = true;
        } else if (command == .agent and std.mem.eql(u8, args[i], "--system-prompt")) {
            if (options.system_prompt_file != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            options.system_prompt_file = args[i];
        } else if (command == .agent and std.mem.eql(u8, args[i], "--skill")) {
            if (options.print.skill != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            options.print.skill = args[i];
        } else if (command == .agent and std.mem.eql(u8, args[i], "--yolo")) {
            if (options.yolo) return error.DuplicateOption;
            options.yolo = true;
        } else if (command == .agent and (std.mem.eql(u8, args[i], "-c") or std.mem.eql(u8, args[i], "--continue"))) {
            if (options.resume_id != null) return error.DuplicateOption;
            options.resume_id = agent.resume_mod.latest;
            options.continuing = true;
        } else if (command == .agent and std.mem.eql(u8, args[i], "--resume")) {
            if (options.resume_id != null) return error.DuplicateOption;
            // The id is optional: alone, the flag opens the session picker.
            if (i + 1 == args.len or args[i + 1].len == 0 or std.mem.startsWith(u8, args[i + 1], "-")) {
                options.resume_id = agent.resume_mod.pick;
            } else {
                i += 1;
                options.resume_id = args[i];
            }
        } else if (command == .agent and (std.mem.eql(u8, args[i], "-p") or std.mem.eql(u8, args[i], "--prompt") or std.mem.eql(u8, args[i], "--prompt-file") or std.mem.eql(u8, args[i], "--session"))) {
            const flag = args[i];
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            const value = args[i];
            if (std.mem.eql(u8, flag, "--session")) {
                if (options.print.session != null) return error.DuplicateOption;
                options.print.session = value;
            } else if (std.mem.eql(u8, flag, "--prompt-file")) {
                if (options.print.prompt != null or options.print.prompt_file != null) return error.ConflictingPromptSources;
                options.print.prompt_file = value;
                options.printing = true;
            } else {
                // `-p <text>` is the short form of `--print --prompt <text>`.
                if (options.print.prompt != null or options.print.prompt_file != null) return error.ConflictingPromptSources;
                options.print.prompt = value;
                options.printing = true;
            }
        } else if (prompts and std.mem.eql(u8, args[i], "--raw")) {
            if (options.generation.raw or options.benchmark.raw) return error.DuplicateOption;
            options.generation.raw = true;
            options.benchmark.raw = true;
        } else if (command == .bench and std.mem.eql(u8, args[i], "--profile")) {
            if (options.benchmark.profile) return error.DuplicateOption;
            options.benchmark.profile = true;
        } else if (command == .bench and std.mem.eql(u8, args[i], "--profile-prefill")) {
            if (options.benchmark.profile_prefill) return error.DuplicateOption;
            options.benchmark.profile_prefill = true;
            options.benchmark.profile = true;
        } else if (command == .bench and std.mem.eql(u8, args[i], "--kernel-stats")) {
            if (options.benchmark.kernel_stats) return error.DuplicateOption;
            options.benchmark.kernel_stats = true;
        } else if (command == .bench and std.mem.eql(u8, args[i], "--unfused-norms")) {
            if (options.benchmark.unfused_norms) return error.DuplicateOption;
            options.benchmark.unfused_norms = true;
        } else if (command == .bench and std.mem.eql(u8, args[i], "--expert-counts")) {
            if (options.benchmark.expert_counts) return error.DuplicateOption;
            options.benchmark.expert_counts = true;
        } else if (command == .eval) {
            const flag = args[i];
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            const value = args[i];
            const e = &options.evaluation;
            const f = &options.flags;
            if (std.mem.eql(u8, flag, "--file")) {
                if (e.file != null) return error.DuplicateOption;
                e.file = value;
            } else if (std.mem.eql(u8, flag, "--reference")) {
                if (e.reference != null) return error.DuplicateOption;
                e.reference = value;
            } else if (std.mem.eql(u8, flag, "--write-reference")) {
                if (e.write_reference != null) return error.DuplicateOption;
                e.write_reference = value;
            } else if (std.mem.eql(u8, flag, "--ctx-size")) {
                // The window, not the configuration's context: an evaluation
                // is comparable from its command line alone.
                if (e.ctx != null) return error.DuplicateOption;
                e.ctx = config.parseTokenCount(value) orelse return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--chunks")) {
                if (e.chunks != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n == 0) return error.InvalidNumber;
                e.chunks = n;
            } else if (std.mem.eql(u8, flag, "--backend")) {
                if (f.backend != null) return error.DuplicateOption;
                f.backend = std.meta.stringToEnum(engine.Backend, value) orelse return error.UnsupportedBackend;
            } else if (std.mem.eql(u8, flag, "--kv")) {
                if (f.kv != null) return error.DuplicateOption;
                f.kv = std.meta.stringToEnum(config.KvPrecision, value) orelse return error.UnsupportedKvPrecision;
            } else if (std.mem.eql(u8, flag, "--kv-paging")) {
                if (f.kv_paging != null) return error.DuplicateOption;
                f.kv_paging = std.meta.stringToEnum(config.KvPaging.Mode, value) orelse return error.UnsupportedKvPagingMode;
            } else if (std.mem.eql(u8, flag, "--kv-cache-mb")) {
                if (f.kv_cache_mb != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n < config.KvPaging.min_cache_mb or n > config.KvPaging.max_cache_mb) return error.InvalidNumber;
                f.kv_cache_mb = n;
            } else if (std.mem.eql(u8, flag, "--kv-read-target")) {
                if (f.kv_read_target != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n < config.KvPaging.min_read_target or n > config.KvPaging.max_read_target) return error.InvalidNumber;
                f.kv_read_target = n;
            } else if (std.mem.eql(u8, flag, "--kv-index-overlay")) {
                if (f.kv_index_overlay != null) return error.DuplicateOption;
                if (value.len == 0 or std.mem.startsWith(u8, value, "--")) return error.MissingOptionValue;
                f.kv_index_overlay = value;
            } else if (std.mem.eql(u8, flag, "--prompt-profile")) {
                if (f.prompt_profile != null) return error.DuplicateOption;
                f.prompt_profile = std.meta.stringToEnum(inference.profiles.Profile, value) orelse return error.UnknownPromptProfile;
            } else if (std.mem.eql(u8, flag, "--lora")) {
                try options.addLora(value);
            } else return error.UnknownOption;
        } else if (generates or command == .tokenize) {
            const flag = args[i];
            // A flag no command here takes is unknown, not missing its value.
            if (!isValueFlag(flag)) return error.UnknownOption;
            i += 1;
            if (i == args.len) return error.MissingOptionValue;
            const value = args[i];
            const g = &options.generation;
            const b = &options.benchmark;
            const f = &options.flags;
            // Tokenize takes only the prompt and the rendering effort: no
            // backend, budget, or sampling can change what it reports.
            const tokenizes = command == .tokenize and !std.mem.eql(u8, flag, "--prompt") and !std.mem.eql(u8, flag, "--prompt-file") and !std.mem.eql(u8, flag, "--think") and !std.mem.eql(u8, flag, "--prompt-profile");
            if (tokenizes) return error.UnknownOption;
            if (std.mem.eql(u8, flag, "--backend")) {
                if (f.backend != null) return error.DuplicateOption;
                f.backend = std.meta.stringToEnum(engine.Backend, value) orelse return error.UnsupportedBackend;
            } else if (std.mem.eql(u8, flag, "--lora")) {
                try options.addLora(value);
            } else if (std.mem.eql(u8, flag, "--prompt")) {
                if (g.prompt != null) return error.DuplicateOption;
                g.prompt = value;
                b.prompt = value;
            } else if (std.mem.eql(u8, flag, "--prompt-file")) {
                if (g.prompt_file != null) return error.DuplicateOption;
                g.prompt_file = value;
                b.prompt_file = value;
            } else if (command == .bench and std.mem.eql(u8, flag, "--prompt-tokens")) {
                if (b.prompt_tokens != null) return error.DuplicateOption;
                b.prompt_tokens = value;
            } else if (command == .bench and std.mem.eql(u8, flag, "--capture")) {
                if (b.capture != null) return error.DuplicateOption;
                b.capture = value;
            } else if (command == .bench and std.mem.eql(u8, flag, "--prefix-cache")) {
                if (b.prefix_cache != null) return error.DuplicateOption;
                b.prefix_cache = value;
            } else if (command == .bench and std.mem.eql(u8, flag, "--verify-rows")) {
                if (b.verify_rows != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n == 0 or n > config.max_draft_length + 1) return error.InvalidNumber;
                b.verify_rows = n;
            } else if (command == .bench and std.mem.eql(u8, flag, "--draft-p-min")) {
                if (b.draft_p_min != null) return error.DuplicateOption;
                const p = std.fmt.parseFloat(f32, value) catch return error.InvalidNumber;
                if (!std.math.isFinite(p) or p < 0 or p > 1) return error.InvalidNumber;
                b.draft_p_min = p;
            } else if (command == .bench and std.mem.eql(u8, flag, "--draft-chain-min")) {
                if (b.draft_chain_min != null) return error.DuplicateOption;
                const c = std.fmt.parseFloat(f32, value) catch return error.InvalidNumber;
                if (!std.math.isFinite(c) or c < 0 or c > 1) return error.InvalidNumber;
                b.draft_chain_min = c;
            } else if (command == .bench and std.mem.eql(u8, flag, "--accept")) {
                if (b.accept != null) return error.DuplicateOption;
                b.accept = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
            } else if (command == .generate and std.mem.eql(u8, flag, "--prompt-tokens")) {
                if (g.prompt_tokens != null) return error.DuplicateOption;
                g.prompt_tokens = value;
            } else if (std.mem.eql(u8, flag, "--max-tokens")) {
                if (f.max_tokens != null) return error.DuplicateOption;
                f.max_tokens = config.parseTokenCount(value) orelse return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--ctx-size")) {
                if (f.ctx_size != null) return error.DuplicateOption;
                f.ctx_size = config.parseTokenCount(value) orelse return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--kv")) {
                if (f.kv != null) return error.DuplicateOption;
                f.kv = std.meta.stringToEnum(config.KvPrecision, value) orelse return error.UnsupportedKvPrecision;
            } else if (std.mem.eql(u8, flag, "--kv-paging")) {
                if (f.kv_paging != null) return error.DuplicateOption;
                f.kv_paging = std.meta.stringToEnum(config.KvPaging.Mode, value) orelse return error.UnsupportedKvPagingMode;
            } else if (std.mem.eql(u8, flag, "--kv-cache-mb")) {
                if (f.kv_cache_mb != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n < config.KvPaging.min_cache_mb or n > config.KvPaging.max_cache_mb) return error.InvalidNumber;
                f.kv_cache_mb = n;
            } else if (std.mem.eql(u8, flag, "--kv-read-target")) {
                if (f.kv_read_target != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n < config.KvPaging.min_read_target or n > config.KvPaging.max_read_target) return error.InvalidNumber;
                f.kv_read_target = n;
            } else if (std.mem.eql(u8, flag, "--kv-index-overlay")) {
                if (f.kv_index_overlay != null) return error.DuplicateOption;
                if (value.len == 0 or std.mem.startsWith(u8, value, "--")) return error.MissingOptionValue;
                f.kv_index_overlay = value;
            } else if (command == .bench and std.mem.eql(u8, flag, "--repeat")) {
                if (b.repeat != null) return error.DuplicateOption;
                b.repeat = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
            } else if (command == .bench and std.mem.eql(u8, flag, "--warmup")) {
                if (b.warmup != null) return error.DuplicateOption;
                b.warmup = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--prompt-profile")) {
                if (f.prompt_profile != null) return error.DuplicateOption;
                f.prompt_profile = std.meta.stringToEnum(inference.profiles.Profile, value) orelse return error.UnknownPromptProfile;
            } else if ((samples or command == .tokenize) and std.mem.eql(u8, flag, "--think")) {
                if (f.think != null) return error.DuplicateOption;
                f.think = std.meta.stringToEnum(inference.profiles.Effort, value) orelse return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--speculative")) {
                if (f.speculative != null) return error.DuplicateOption;
                f.speculative = parseOnOff(value) orelse return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--draft")) {
                if (f.draft != null) return error.DuplicateOption;
                if (value.len == 0 or std.mem.startsWith(u8, value, "-")) return error.MissingOptionValue;
                f.draft = value;
            } else if (std.mem.eql(u8, flag, "--draft-length")) {
                if (f.draft_length != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n == 0 or n > config.max_draft_length) return error.InvalidNumber;
                f.draft_length = n;
            } else if (std.mem.eql(u8, flag, "--draft-max-depth")) {
                if (f.draft_max_depth != null) return error.DuplicateOption;
                const n = config.parseTokenCount(value) orelse return error.InvalidNumber;
                if (n > config.max_context) return error.InvalidNumber;
                f.draft_max_depth = n;
            } else if (command == .agent and std.mem.eql(u8, flag, "--thinking-budget")) {
                if (f.thinking_budget != null) return error.DuplicateOption;
                const n = config.parseTokenCount(value) orelse return error.InvalidNumber;
                if (n > config.max_output_tokens) return error.InvalidNumber;
                f.thinking_budget = n;
            } else if (command == .agent and std.mem.eql(u8, flag, "--max-steps")) {
                if (f.max_steps != null) return error.DuplicateOption;
                const n = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
                if (n == 0 or n > config.max_steps) return error.InvalidNumber;
                f.max_steps = n;
            } else if ((command == .generate or command == .agent) and std.mem.eql(u8, flag, "--image-max-tokens")) {
                if (f.image_max_tokens != null) return error.DuplicateOption;
                const cap = config.ImageMaxTokens.parse(value) orelse return error.InvalidNumber;
                if (cap.count()) |n| if (n == 0 or n > config.max_image_tokens) return error.InvalidNumber;
                f.image_max_tokens = cap;
            } else if (std.mem.eql(u8, flag, "--temperature")) {
                if (f.sampling.temperature != null) return error.DuplicateOption;
                f.sampling.temperature = std.fmt.parseFloat(f32, value) catch return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--top-p")) {
                if (f.sampling.top_p != null) return error.DuplicateOption;
                f.sampling.top_p = std.fmt.parseFloat(f32, value) catch return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--top-k")) {
                if (f.sampling.top_k != null) return error.DuplicateOption;
                f.sampling.top_k = std.fmt.parseInt(usize, value, 10) catch return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--min-p")) {
                if (f.sampling.min_p != null) return error.DuplicateOption;
                f.sampling.min_p = std.fmt.parseFloat(f32, value) catch return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--presence-penalty")) {
                if (f.sampling.presence_penalty != null) return error.DuplicateOption;
                f.sampling.presence_penalty = std.fmt.parseFloat(f32, value) catch return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--repetition-penalty")) {
                if (f.sampling.repetition_penalty != null) return error.DuplicateOption;
                f.sampling.repetition_penalty = std.fmt.parseFloat(f32, value) catch return error.InvalidNumber;
            } else if (std.mem.eql(u8, flag, "--seed")) {
                if (g.seed != null) return error.DuplicateOption;
                g.seed = std.fmt.parseInt(u64, value, 10) catch return error.InvalidNumber;
                b.seed = g.seed;
            } else if (command == .generate and std.mem.eql(u8, flag, "--image")) {
                if (g.image_count >= g.images.len) return error.TooManyImages;
                g.images[g.image_count] = value;
                g.image_count += 1;
            } else if (command == .generate and std.mem.eql(u8, flag, "--audio")) {
                if (g.clip_count >= g.clips.len) return error.TooManyClips;
                g.clips[g.clip_count] = value;
                g.clip_count += 1;
            } else if (command == .generate and std.mem.eql(u8, flag, "--logits")) {
                if (g.logits_path != null) return error.DuplicateOption;
                g.logits_path = value;
            } else if (command == .generate and std.mem.eql(u8, flag, "--trace-dir")) {
                if (g.trace_dir != null) return error.DuplicateOption;
                g.trace_dir = value;
            } else return error.UnknownOption;
        } else return error.UnknownOption;
    }
    if (command == .agent) {
        // A terminal surface has no JSON form, and a printed turn needs
        // something to print.
        if (options.json and !options.printing and options.agent_action != .ls) return error.UnknownOption;
        if (options.printing and options.print.prompt == null and options.print.prompt_file == null) return error.MissingPrompt;
        if (options.print.session != null and !options.printing) return error.UnknownOption;
        if (options.print.skill != null and !options.printing) return error.UnknownOption;
        options.print.json = options.json;
        options.print.seed = options.generation.seed;
        // A script has no picker: a bare `--resume` is the newest session.
        options.print.resume_id = if (options.resume_id) |id|
            (if (std.mem.eql(u8, id, agent.resume_mod.pick)) agent.resume_mod.latest else id)
        else
            null;
        options.print.continuing = options.continuing;
        options.print.system_prompt = options.system_prompt_file;
    }
    if (command == .eval and options.evaluation.file == null) return error.MissingTextFile;
    const token_prompt = options.benchmark.prompt_tokens != null or options.generation.prompt_tokens != null;
    const sources = @as(u8, @intFromBool(options.generation.prompt != null)) + @intFromBool(options.generation.prompt_file != null) + @intFromBool(token_prompt);
    if (options.benchmark.kernel_stats) {
        // Standalone: it loads no model, so a prompt would be ignored.
        if (sources > 0) return error.ConflictingOptions;
        return options;
    }
    if (prompts and sources == 0) return error.MissingPrompt;
    // Token prompts are fed as given: --raw would suggest a rendering choice that does not exist.
    if (sources > 1 or (token_prompt and (options.benchmark.raw or options.generation.raw))) return error.ConflictingPromptSources;
    return options;
}

/// Returns true only when the user explicitly typed `yolo` at the confirmation prompt.
pub fn yoloConfirmed(line: ?[]const u8) bool {
    const raw = line orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "yolo");
}

fn confirmYolo(io: std.Io, out: *std.Io.Writer, ui: kit.Ui) !bool {
    try out.print(
        "\n{s}WARNING: --yolo DISABLES EVERY SAFETY GUARDRAIL{s}\n\n" ++
            "  In --yolo mode, the agent can:\n" ++
            "  - Read, overwrite, or delete ANY file on this machine (workspace jail OFF)\n" ++
            "  - Run sudo and destructive shell commands without OS sandboxing (sandbox & static guard OFF)\n" ++
            "  - Destroy uncommitted git changes and stashes (git discard guard OFF)\n" ++
            "  - Read every environment variable, secret, and credential (env filter OFF)\n\n" ++
            "  Use --yolo ONLY inside a disposable VM or container.\n\n" ++
            "Type \"yolo\" to proceed (Enter or Ctrl-C aborts): ",
        .{ ui.on(.fail), ui.off(.fail) },
    );
    try out.flush();
    var buf: [64]u8 = undefined;
    var stdin_file = std.Io.File.stdin();
    var len: usize = 0;
    var overflowed = false;
    while (true) {
        var byte: [1]u8 = undefined;
        const got = stdin_file.readStreaming(io, &.{&byte}) catch return false;
        if (got == 0 or byte[0] == '\n') break;
        if (len < buf.len) {
            buf[len] = byte[0];
            len += 1;
        } else {
            overflowed = true;
        }
    }
    return !overflowed and yoloConfirmed(buf[0..len]);
}

/// `on`/`off` as a boolean flag value (`--speculative on`), or null for
/// anything else so the caller reports `InvalidNumber`.
fn parseOnOff(value: []const u8) ?bool {
    if (std.mem.eql(u8, value, "on")) return true;
    if (std.mem.eql(u8, value, "off")) return false;
    return null;
}

/// `model pull <name|owner/repo> [flags]` | `model inspect <name|owner/repo>
/// [--file] [--revision] [--json]` | `model rm <name> [--with r,… | --all]
/// [--json]` | `model adopt <path> [--force] [--json]` | `model ls [-l]
/// [--available [--all]] [--json]`: the action and the
/// repository are positional; the flags are the command's own, none of the
/// generation flags apply, and `--model` in particular does not (there is
/// no model to open).
const mtp_notice = "`mtp` is now `draft` (`--with draft`, `--with draft=<variant>`); the old name goes in the next minor release";

fn parseModelArgs(args: []const []const u8, at: *usize) !Options {
    if (args.len == 0) return error.MissingModelAction;
    var options: Options = .{ .command = .model };
    options.model_action = std.meta.stringToEnum(@FieldType(Options, "model_action"), args[0]) orelse return error.UnknownModelAction;
    var i: usize = 1;
    if (options.model_action == .pull and i < args.len and std.mem.eql(u8, args[i], "--catalogue")) {
        options.pull.catalogue = true;
        i += 1;
    } else if (options.model_action == .pull and i < args.len and std.mem.eql(u8, args[i], "--full-catalogue")) {
        options.pull.full_catalogue = true;
        i += 1;
    } else if (options.model_action != .ls) {
        if (i == args.len or std.mem.startsWith(u8, args[i], "--")) return error.MissingRepository;
        options.pull.repo = args[i];
        i += 1;
    }
    const p = &options.pull;
    while (i < args.len) : (i += 1) {
        at.* = i + 1;
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--json")) {
            if (options.json) return error.DuplicateOption;
            options.json = true;
            continue;
        }
        if (options.model_action == .ls) {
            const l = &options.ls;
            if (std.mem.eql(u8, flag, "-l") or std.mem.eql(u8, flag, "--long")) {
                if (l.long) return error.DuplicateOption;
                l.long = true;
            } else if (std.mem.eql(u8, flag, "--available")) {
                if (l.available) return error.DuplicateOption;
                l.available = true;
            } else if (std.mem.eql(u8, flag, "--all")) {
                if (l.all) return error.DuplicateOption;
                l.all = true;
            } else return error.UnknownOption;
            continue;
        }
        if (options.model_action == .inspect and (std.mem.eql(u8, flag, "--metadata") or std.mem.eql(u8, flag, "--tensors"))) {
            const set = if (flag[2] == 'm') &options.detail.metadata else &options.detail.tensors;
            if (set.*) return error.DuplicateOption;
            set.* = true;
            continue;
        }
        if (options.model_action == .inspect and std.mem.eql(u8, flag, "--against")) {
            if (options.detail.against != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len or args[i].len == 0 or std.mem.startsWith(u8, args[i], "--")) return error.MissingOptionValue;
            options.detail.against = args[i];
            continue;
        }
        if (options.model_action == .inspect and std.mem.eql(u8, flag, "--context")) {
            if (options.detail.context != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len or args[i].len == 0 or std.mem.startsWith(u8, args[i], "--")) return error.MissingOptionValue;
            options.detail.context = args[i];
            continue;
        }
        if (options.model_action == .inspect and std.mem.eql(u8, flag, "--layout")) {
            if (options.detail.layout) return error.DuplicateOption;
            options.detail.layout = true;
            continue;
        }
        if (options.model_action == .inspect and std.mem.eql(u8, flag, "--pull")) {
            if (options.inspect_pull) return error.DuplicateOption;
            options.inspect_pull = true;
            continue;
        }
        if (options.model_action == .inspect and std.mem.eql(u8, flag, "--tensor")) {
            if (options.detail.tensor != null) return error.DuplicateOption;
            i += 1;
            if (i == args.len or args[i].len == 0) return error.MissingOptionValue;
            options.detail.tensor = args[i];
            continue;
        }
        if (options.model_action == .adopt) {
            if (!std.mem.eql(u8, flag, "--force")) return error.UnknownOption;
            if (p.force) return error.DuplicateOption;
            p.force = true;
            continue;
        }
        // `inspect --pull` takes pull's flags; without `--pull` they conflict.
        const pulls = options.model_action == .pull or options.model_action == .inspect;
        // `rm` takes the companion choice and nothing else of pull's.
        const removes = options.model_action == .rm;
        // After a name, `--catalogue` is a second subject, not a flag.
        if (pulls and (std.mem.eql(u8, flag, "--catalogue") or std.mem.eql(u8, flag, "--full-catalogue"))) return error.ConflictingOptions;
        if (pulls and std.mem.eql(u8, flag, "--extra")) {
            if (!p.catalogue) return error.ConflictingOptions;
            if (p.extra) return error.DuplicateOption;
            p.extra = true;
            continue;
        }
        if (pulls and std.mem.eql(u8, flag, "--force")) {
            if (p.force) return error.DuplicateOption;
            p.force = true;
            continue;
        }
        if ((pulls or removes) and std.mem.eql(u8, flag, "--all")) {
            if (p.all) return error.DuplicateOption;
            p.all = true;
            continue;
        }
        if (pulls and std.mem.eql(u8, flag, "--variants")) {
            if (p.variants) return error.DuplicateOption;
            p.variants = true;
            continue;
        }
        if (removes and !std.mem.eql(u8, flag, "--with")) return error.UnknownOption;
        if (!pulls and !removes and !std.mem.eql(u8, flag, "--file") and !std.mem.eql(u8, flag, "--revision")) return error.UnknownOption;
        // An unknown last flag is unknown, not one missing its value.
        const takes_value = for ([_][]const u8{ "--file", "--revision", "--role", "--register", "--profile", "--with" }) |known| {
            if (std.mem.eql(u8, flag, known)) break true;
        } else false;
        if (!takes_value) return error.UnknownOption;
        i += 1;
        if (i == args.len) return error.MissingOptionValue;
        const value = args[i];
        if (std.mem.eql(u8, flag, "--file")) {
            if (p.file != null) return error.DuplicateOption;
            p.file = value;
        } else if (std.mem.eql(u8, flag, "--revision")) {
            if (p.revision != null) return error.DuplicateOption;
            p.revision = value;
        } else if (pulls and std.mem.eql(u8, flag, "--role")) {
            if (p.role != null) return error.DuplicateOption;
            p.role = model.Role.parse(value) orelse return error.UnknownRole;
            if (std.mem.eql(u8, value, "mtp")) options.old_spelling = mtp_notice;
        } else if (pulls and std.mem.eql(u8, flag, "--register")) {
            if (p.register != null) return error.DuplicateOption;
            if (value.len == 0 or std.mem.startsWith(u8, value, "--")) return error.MissingOptionValue;
            p.register = value;
        } else if (pulls and std.mem.eql(u8, flag, "--profile")) {
            if (p.profile != null) return error.DuplicateOption;
            p.profile = std.meta.stringToEnum(config.Profile, value) orelse return error.UnknownPromptProfile;
        } else if ((pulls or removes) and std.mem.eql(u8, flag, "--with")) {
            if (p.with.count() != 0) return error.DuplicateOption;
            var roles = std.mem.splitScalar(u8, value, ',');
            while (roles.next()) |item| {
                // `draft=<variant>` picks a draft other than the default.
                const eq = std.mem.indexOfScalar(u8, item, '=');
                const name = if (eq) |e| item[0..e] else item;
                const role = model.Role.parse(name) orelse return error.UnknownRole;
                if (role == .main) return error.UnknownRole;
                if (std.mem.eql(u8, name, "mtp")) options.old_spelling = mtp_notice;
                if (eq) |e| {
                    if (role != .draft or !pulls or item.len == e + 1) return error.UnknownRole;
                    p.draft_variant = item[e + 1 ..];
                }
                p.with.insert(role);
            }
            if (p.with.count() == 0) return error.MissingOptionValue;
        } else return error.UnknownOption;
    }
    // The catalogue pins every entry's files, commit, and companions.
    if (p.catalogue and (p.all or p.variants or p.with.count() != 0 or p.file != null or p.revision != null or p.role != null or p.register != null or p.profile != null)) return error.ConflictingOptions;
    // The picker is the person's choice at a terminal: it writes no JSON
    // (`--catalogue --json` does), and pins what the catalogue pins.
    if (p.full_catalogue and (options.json or p.all or p.variants or p.with.count() != 0 or p.file != null or p.revision != null or p.role != null or p.register != null or p.profile != null)) return error.ConflictingOptions;
    if (p.profile != null and p.register == null) return error.ConflictingOptions;
    if (p.variants and !p.all) return error.ConflictingOptions;
    if (options.ls.all and !options.ls.available) return error.ConflictingOptions;
    if (options.model_action == .rm and p.all and p.with.count() != 0) return error.ConflictingOptions;
    if (options.model_action == .inspect and !options.inspect_pull and (p.force or p.all or p.variants or p.with.count() != 0 or p.role != null or p.register != null)) return error.ConflictingOptions;
    return options;
}

/// `diag` receives the human-readable reason when a configuration error
/// unwinds (the key path and the rule it broke); `main` prints it beside
/// the error name. Nothing here logs, so the function is testable.
pub fn run(alloc: std.mem.Allocator, io: std.Io, environ: *const std.process.Environ.Map, options: Options, out: *std.Io.Writer, diag: *config.Diagnostic) !void {
    switch (options.command) {
        // Before anything that probes the terminal: a Tab waits on this.
        .complete => return completion.run(alloc, io, environ, options.words, out),
        .index => {
            try catalog.writeJson(out);
            return;
        },
        .completion => return out.writeAll(completion.script(options.shell)),
        else => {},
    }
    // Text reports are styled only on a terminal; `--json` never is.
    const ui: kit.Ui = if (options.json) .plain else kit.Ui.detect(environ, io, std.Io.File.stdout());
    if (options.old_spelling) |notice| std.log.warn("{s}", .{notice});
    switch (options.command) {
        .help => return help_text.write(out, ui, options.help_topic, version),
        .version => return out.writeAll("nuclis " ++ version ++ "\n"),
        // Compiles the kernels only: no model, root, or configuration.
        .bench => if (options.benchmark.kernel_stats) return bench.kernelStats(alloc, options.json, out, ui, diag),
        else => {},
    }
    // Every other command starts from the user root and the configuration
    // file beneath it (defaults when there is none); `--model` alone works
    // without a root.
    const root = try paths.root(alloc, environ.get("NUCLIS_HOME"), environ.get("HOME"));
    defer if (root) |dir| alloc.free(dir);
    const config_path: ?[]u8 = if (root) |dir| try paths.configPath(alloc, dir) else null;
    defer if (config_path) |p| alloc.free(p);
    if (options.command == .model) {
        // Needs the root (the models directory) and nothing from the
        // configuration file: a broken nuclis.json must not block a
        // download. The one exception is a pull by registry name, which
        // only the file can resolve.
        const dir = root orelse return error.MissingHome;
        switch (options.model_action) {
            .ls => {
                // The registry names what is listed; a file that fails to
                // load leaves the listing unannotated rather than blocked.
                var loaded: ?config.Loaded = config.load(alloc, io, .cwd(), config_path, diag) catch |err| blk: {
                    std.log.warn("{s}: {s}; listing without registry names", .{ config_path.?, if (diag.len > 0) diag.message() else @errorName(err) });
                    break :blk null;
                };
                defer if (loaded) |*l| l.deinit();
                return model.ls(alloc, io, dir, if (loaded) |l| l.config.models else .{}, if (loaded) |l| l.config.engine.model else null, options.ls, options.json, out, ui);
            },
            .adopt => return model.adopt(alloc, io, dir, options.pull.repo, options.pull.force, options.json, out, ui, diag),
            .inspect => {
                var judged = try model.inspect(alloc, io, environ, dir, options.pull, options.detail, options.json, out, ui, diag);
                defer judged.deinit();
                if (options.inspect_pull) try model.pullJudged(alloc, io, environ, dir, options.pull, config_path, judged, options.json, out, ui, diag);
                return;
            },
            // The registry decides which files other entries still use, so
            // a file that fails to load stops the removal.
            .rm => {
                var loaded = try config.load(alloc, io, .cwd(), config_path, diag);
                defer loaded.deinit();
                return model.rm(alloc, io, dir, loaded.config.models, options.pull, options.json, out, ui, diag);
            },
            .pull => {
                if (options.pull.catalogue) return model.pullCatalogue(alloc, io, environ, dir, options.pull, options.json, out, ui, diag);
                if (options.pull.full_catalogue) return model.pullFullCatalogue(alloc, io, environ, dir, options.pull, options.json, out, ui, diag);
                var pull_options = options.pull;
                pull_options.config_path = config_path;
                var loaded: ?config.Loaded = null;
                defer if (loaded) |*l| l.deinit();
                if (model.isRegistryName(options.pull.repo)) {
                    if (options.pull.register != null) {
                        diag.set("{s} is a registry entry already; --register names a new one for an owner/repo pull", .{options.pull.repo});
                        return error.ConflictingOptions;
                    }
                    loaded = try config.load(alloc, io, .cwd(), config_path, diag);
                    const entry = loaded.?.config.models.find(options.pull.repo) orelse {
                        if (catalog.renamedAudio(options.pull.repo)) |now| {
                            diag.set("{s} is now {s}: a speech model's name says CustomVoice or Base", .{ options.pull.repo, now });
                            return error.UnknownModel;
                        }
                        diag.set("{s} is not a catalogue name, an entry of the models registry in {s}, or an owner/repo id", .{ options.pull.repo, config_path.? });
                        return error.UnknownModel;
                    };
                    pull_options = try model.fromRegistry(options.pull, entry, diag);
                }
                return model.pull(alloc, io, environ, dir, pull_options, options.json, out, ui, diag);
            },
        }
    }
    if (options.command == .decide) return runDecide(alloc, io, root, config_path, options.words, out, ui, diag);
    if (options.command == .embed) return runEmbed(alloc, io, root, config_path, options.words, out, ui, diag);
    if (options.command == .transcribe) return runTranscribe(alloc, io, environ, root, config_path, options.words, out, ui, diag);
    if (options.command == .speak) {
        var loaded = try config.load(alloc, io, .cwd(), config_path, diag);
        defer loaded.deinit();
        var speak_step = kit.Step.init(io, environ);
        return speak.run(alloc, io, root, &loaded, options.words, out, ui, &speak_step, diag);
    }
    if (options.command == .voice) return voice_cli.run(alloc, io, root, options.words, out, ui, diag);
    if (options.command == .serve) return runServe(alloc, io, root, config_path, options.words, out, ui, diag);
    if (options.command == .agent and options.agent_action == .ls) {
        const dir = root orelse return error.MissingHome;
        const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", alloc);
        defer alloc.free(cwd);
        return agent.resume_mod.ls(alloc, io, dir, cwd, options.json, out, ui);
    }
    if (options.command == .agent and options.agent_action == .rm) {
        const dir = root orelse return error.MissingHome;
        const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", alloc);
        defer alloc.free(cwd);
        return removeSession(alloc, io, dir, cwd, options.session_id, out, ui, diag);
    }
    if (options.command == .agent and options.agent_action == .@"export") {
        const dir = root orelse return error.MissingHome;
        const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", alloc);
        defer alloc.free(cwd);
        return exportSession(alloc, io, dir, cwd, options.session_id, options.export_path, out, ui, diag);
    }
    if (options.command == .cache) {
        const dir = root orelse return error.MissingHome;
        return switch (options.cache_action) {
            .ls => {
                // The budget the directory counts against; an unreadable
                // file lists against the default rather than not at all.
                var budget = (config.Config.Cache{}).disk_bytes;
                if (config_path) |file| if (config.load(alloc, io, .cwd(), file, diag)) |loaded_value| {
                    var loaded = loaded_value;
                    defer loaded.deinit();
                    budget = loaded.config.cache.disk_bytes;
                } else |_| {
                    diag.len = 0;
                };
                return cache_cli.ls(alloc, io, dir, budget, options.json, out, ui);
            },
            .clear => cache_cli.clear(alloc, io, dir, out, ui),
        };
    }
    if (options.command == .config) {
        const file = config_path orelse return error.MissingHome;
        switch (options.config_action) {
            // A missing file is shown as the defaults it means; nothing is written.
            .show => {
                var loaded = try config.load(alloc, io, .cwd(), file, diag);
                defer loaded.deinit();
                var arena_state = std.heap.ArenaAllocator.init(alloc);
                defer arena_state.deinit();
                try config_cli.show(arena_state.allocator(), &loaded, out, options.json, ui);
            },
            .set => {
                const current = try config.readText(alloc, io, .cwd(), file, diag);
                defer if (current) |c| alloc.free(c);
                var edit = try config.set(alloc, current, file, options.set_key, options.set_value, diag);
                defer edit.deinit(alloc);
                // The schema accepted the value; the model must also be
                // reachable, or the next command fails on it.
                if (std.mem.eql(u8, options.set_key, "engine.model")) {
                    var loaded = try config.fromText(alloc, edit.text, file, diag);
                    defer loaded.deinit();
                    const path = try paths.modelPath(alloc, null, loaded.config.engine.model, root, loaded.config.models);
                    defer alloc.free(path);
                    std.Io.Dir.cwd().access(io, path, .{}) catch {
                        diag.set("engine.model {s}: no file at {s} (a registry entry, a catalogue name, or a path; `nuclis model ls` shows what is present)", .{ options.set_value, path });
                        return error.UnknownModel;
                    };
                }
                try config.write(io, .cwd(), file, edit.text);
                try renderSet(out, ui, options.set_key, edit.previous, options.set_value, file);
            },
        }
        return;
    }
    // A Hub URL is read remotely, as `model inspect` reads it.
    if (options.command == .inspect) if (options.model) |m| if (model.isHubReference(m)) {
        var judged = try model.inspect(alloc, io, environ, root, .{ .repo = m }, options.detail, options.json, out, ui, diag);
        defer judged.deinit();
        if (options.inspect_pull) try model.pullJudged(alloc, io, environ, root orelse return error.MissingHome, .{ .repo = m }, config_path, judged, options.json, out, ui, diag);
        return;
    };
    if (options.inspect_pull) {
        diag.set("--pull fetches what a remote inspection judged: give a Hub URL (`--model https://huggingface.co/…`), or use `nuclis model inspect <name|owner/repo> --pull`", .{});
        return error.ConflictingOptions;
    }
    if (options.command == .agent and options.yolo) {
        const interactive = !options.printing and (std.Io.File.stdin().isTty(io) catch false) and (std.Io.File.stdout().isTty(io) catch false);
        if (!interactive) {
            diag.set("--yolo requires an interactive terminal for explicit confirmation; for scripted disposable VMs, set agent.sandbox = \"off\" in nuclis.json", .{});
            return error.YoloRequiresTerminal;
        }
        if (!try confirmYolo(io, out, ui)) {
            try out.writeAll("Aborted.\n");
            return;
        }
    }
    var loaded = try config.load(alloc, io, .cwd(), config_path, diag);
    defer loaded.deinit();
    // A resume continues with the session's model, context, effort and
    // drafting, each unless a flag names its own, chosen before the engine
    // opens so the configured default never loads in its place.
    var flags = options.flags;
    const session_model: ?[]u8 = if (options.command == .agent) try adoptSession(alloc, io, root, &loaded, options, &flags) else null;
    defer if (session_model) |m| alloc.free(m);
    const model_arg: ?[]const u8 = options.model orelse session_model;
    const wanted = model_arg orelse loaded.config.engine.model;
    // `inspect` reads any model's file; the others run chat models only.
    if (options.command != .inspect) switch (catalog.kindOf(loaded.config.models, wanted)) {
        .generation => {},
        .decision => {
            diag.set("{s} is a decision model; `nuclis decide --model {s}` runs it", .{ wanted, wanted });
            return error.DecisionModel;
        },
        .embedding => {
            diag.set("{s} is an embedding model; `nuclis embed --model {s}` runs it", .{ wanted, wanted });
            return error.EmbeddingModel;
        },
        .speech, .transcription => |kind| {
            diag.set("{s} is a {s} model; `{s} --model {s}` runs it", .{ wanted, catalog.kindName(kind), catalog.command(kind), wanted });
            return error.AudioModel;
        },
    };
    const path = try paths.modelPath(alloc, model_arg, loaded.config.engine.model, root, loaded.config.models);
    defer alloc.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => {
            diag.set("no model file at {s} (engine.model or --model; `nuclis model ls` shows what is present, `nuclis model pull <name>` fetches it)", .{path});
            return error.ModelFileNotFound;
        },
        else => return err,
    };
    if (options.command != .inspect and options.command != .validate and options.command != .tokenize) previewNotice(path);
    // A file named by path takes the settings of the registry entry that
    // locates it, as its name would.
    const model_name: ?[]const u8 = if (model_arg) |m| (try paths.registryName(alloc, path, root, loaded.config.models)) orelse m else null;
    if (flags.draft != null or (if (config.resolve(&loaded, model_name, flags, .generate).entry) |e| e.generation.draft != null else false)) {
        const probe = config.resolve(&loaded, model_name, flags, .generate);
        _ = probe.draftFile() catch |err| {
            diag.set("{s} has no draft variant {s} in the index (`nuclis model ls --available -l` lists each model's variants)", .{ probe.model, probe.draft.? });
            return err;
        };
    }
    // Progress of a long command (a benchmark's runs, an evaluation's
    // windows) goes to stderr, apart from the result on stdout.
    var step = kit.Step.init(io, environ);
    // The LoRA adapters the model opens with: `--lora`, else the entry's
    // `loras`, as files (a Hub adapter downloaded once, before the engine opens).
    const opens_engine = options.command == .generate or options.command == .bench or options.command == .eval or options.command == .agent;
    var loras: lora_cli.Resolved = if (opens_engine)
        try lora_cli.resolve(alloc, io, environ, options.loraArgs(), config.resolve(&loaded, model_name, flags, .generate).loras, root, path, diag)
    else
        .init(alloc);
    defer loras.deinit();
    const kv_cache_dir: ?[]u8 = if (opens_engine) (if (root) |r| try paths.kvCachePath(alloc, r) else null) else null;
    defer if (kv_cache_dir) |d| alloc.free(d);
    var print_options = options.print;
    print_options.loras = loras.specs;
    var generation = options.generation;
    generation.loras = loras.specs;
    generation.kv_cache_dir = kv_cache_dir;
    var benchmark = options.benchmark;
    benchmark.loras = loras.specs;
    benchmark.kv_cache_dir = kv_cache_dir;
    var evaluation = options.evaluation;
    evaluation.loras = loras.specs;
    evaluation.kv_cache_dir = kv_cache_dir;
    // The engine reports an architecture without an adapter as a typed
    // error; the reason (which ids the tree has) is added here, where the
    // diagnostic lives.
    (switch (options.command) {
        .help, .version, .config, .model, .cache, .decide, .embed, .transcribe, .speak, .voice, .serve, .completion, .complete, .index => unreachable,
        .generate => generate.run(alloc, io, path, config.resolve(&loaded, model_name, options.flags, .generate), generation, options.json, out, ui),
        .bench => bench.run(alloc, io, path, config.resolve(&loaded, model_name, options.flags, .bench), benchmark, options.json, out, ui, &step),
        .tokenize => blk: {
            const resolved = config.resolve(&loaded, model_name, options.flags, .generate);
            break :blk tokenize.run(alloc, io, path, resolved.think, resolved.forced_profile, options.generation, options.json, out, ui);
        },
        .eval => eval.run(alloc, io, path, config.resolve(&loaded, model_name, options.flags, .bench), evaluation, options.json, out, ui, &step, diag),
        .agent => if (options.printing)
            agent.print_mode.run(alloc, io, environ, path, config.resolve(&loaded, model_name, flags, .agent), print_options, out, diag)
        else
            agent.run(alloc, io, environ, path, root, config.resolve(&loaded, model_name, flags, .agent), .{ .loaded = &loaded, .flags = options.flags, .model_given = options.model != null }, loras.specs, options.generation.seed, options.resume_id, options.system_prompt_file, options.yolo, out),
        .inspect, .validate => blk: {
            if (try isSafetensors(io, path)) {
                if (options.command == .validate) {
                    diag.set("{s}: a safetensors checkpoint; no text-generation family runs one (`decide` and `speak` do; `nuclis inspect --model` reads it)", .{path});
                    break :blk error.NotRunnable;
                }
                var checkpoint = inference.safetensors.Checkpoint.open(alloc, io, path, .{}) catch |err| {
                    switch (err) {
                        error.NoCheckpoint => diag.set("{s}: no .safetensors file or index directly in this directory", .{path}),
                        error.AmbiguousCheckpoint => diag.set("{s}: several .safetensors files and no model.safetensors or index; name the file", .{path}),
                        error.IndexMismatch => diag.set("{s}: the index and its shards disagree on which tensor lives where", .{path}),
                        else => {},
                    }
                    break :blk err;
                };
                defer checkpoint.deinit(io);
                var arena_state = std.heap.ArenaAllocator.init(alloc);
                defer arena_state.deinit();
                if (options.detail.metadata or options.detail.tensors) {
                    diag.set("{s}: --metadata and --tensors read GGUF files; a safetensors checkpoint lists its tensors' dtypes, and --tensor reads one", .{path});
                    break :blk error.UnsupportedFormat;
                }
                if (options.detail.tensor) |name| {
                    const ref = checkpoint.get(name) orelse {
                        diag.set("{s}: no tensor named {s} (names match in full, as the header spells them)", .{ path, name });
                        break :blk error.TensorNotFound;
                    };
                    const peek = try inspection.tensorPeek(arena_state.allocator(), ref);
                    try peek.render(arena_state.allocator(), out, options.json, ui);
                    break :blk {};
                }
                var result = try inspection.safetensorsSnapshot(arena_state.allocator(), &checkpoint, path);
                if (model.wantsExtras(options.detail)) {
                    const a = arena_state.allocator();
                    const there = if (options.detail.against) |text| try model.loadReference(a, alloc, io, environ, root, text, diag) else null;
                    const x = try model.extrasFor(a, try model.localInventory(a, alloc, io, path, diag), result.tensor_bytes, options.detail, there, diag);
                    result.layout = x.layout;
                    result.memory = x.memory;
                    result.against = x.against;
                }
                try result.render(arena_state.allocator(), out, options.json, ui);
                break :blk {};
            }
            if (options.command == .inspect) if (options.detail.tensor) |name| {
                const single_shard = if (inference.gguf.parseShardName(path)) |sn| sn.index > 1 else false;
                if (single_shard) {
                    var doc = try inference.gguf.open(alloc, io, path, .{});
                    defer doc.deinit();
                    const tensor = inspection.findTensor(doc, name) orelse {
                        diag.set("{s}: no tensor named {s} (names match in full; --tensors lists them)", .{ path, name });
                        break :blk error.TensorNotFound;
                    };
                    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
                    defer file.close(io);
                    const count: usize = @intCast(inspection.firstRowBytes(tensor)); // checked: bounded by `peek_row_bytes` (1 MiB)
                    var arena_state = std.heap.ArenaAllocator.init(alloc);
                    defer arena_state.deinit();
                    const row = try arena_state.allocator().alloc(u8, count);
                    const start = try std.math.add(u64, doc.data_offset, tensor.offset);
                    if (try file.readPositionalAll(io, row, start) != count) break :blk error.EndOfStream;
                    const peek = try inspection.ggufPeek(arena_state.allocator(), doc, tensor, row);
                    try peek.render(arena_state.allocator(), out, options.json, ui);
                    break :blk {};
                }
                var missing: inference.gguf.Missing = .{};
                var mapped = inference.weights.Mapped.openDiagnosed(alloc, io, path, &missing) catch |err| {
                    if (err == error.ShardMissing) if (missing.path()) |mp| diag.set("{s}: missing shard {s}", .{ path, mp });
                    break :blk err;
                };
                defer mapped.deinit(io);
                const tensor = inspection.findTensor(mapped.document, name) orelse {
                    diag.set("{s}: no tensor named {s} (names match in full; --tensors lists them)", .{ path, name });
                    break :blk error.TensorNotFound;
                };
                const bytes = try mapped.view().bytes(tensor);
                var arena_state = std.heap.ArenaAllocator.init(alloc);
                defer arena_state.deinit();
                const peek = try inspection.ggufPeekAt(arena_state.allocator(), mapped.set.shards[tensor.shard].data_offset, tensor, bytes[0..@intCast(inspection.firstRowBytes(tensor))]); // checked: bounded by `peek_row_bytes` and tensor byte length
                try peek.render(arena_state.allocator(), out, options.json, ui);
                break :blk {};
            };
            const inspect_single_shard = options.command == .inspect and (if (inference.gguf.parseShardName(path)) |sn| sn.index > 1 else false);
            if (inspect_single_shard) {
                var document = try inference.gguf.open(alloc, io, path, .{});
                defer document.deinit();
                var histogram: [32]inspection.EncodingCount = undefined;
                var result = try inspection.snapshot(document, path, &histogram);
                var arena_state = std.heap.ArenaAllocator.init(alloc);
                defer arena_state.deinit();
                if (options.detail.metadata) result.metadata = try inspection.metadataRows(arena_state.allocator(), document, try readDirectory(arena_state.allocator(), io, path, document));
                if (options.detail.tensors) result.tensors = try inspection.tensorRows(arena_state.allocator(), document);
                if (model.wantsExtras(options.detail)) {
                    const a = arena_state.allocator();
                    const there = if (options.detail.against) |text| try model.loadReference(a, alloc, io, environ, root, text, diag) else null;
                    const x = try model.extrasFor(a, try compare.fromGguf(a, document), result.tensor_bytes, options.detail, there, diag);
                    result.layout = x.layout;
                    result.memory = x.memory;
                    result.against = x.against;
                }
                try result.render(arena_state.allocator(), out, options.json, ui);
                break :blk {};
            }
            var missing: inference.gguf.Missing = .{};
            var set = inference.gguf.Set.openDiagnosed(alloc, io, path, .{}, null, &missing) catch |err| {
                if (err == error.ShardMissing) if (missing.path()) |mp| diag.set("{s}: missing shard {s}", .{ path, mp });
                break :blk err;
            };
            defer set.deinit();
            const document = set.document;
            if (options.command == .validate) {
                const adapter = try selectAdapter(&document, diag);
                const summary = try inference.chat.registry.validate(adapter, alloc, &document);
                var arena_state = std.heap.ArenaAllocator.init(alloc);
                defer arena_state.deinit();
                try validation.render(arena_state.allocator(), path, summary, out, options.json, ui);
            } else {
                var histogram: [32]inspection.EncodingCount = undefined;
                var arena_state = std.heap.ArenaAllocator.init(alloc);
                defer arena_state.deinit();
                var result = try inspection.snapshotSet(arena_state.allocator(), &set, path, &histogram);
                if (options.detail.metadata) result.metadata = try inspection.metadataRows(arena_state.allocator(), document, try readDirectory(arena_state.allocator(), io, path, document));
                if (options.detail.tensors) result.tensors = try inspection.tensorRowsSet(arena_state.allocator(), &set);
                if (model.wantsExtras(options.detail)) {
                    const a = arena_state.allocator();
                    const there = if (options.detail.against) |text| try model.loadReference(a, alloc, io, environ, root, text, diag) else null;
                    const x = try model.extrasFor(a, try compare.fromGguf(a, document), result.tensor_bytes, options.detail, there, diag);
                    result.layout = x.layout;
                    result.memory = x.memory;
                    if (result.memory) |*m| m.shards = @intCast(set.shards.len); // checked: `set.shards.len <= Limits.shard_count`
                    result.against = x.against;
                }
                try result.render(arena_state.allocator(), out, options.json, ui);
            }
            break :blk {};
        },
    }) catch |err| switch (err) {
        error.MetalNotEnabled => {
            diag.set("this binary was built without the Metal backend: rebuild with `zig build -Dmetal=true` (or `make metal`), or run with `--backend cpu`", .{});
            return err;
        },
        error.UnknownArchitecture => {
            if (diag.len == 0) diag.set("the model's general.architecture has no adapter; known: {s} (`nuclis model inspect` names the file's)", .{known_architectures});
            return err;
        },
        error.SessionNotFound => {
            const id = options.print.resume_id orelse options.resume_id orelse "";
            if (std.mem.eql(u8, id, agent.resume_mod.latest))
                diag.set("no saved session for this workspace yet (`nuclis agent ls` lists them under {s})", .{root orelse "~/.nuclis"})
            else
                diag.set("no saved session {s} for this workspace (`nuclis agent ls` and /resume list the sessions under {s})", .{ id, root orelse "~/.nuclis" });
            return err;
        },
        error.ShardMissing => {
            if (diag.len == 0) {
                if (paths.modelPath(alloc, options.model orelse "", loaded.config.engine.model, root, loaded.config.models) catch null) |mp| {
                    defer alloc.free(mp);
                    if (inference.gguf.firstMissingShard(alloc, io, mp, .{}) catch null) |missing_file| {
                        defer alloc.free(missing_file);
                        diag.set("{s}: missing shard {s}", .{ mp, missing_file });
                    }
                }
            }
            return err;
        },
        else => return err,
    };
}

/// For `agent --resume <id>` and `-c`: the session's last configuration
/// (`resume.lastConfig`) fills the flags the command line left unset: its
/// context size and effort always, its drafting when its model is the one
/// that opens. Returns the `--model` value that opens its model file, owned,
/// or null when `--model` was given, the file is gone, or there is no such
/// session (the agent then says why, when it replays).
fn adoptSession(alloc: std.mem.Allocator, io: std.Io, root: ?[]const u8, loaded: *const config.Loaded, options: Options, flags: *config.Flags) !?[]u8 {
    const id = (if (options.printing) options.print.resume_id else options.resume_id) orelse return null;
    if (std.mem.eql(u8, id, agent.resume_mod.pick)) return null;
    const cwd = std.Io.Dir.cwd().realPathFileAlloc(io, ".", alloc) catch return null;
    defer alloc.free(cwd);
    const found = agent.resume_mod.find(alloc, io, root orelse "", cwd, id) catch null;
    const session_path = found orelse return null;
    defer alloc.free(session_path);
    const stored = agent.session_log.load(alloc, io, .cwd(), session_path, null) catch return null;
    defer stored.deinit();
    const last = agent.resume_mod.lastConfig(stored);
    if (flags.ctx_size == null) flags.ctx_size = last.ctx_size;
    if (flags.think == null) flags.think = std.meta.stringToEnum(config.Effort, last.effort);
    if (options.model != null) return null;
    std.Io.Dir.cwd().access(io, last.model_path, .{}) catch return null;
    const model_arg = try paths.modelArgFor(alloc, last.model_path, last.model_name, root, loaded.config.models);
    // A file reached by its path alone has no entry to name its drafter:
    // drafting on is adopted only through a name.
    const named = !std.mem.eql(u8, model_arg, last.model_path);
    if (flags.speculative == null and (named or last.speculative == false)) flags.speculative = last.speculative;
    if (flags.draft_length == null and named) flags.draft_length = last.draft_length;
    return model_arg;
}

/// A `.safetensors` file, an index, or a directory (which only a
/// safetensors checkpoint can be; a GGUF is always one file).
fn isSafetensors(io: std.Io, path: []const u8) !bool {
    if (std.mem.endsWith(u8, path, ".safetensors") or std.mem.endsWith(u8, path, ".safetensors.index.json")) return true;
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    return stat.kind == .directory;
}

/// `nuclis agent rm <id>`: deletes the workspace's session `query` names
/// (a whole id or a prefix of exactly one) and its token-cache states.
fn removeSession(alloc: std.mem.Allocator, io: std.Io, root: []const u8, cwd: []const u8, query: []const u8, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    const found = try agent.resume_mod.match(alloc, io, root, cwd, query);
    defer found.deinit(alloc);
    switch (found) {
        .none => {
            diag.set("no saved session of {s} has an id starting {s} (`nuclis agent ls` lists them)", .{ cwd, query });
            return error.SessionNotFound;
        },
        .many => |matches| {
            var ids: [160]u8 = undefined;
            var w: std.Io.Writer = .fixed(&ids);
            for (matches, 0..) |m, i| w.print("{s}{s}", .{ if (i > 0) ", " else "", if (m.id.len > 8) m.id[0..8] else m.id }) catch break;
            diag.set("{d} sessions start {s} ({s}); give more of the id", .{ matches.len, query, w.buffered() });
            return error.AmbiguousSession;
        },
        .one => |summary| {
            const removed = try agent.resume_mod.delete(alloc, io, root, summary.path);
            var arena_state = std.heap.ArenaAllocator.init(alloc);
            defer arena_state.deinit();
            const a = arena_state.allocator();
            const prompt = try kit.text.clean(a, summary.first_prompt);
            try kit.blocks.result(out, ui, .ok, try std.fmt.allocPrint(a, "deleted {s}", .{try kit.text.clean(a, summary.id)}), try std.fmt.allocPrint(a, "{s}{s}{f}", .{ prompt, if (prompt.len > 0) " · " else "", kit.values.countIrregular(removed, "cached state", "cached states") }));
        },
    }
}

/// `agent export <id> [path]`: the session as markdown, derived from its
/// entries (what the model saw), at `path` or under `<root>/agent/exports/`.
fn exportSession(alloc: std.mem.Allocator, io: std.Io, root: []const u8, cwd: []const u8, query: []const u8, path: ?[]const u8, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    const found = try agent.resume_mod.match(alloc, io, root, cwd, query);
    defer found.deinit(alloc);
    const summary = switch (found) {
        .none => {
            diag.set("no saved session of {s} has an id starting {s} (`nuclis agent ls` lists them)", .{ cwd, query });
            return error.SessionNotFound;
        },
        .many => |matches| {
            diag.set("{d} sessions start {s}; give more of the id", .{ matches.len, query });
            return error.AmbiguousSession;
        },
        .one => |one| one,
    };
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var diagnostic: agent.session_log.Diagnostic = .{};
    const loaded = agent.session_log.load(a, io, .cwd(), summary.path, &diagnostic) catch |err| {
        var words: [64]u8 = undefined;
        diag.set("{s}, line {d}: {s}", .{ summary.path, diagnostic.line, errors.words(&words, @errorName(err)) });
        return err;
    };
    defer loaded.deinit();
    const target = path orelse try agent.session_log.exportPath(a, root, loaded.header.id, loaded.header.time);
    var document: std.Io.Writer.Allocating = .init(a);
    try agent.session_log.exportMarkdown(loaded, &document.writer);
    if (std.fs.path.dirname(target)) |parent| try std.Io.Dir.cwd().createDirPath(io, parent);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = target, .data = document.written() });
    try kit.blocks.result(out, ui, .ok, try std.fmt.allocPrint(a, "exported {s}", .{try kit.text.clean(a, summary.id)}), try std.fmt.allocPrint(a, "to {s}", .{try kit.text.clean(a, target)}));
}

/// `decide`: its own flags, a checkpoint directory rather than a GGUF file,
/// and none of the engine's keys.
fn runDecide(alloc: std.mem.Allocator, io: std.Io, root: ?[]const u8, config_path: ?[]const u8, words: []const []const u8, out: *std.Io.Writer, ui_detected: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const options = try decide.parseArgs(arena, words, diag);
    const ui: kit.Ui = if (options.json) .plain else ui_detected;
    var loaded = try config.load(alloc, io, .cwd(), config_path, diag);
    defer loaded.deinit();
    const name = options.model orelse loaded.config.decide.model;
    const located = try decision_catalog.locate(arena, io, root, loaded.config.models, name, true, diag);
    return decide.run(alloc, io, located.path, located.identity, options, out, ui, diag);
}

/// `embed`: its own flags, and a model of the embedding kind only.
fn runEmbed(alloc: std.mem.Allocator, io: std.Io, root: ?[]const u8, config_path: ?[]const u8, words: []const []const u8, out: *std.Io.Writer, ui_detected: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const options = try embed.parseArgs(arena, words, diag);
    const ui: kit.Ui = if (options.json) .plain else ui_detected;
    var loaded = try config.load(alloc, io, .cwd(), config_path, diag);
    defer loaded.deinit();
    const name = options.model orelse loaded.config.embed.model;
    const located = try embedding_catalog.locate(arena, io, root, loaded.config.models, name, diag);
    return embed.run(alloc, io, located.path, located.mmproj, located.identity, options, out, ui, diag);
}

/// `transcribe`: its own flags; `--model` (else `transcribe.model`) is a
/// transcription registry entry, catalogue name, or GGUF.
fn runTranscribe(alloc: std.mem.Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: ?[]const u8, config_path: ?[]const u8, words: []const []const u8, out: *std.Io.Writer, ui_detected: kit.Ui, diag: *config.Diagnostic) !void {
    const options = try transcribe.parseArgs(words, diag);
    const ui: kit.Ui = if (options.format != .text) .plain else ui_detected;
    var step = kit.Step.init(io, environ);
    var loaded = try config.load(alloc, io, .cwd(), config_path, diag);
    defer loaded.deinit();
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const located = try audio_catalog.locate(arena_state.allocator(), io, root, loaded.config.models, options.model orelse loaded.config.transcribe.model, .transcription, true, diag);
    previewNotice(located.directory);
    const recognizer = located.engine.?; // checked: `locate` sets it for a transcription model
    return transcribe.run(alloc, io, located.directory, recognizer, options, out, ui, &step, diag);
}

/// `serve`: the API over every model kind, each opened on its first request
/// unless `--model` names it.
fn runServe(alloc: std.mem.Allocator, io: std.Io, root: ?[]const u8, config_path: ?[]const u8, words: []const []const u8, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    var loaded = try config.load(alloc, io, .cwd(), config_path, diag);
    defer loaded.deinit();
    const options = try api.parseArgs(arena_state.allocator(), words, loaded.config.serve, diag);
    return api.serve(alloc, io, .{ .root = root, .loaded = &loaded, .registry = loaded.config.models, .default_model = loaded.config.decide.model, .version = version }, options, out, ui, diag);
}

/// The registry's architectures as one comma-separated list, joined at
/// compile time for the adapter diagnostics.
const known_architectures = blk: {
    var list: []const u8 = "";
    for (inference.chat.known, 0..) |name, i| list = list ++ (if (i > 0) ", " else "") ++ name;
    break :blk list;
};

/// The registry's adapter for an opened file, or `UnknownArchitecture`
/// with the file's id and the known ones in the diagnostic.
/// The file's bytes up to its tensor data (the parsed header bounds them),
/// owned by `arena`, for metadata that stays lazy in the Document.
fn readDirectory(arena: std.mem.Allocator, io: std.Io, path: []const u8, document: inference.gguf.Document) ![]const u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const bytes = try arena.alloc(u8, @intCast(document.directory_bytes));
    var buffer: [64 * 1024]u8 = undefined;
    var reader = file.reader(io, &buffer);
    try reader.interface.readSliceAll(bytes);
    return bytes;
}

fn selectAdapter(document: *const inference.gguf.Document, diag: *Diagnostic) !inference.chat.Adapter {
    const architecture = document.string("general.architecture") orelse "";
    return inference.chat.select(architecture) catch |err| {
        diag.set("no adapter for architecture \"{s}\"; known: {s}", .{ architecture, known_architectures });
        return err;
    };
}

/// On stderr, apart from the result: the model about to run is a preview,
/// and why.
fn previewNotice(path: []const u8) void {
    var buffer: [512]u8 = undefined;
    if (catalog.ofPath(path)) |a| if (catalog.notice(&buffer, a)) |line| std.log.warn("{s}", .{line});
}

/// `config set`: `✓ <key>  <was> → <now>`, then the file, muted; `<was>`
/// only when the file stated the key. Values came from the command line and
/// the file, so they are cleaned.
fn renderSet(out: *std.Io.Writer, ui: kit.Ui, key: []const u8, previous: ?[]const u8, value: []const u8, file: []const u8) !void {
    var buffer: [4096]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&buffer);
    const a = fba.allocator();
    try out.print("{s}{s}{s} {s}{s}{s}  ", .{ ui.on(.ok), ui.glyphs.ok, ui.off(.ok), ui.on(.id), try kit.text.clean(a, key), ui.off(.id) });
    if (previous) |p| try out.print("{s}{s} {s}{s} ", .{ ui.on(.muted), kit.text.clean(a, p) catch p, ui.glyphs.arrow, ui.off(.muted) });
    try out.print("{s}{s}{s}  {s}in {s}{s}\n", .{ ui.on(.changed), kit.text.clean(a, value) catch value, ui.off(.changed), ui.on(.muted), kit.text.clean(a, file) catch file, ui.off(.muted) });
}

test "completion takes one shell; the hidden command takes every word" {
    try std.testing.expectEqual(completion.Shell.zsh, (try parseArgs(&.{ "completion", "zsh" })).shell);
    try std.testing.expectError(error.MissingShell, parseArgs(&.{"completion"}));
    try std.testing.expectError(error.UnknownShell, parseArgs(&.{ "completion", "tcsh" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "completion", "fish", "bash" }));
    try std.testing.expectEqual(help_text.Topic.completion, (try parseArgs(&.{ "completion", "--help" })).help_topic.?);
    const words = try parseArgs(&.{ "__complete", "agent", "--model", "" });
    try std.testing.expect(words.command == .complete);
    try std.testing.expectEqual(@as(usize, 3), words.words.len);
    try std.testing.expectEqualStrings("", words.words[2]);
}

test "parse inspection and reject ambiguous or incomplete flags" {
    const options = try parseArgs(&.{ "inspect", "--json", "--model", "a.gguf" });
    try std.testing.expect(options.json);
    try std.testing.expectEqualStrings("a.gguf", options.model.?);
    try std.testing.expectError(error.MissingModelPath, parseArgs(&.{ "inspect", "--model", "--json" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "inspect", "--json", "--json" }));
    try std.testing.expectError(error.MissingPrompt, parseArgs(&.{"generate"}));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "inspect", "--typo" }));
    const peek = try parseArgs(&.{ "inspect", "--model", "laya", "--tensor", "temperature" });
    try std.testing.expectEqualStrings("temperature", peek.detail.tensor.?);
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "inspect", "--tensor" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "inspect", "--tensor", "a", "--tensor", "b" }));
    const listing = try parseArgs(&.{ "inspect", "--metadata", "--tensors" });
    try std.testing.expect(listing.detail.metadata and listing.detail.tensors);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "inspect", "--tensors", "--tensors" }));
    var remote_at: usize = 0;
    const remote = try parseModelArgs(&.{ "inspect", "o/r", "--file", "f.gguf", "--metadata", "--tensor", "x.weight" }, &remote_at);
    try std.testing.expect(remote.detail.metadata and !remote.detail.tensors);
    try std.testing.expectEqualStrings("x.weight", remote.detail.tensor.?);
    try std.testing.expectError(error.UnknownOption, parseModelArgs(&.{ "pull", "o/r", "--tensors" }, &remote_at));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--tensor", "a" }));
}

test "agent print mode takes a prompt, JSON lines, and a session file" {
    const short = try parseArgs(&.{ "agent", "-p", "hello" });
    try std.testing.expect(short.printing);
    try std.testing.expectEqualStrings("hello", short.print.prompt.?);
    try std.testing.expect(!short.print.json);
    const long = try parseArgs(&.{ "agent", "--print", "--prompt-file", "p.txt", "--json", "--session", "s.jsonl", "--think", "low" });
    try std.testing.expect(long.printing and long.json and long.print.json);
    try std.testing.expectEqualStrings("p.txt", long.print.prompt_file.?);
    try std.testing.expectEqualStrings("s.jsonl", long.print.session.?);
    try std.testing.expectEqual(.low, long.flags.think.?);
    // The seed is shared with the other generating commands.
    try std.testing.expectEqual(@as(u64, 7), (try parseArgs(&.{ "agent", "-p", "x", "--seed", "7" })).print.seed.?);
    // An interactive agent has no JSON form, and a printed turn needs a prompt.
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "--json" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "--session", "s.jsonl" }));
    try std.testing.expectError(error.MissingPrompt, parseArgs(&.{ "agent", "--print" }));
    try std.testing.expectError(error.ConflictingPromptSources, parseArgs(&.{ "agent", "-p", "a", "--prompt-file", "b" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "agent", "-p" }));
    // The other commands do not gain the agent's flags.
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--prompt", "a", "--session", "s" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "bench", "--prompt", "a", "-p", "x" }));
    // `--resume` works on the interactive surface and in print mode alike.
    const resumed = try parseArgs(&.{ "agent", "--resume", "abcdef" });
    try std.testing.expectEqualStrings("abcdef", resumed.resume_id.?);
    try std.testing.expect(!resumed.printing);
    const print_resume = try parseArgs(&.{ "agent", "-p", "hi", "--resume", "abcdef" });
    try std.testing.expectEqualStrings("abcdef", print_resume.print.resume_id.?);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "--resume", "a", "--resume", "b" }));
    // Alone, `--resume` opens the picker, or in print mode is the newest
    // session; a following flag is not an id.
    try std.testing.expectEqualStrings(agent.resume_mod.pick, (try parseArgs(&.{ "agent", "--resume" })).resume_id.?);
    try std.testing.expectEqualStrings(agent.resume_mod.latest, (try parseArgs(&.{ "agent", "--resume", "latest" })).resume_id.?);
    const latest_print = try parseArgs(&.{ "agent", "--resume", "-p", "hi" });
    try std.testing.expectEqualStrings(agent.resume_mod.latest, latest_print.print.resume_id.?);
    try std.testing.expectEqualStrings("hi", latest_print.print.prompt.?);
    // `-c` continues the newest session, on the interactive surface and in
    // print mode, where an empty workspace then starts a new one.
    for ([_][]const u8{ "-c", "--continue" }) |flag| {
        const continued = try parseArgs(&.{ "agent", flag });
        try std.testing.expectEqualStrings(agent.resume_mod.latest, continued.resume_id.?);
        try std.testing.expect(continued.continuing);
    }
    const continued_print = try parseArgs(&.{ "agent", "-c", "-p", "hi" });
    try std.testing.expectEqualStrings(agent.resume_mod.latest, continued_print.print.resume_id.?);
    try std.testing.expect(continued_print.print.continuing);
    try std.testing.expect(!(try parseArgs(&.{ "agent", "--resume", "-p", "hi" })).print.continuing);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "-c", "--resume", "ab" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "--resume", "-c" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--prompt", "a", "-c" }));
    // `agent ls` lists sessions; `--json` applies.
    const rm = try parseArgs(&.{ "agent", "rm", "ab12" });
    try std.testing.expect(rm.agent_action == .rm);
    try std.testing.expectEqualStrings("ab12", rm.session_id);
    try std.testing.expectError(error.MissingSessionId, parseArgs(&.{ "agent", "rm" }));
    const exported = try parseArgs(&.{ "agent", "export", "ab12", "out.md" });
    try std.testing.expect(exported.agent_action == .@"export");
    try std.testing.expectEqualStrings("ab12", exported.session_id);
    try std.testing.expectEqualStrings("out.md", exported.export_path.?);
    try std.testing.expect((try parseArgs(&.{ "agent", "export", "ab12" })).export_path == null);
    try std.testing.expectError(error.MissingSessionId, parseArgs(&.{ "agent", "export" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "export", "a", "b", "c" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "rm", "a", "b" }));
    try std.testing.expect((try parseArgs(&.{"cache"})).cache_action == .ls);
    try std.testing.expect((try parseArgs(&.{ "cache", "ls", "--json" })).json);
    try std.testing.expect((try parseArgs(&.{ "cache", "clear" })).cache_action == .clear);
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "cache", "clear", "--json" }));
    try std.testing.expectError(error.UnknownCacheAction, parseArgs(&.{ "cache", "purge" }));
    const listing = try parseArgs(&.{ "agent", "ls", "--json" });
    try std.testing.expect(listing.agent_action == .ls);
    try std.testing.expect(listing.json);
    try std.testing.expect((try parseArgs(&.{"agent"})).agent_action == .run);
    // A flag after a bare `--resume` is parsed as itself: print mode still wants its prompt.
    try std.testing.expectError(error.MissingPrompt, parseArgs(&.{ "agent", "--resume", "--print" }));
    // `--system-prompt` reaches both modes; it needs a value and is given once.
    const tuned = try parseArgs(&.{ "agent", "-p", "hi", "--system-prompt", "p.txt" });
    try std.testing.expectEqualStrings("p.txt", tuned.print.system_prompt.?);
    try std.testing.expectEqualStrings("p.txt", (try parseArgs(&.{ "agent", "--system-prompt", "p.txt" })).system_prompt_file.?);
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "agent", "--system-prompt" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "--system-prompt", "a", "--system-prompt", "b" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--system-prompt", "a" }));
    // `--skill` is print-mode only, needs a value, and is given once.
    const skilled = try parseArgs(&.{ "agent", "-p", "hi", "--skill", "tracker" });
    try std.testing.expectEqualStrings("tracker", skilled.print.skill.?);
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "--skill", "tracker" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "agent", "-p", "hi", "--skill" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "-p", "hi", "--skill", "a", "--skill", "b" }));
    // `--yolo` is accepted on `agent` once, refused on other commands, and confirmation requires exact `yolo`.
    try std.testing.expect((try parseArgs(&.{ "agent", "--yolo" })).yolo);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "--yolo", "--yolo" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--prompt", "hi", "--yolo" }));
    try std.testing.expect(yoloConfirmed("yolo"));
    try std.testing.expect(yoloConfirmed("  yolo\r\n"));
    try std.testing.expect(!yoloConfirmed(null));
    try std.testing.expect(!yoloConfirmed(""));
    try std.testing.expect(!yoloConfirmed("y"));
    try std.testing.expect(!yoloConfirmed("yes"));
    try std.testing.expect(!yoloConfirmed("YOLO"));
}

test "agent parses sampling and effort flags without a prompt" {
    const options = try parseArgs(&.{ "agent", "--think", "low", "--backend", "cpu", "--max-tokens", "8", "--temperature", "0.7" });
    try std.testing.expectEqual(.agent, options.command);
    try std.testing.expectEqual(.low, options.flags.think.?);
    try std.testing.expectEqual(.cpu, options.flags.backend.?);
    try std.testing.expectEqual(@as(usize, 8), options.flags.max_tokens.?);
    try std.testing.expect(options.flags.ctx_size == null);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "agent", "--think", "loud" }));
    // A flag the agent does not take is unknown, last or not; a known one without its value is missing it.
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "--raw" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--bogus" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "agent", "--think" }));
    // A forced prompt profile is a common option of every command that renders.
    try std.testing.expectEqual(.gemma4, (try parseArgs(&.{ "agent", "--prompt-profile", "gemma4" })).flags.prompt_profile.?);
    try std.testing.expectEqual(.gemma4, (try parseArgs(&.{ "tokenize", "--prompt", "a", "--prompt-profile", "gemma4" })).flags.prompt_profile.?);
    try std.testing.expectEqual(.qwen4, (try parseArgs(&.{ "bench", "--prompt", "a", "--prompt-profile", "qwen4" })).flags.prompt_profile.?);
    try std.testing.expectError(error.UnknownPromptProfile, parseArgs(&.{ "generate", "--prompt", "a", "--prompt-profile", "llama" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--prompt-profile", "gemma4", "--prompt-profile", "gemma4" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "--raw", "--think", "low" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "bench", "--prompt", "a", "--think", "low" }));
    // Speculative decoding: the switch and the draft length on every command
    // that generates; the host bound is `config.max_draft_length`.
    try std.testing.expect((try parseArgs(&.{ "generate", "--prompt", "a", "--speculative", "on" })).flags.speculative.?);
    try std.testing.expect(!(try parseArgs(&.{ "bench", "--prompt", "a", "--speculative", "off" })).flags.speculative.?);
    try std.testing.expectEqual(@as(usize, 2), (try parseArgs(&.{ "agent", "--speculative", "on", "--draft-length", "2" })).flags.draft_length.?);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--speculative", "maybe" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--draft-length", "0" }));
    try std.testing.expectEqual(@as(usize, 0), (try parseArgs(&.{ "bench", "--prompt", "a", "--draft-max-depth", "0" })).flags.draft_max_depth.?);
    try std.testing.expectEqual(@as(usize, 49152), (try parseArgs(&.{ "agent", "--draft-max-depth", "49152" })).flags.draft_max_depth.?);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--draft-max-depth", "99999999" }));
    try std.testing.expectEqual(config.ImageMaxTokens{ .tokens = 512 }, (try parseArgs(&.{ "generate", "--prompt", "a", "--image-max-tokens", "512" })).flags.image_max_tokens.?);
    try std.testing.expectEqual(config.ImageMaxTokens.auto, (try parseArgs(&.{ "agent", "--image-max-tokens", "auto" })).flags.image_max_tokens.?);
    try std.testing.expectEqual(@as(?usize, 0), (try parseArgs(&.{ "agent", "--thinking-budget", "0" })).flags.thinking_budget);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "agent", "--thinking-budget", "99999" }));
    try std.testing.expectEqual(@as(?usize, 64), (try parseArgs(&.{ "agent", "--max-steps", "64" })).flags.max_steps);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "agent", "--max-steps", "0" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "agent", "--max-steps", "129" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--image-max-tokens", "0" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--image-max-tokens", "4097" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--image-max-tokens", "most" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "bench", "--prompt", "a", "--image-max-tokens", "512" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--draft-length", "16" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--speculative", "on", "--speculative", "off" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--draft-length", "2", "--draft-length", "3" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "tokenize", "--prompt", "a", "--speculative", "on" }));
    const sampled = try parseArgs(&.{ "bench", "--prompt", "a", "--temperature", "0.7", "--top-k", "40", "--top-p", "0.95", "--seed", "3" });
    try std.testing.expectEqual(@as(f32, 0.7), sampled.flags.sampling.temperature.?);
    try std.testing.expectEqual(@as(usize, 40), sampled.flags.sampling.top_k.?);
    try std.testing.expectEqual(@as(f32, 0.95), sampled.flags.sampling.top_p.?);
    try std.testing.expectEqual(@as(u64, 3), sampled.benchmark.seed.?);
    try std.testing.expect(sampled.flags.sampling.min_p == null);
    try std.testing.expectEqual(.medium, (try parseArgs(&.{ "generate", "--prompt", "a", "--think", "medium" })).flags.think.?);
}

test "sampling flags are per-option overrides shared by generate, bench, and the agent" {
    // Unflagged: every override is null, so the profile (or bench's neutral
    // options) applies untouched.
    const plain = try parseArgs(&.{ "generate", "--prompt", "a" });
    try std.testing.expectEqual(config.Flags{}, plain.flags);
    try std.testing.expectEqual(inference.sampling.Options{ .temperature = 0.7, .top_p = 0.8, .top_k = 20, .presence_penalty = 1.5 }, inference.profiles.Profile.qwen4.samplingOptions(.off, plain.flags.sampling));
    const flagged = try parseArgs(&.{ "agent", "--min-p", "0.05", "--presence-penalty", "0.5", "--repetition-penalty", "1.1" });
    try std.testing.expectEqual(@as(f32, 0.05), flagged.flags.sampling.min_p.?);
    try std.testing.expectEqual(@as(f32, 0.5), flagged.flags.sampling.presence_penalty.?);
    try std.testing.expectEqual(@as(f32, 1.1), flagged.flags.sampling.repetition_penalty.?);
    try std.testing.expect(flagged.flags.sampling.temperature == null);
    const for_bench = try parseArgs(&.{ "bench", "--prompt", "a", "--min-p", "0.1", "--presence-penalty", "1.5", "--repetition-penalty", "1.2" });
    try std.testing.expectEqual(flagged.flags.sampling.min_p.? * 2, for_bench.flags.sampling.min_p.?);
    try std.testing.expectEqual(@as(f32, 1.5), for_bench.flags.sampling.presence_penalty.?);
    try std.testing.expectEqual(@as(f32, 1.2), for_bench.flags.sampling.repetition_penalty.?);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--min-p", "0.1", "--min-p", "0.2" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--presence-penalty", "1", "--presence-penalty", "1" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--repetition-penalty", "1", "--repetition-penalty", "1" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--min-p", "lots" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--presence-penalty", "" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "generate", "--prompt", "a", "--repetition-penalty" }));
    // Range validation of flags is the sampler's job (it runs before the model loads), not the parser's.
    try std.testing.expectEqual(@as(f32, 5), (try parseArgs(&.{ "generate", "--prompt", "a", "--min-p", "5" })).flags.sampling.min_p.?);
    try std.testing.expectError(error.InvalidSamplingOptions, inference.sampling.Sampler.init(0, inference.profiles.Profile.qwen4.samplingOptions(.off, .{ .min_p = 5 })));
}

test "config parses its positional action and rejects the model and generation flags" {
    // `init` and `sync` are retired: the file holds only what `set` wrote.
    try std.testing.expectError(error.UnknownConfigAction, parseArgs(&.{ "config", "init" }));
    try std.testing.expectError(error.UnknownConfigAction, parseArgs(&.{ "config", "sync" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "config", "show", "--discover" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "config", "show", "--dry-run" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "config", "show", "--prune" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "config", "show", "--json", "--json" }));
    const show = try parseArgs(&.{ "config", "show", "--json" });
    try std.testing.expectEqual(.config, show.command);
    try std.testing.expectEqual(.show, show.config_action);
    try std.testing.expect(show.json);
    try std.testing.expectError(error.MissingConfigAction, parseArgs(&.{"config"}));
    try std.testing.expectError(error.UnknownConfigAction, parseArgs(&.{ "config", "reset" }));
    const set = try parseArgs(&.{ "config", "set", "engine.model", "hauhau" });
    try std.testing.expectEqual(.set, set.config_action);
    try std.testing.expectEqualStrings("engine.model", set.set_key);
    try std.testing.expectEqualStrings("hauhau", set.set_value);
    try std.testing.expectError(error.MissingSetArguments, parseArgs(&.{ "config", "set", "engine.model" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "config", "set", "engine.model", "x", "--json" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "config", "show", "--model", "m.gguf" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "config", "show", "--ctx-size", "16" }));
    try std.testing.expectEqual(.help, (try parseArgs(&.{ "config", "--help" })).command);
}

test "config show and set run against NUCLIS_HOME without touching the real root" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var environ: std.process.Environ.Map = .init(alloc);
    defer environ.deinit();
    try environ.put("NUCLIS_HOME", root);
    try environ.put("LANG", "en_US.UTF-8");
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    var diag: config.Diagnostic = .{};
    // No file: every value with its layer, and nothing written.
    try run(alloc, io, &environ, try parseArgs(&.{ "config", "show" }), &out.writer, &diag);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "not found; built-in defaults") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), " catalogue\n") != null);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "nuclis.json", .{}));
    // set writes the one key, sparse, under the root it was given.
    out.clearRetainingCapacity();
    try run(alloc, io, &environ, try parseArgs(&.{ "config", "set", "generation.sampling.temperature", "0.7" }), &out.writer, &diag);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "✓ generation.sampling.temperature  0.7  in "));
    out.clearRetainingCapacity();
    try run(alloc, io, &environ, try parseArgs(&.{ "config", "set", "models.qwen4-35b-a3b.ctx_size", "16384" }), &out.writer, &diag);
    {
        const text = try tmp.dir.readFileAlloc(io, "nuclis.json", alloc, .limited(4096));
        defer alloc.free(text);
        try std.testing.expectEqualStrings(
            \\{
            \\  "schema_version": 1,
            \\  "generation": {
            \\    "sampling": {
            \\      "temperature": 0.7
            \\    }
            \\  },
            \\  "models": {
            \\    "qwen4-35b-a3b": {
            \\      "ctx_size": 16384
            \\    }
            \\  }
            \\}
            \\
        , text);
    }
    // A model that is not there is refused before the file changes.
    try std.testing.expectError(error.UnknownModel, run(alloc, io, &environ, try parseArgs(&.{ "config", "set", "engine.model", "missing.gguf" }), &out.writer, &diag));
    out.clearRetainingCapacity();
    try run(alloc, io, &environ, try parseArgs(&.{ "config", "show", "--json" }), &out.writer, &diag);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("found").?.bool);
    const sources = parsed.value.object.get("sources").?.object;
    try std.testing.expectEqualStrings("default", sources.get("engine.model").?.string);
    try std.testing.expectEqualStrings("file", sources.get("generation.sampling.temperature").?.string);
    try std.testing.expectEqualStrings("model", sources.get("engine.ctx_size").?.string);
    try std.testing.expectEqualStrings("default", sources.get("agent.think").?.string);
    try std.testing.expectEqual(@as(i64, 16384), parsed.value.object.get("effective").?.object.get("engine").?.object.get("ctx_size").?.integer);
    // The effective view carries every section the file can hold.
    inline for (@typeInfo(config.Config).@"struct".field_names) |name| {
        if (comptime std.mem.eql(u8, name, "schema_version") or std.mem.eql(u8, name, "models")) continue;
        try std.testing.expect(parsed.value.object.get("effective").?.object.get(name) != null);
    }
    // A broken file stops every model command with the key named, before any model is opened.
    try tmp.dir.writeFile(io, .{ .sub_path = "nuclis.json", .data = "{ \"schema_version\": 1, \"engine\": { \"ctx\": 1 } }" });
    try std.testing.expectError(error.UnknownConfigKey, run(alloc, io, &environ, try parseArgs(&.{ "generate", "--prompt", "hi" }), &out.writer, &diag));
    try std.testing.expectEqualStrings("unknown key engine.ctx", diag.message());
    try std.testing.expectError(error.UnknownConfigKey, run(alloc, io, &environ, try parseArgs(&.{ "config", "show" }), &out.writer, &diag));
    // No root at all: config needs one, model commands with --model do not need it to resolve the path.
    var empty: std.process.Environ.Map = .init(alloc);
    defer empty.deinit();
    try std.testing.expectError(error.MissingHome, run(alloc, io, &empty, try parseArgs(&.{ "config", "show" }), &out.writer, &diag));
    try std.testing.expectError(error.MissingHome, run(alloc, io, &empty, try parseArgs(&.{ "inspect", "--json" }), &out.writer, &diag));
    // A model that is not there fails before anything opens, naming the resolved path.
    try tmp.dir.writeFile(io, .{ .sub_path = "nuclis.json", .data = "{ \"schema_version\": 1 }" });
    try std.testing.expectError(error.ModelFileNotFound, run(alloc, io, &environ, try parseArgs(&.{ "inspect", "--json" }), &out.writer, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "/models/unsloth/Qwen4-35B-A3B-GGUF/") != null);
    try std.testing.expectError(error.ModelFileNotFound, run(alloc, io, &environ, try parseArgs(&.{ "inspect", "--model", "missing.gguf" }), &out.writer, &diag));
    try std.testing.expectEqualStrings("no model file at missing.gguf", diag.message()[0.."no model file at missing.gguf".len]);
}

test "model parses its action, the positional repository, and its own flags only" {
    const pull = try parseArgs(&.{ "model", "pull", "unsloth/Qwen4-35B-A3B-GGUF", "--file", "MTP/mtp.gguf", "--revision", "main", "--role", "mtp", "--force", "--json" });
    try std.testing.expectEqual(.model, pull.command);
    try std.testing.expectEqual(.pull, pull.model_action);
    try std.testing.expectEqualStrings("unsloth/Qwen4-35B-A3B-GGUF", pull.pull.repo);
    try std.testing.expectEqualStrings("MTP/mtp.gguf", pull.pull.file.?);
    try std.testing.expectEqualStrings("main", pull.pull.revision.?);
    // `mtp` is the old name of the draft role: it parses, with a notice.
    try std.testing.expectEqual(model.Role.draft, pull.pull.role.?);
    try std.testing.expect(pull.old_spelling != null);
    try std.testing.expect(pull.pull.force and pull.json);
    const plain = try parseArgs(&.{ "model", "pull", "a/b" });
    try std.testing.expect(plain.pull.file == null and plain.pull.revision == null and plain.pull.role == null and !plain.pull.force and !plain.json);
    try std.testing.expect(plain.pull.with.count() == 0 and !plain.pull.all);
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--dry-run" }));
    const with = try parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "mmproj,draft" });
    try std.testing.expect(with.pull.with.contains(.mmproj) and with.pull.with.contains(.draft) and !with.pull.with.contains(.imatrix));
    try std.testing.expect(with.old_spelling == null and with.pull.draft_variant == null);
    const old = try parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "mtp" });
    try std.testing.expect(old.pull.with.contains(.draft) and old.old_spelling != null);
    const variant = try parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "mmproj,draft=dspark" });
    try std.testing.expectEqualStrings("dspark", variant.pull.draft_variant.?);
    try std.testing.expectError(error.UnknownRole, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "mmproj=x" }));
    try std.testing.expectError(error.UnknownRole, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "draft=" }));
    try std.testing.expectError(error.UnknownRole, parseArgs(&.{ "model", "rm", "qwen4-35b-a3b", "--with", "draft=dspark" }));
    try std.testing.expect((try parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--all" })).pull.all);
    const every = try parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--all", "--variants" });
    try std.testing.expect(every.pull.all and every.pull.variants);
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--variants" }));
    const registered = try parseArgs(&.{ "model", "pull", "HauhauCS/Gemma4", "--file", "g.gguf", "--register", "hauhau", "--profile", "gemma4" });
    try std.testing.expectEqualStrings("hauhau", registered.pull.register.?);
    try std.testing.expectEqual(.gemma4, registered.pull.profile.?);
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "pull", "HauhauCS/Gemma4", "--file", "g.gguf", "--profile", "gemma4" }));
    try std.testing.expectError(error.UnknownPromptProfile, parseArgs(&.{ "model", "pull", "a/b", "--register", "x", "--profile", "llama" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "model", "pull", "a/b", "--register", "--json" }));
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "inspect", "a/b", "--register", "x" }));
    try std.testing.expectError(error.UnknownRole, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "main" }));
    try std.testing.expectError(error.UnknownRole, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "mmproj,eagle" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--with", "mtp", "--with", "mmproj" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "model", "pull", "qwen4-35b-a3b", "--all", "--all" }));
    const ls = try parseArgs(&.{ "model", "ls", "--json" });
    try std.testing.expectEqual(.ls, ls.model_action);
    try std.testing.expect(ls.json and !ls.ls.long and !ls.ls.available);
    const long = try parseArgs(&.{ "model", "ls", "-l", "--available", "--all" });
    try std.testing.expect(long.ls.long and long.ls.available and long.ls.all);
    try std.testing.expect((try parseArgs(&.{ "model", "ls", "--long" })).ls.long);
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "ls", "--all" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "model", "ls", "-l", "--long" }));
    const adopt = try parseArgs(&.{ "model", "adopt", "o/r/f.gguf", "--force", "--json" });
    try std.testing.expectEqual(.adopt, adopt.model_action);
    try std.testing.expectEqualStrings("o/r/f.gguf", adopt.pull.repo);
    try std.testing.expect(adopt.pull.force and adopt.json);
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "adopt" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "adopt", "f.gguf", "--with", "mmproj" }));
    try std.testing.expectEqual(.help, (try parseArgs(&.{ "model", "--help" })).command);
    try std.testing.expectError(error.MissingModelAction, parseArgs(&.{"model"}));
    try std.testing.expectError(error.UnknownModelAction, parseArgs(&.{ "model", "delete" }));
    // rm: the name, the companion choice, --json; nothing else of pull's.
    const rm = try parseArgs(&.{ "model", "rm", "qwen4-35b-a3b", "--with", "mmproj,draft", "--json" });
    try std.testing.expectEqual(.rm, rm.model_action);
    try std.testing.expectEqualStrings("qwen4-35b-a3b", rm.pull.repo);
    try std.testing.expect(rm.pull.with.contains(.mmproj) and rm.pull.with.contains(.draft) and rm.json);
    try std.testing.expect((try parseArgs(&.{ "model", "rm", "laya", "--all" })).pull.all);
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "rm" }));
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "rm", "--all" }));
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "rm", "qwen4-35b-a3b", "--all", "--with", "mtp" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "rm", "qwen4-35b-a3b", "--force" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "rm", "qwen4-35b-a3b", "--file", "x.gguf" }));
    try std.testing.expectError(error.UnknownRole, parseArgs(&.{ "model", "rm", "qwen4-35b-a3b", "--with", "main" }));
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "pull" }));
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "pull", "--file", "x.gguf" }));
    // --catalogue stands in for the name and takes only --extra, --force,
    // and --json; --extra goes with nothing else.
    const whole = try parseArgs(&.{ "model", "pull", "--catalogue", "--force", "--json" });
    try std.testing.expect(whole.pull.catalogue and whole.pull.force and whole.json and whole.pull.repo.len == 0 and !whole.pull.extra);
    try std.testing.expect((try parseArgs(&.{ "model", "pull", "--catalogue", "--extra" })).pull.extra);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "model", "pull", "--catalogue", "--extra", "--extra" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "ls", "--extra" }));
    for ([_][]const []const u8{
        &.{ "model", "pull", "laya", "--extra" },
        &.{ "model", "pull", "a/b", "--extra" },
        &.{ "model", "pull", "--catalogue", "--all" },
        &.{ "model", "pull", "--catalogue", "--with", "draft" },
        &.{ "model", "pull", "--catalogue", "--revision", "main" },
        &.{ "model", "pull", "--catalogue", "--register", "x" },
        &.{ "model", "pull", "laya", "--catalogue" },
    }) |argv| try std.testing.expectError(error.ConflictingOptions, parseArgs(argv));
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "inspect", "--catalogue" }));
    // --full-catalogue stands in for the name too, and takes only --force:
    // the picker writes no JSON.
    const picked = try parseArgs(&.{ "model", "pull", "--full-catalogue", "--force" });
    try std.testing.expect(picked.pull.full_catalogue and picked.pull.force and !picked.pull.catalogue and picked.pull.repo.len == 0 and !picked.json);
    try std.testing.expect((try parseArgs(&.{ "model", "pull", "--full-catalogue" })).pull.full_catalogue);
    for ([_][]const []const u8{
        &.{ "model", "pull", "--full-catalogue", "--catalogue" },
        &.{ "model", "pull", "--catalogue", "--full-catalogue" },
        &.{ "model", "pull", "--full-catalogue", "--extra" },
        &.{ "model", "pull", "--full-catalogue", "--all" },
        &.{ "model", "pull", "--full-catalogue", "--with", "draft" },
        &.{ "model", "pull", "--full-catalogue", "--revision", "main" },
        &.{ "model", "pull", "--full-catalogue", "--register", "x" },
        &.{ "model", "pull", "--full-catalogue", "--json" },
        &.{ "model", "pull", "laya", "--full-catalogue" },
    }) |argv| try std.testing.expectError(error.ConflictingOptions, parseArgs(argv));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "model", "pull", "--full-catalogue", "--force", "--force" }));
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "inspect", "--full-catalogue" }));
    try std.testing.expectError(error.UnknownRole, parseArgs(&.{ "model", "pull", "a/b", "--role", "eagle" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "model", "pull", "a/b", "--file", "x", "--file", "y" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "model", "pull", "a/b", "--revision" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "pull", "a/b", "--model", "m.gguf" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "ls", "--force" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "model", "ls", "--file", "x" }));
    // inspect: the repository, --file, --revision, --json; nothing of pull's.
    const inspect = try parseArgs(&.{ "model", "inspect", "a/b", "--file", "x.gguf", "--revision", "v1", "--json" });
    try std.testing.expectEqual(.inspect, inspect.model_action);
    try std.testing.expectEqualStrings("a/b", inspect.pull.repo);
    try std.testing.expectEqualStrings("x.gguf", inspect.pull.file.?);
    try std.testing.expectEqualStrings("v1", inspect.pull.revision.?);
    try std.testing.expect(inspect.json);
    try std.testing.expectEqualStrings("qwen4-35b-a3b", (try parseArgs(&.{ "model", "inspect", "qwen4-35b-a3b" })).pull.repo);
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "inspect" }));
    try std.testing.expectError(error.MissingRepository, parseArgs(&.{ "model", "inspect", "--file", "x.gguf" }));
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "inspect", "a/b", "--force" }));
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "inspect", "a/b", "--all" }));
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "inspect", "a/b", "--with", "mtp" }));
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "model", "inspect", "a/b", "--role", "mtp" }));
}

test "model ls runs against NUCLIS_HOME and needs no configuration file" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var environ: std.process.Environ.Map = .init(alloc);
    defer environ.deinit();
    try environ.put("NUCLIS_HOME", root);
    // A broken configuration must not block model commands. Its warning is
    // expected; above `warn` it stays off stderr, where the build runner
    // would print the run as a failed command.
    std.testing.log_level = .err;
    defer std.testing.log_level = .warn;
    try tmp.dir.writeFile(io, .{ .sub_path = "nuclis.json", .data = "{ \"schema_version\": 1, \"engine\": { \"ctx\": 1 } }" });
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    var diag: config.Diagnostic = .{};
    try run(alloc, io, &environ, try parseArgs(&.{ "model", "ls" }), &out.writer, &diag);
    // A fresh root lists nothing installed and points at the catalogue (the
    // broken file is a warning on stderr).
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "nothing installed") != null);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models", .{}));
    out.clearRetainingCapacity();
    try run(alloc, io, &environ, try parseArgs(&.{ "model", "ls", "--available" }), &out.writer, &diag);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "qwen4-35b-a3b ") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "not pulled") != null);
    var empty: std.process.Environ.Map = .init(alloc);
    defer empty.deinit();
    try std.testing.expectError(error.MissingHome, run(alloc, io, &empty, try parseArgs(&.{ "model", "ls" }), &out.writer, &diag));
    try std.testing.expectError(error.MissingRepository, run(alloc, io, &environ, .{ .command = .model, .model_action = .pull }, &out.writer, &diag));
    try std.testing.expectError(error.MissingRepository, run(alloc, io, &environ, .{ .command = .model, .model_action = .inspect }, &out.writer, &diag));
    // A pull by registry name is the one model command that reads the
    // file: the broken file above stops it with the key named ...
    try std.testing.expectError(error.UnknownConfigKey, run(alloc, io, &environ, try parseArgs(&.{ "model", "pull", "gemma" }), &out.writer, &diag));
    // ... a valid file without the entry names the three forms ...
    try tmp.dir.writeFile(io, .{ .sub_path = "nuclis.json", .data = "{ \"schema_version\": 1, \"models\": { \"local\": { \"path\": \"/scratch/x.gguf\" } } }" });
    try std.testing.expectError(error.UnknownModel, run(alloc, io, &environ, try parseArgs(&.{ "model", "pull", "gemma" }), &out.writer, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "gemma is not a catalogue name, an entry of the models registry in ") != null);
    // ... and an entry that names a path has nothing to pull.
    try std.testing.expectError(error.NotPullable, run(alloc, io, &environ, try parseArgs(&.{ "model", "pull", "local" }), &out.writer, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "local names a local path (/scratch/x.gguf)") != null);
    // A registry entry resolves `--model` and `engine.model` to its path before anything opens.
    try std.testing.expectError(error.ModelFileNotFound, run(alloc, io, &environ, try parseArgs(&.{ "inspect", "--model", "local" }), &out.writer, &diag));
    try std.testing.expect(std.mem.startsWith(u8, diag.message(), "no model file at /scratch/x.gguf"));
    try tmp.dir.writeFile(io, .{ .sub_path = "nuclis.json", .data = "{ \"schema_version\": 1, \"engine\": { \"model\": \"g\" }, \"models\": { \"g\": { \"repo\": \"a/b\", \"file\": \"g.gguf\" } } }" });
    try std.testing.expectError(error.ModelFileNotFound, run(alloc, io, &environ, try parseArgs(&.{ "inspect", "--json" }), &out.writer, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "/models/a/b/g.gguf") != null);
}

// The `app` package's tests run in its own compilation unit (`build.zig`).
test {
    _ = agent;
    _ = model;
    _ = inspection;
    _ = @import("inspect_extras.zig");
    _ = validation;
    _ = help_text;
    _ = tokenize;
    _ = bench;
    _ = generate;
    _ = eval;
    _ = config_cli;
    _ = cache_cli;
    _ = voice_cli;
    _ = completion;
    _ = decide;
    _ = embed;
    _ = speak;
    _ = transcribe;
}

test "bench parses shared prompt flags and its own repetition flags" {
    const options = try parseArgs(&.{ "bench", "--prompt-file", "p.txt", "--repeat", "5", "--warmup", "0", "--backend", "metal", "--json" });
    try std.testing.expectEqual(.bench, options.command);
    try std.testing.expectEqualStrings("p.txt", options.benchmark.prompt_file.?);
    try std.testing.expectEqual(@as(usize, 5), options.benchmark.repeat.?);
    try std.testing.expectEqual(@as(usize, 0), options.benchmark.warmup.?);
    try std.testing.expectEqual(.metal, options.flags.backend.?);
    try std.testing.expectError(error.MissingPrompt, parseArgs(&.{"bench"}));
    try std.testing.expectError(error.ConflictingPromptSources, parseArgs(&.{ "bench", "--prompt", "a", "--prompt-file", "b" }));
    const tokens = try parseArgs(&.{ "bench", "--prompt-tokens", "ids.json", "--max-tokens", "128" });
    try std.testing.expectEqualStrings("ids.json", tokens.benchmark.prompt_tokens.?);
    try std.testing.expect(tokens.benchmark.prompt == null and tokens.benchmark.prompt_file == null);
    try std.testing.expectError(error.ConflictingPromptSources, parseArgs(&.{ "bench", "--prompt-tokens", "a", "--prompt-file", "b" }));
    try std.testing.expectError(error.ConflictingPromptSources, parseArgs(&.{ "bench", "--prompt-tokens", "a", "--raw" }));
    const generate_tokens = try parseArgs(&.{ "generate", "--prompt-tokens", "ids.json" });
    try std.testing.expectEqualStrings("ids.json", generate_tokens.generation.prompt_tokens.?);
    try std.testing.expectError(error.ConflictingPromptSources, parseArgs(&.{ "generate", "--prompt-tokens", "a", "--raw" }));
    try std.testing.expectError(error.ConflictingPromptSources, parseArgs(&.{ "generate", "--prompt-tokens", "a", "--prompt", "b" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "tokenize", "--prompt-tokens", "a" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "bench", "--prompt", "a", "--logits", "l.f32" }));
    try std.testing.expect((try parseArgs(&.{ "bench", "--prompt", "a", "--profile" })).benchmark.profile);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "bench", "--prompt", "a", "--profile", "--profile" }));
    try std.testing.expect((try parseArgs(&.{ "bench", "--kernel-stats", "--json" })).benchmark.kernel_stats);
    try std.testing.expectError(error.ConflictingOptions, parseArgs(&.{ "bench", "--kernel-stats", "--prompt", "a" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "bench", "--kernel-stats", "--kernel-stats" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--kernel-stats", "--prompt", "a" }));
    try std.testing.expectEqualStrings("t.gputrace", (try parseArgs(&.{ "bench", "--prompt", "a", "--capture", "t.gputrace" })).benchmark.capture.?);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "bench", "--prompt", "a", "--capture", "a", "--capture", "b" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--prompt", "a", "--capture", "t.gputrace" }));
    const verify = (try parseArgs(&.{ "bench", "--prompt", "a", "--prefix-cache", "d", "--verify-rows", "4", "--accept", "2" })).benchmark;
    try std.testing.expectEqualStrings("d", verify.prefix_cache.?);
    try std.testing.expectEqual(@as(usize, 4), verify.verify_rows.?);
    try std.testing.expectEqual(@as(usize, 2), verify.accept.?);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "bench", "--prompt", "a", "--verify-rows", "0" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--prompt", "a", "--verify-rows", "2" }));
    try std.testing.expectEqual(@as(f32, 0.5), (try parseArgs(&.{ "bench", "--prompt", "a", "--draft-p-min", "0.5" })).benchmark.draft_p_min.?);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "bench", "--prompt", "a", "--draft-p-min", "1.5" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "bench", "--prompt", "a", "--draft-p-min", "nan" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "agent", "--draft-p-min", "0.5" }));
    try std.testing.expectEqual(@as(f32, 0.4), (try parseArgs(&.{ "bench", "--prompt", "a", "--draft-chain-min", "0.4" })).benchmark.draft_chain_min.?);
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "bench", "--prompt", "a", "--draft-chain-min", "-0.1" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--draft-chain-min", "0.4" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--profile", "--prompt", "a" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "generate", "--prompt", "a", "--repeat", "1" }));
}

test "validation uses the shared model flags and supports command help" {
    const options = try parseArgs(&.{ "validate", "--model", "model.gguf", "--json" });
    try std.testing.expectEqual(.validate, options.command);
    try std.testing.expect(options.json);
    try std.testing.expectEqualStrings("model.gguf", options.model.?);
    try std.testing.expectEqual(.help, (try parseArgs(&.{ "validate", "--help" })).command);
}

test "generation parses bounds and rejects duplicate or malformed options" {
    const options = try parseArgs(&.{ "generate", "--prompt", "Hi", "--max-tokens", "2", "--ctx-size", "16", "--raw" });
    try std.testing.expectEqual(@as(usize, 2), options.flags.max_tokens.?);
    try std.testing.expectEqual(@as(usize, 16), options.flags.ctx_size.?);
    try std.testing.expectEqual(@as(usize, 262144), (try parseArgs(&.{ "generate", "--prompt", "Hi", "--ctx-size", "256k" })).flags.ctx_size.?);
    try std.testing.expectEqual(@as(usize, 8192), (try parseArgs(&.{ "agent", "--max-tokens", "8k", "--thinking-budget", "4k", "--draft-max-depth", "32k" })).flags.max_tokens.?);
    try std.testing.expectEqual(@as(usize, 32768), (try parseArgs(&.{ "eval", "--file", "wiki.raw", "--ctx-size", "32k" })).evaluation.ctx.?);
    try std.testing.expect(options.generation.raw);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--prompt", "b" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "generate", "--prompt", "a", "--backend", "cpu", "--backend", "metal" }));
    try std.testing.expectEqual(.f32, (try parseArgs(&.{ "generate", "--prompt", "a", "--kv", "f32" })).flags.kv.?);
    try std.testing.expectEqual(.f16, (try parseArgs(&.{ "bench", "--prompt", "a", "--kv", "f16" })).flags.kv.?);
    try std.testing.expect(options.flags.kv == null);
    try std.testing.expectError(error.UnsupportedKvPrecision, parseArgs(&.{ "agent", "--kv", "f64" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "--kv", "f16", "--kv", "f32" }));
    const paged = try parseArgs(&.{ "generate", "--prompt", "a", "--kv-paging", "memory", "--kv-cache-mb", "512", "--kv-read-target", "32", "--kv-index-overlay", "/tmp/idx.safetensors" });
    try std.testing.expectEqual(config.KvPaging.Mode.memory, paged.flags.kv_paging.?);
    try std.testing.expectEqual(@as(usize, 512), paged.flags.kv_cache_mb.?);
    try std.testing.expectEqual(@as(usize, 32), paged.flags.kv_read_target.?);
    try std.testing.expectEqualStrings("/tmp/idx.safetensors", paged.flags.kv_index_overlay.?);
    try std.testing.expectEqual(config.KvPaging.Mode.ssd, (try parseArgs(&.{ "bench", "--prompt", "a", "--kv-paging", "ssd" })).flags.kv_paging.?);
    try std.testing.expectEqual(config.KvPaging.Mode.memory, (try parseArgs(&.{ "eval", "--file", "w.txt", "--kv-paging", "memory", "--kv-cache-mb", "256" })).flags.kv_paging.?);
    try std.testing.expectError(error.UnsupportedKvPagingMode, parseArgs(&.{ "agent", "--kv-paging", "nvme" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--kv-cache-mb", "16" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--kv-read-target", "0" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "agent", "--kv-paging", "off", "--kv-paging", "memory" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "generate", "--prompt", "a", "--max-tokens", "-1" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "generate", "--prompt" }));
}

test "eval takes a text file, its window, and the engine's precision flags" {
    const options = try parseArgs(&.{ "eval", "--file", "wiki.test.raw", "--ctx-size", "512", "--chunks", "8", "--reference", "r.json", "--write-reference", "w.json", "--backend", "metal", "--kv", "f32", "--model", "m.gguf", "--json" });
    try std.testing.expectEqual(.eval, options.command);
    try std.testing.expectEqualStrings("wiki.test.raw", options.evaluation.file.?);
    try std.testing.expectEqual(@as(usize, 512), options.evaluation.ctx.?);
    try std.testing.expectEqual(@as(usize, 8), options.evaluation.chunks.?);
    try std.testing.expectEqualStrings("r.json", options.evaluation.reference.?);
    try std.testing.expectEqualStrings("w.json", options.evaluation.write_reference.?);
    try std.testing.expectEqual(.f32, options.flags.kv.?);
    // The window is the command's own, never the configuration's context.
    try std.testing.expect(options.flags.ctx_size == null);
    try std.testing.expect(options.json);
    try std.testing.expectError(error.MissingTextFile, parseArgs(&.{"eval"}));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "eval", "--file", "t", "--chunks", "0" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "eval", "--file", "t", "--file", "u" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "eval", "--file", "t", "--prompt", "a" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "eval", "--raw", "--file", "t" }));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "eval", "--file" }));
}

test "tokenize takes the prompt, the rendering, and the effort only" {
    const options = try parseArgs(&.{ "tokenize", "--prompt-file", "p.txt", "--raw", "--think", "low", "--model", "m.gguf", "--json" });
    try std.testing.expectEqual(.tokenize, options.command);
    try std.testing.expectEqualStrings("p.txt", options.generation.prompt_file.?);
    try std.testing.expect(options.generation.raw and options.json);
    try std.testing.expectEqual(.low, options.flags.think.?);
    try std.testing.expectEqualStrings("m.gguf", options.model.?);
    try std.testing.expectError(error.MissingPrompt, parseArgs(&.{"tokenize"}));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "tokenize", "--prompt", "a", "--backend", "cpu" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "tokenize", "--prompt", "a", "--max-tokens", "4" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "tokenize", "--prompt", "a", "--temperature", "0" }));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "tokenize", "--prompt", "a", "--raw", "--raw" }));
}

test "agent export writes a session of this workspace as markdown, found by id prefix" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", alloc);
    defer alloc.free(cwd);
    var environ: std.process.Environ.Map = .init(alloc);
    defer environ.deinit();
    try environ.put("NUCLIS_HOME", root);
    var log = try agent.session_log.create(alloc, io, .cwd(), .{ .root_dir = root, .id = "feedc0de", .time = "2026-10-04T10:00:00Z", .cwd = cwd, .model_path = "/m.gguf", .effort = "low", .ctx_size = 8192 });
    defer log.deinit();
    try log.append(.{ .user = .{ .text = "what is this project?" } }, "2026-10-04T10:00:01Z");
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    var diag: config.Diagnostic = .{};
    const target = try std.fs.path.join(alloc, &.{ root, "out", "s.md" });
    defer alloc.free(target);
    try run(alloc, io, &environ, try parseArgs(&.{ "agent", "export", "feed", target }), &out.writer, &diag);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "exported feedc0de") != null);
    const document = try std.Io.Dir.cwd().readFileAlloc(io, target, alloc, .limited(1 << 16));
    defer alloc.free(document);
    try std.testing.expect(std.mem.indexOf(u8, document, "what is this project?") != null);
    // Without a path it goes under the root's exports directory.
    try run(alloc, io, &environ, try parseArgs(&.{ "agent", "export", "feedc0de" }), &out.writer, &diag);
    try tmp.dir.access(io, "agent/exports/20261004T100000Z_feedc0de.md", .{});
    try std.testing.expectError(error.SessionNotFound, run(alloc, io, &environ, try parseArgs(&.{ "agent", "export", "zz" }), &out.writer, &diag));
}

test "inspect --pull takes pull's flags; without --pull they conflict" {
    var at: usize = 0;
    const pulled = try parseModelArgs(&.{ "inspect", "o/r", "--file", "m.gguf", "--pull", "--register", "mine", "--force" }, &at);
    try std.testing.expect(pulled.inspect_pull and pulled.pull.force);
    try std.testing.expectEqualStrings("mine", pulled.pull.register.?);
    const index = try parseModelArgs(&.{ "inspect", "qwen4-35b-a3b", "--with", "draft", "--pull" }, &at);
    try std.testing.expect(index.inspect_pull and index.pull.with.count() == 1);
    try std.testing.expectError(error.ConflictingOptions, parseModelArgs(&.{ "inspect", "o/r", "--register", "mine" }, &at));
    try std.testing.expectError(error.ConflictingOptions, parseModelArgs(&.{ "inspect", "qwen4-35b-a3b", "--all" }, &at));
    try std.testing.expectError(error.DuplicateOption, parseModelArgs(&.{ "inspect", "o/r", "--pull", "--pull" }, &at));
    const url = try parseArgs(&.{ "inspect", "--model", "https://hf.co/o/r", "--pull" });
    try std.testing.expect(url.inspect_pull);
}
