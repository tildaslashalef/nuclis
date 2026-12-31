//! `bash` — run one shell command in the workspace.
//!
//! One command string through `/bin/sh -c`, with host-constant bounds on the
//! combined output (1 MiB) and wall time (`agent.bash_timeout`, default 300 s,
//! ceiling 900 s; a model-supplied `timeout` is clamped to
//! `[1, agent.bash_timeout]`). The command's stderr is folded into its stdout
//! at the shell level (`exec 2>&1`), so the model reads one ordered stream
//! rather than two interleaved approximations. The shell leads its own process
//! group: cancellation, the timeout, the output bound, and clean exit of a
//! model-invoked command end any surviving process in the group (TERM, polling
//! up to the grace window, then KILL) before reaping the shell, so a command
//! that ignores TERM, a pipeline, or a `&` job in the group cannot outlive
//! them. Exceeding the output bound returns the prefix with `truncated` set.
//! A command quiet 15 s with a process of its group listening on TCP and no
//! active sibling foreground work is a server in the foreground and is stopped
//! the same way (`listening`). A command the user types (`runTyped`) is
//! checked sooner, and its server, or a `&` job left holding its output, runs
//! on as a `Job` in the caller's `Jobs` instead, its output still read so it
//! never blocks on a full pipe. An output longer than
//! `head_lines + tail_lines` reaches the model as its head and tail with the
//! omitted count marked between them.
//!
//! The child sees a **minimal environment**: only `PATH`, `HOME`, `LANG`,
//! `TERM`, `TMPDIR`, and `CHROME_PATH` are forwarded from the parent, so a secret sitting in
//! the parent environment (an API token, credentials) is not reachable from
//! the model's commands; fixed host values (`fixed_env`) turn off git's
//! editor, pager, and credential prompt, and ssh's questions. `expand_arg0` is off: `/bin/sh` is
//! an absolute path, never resolved through the child environment.
//!
//! A git command that would discard the user's work (`discardsWork`) is not
//! run when git says there is work to lose; the refusal is a typed result.
const std = @import("std");
const builtin = @import("builtin");
const root = @import("root.zig");
const sandbox = @import("sandbox.zig");
const config = @import("app").config;
const interrupt = @import("app").interrupt;

pub const tool: root.Tool = .{
    .name = "bash",
    .description = "Run a shell command in the workspace and get its exit status and output (stdout and stderr together, bounded). For running things: tests, builds, git, scripts, and counting over files (wc, grep -c, sort | uniq -c). Not for workspace files: read_file reads one, grep and glob search, write_file creates one, edit_file changes one, and they show the user the change.",
    .parameters = "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"The command line, run by /bin/sh from the workspace root.\"},\"timeout\":{\"type\":\"integer\",\"description\":\"Optional deadline in seconds; clamped to the host limit.\"}},\"required\":[\"command\"]}",
    .label = "Running command",
    .display = "Bash",
    .subject = "command",
    .detail_prefix = "$ ",
    .run = run,
};

const max_output: usize = 1024 * 1024;
/// Lines of a long output the model reads: its head and, since a failure
/// reports at the end, a longer tail, with the count omitted between them.
/// The loop's context cut keeps the same proportion (`Agent.fit`).
pub const head_lines: usize = 40;
pub const tail_lines: usize = 80;
/// What every note the tool writes starts with.
pub const note_prefix = "[bash: ";
/// How the elision marker, `note_prefix` and a count, ends.
pub const omitted_suffix = " lines omitted]";
const max_command: usize = 32 * 1024;
const poll_ms: i64 = 100;
/// How long a stopped command's group has to exit on TERM before KILL.
const grace_ms: i64 = 2000;
/// Only these names cross into the child; everything else is dropped.
const forward_env = [_][]const u8{ "PATH", "HOME", "LANG", "TERM", "TMPDIR", "CHROME_PATH" };
/// Set in the child whatever the parent has: no editor, pager, or credential
/// prompt can wait on a terminal the command does not have. With
/// `GIT_EDITOR=true` a `git commit` without `-m` aborts on the empty message.
/// ssh opens `/dev/tty` itself for a host key or a passphrase, and the child
/// shares the app's terminal from a background group, so it would stop on
/// the read; `force` sends each question to `SSH_ASKPASS`, whose `false`
/// answers none, and ssh fails at once whatever `core.sshCommand` says.
const fixed_env = [_][2][]const u8{
    .{ "GIT_EDITOR", "true" },
    .{ "GIT_SEQUENCE_EDITOR", "true" },
    .{ "GIT_PAGER", "cat" },
    .{ "PAGER", "cat" },
    .{ "GIT_TERMINAL_PROMPT", "0" },
    .{ "SSH_ASKPASS", "/usr/bin/false" },
    .{ "SSH_ASKPASS_REQUIRE", "force" },
};
/// The most of a git probe's answer (`git status --porcelain`, `git clean
/// -n`, `git stash list`) read, and how long it may take; past the bound
/// there is something to lose, past the time the command runs unchecked.
const git_probe_max: usize = 256;
const git_probe_timeout_ms: i64 = 5000;
const fallback_path = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";

const Args = struct { command: []const u8, timeout: ?i64 = null };

/// Resolves the effective bash wall-clock deadline in seconds: the host ceiling
/// (`agent.bash_timeout`, bounded to `1..config.max_bash_timeout`), optionally
/// lowered by a model-supplied `timeout` clamped to `[1, host_timeout]`.
pub fn effectiveTimeout(host_timeout: usize, requested: ?i64) usize {
    const host = std.math.clamp(host_timeout, 1, config.max_bash_timeout);
    const req = requested orelse return host;
    if (req <= 1) return 1;
    const req_u: u64 = @intCast(req); // checked: `req > 1`
    if (req_u >= host) return host;
    return @intCast(req_u); // checked: `req_u < host <= config.max_bash_timeout`
}

/// How long the output is still read after the shell exits while a process
/// it left in the background holds the output open.
const drain_ms: i64 = 1000;

/// A command still running with its output quiet this long is checked
/// for a server: a process of its group listening on TCP (`listening`),
/// every `server_check_ms` after.
const server_quiet_ms: i64 = if (builtin.is_test) 300 else 15_000;
const server_check_ms: i64 = if (builtin.is_test) 200 else 5_000;
/// The most of `lsof`'s output read, and how long it may take.
const lsof_max: usize = 4096;
const lsof_timeout_ms: i64 = 2000;
/// A typed command (`runTyped`) is checked for a server once quiet this
/// long, every `typed_check_ms` after: the user is waiting at the prompt.
const typed_quiet_ms: i64 = if (builtin.is_test) 300 else 1500;
const typed_check_ms: i64 = if (builtin.is_test) 200 else 1000;
/// Background jobs one `Jobs` holds; past it a server is stopped as a
/// model's is.
pub const max_jobs: usize = 8;
/// The most of a job's recent output kept (`Job.tail`).
pub const job_tail_max: usize = 8 * 1024;
/// Polls of a job's output per `Jobs.poll`, so a job that writes without
/// pause cannot hold the caller.
const job_fills: usize = 16;

const Outcome = enum { completed, timed_out, cancelled, truncated, read_failed, left_running, serving };

fn run(workspace: root.Workspace, alloc: std.mem.Allocator, arguments: []const u8) std.mem.Allocator.Error!root.Result {
    const parsed = std.json.parseFromSlice(Args, alloc, arguments, .{ .ignore_unknown_fields = true }) catch {
        return root.fail(alloc, "bash: arguments must be a JSON object with a \"command\" string and optional integer \"timeout\"", .{});
    };
    defer parsed.deinit();
    return execute(workspace, alloc, parsed.value.command, parsed.value.timeout, null);
}

/// Runs a command the user typed (`!`): `run`'s bounds and result, except
/// that a server it starts, or a `&` job left holding its output, runs on
/// as a `Job` in `jobs` while fewer than `max_jobs` do. The result is
/// owned by `jobs.alloc`.
pub fn runTyped(workspace: root.Workspace, jobs: *Jobs, command: []const u8) std.mem.Allocator.Error!root.Result {
    return execute(workspace, jobs.alloc, command, null, jobs);
}

/// The readers of a command's output, on the heap: a kept job takes them
/// over mid-read, and their pending reads point into `storage`.
const Pipes = struct {
    reader: std.Io.File.MultiReader,
    storage: std.Io.File.MultiReader.Buffer(2),
};

fn execute(workspace: root.Workspace, alloc: std.mem.Allocator, command: []const u8, requested_timeout: ?i64, jobs: ?*Jobs) std.mem.Allocator.Error!root.Result {
    if (command.len == 0) return root.fail(alloc, "bash: command is empty", .{});
    if (command.len > max_command) return root.fail(alloc, "bash: command is too long ({d} bytes, max {d})", .{ command.len, max_command });
    if (std.mem.indexOfScalar(u8, command, 0) != null) return root.fail(alloc, "bash: command contains a NUL byte", .{});
    // Layer 2 static guard for model-invoked commands (lifted in `--yolo` mode).
    if (jobs == null and !workspace.yolo) {
        if (try destructiveRefusal(alloc, workspace, command)) |refused| return refused;
    }
    const limit_s = effectiveTimeout(workspace.bash_timeout, requested_timeout);
    const limit_ns: i96 = @as(i96, limit_s) * std.time.ns_per_s;

    var env = try childEnv(alloc, workspace);
    defer env.deinit();
    // Python buffers a pipe's stdout, so a server's banner (its address)
    // would reach the user only when it exits.
    if (jobs != null) try env.put("PYTHONUNBUFFERED", "1");
    const pipes = try alloc.create(Pipes);
    var pipes_owned = true;
    defer if (pipes_owned) alloc.destroy(pipes);

    const script = try alloc.print("exec 2>&1\n{s}", .{command});
    defer alloc.free(script);
    const argv = [_][]const u8{ "/bin/sh", "-c", script };

    const want_sandbox = jobs == null and !workspace.yolo and workspace.sandbox == .auto;
    var sandboxed = false;
    var child: std.process.Child = blk: {
        if (want_sandbox) {
            const maybe = sandbox.spawnSandboxed(alloc, workspace.io, workspace, childCwd(workspace), script, &env) catch |err|
                return root.fail(alloc, "bash: could not start a shell: {s}", .{@errorName(err)});
            if (maybe) |spawned| {
                sandboxed = true;
                break :blk spawned;
            }
        }
        break :blk std.process.spawn(workspace.io, .{
            .argv = &argv,
            .cwd = childCwd(workspace),
            .environ_map = &env,
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .pipe,
            .expand_arg0 = .no_expand,
            // Its own group, so `stop` reaches every process the command starts.
            .pgid = 0,
        }) catch |err| return root.fail(alloc, "bash: could not start a shell: {s}", .{@errorName(err)});
    };

    const reader = &pipes.reader;
    var reader_ready = false;
    var child_live = true;
    defer {
        if (reader_ready) reader.deinit();
        if (child_live) stop(&child, workspace.io);
    }
    reader.init(alloc, workspace.io, pipes.storage.toStreams(), &.{ child.stdout.?, child.stderr.? }); // checked: both spawned as pipes
    reader_ready = true;

    const started = std.Io.Clock.awake.now(workspace.io);
    var outcome: Outcome = .completed;
    // When the shell exited with the output still open: a `&` job holds it.
    var shell_gone: ?std.Io.Timestamp = null;
    // The output's length when it last grew, and when; the last server check.
    var heard: usize = 0;
    var heard_at = started;
    var checked_at: ?std.Io.Timestamp = null;
    var ports: Ports = .{};
    const quiet_ms = if (jobs != null) typed_quiet_ms else server_quiet_ms;
    const check_ms = if (jobs != null) typed_check_ms else server_check_ms;
    while (true) {
        // The agent's beat, before anything else: read the keyboard and
        // repaint while the command holds the loop. A Ctrl-C read here sets
        // the interrupt and the check below reaps the child.
        if (workspace.tick) |beat| beat.call(beat.context);
        if (interrupt.requested()) {
            outcome = .cancelled;
            break;
        }
        if (started.durationTo(std.Io.Clock.awake.now(workspace.io)).nanoseconds >= limit_ns) {
            outcome = .timed_out;
            break;
        }
        // A short poll interval keeps cancellation and the deadline responsive
        // while the child is idle; data arriving wakes the wait early.
        reader.fill(64, .{ .duration = .{ .raw = .{ .nanoseconds = poll_ms * std.time.ns_per_ms }, .clock = .awake } }) catch |err| switch (err) {
            error.EndOfStream => break,
            error.Timeout => {},
            else => {
                outcome = .read_failed;
                break;
            },
        };
        if (reader.reader(0).buffered().len + reader.reader(1).buffered().len > max_output) {
            outcome = .truncated;
            break;
        }
        // Checked on every pass: a job that writes often never lets a read
        // time out.
        if (shell_gone) |gone| {
            if (gone.durationTo(std.Io.Clock.awake.now(workspace.io)).nanoseconds >= drain_ms * std.time.ns_per_ms) {
                outcome = .left_running;
                break;
            }
        } else if (exited(child.id.?)) { // checked: spawned
            shell_gone = std.Io.Clock.awake.now(workspace.io);
        } else {
            const now = std.Io.Clock.awake.now(workspace.io);
            const size = reader.reader(0).buffered().len + reader.reader(1).buffered().len;
            if (size != heard) {
                heard = size;
                heard_at = now;
            } else if (heard_at.durationTo(now).nanoseconds >= quiet_ms * std.time.ns_per_ms and
                (if (checked_at) |at| at.durationTo(now).nanoseconds >= check_ms * std.time.ns_per_ms else true))
            {
                checked_at = now;
                const pgid = child.id.?; // checked: spawned
                var listeners: Listeners = .{};
                if (listening(alloc, workspace.io, pgid, &ports, &listeners)) {
                    var sibling = hasSiblingWork(alloc, workspace.io, pgid, listeners.slice());
                    if (!sibling and !containsPid(listeners.slice(), pgid)) {
                        // One brief re-probe guards against catching the sub-millisecond
                        // fork gap between iterations of a background-server polling loop.
                        workspace.io.sleep(.fromMilliseconds(60), .awake) catch {};
                        sibling = hasSiblingWork(alloc, workspace.io, pgid, listeners.slice());
                    }
                    if (!sibling) {
                        outcome = .serving;
                        break;
                    }
                }
            }
        }
    }

    // Copy the buffered output before cleanup closes the pipes.
    const stdout_owned = try capture(alloc, reader.reader(0));
    defer alloc.free(stdout_owned);
    const stderr_owned = try capture(alloc, reader.reader(1));
    defer alloc.free(stderr_owned);

    // A typed command's server, or the job it left, runs on as a `Job`
    // with its readers as they are, emptied of what this result holds.
    var kept: ?*Job = null;
    if (jobs) |list| if (list.list.items.len < max_jobs and (outcome == .serving or outcome == .left_running)) {
        var listeners: Listeners = .{};
        if (outcome == .left_running) _ = listening(alloc, workspace.io, child.id.?, &ports, &listeners); // checked: spawned
        reader.reader(0).tossBuffered();
        reader.reader(1).tossBuffered();
        kept = try list.adopt(child, pipes, command, ports, outcome == .serving);
        pipes_owned = false;
        reader_ready = false;
        child_live = false;
    };

    var term: std.process.Child.Term = .{ .exited = 0 };
    var stopped_left = false;
    var stopped_orphan = false;
    if (kept != null) {
        // Its shell is the job's: reaped when the job ends or is stopped.
    } else if (outcome == .left_running) {
        // Signal surviving group members while the unreaped shell pins `-pgid`
        // and while pipes are still open (so writers do not race on SIGPIPE),
        // then close pipes and reap the shell.
        const pid = child.id.?; // checked: spawned
        stopped_left = endGroupOrphans(pid, workspace.io);
        if (reader_ready) {
            reader.deinit();
            reader_ready = false;
        }
        term = child.wait(workspace.io) catch |err| return root.fail(alloc, "bash: could not reap the command: {s}", .{@errorName(err)});
        child_live = false;
    } else if (outcome == .completed) {
        if (reader_ready) {
            reader.deinit();
            reader_ready = false;
        }
        const pid = child.id.?; // checked: spawned
        // Wait until the shell has exited without reaping it so its exit status
        // is locked in and `-pgid` stays pinned while any stray orphans in the
        // group are stopped (model-invoked commands only).
        if (jobs == null) {
            waitExitedNoReap(pid);
            stopped_orphan = endGroupOrphans(pid, workspace.io);
        }
        term = child.wait(workspace.io) catch |err| return root.fail(alloc, "bash: could not reap the command: {s}", .{@errorName(err)});
        child_live = false;
    } else {
        if (reader_ready) {
            reader.deinit();
            reader_ready = false;
        }
        stop(&child, workspace.io);
        child_live = false;
    }

    var text: std.ArrayList(u8) = .empty;
    errdefer text.deinit(alloc);
    try text.appendSlice(alloc, stdout_owned);
    if (stderr_owned.len > 0) {
        if (text.items.len > 0) try text.append(alloc, '\n');
        try text.appendSlice(alloc, stderr_owned);
    }
    const lines = countLines(text.items);
    try elide(alloc, &text, lines);
    // The detail row leads with what went wrong, or with `exit 0`.
    var summary: std.ArrayList(u8) = .empty;
    errdefer summary.deinit(alloc);
    var is_error = false;
    if (kept) |job| {
        var buf: [96]u8 = undefined;
        const address = job.url(&buf);
        try text.print(alloc, "\n[bash: still running in the background as job {d} (pid {d})", .{ job.id, job.child.id.? }); // checked: spawned
        if (job.ports.len > 0) try text.print(alloc, ", listening on {s}", .{job.ports.buf[0..job.ports.len]});
        if (address) |u| try text.print(alloc, " ({s})", .{u});
        try text.appendSlice(alloc, "; /jobs lists it and stops it, and it stops when the agent exits]");
        try summary.print(alloc, "running in the background as job {d}", .{job.id});
        if (address) |u| try summary.print(alloc, " · {s}", .{u});
    } else switch (outcome) {
        // The loop marks the call cancelled and the row says so with its
        // time; the summary keeps only what the command had printed.
        .cancelled => {
            is_error = true;
            try text.appendSlice(alloc, "\n[bash: cancelled]");
            if (lines > 0) try summary.print(alloc, "{d} line{s} of output", .{ lines, if (lines == 1) "" else "s" });
        },
        .timed_out => {
            is_error = true;
            try text.print(alloc, "\n[bash: timed out after {d} s; a command that does not exit, such as a server, runs in the background: `cmd > cmd.log 2>&1 & sleep 2; …; kill $!`]", .{limit_s});
            try summary.print(alloc, "timed out after {d} s", .{limit_s});
        },
        .read_failed => {
            is_error = true;
            try text.appendSlice(alloc, "\n[bash: could not read the command's output]");
            try summary.appendSlice(alloc, "could not read the output");
        },
        .left_running => {
            try text.print(alloc, "\n[bash: the command exited, but a process it started in the background still held its output{s}; give a background process its own output (`cmd > cmd.log 2>&1 &`) and stop it with `kill $!`]", .{if (stopped_left) ", and was stopped" else " outside the command's process group, and could not be stopped"});
            try summary.appendSlice(alloc, if (stopped_left) "a background process was stopped" else "a background process holds the output");
        },
        .serving => {
            is_error = true;
            const seconds = @divFloor(started.durationTo(std.Io.Clock.awake.now(workspace.io)).nanoseconds, std.time.ns_per_s);
            try text.print(alloc, "\n[bash: the command was still running after {d} s, listening on {s} with no output for {d} s, so it was stopped as a server in the foreground; run a server in the background: `cmd > cmd.log 2>&1 & sleep 2; …; kill $!`]", .{ seconds, ports.slice(), @divFloor(server_quiet_ms, 1000) });
            try summary.print(alloc, "a server in the foreground, stopped after {d} s", .{seconds});
        },
        .truncated => {
            try text.print(alloc, "\n[bash: output stopped at {d} bytes and the command was killed]", .{max_output});
            try summary.print(alloc, "output truncated at {d} bytes", .{max_output});
        },
        .completed => if (stopped_orphan) {
            try text.appendSlice(alloc, "\n[bash: stopped a background process left running after the command exited]");
        },
    }
    switch (term) {
        .exited => |code| if (code != 0) {
            is_error = true;
            var note: [32]u8 = undefined;
            try text.appendSlice(alloc, std.fmt.bufPrint(&note, "\n[bash: exit code {d}]", .{code}) catch "\n[bash: non-zero exit]");
            if (summary.items.len > 0) try summary.appendSlice(alloc, " · ");
            try summary.print(alloc, "exit {d}", .{code});
        },
        .signal => |sig| {
            is_error = true;
            var note: [40]u8 = undefined;
            try text.appendSlice(alloc, std.fmt.bufPrint(&note, "\n[bash: killed by signal {d}]", .{sig}) catch "\n[bash: killed by a signal]");
            if (summary.items.len > 0) try summary.appendSlice(alloc, " · ");
            try summary.print(alloc, "killed by signal {d}", .{sig});
        },
        else => {},
    }
    const exit_nonzero = switch (term) {
        .exited => |code| code != 0,
        .signal => true,
        else => false,
    };
    if (sandboxed) {
        if (builtin.os.tag.isDarwin() and hasNestedSandboxError(text.items)) {
            try text.appendSlice(alloc, "\n" ++ sandbox_nested_note);
        } else if (exit_nonzero and hasPermissionError(text.items)) {
            try text.appendSlice(alloc, "\n" ++ sandbox_eperm_note);
        }
    }
    // Blank output from a clean run reads to a model like a broken tool, not
    // like its own script matching nothing; say which it was.
    const clean = outcome == .completed and term == .exited and term.exited == 0;
    if (clean and std.mem.trim(u8, text.items, " \t\r\n").len == 0) {
        try text.appendSlice(alloc, "[bash: no output, exit 0]");
        try summary.appendSlice(alloc, "exit 0 · no output");
    } else {
        if (clean) try summary.appendSlice(alloc, "exit 0");
        if (summary.items.len > 0 and outcome != .cancelled) try summary.print(alloc, " · {d} line{s}", .{ lines, if (lines == 1) "" else "s" });
    }
    // Only a shell that was waited for has a status of its own.
    const exit_code: ?u8 = if (kept == null and (outcome == .completed or outcome == .left_running) and term == .exited) term.exited else null;
    const owned_summary: ?[]u8 = if (summary.items.len > 0) try summary.toOwnedSlice(alloc) else null;
    errdefer if (owned_summary) |s| alloc.free(s);
    return .{ .text = try text.toOwnedSlice(alloc), .truncated = outcome == .truncated, .is_error = is_error, .summary = owned_summary, .exit_code = exit_code };
}

/// The child's environment: `forward_env` from the parent (or the full parent
/// environment in `--yolo` mode), `PATH` and `LANG` defaults, then `fixed_env`
/// (always applied so git/ssh never block on a TTY prompt). Caller owns the map.
fn childEnv(alloc: std.mem.Allocator, workspace: root.Workspace) std.mem.Allocator.Error!std.process.Environ.Map {
    var env = std.process.Environ.Map.init(alloc);
    errdefer env.deinit();
    if (workspace.environ) |parent| {
        if (workspace.yolo) {
            var it = parent.iterator();
            while (it.next()) |entry| try env.put(entry.key_ptr.*, entry.value_ptr.*);
        } else {
            for (forward_env) |key| {
                if (parent.get(key)) |value| try env.put(key, value);
            }
        }
    }
    if (env.get("PATH") == null) try env.put("PATH", fallback_path);
    if (env.get("LANG") == null) try env.put("LANG", "C");
    for (fixed_env) |pair| try env.put(pair[0], pair[1]);
    return env;
}

pub const sandbox_eperm_note = "[bash: the Safe Auto sandbox blocks deleting files outside the workspace and /tmp, and protects ~/Downloads, sibling repos, dotfiles, and credentials]";
pub const sandbox_nested_note = "[bash: Safe Auto runs inside a macOS Seatbelt sandbox that cannot nest and hides ~/Library/Keychains; Chromium/Brave needs --no-sandbox --use-mock-keychain --user-data-dir=/tmp/...]";

/// Whether a command's output contains a kernel permission denial that warrants
/// appending `sandbox_eperm_note`.
pub fn hasPermissionError(output: []const u8) bool {
    return std.mem.indexOf(u8, output, "Operation not permitted") != null or
        std.mem.indexOf(u8, output, "Permission denied") != null or
        std.mem.indexOf(u8, output, "EPERM") != null;
}

/// Whether a command's output shows a nested-sandbox or Keychain-blocked
/// failure (such as Chromium/Brave launched inside macOS Seatbelt).
pub fn hasNestedSandboxError(output: []const u8) bool {
    if (std.mem.indexOf(u8, output, "sandbox initialization failed") != null or
        std.mem.indexOf(u8, output, "Failed to initialize sandbox") != null)
    {
        return true;
    }
    return std.mem.indexOf(u8, output, "Encryption is not available") != null and
        (std.mem.indexOf(u8, output, "login_database") != null or
            std.mem.indexOf(u8, output, "os_crypt") != null);
}

/// Static classification of an obviously destructive out-of-workspace command
/// refused before spawning `/bin/sh` (Layer 2 guard, lifted in `--yolo` mode).
pub const Destructive = struct {
    kind: Kind,
    detail: []const u8,

    pub const Kind = enum {
        outside_delete,
        privilege,
        disk,
        recursive_perm,
    };
};

/// Returns a typed refusal result when `command` triggers the Layer 2 static
/// destructive-command guard, or null when allowed.
pub fn destructiveRefusal(alloc: std.mem.Allocator, workspace: root.Workspace, command: []const u8) std.mem.Allocator.Error!?root.Result {
    const home = if (workspace.environ) |env| env.get("HOME") else null;
    const found = destructiveCommand(command, workspace.root, workspace.scratch, home) orelse return null;
    return switch (found.kind) {
        .outside_delete => try root.fail(alloc, "bash: refused: deleting `{s}` targets a path outside the workspace and /tmp; nothing was run", .{found.detail}),
        .privilege => try root.fail(alloc, "bash: refused: `{s}` (privilege escalation) is not allowed; nothing was run", .{found.detail}),
        .disk => try root.fail(alloc, "bash: refused: `{s}` writes or erases raw disks/filesystems; nothing was run", .{found.detail}),
        .recursive_perm => try root.fail(alloc, "bash: refused: recursive permission/ownership change on `{s}` targets a path outside the workspace; nothing was run", .{found.detail}),
    };
}

/// Pure Layer 2 classifier: inspects every simple command in `command` (using
/// `Commands` and `Words`) for `sudo`/`doas`, `mkfs*`, `diskutil erase*`,
/// `dd of=/dev/...`, `rm`/`rmdir` targeting outside `workspace_root` and
/// `/tmp`/`scratch`, and recursive `chmod`/`chown` outside `workspace_root`.
pub fn destructiveCommand(command: []const u8, workspace_root: []const u8, scratch: []const []const u8, home: ?[]const u8) ?Destructive {
    return destructiveCommandDepth(command, workspace_root, scratch, home, 0);
}

fn destructiveCommandDepth(command: []const u8, workspace_root: []const u8, scratch: []const []const u8, home: ?[]const u8, depth: usize) ?Destructive {
    if (depth > 4) return null;
    // Also scan command substitutions `$(...)` and backticks inside `command`.
    if (scanSubstitutions(command, workspace_root, scratch, home, depth)) |found| return found;

    var cwd: PathBuf = .fromSlice(workspace_root);
    var cwd_unknown = false;
    var subshell_depth: usize = 0;
    var saved_cwd: PathBuf = cwd;
    var saved_unknown = false;
    var commands: Commands = .{ .text = command };
    while (commands.next()) |stage| {
        const trimmed = std.mem.trim(u8, stage, " \t\r");
        if (trimmed.len == 0) continue;
        // Track `(...)` subshells across compound stages so `cd` inside a
        // subshell never leaks into commands after `)`.
        const opens = countLeading(trimmed, '(');
        const closes = countTrailing(trimmed, ')');
        if (opens > 0 and subshell_depth == 0) {
            saved_cwd = cwd;
            saved_unknown = cwd_unknown;
        }
        subshell_depth += opens;
        defer if (closes > 0) {
            subshell_depth -|= closes;
            if (subshell_depth == 0) {
                cwd = saved_cwd;
                cwd_unknown = saved_unknown;
            }
        };
        const simple = std.mem.trim(u8, trimmed, " \t\r({})");
        if (simple.len == 0) continue;

        var words: Words = .{ .text = simple };
        const head = unwrapCommand(&words) orelse continue;
        switch (head) {
            .privilege => |priv| return .{ .kind = .privilege, .detail = priv },
            .command => {},
        }
        const bin = std.fs.path.basename(head.command);

        if (std.mem.eql(u8, bin, "cd")) {
            var cd_args: GitArgs = .{ .words = &words };
            var after_dashes = false;
            var target: ?[]const u8 = null;
            while (cd_args.next()) |arg| {
                if (!after_dashes and std.mem.eql(u8, arg, "--")) {
                    after_dashes = true;
                    continue;
                }
                if (!after_dashes and arg.len > 1 and arg[0] == '-') continue;
                target = arg;
                break;
            }
            if (target) |to| {
                if (std.mem.eql(u8, to, "-")) {
                    cwd_unknown = true;
                } else if (resolveStaticPath(if (cwd_unknown) "/__unknown__" else cwd.slice(), to, home)) |next_dir| {
                    cwd = next_dir;
                    cwd_unknown = false;
                } else {
                    cwd_unknown = true;
                }
            } else if (home) |h| {
                cwd = .fromSlice(h);
                cwd_unknown = false;
            } else {
                cwd_unknown = true;
            }
            continue;
        }
        if (std.mem.eql(u8, bin, "mkfs") or std.mem.startsWith(u8, bin, "mkfs.")) {
            return .{ .kind = .disk, .detail = bin };
        }
        if (std.mem.eql(u8, bin, "diskutil")) {
            var d_args: GitArgs = .{ .words = &words };
            if (d_args.next()) |sub| {
                if (std.mem.startsWith(u8, sub, "erase") or
                    std.mem.eql(u8, sub, "partitionDisk") or
                    std.mem.eql(u8, sub, "zeroDisk") or
                    std.mem.eql(u8, sub, "secureErase"))
                {
                    return .{ .kind = .disk, .detail = sub };
                }
            }
            continue;
        }
        if (std.mem.eql(u8, bin, "dd")) {
            var dd_args: GitArgs = .{ .words = &words };
            while (dd_args.next()) |arg| {
                var unquoted_buf: [std.fs.max_path_bytes]u8 = undefined;
                const clean = unquoteWord(arg, &unquoted_buf);
                if (std.mem.startsWith(u8, clean, "of=")) {
                    const out_raw = clean["of=".len..];
                    const resolved = resolveStaticPath(if (cwd_unknown) "/__unknown__" else cwd.slice(), out_raw, home);
                    const out_path = if (resolved) |*r| r.slice() else out_raw;
                    if (std.mem.startsWith(u8, out_path, "/dev/") and
                        !std.mem.eql(u8, out_path, "/dev/null") and
                        !std.mem.eql(u8, out_path, "/dev/zero") and
                        !std.mem.eql(u8, out_path, "/dev/stdout") and
                        !std.mem.eql(u8, out_path, "/dev/stderr"))
                    {
                        return .{ .kind = .disk, .detail = arg };
                    }
                }
            }
            continue;
        }
        if (std.mem.eql(u8, bin, "rm") or std.mem.eql(u8, bin, "rmdir")) {
            var after_dashes = false;
            var args: GitArgs = .{ .words = &words };
            while (args.next()) |arg| {
                if (!after_dashes and std.mem.eql(u8, arg, "--")) {
                    after_dashes = true;
                    continue;
                }
                if (!after_dashes and arg.len > 1 and arg[0] == '-') continue;
                const cur = if (cwd_unknown) "/__unknown__" else cwd.slice();
                if (!pathAllowedForDelete(cur, arg, workspace_root, scratch, home)) {
                    return .{ .kind = .outside_delete, .detail = arg };
                }
            }
            continue;
        }
        if (std.mem.eql(u8, bin, "chmod") or std.mem.eql(u8, bin, "chown")) {
            var recursive = false;
            var after_dashes = false;
            var saw_spec = false;
            var args: GitArgs = .{ .words = &words };
            while (args.next()) |arg| {
                if (!after_dashes and std.mem.eql(u8, arg, "--")) {
                    after_dashes = true;
                    continue;
                }
                if (!after_dashes and arg.len > 1 and arg[0] == '-') {
                    if (std.mem.eql(u8, arg, "--recursive") or shortFlag(arg, 'R', "")) recursive = true;
                    if (std.mem.startsWith(u8, arg, "--reference=")) saw_spec = true;
                    continue;
                }
                if (!saw_spec) {
                    saw_spec = true;
                    continue;
                }
                const cur = if (cwd_unknown) "/__unknown__" else cwd.slice();
                if (recursive and !pathAllowedForDelete(cur, arg, workspace_root, scratch, home)) {
                    return .{ .kind = .recursive_perm, .detail = arg };
                }
            }
            continue;
        }
    }
    return null;
}

fn countLeading(s: []const u8, ch: u8) usize {
    var n: usize = 0;
    while (n < s.len and s[n] == ch) : (n += 1) {}
    return n;
}

fn countTrailing(s: []const u8, ch: u8) usize {
    var n: usize = 0;
    while (n < s.len and s[s.len - 1 - n] == ch) : (n += 1) {}
    return n;
}

fn scanSubstitutions(command: []const u8, workspace_root: []const u8, scratch: []const []const u8, home: ?[]const u8, depth: usize) ?Destructive {
    var i: usize = 0;
    var single_quoted = false;
    var double_quoted = false;
    while (i < command.len) : (i += 1) {
        const c = command[i];
        if (single_quoted) {
            if (c == '\'') single_quoted = false;
            continue;
        }
        if (c == '\\') {
            i += 1;
            continue;
        }
        if (c == '"') {
            double_quoted = !double_quoted;
            continue;
        }
        if (c == '\'' and !double_quoted) {
            single_quoted = true;
            continue;
        }
        if (c == '$' and i + 1 < command.len and command[i + 1] == '(') {
            const start = i + 2;
            var paren: usize = 1;
            var j = start;
            while (j < command.len and paren > 0) : (j += 1) {
                if (command[j] == '\\') {
                    if (j + 1 < command.len) j += 1;
                    continue;
                }
                if (command[j] == '(') paren += 1 else if (command[j] == ')') paren -= 1;
            }
            const end = if (paren == 0) j - 1 else command.len;
            if (destructiveCommandDepth(command[start..end], workspace_root, scratch, home, depth + 1)) |found| return found;
            i = end;
        } else if (c == '`') {
            const start = i + 1;
            var j = start;
            while (j < command.len and command[j] != '`') : (j += 1) {
                if (command[j] == '\\' and j + 1 < command.len) j += 1;
            }
            const end = @min(j, command.len);
            if (destructiveCommandDepth(command[start..end], workspace_root, scratch, home, depth + 1)) |found| return found;
            i = end;
        }
    }
    return null;
}

const Unwrapped = union(enum) { privilege: []const u8, command: []const u8 };

/// Advances past env assignments (`K=V`) and command wrappers (`env`, `command`,
/// `exec`, `nohup`, `time`, `nice`, with or without path prefixes and flags),
/// catching `sudo`/`doas` at any position before the target command.
fn unwrapCommand(words: *Words) ?Unwrapped {
    while (words.next()) |word| {
        if (std.mem.indexOfScalar(u8, word, '=')) |eq| if (eq > 0 and (std.ascii.isAlphabetic(word[0]) or word[0] == '_')) continue;
        const base = std.fs.path.basename(word);
        if (std.mem.eql(u8, base, "sudo") or std.mem.eql(u8, base, "doas")) return .{ .privilege = base };
        if (std.mem.eql(u8, base, "env") or std.mem.eql(u8, base, "command") or std.mem.eql(u8, base, "exec") or
            std.mem.eql(u8, base, "nohup") or std.mem.eql(u8, base, "time") or std.mem.eql(u8, base, "nice"))
        {
            // Skip wrapper flags (and option arguments for `-u`, `-C`, `-a`, `-n`).
            while (words.next()) |w| {
                if (std.mem.eql(u8, w, "--")) {
                    const after = words.next() orelse return null;
                    const inner = std.fs.path.basename(after);
                    if (std.mem.eql(u8, inner, "sudo") or std.mem.eql(u8, inner, "doas")) return .{ .privilege = inner };
                    return .{ .command = after };
                }
                if (w.len > 1 and w[0] == '-') {
                    if (std.mem.eql(u8, w, "-u") or std.mem.eql(u8, w, "-C") or std.mem.eql(u8, w, "-a") or std.mem.eql(u8, w, "-n")) {
                        _ = words.next();
                    }
                    continue;
                }
                if (std.mem.indexOfScalar(u8, w, '=')) |eq| if (eq > 0 and (std.ascii.isAlphabetic(w[0]) or w[0] == '_')) continue;
                const inner = std.fs.path.basename(w);
                if (std.mem.eql(u8, inner, "sudo") or std.mem.eql(u8, inner, "doas")) return .{ .privilege = inner };
                if (std.mem.eql(u8, inner, "env") or std.mem.eql(u8, inner, "command") or std.mem.eql(u8, inner, "exec") or
                    std.mem.eql(u8, inner, "nohup") or std.mem.eql(u8, inner, "time") or std.mem.eql(u8, inner, "nice"))
                {
                    continue;
                }
                return .{ .command = w };
            }
            return null;
        }
        return .{ .command = word };
    }
    return null;
}

/// Strips shell quotes (`"` and `'`) from a word into `buf` for path checks.
fn unquoteWord(raw: []const u8, buf: []u8) []const u8 {
    var len: usize = 0;
    var quote: u8 = 0;
    var i: usize = 0;
    while (i < raw.len and len < buf.len) : (i += 1) {
        const c = raw[i];
        if (quote == 0) {
            if (c == '\'' or c == '"') {
                quote = c;
            } else if (c == '\\' and i + 1 < raw.len) {
                i += 1;
                buf[len] = raw[i];
                len += 1;
            } else {
                buf[len] = c;
                len += 1;
            }
        } else if (c == quote) {
            quote = 0;
        } else if (quote == '"' and c == '\\' and i + 1 < raw.len) {
            i += 1;
            buf[len] = raw[i];
            len += 1;
        } else {
            buf[len] = c;
            len += 1;
        }
    }
    return buf[0..len];
}

const PathBuf = struct {
    buf: [std.fs.max_path_bytes]u8 = undefined,
    len: usize = 0,

    fn fromSlice(path: []const u8) PathBuf {
        var p: PathBuf = .{};
        const n = @min(path.len, p.buf.len);
        @memcpy(p.buf[0..n], path[0..n]);
        p.len = n;
        return p;
    }

    fn slice(self: *const PathBuf) []const u8 {
        return self.buf[0..self.len];
    }
};

/// Resolves `raw` relative to `cwd`, expanding leading `~`, `$HOME`, `${HOME}`,
/// and normalizing `.` and `..`. Returns null for unresolved dynamic variables
/// like `$FILE` that do not start with a home/root/parent anchor.
fn resolveStaticPath(cwd: []const u8, raw_word: []const u8, home: ?[]const u8) ?PathBuf {
    var unquoted_buf: [std.fs.max_path_bytes]u8 = undefined;
    const raw = unquoteWord(raw_word, &unquoted_buf);
    if (raw.len == 0) return null;
    var base: PathBuf = .{};
    var rest: []const u8 = raw;
    if (std.mem.eql(u8, raw, "~") or std.mem.startsWith(u8, raw, "~/")) {
        base = .fromSlice(home orelse "/__unexpanded_home__");
        rest = if (raw.len > 1) raw[2..] else "";
    } else if (raw[0] == '~') {
        // `~otheruser/...` always targets outside the workspace.
        return .fromSlice("/__other_home__");
    } else if (std.mem.eql(u8, raw, "$HOME") or std.mem.startsWith(u8, raw, "$HOME/")) {
        base = .fromSlice(home orelse "/__unexpanded_home__");
        rest = if (raw.len > "$HOME".len) raw["$HOME/".len..] else "";
    } else if (std.mem.eql(u8, raw, "${HOME}") or std.mem.startsWith(u8, raw, "${HOME}/")) {
        base = .fromSlice(home orelse "/__unexpanded_home__");
        rest = if (raw.len > "${HOME}".len) raw["${HOME}/".len..] else "";
    } else if (raw[0] == '/') {
        base = .fromSlice("/");
        rest = raw[1..];
    } else if (raw[0] == '$') {
        return null;
    } else {
        base = .fromSlice(cwd);
    }

    var parts = std.mem.splitScalar(u8, rest, '/');
    while (parts.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, ".")) continue;
        if (std.mem.eql(u8, part, "..")) {
            if (base.len <= 1) {
                base = .fromSlice("/");
            } else {
                const trimmed = std.mem.trimEnd(u8, base.slice(), "/");
                if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |slash| {
                    base.len = if (slash == 0) 1 else slash;
                } else base = .fromSlice("/");
            }
            continue;
        }
        const need_sep = base.len > 0 and base.buf[base.len - 1] != '/';
        const add_len = @as(usize, @intFromBool(need_sep)) + part.len;
        if (base.len + add_len > base.buf.len) return null;
        if (need_sep) {
            base.buf[base.len] = '/';
            base.len += 1;
        }
        @memcpy(base.buf[base.len..][0..part.len], part);
        base.len += part.len;
    }
    if (base.len == 0) return .fromSlice("/");
    return base;
}

fn pathAllowedForDelete(cwd: []const u8, raw: []const u8, workspace_root: []const u8, scratch: []const []const u8, home: ?[]const u8) bool {
    // Unresolved simple variable inside workspace (e.g. `rm -f "$PIDFILE"`):
    // allow statically and let the OS kernel sandbox enforce the real path.
    if (raw.len > 0 and raw[0] == '$' and !std.mem.startsWith(u8, raw, "$HOME") and !std.mem.startsWith(u8, raw, "${HOME}")) {
        return isAllowedRoot(cwd, workspace_root, scratch);
    }
    const resolved = resolveStaticPath(cwd, raw, home) orelse return false;
    const abs = resolved.slice();
    if (std.mem.eql(u8, abs, "/") or std.mem.eql(u8, abs, "/tmp") or std.mem.eql(u8, abs, "/private/tmp")) return false;
    if (home) |h| if (std.mem.eql(u8, abs, std.mem.trimEnd(u8, h, "/"))) return false;
    return isAllowedRoot(abs, workspace_root, scratch);
}

fn isAllowedRoot(abs: []const u8, workspace_root: []const u8, scratch: []const []const u8) bool {
    if (root.within(workspace_root, abs)) return true;
    if (root.within("/tmp", abs) or root.within("/private/tmp", abs)) return true;
    for (scratch) |dir| if (root.within(dir, abs)) return true;
    return false;
}

/// The answer to a model's `bash` command that would discard the user's
/// work (`discardsWork`) while git says there is work to lose: nothing
/// runs, and the result names `git stash` and `git diff`. Null for any
/// other command. The loop asks it; a command the user types (`!`) runs as
/// typed.
pub fn discardRefusal(alloc: std.mem.Allocator, workspace: root.Workspace, command: []const u8) std.mem.Allocator.Error!?root.Result {
    // `run` refuses an oversized command itself; the classifier never reads one.
    if (command.len > max_command) return null;
    var env = try childEnv(alloc, workspace);
    defer env.deinit();
    const lookup: WorkspaceLookup = .{ .alloc = alloc, .workspace = workspace, .env = &env };
    const found = discardsWork(command, workspace.root, lookup.lookup()) orelse return null;
    if (!somethingToLose(alloc, workspace, &env, found)) return null;
    return switch (found.loses) {
        .changes => try root.fail(alloc, "bash: not run: `{s}` would throw away uncommitted changes in the workspace, which are the user's work. To run it with them kept: `git stash`, then the command, then `git stash pop` (one call may chain them with `&&`). `git diff` shows the changes.", .{found.command}),
        .untracked => try root.fail(alloc, "bash: not run: `{s}` would delete untracked files in the workspace, which may be the user's work. `git clean -n` with the same flags lists them; remove the ones meant by name, or `git stash -u` first to keep them.", .{found.command}),
        .stash => try root.fail(alloc, "bash: not run: `{s}` would delete stashed changes, which are the user's work. `git stash list` and `git stash show -p` show them.", .{found.command}),
    };
}

/// Ends the command's process group: TERM to all of it, up to `grace_ms`
/// for the shell to exit, KILL to whatever is left, then the shell's reap.
fn stop(child: *std.process.Child, io: std.Io) void {
    const pid = child.id orelse return;
    std.posix.kill(-pid, .TERM) catch {};
    // The grace is read off the clock: a loaded machine stretches each sleep.
    const termed = std.Io.Clock.awake.now(io);
    while (!exited(pid) and termed.durationTo(std.Io.Clock.awake.now(io)).nanoseconds < grace_ms * std.time.ns_per_ms) {
        io.sleep(.fromMilliseconds(10), .awake) catch break;
    }
    std.posix.kill(-pid, .KILL) catch {};
    _ = child.wait(io) catch {};
}

/// Ends any surviving processes other than the exited, unreaped shell `pid`
/// in process group `-pid`: returns false immediately with zero sleep when no
/// other process is in the group; otherwise sends TERM, polls up to `grace_ms`
/// until no other member remains, and sends KILL if any survive. The caller
/// reaps `pid` afterward, so `-pid` stays pinned throughout and cannot be
/// reused by an unrelated process group.
fn endGroupOrphans(pid: std.posix.pid_t, io: std.Io) bool {
    if (!groupHasOtherMember(pid, io)) return false;
    std.posix.kill(-pid, .TERM) catch return false;
    const termed = std.Io.Clock.awake.now(io);
    while (termed.durationTo(std.Io.Clock.awake.now(io)).nanoseconds < grace_ms * std.time.ns_per_ms) {
        if (!groupHasOtherMember(pid, io)) return true;
        io.sleep(.fromMilliseconds(10), .awake) catch break;
    }
    if (groupHasOtherMember(pid, io)) std.posix.kill(-pid, .KILL) catch {};
    return true;
}

/// Whether process group `pgid` contains any live process other than `pgid`
/// itself (the unreaped shell zombie). Zero-fork kernel lookup on macOS
/// (`proc_listpgrppids`) and `/proc` scan on Linux.
fn groupHasOtherMember(pgid: std.posix.pid_t, io: std.Io) bool {
    if (builtin.os.tag.isDarwin()) {
        const darwin = struct {
            // Unlike `proc_listpids` (which returns bytes), `proc_listpgrppids`
            // returns the number of `pid_t` entries written into `buffer`.
            extern "c" fn proc_listpgrppids(pgrpid: std.posix.pid_t, buffer: ?*anyopaque, buffersize: c_int) c_int;
        };
        var pids: [64]std.posix.pid_t = undefined;
        const n = darwin.proc_listpgrppids(pgid, &pids, @sizeOf(@TypeOf(pids)));
        if (n <= 0) return false;
        const count = @min(@as(usize, @intCast(n)), pids.len); // checked: `n > 0`
        for (pids[0..count]) |p| if (p != pgid) return true;
        return false;
    } else if (builtin.os.tag == .linux) {
        var proc_dir = std.Io.Dir.openDirAbsolute(io, "/proc", .{ .iterate = true }) catch return false;
        defer proc_dir.close(io);
        var it = proc_dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (entry.kind != .directory and entry.kind != .unknown) continue;
            const pid = std.fmt.parseInt(std.posix.pid_t, entry.name, 10) catch continue;
            if (pid == pgid) continue;
            var path_buf: [64]u8 = undefined;
            const stat_path = std.fmt.bufPrint(&path_buf, "{s}/stat", .{entry.name}) catch continue;
            var file = proc_dir.openFile(io, stat_path, .{}) catch continue;
            defer file.close(io);
            var stat_buf: [512]u8 = undefined;
            // `/proc/<pid>/stat` reports st_size == 0; stream directly instead of stat-sizing.
            const got = file.readStreaming(io, &.{&stat_buf}) catch continue;
            const content = stat_buf[0..got];
            const rparen = std.mem.lastIndexOfScalar(u8, content, ')') orelse continue;
            var fields = std.mem.tokenizeScalar(u8, content[rparen + 1 ..], ' ');
            const state = fields.next() orelse continue;
            if (state.len > 0 and state[0] == 'Z') continue;
            _ = fields.next() orelse continue; // ppid
            const pgrp_s = fields.next() orelse continue;
            const pgrp = std.fmt.parseInt(std.posix.pid_t, pgrp_s, 10) catch continue;
            if (pgrp == pgid) return true;
        }
        return false;
    }
    return false;
}

/// The addresses `listening` found, as `lsof` names them (`*:3000`).
pub const Ports = struct {
    buf: [128]u8 = undefined,
    len: usize = 0,

    fn slice(self: *const Ports) []const u8 {
        return if (self.len == 0) "a port" else self.buf[0..self.len];
    }

    /// The first address as a URL a browser on this machine opens (`*:8000`
    /// is `http://localhost:8000`), written into `buf`; null with none.
    /// The scheme is a guess: a TLS server's answers on https.
    pub fn url(self: *const Ports, buf: []u8) ?[]const u8 {
        const all = self.buf[0..self.len];
        const first = all[0 .. std.mem.indexOf(u8, all, ", ") orelse all.len];
        const colon = std.mem.lastIndexOfScalar(u8, first, ':') orelse return null;
        const host = first[0..colon];
        const any = std.mem.eql(u8, host, "*") or std.mem.eql(u8, host, "0.0.0.0") or std.mem.eql(u8, host, "[::]");
        return std.fmt.bufPrint(buf, "http://{s}:{s}", .{ if (any) "localhost" else host, first[colon + 1 ..] }) catch null;
    }
};

/// A typed command that runs on in the background (`runTyped`): its shell,
/// which leads the process group, and the readers still draining its output.
pub const Job = struct {
    /// Numbered from 1 within its `Jobs`, never reused.
    id: usize,
    child: std.process.Child,
    pipes: *Pipes,
    /// Owned.
    command: []u8,
    ports: Ports,
    started: std.Io.Timestamp,
    /// Whether the shell runs the server itself, so its status is the
    /// server's; a `&` job's shell had already exited when it was kept.
    shell_runs: bool,
    /// The newest `tail_len` bytes of output, oldest first.
    tail: [job_tail_max]u8 = undefined,
    tail_len: usize = 0,
    status: Status = .running,

    /// `ended` once its output closed and its shell was reaped: the
    /// shell's status, or null for a `&` job, whose shell says nothing.
    pub const Status = union(enum) { running, ended: ?std.process.Child.Term };

    pub fn url(self: *const Job, buf: []u8) ?[]const u8 {
        return self.ports.url(buf);
    }

    /// The output kept, oldest first.
    pub fn output(self: *const Job) []const u8 {
        return self.tail[0..self.tail_len];
    }

    fn remember(self: *Job, bytes: []const u8) void {
        const take = bytes[bytes.len -| job_tail_max..];
        const drop = (self.tail_len + take.len) -| job_tail_max;
        if (drop > 0) {
            std.mem.copyForwards(u8, self.tail[0 .. self.tail_len - drop], self.tail[drop..self.tail_len]);
            self.tail_len -= drop;
        }
        @memcpy(self.tail[self.tail_len..][0..take.len], take);
        self.tail_len += take.len;
    }

    /// Reads what arrived without waiting; once both outputs closed, ends
    /// the job: the readers go and the shell is reaped. A process that
    /// closed its output on purpose (a daemon) is left alone, as `run`
    /// leaves one a finished command started.
    fn drain(self: *Job, io: std.Io) void {
        const reader = &self.pipes.reader;
        var open = true;
        for (0..job_fills) |_| {
            reader.fill(64, .{ .duration = .{ .raw = .zero, .clock = .awake } }) catch |err| switch (err) {
                error.Timeout => break,
                else => {
                    open = false;
                    break;
                },
            };
        }
        for (0..2) |i| {
            const r = reader.reader(i);
            self.remember(r.buffered());
            r.tossBuffered();
        }
        if (open) return;
        reader.deinit();
        const pid = self.child.id.?; // checked: spawned
        if (!exited(pid)) {
            // Output closed with the shell still running: end the group.
            stop(&self.child, io);
            self.status = .{ .ended = null };
            return;
        }
        const term = self.child.wait(io) catch {
            self.status = .{ .ended = null };
            return;
        };
        self.status = .{ .ended = if (self.shell_runs) term else null };
    }
};

/// The background jobs of one interactive session. Single-threaded: the
/// driver polls it between keys (`poll`) and stops what is left on exit.
pub const Jobs = struct {
    /// Owns the jobs, and the results `runTyped` returns.
    alloc: std.mem.Allocator,
    io: std.Io,
    list: std.ArrayList(*Job) = .empty,
    next_id: usize = 1,

    pub fn init(alloc: std.mem.Allocator, io: std.Io) Jobs {
        return .{ .alloc = alloc, .io = io };
    }

    /// Stops every job still running (TERM, a grace, KILL) and frees all.
    pub fn deinit(self: *Jobs) void {
        for (self.list.items) |job| self.release(job);
        self.list.deinit(self.alloc);
    }

    fn adopt(self: *Jobs, child: std.process.Child, pipes: *Pipes, command: []const u8, ports: Ports, shell_runs: bool) std.mem.Allocator.Error!*Job {
        try self.list.ensureUnusedCapacity(self.alloc, 1);
        const owned = try self.alloc.dupe(u8, command);
        errdefer self.alloc.free(owned);
        const job = try self.alloc.create(Job);
        job.* = .{ .id = self.next_id, .child = child, .pipes = pipes, .command = owned, .ports = ports, .started = std.Io.Clock.awake.now(self.io), .shell_runs = shell_runs };
        self.next_id += 1;
        self.list.appendAssumeCapacity(job);
        return job;
    }

    /// Reads what each running job wrote since the last call, without
    /// waiting, keeping its newest `job_tail_max` bytes; marks a job whose
    /// output closed as ended. Cheap enough for every key poll.
    pub fn poll(self: *Jobs) void {
        for (self.list.items) |job| if (job.status == .running) job.drain(self.io);
    }

    /// Removes the first ended job from the list and returns it; the caller
    /// reads it, then hands it to `release`.
    pub fn takeEnded(self: *Jobs) ?*Job {
        for (self.list.items, 0..) |job, i| if (job.status != .running) return self.list.orderedRemove(i);
        return null;
    }

    /// Removes job `id` and returns it, still running; null when no job
    /// has that id. The caller hands it to `release`, which stops it.
    pub fn take(self: *Jobs, id: usize) ?*Job {
        for (self.list.items, 0..) |job, i| if (job.id == id) return self.list.orderedRemove(i);
        return null;
    }

    /// Stops a job taken from the list if it still runs, and frees it.
    pub fn release(self: *Jobs, job: *Job) void {
        if (job.status == .running) {
            job.pipes.reader.deinit();
            stop(&job.child, self.io);
        }
        self.alloc.destroy(job.pipes);
        self.alloc.free(job.command);
        self.alloc.destroy(job);
    }
};

const Listeners = struct {
    buf: [16]std.posix.pid_t = undefined,
    len: usize = 0,

    fn add(self: *Listeners, pid: std.posix.pid_t) void {
        if (containsPid(self.slice(), pid)) return;
        if (self.len < self.buf.len) {
            self.buf[self.len] = pid;
            self.len += 1;
        }
    }

    fn slice(self: *const Listeners) []const std.posix.pid_t {
        return self.buf[0..self.len];
    }
};

fn containsPid(list: []const std.posix.pid_t, pid: std.posix.pid_t) bool {
    for (list) |p| if (p == pid) return true;
    return false;
}

const Proc = struct { pid: std.posix.pid_t, ppid: std.posix.pid_t };

/// Whether a process in group `pgid` listens on TCP, asked of `lsof`
/// (bounded in time and output); false when it cannot tell, as where
/// `lsof` is missing. Fills `ports` with the addresses and `listeners`
/// with the listening PIDs.
fn listening(alloc: std.mem.Allocator, io: std.Io, pgid: std.posix.pid_t, ports: *Ports, listeners: *Listeners) bool {
    var number: [24]u8 = undefined;
    const group = std.fmt.bufPrint(&number, "{d}", .{pgid}) catch return false;
    const result = std.process.run(alloc, io, .{
        .argv = &.{ "lsof", "-nP", "-b", "-w", "-a", "-g", group, "-iTCP", "-sTCP:LISTEN", "-Fpn" },
        .stdout_limit = .limited(lsof_max),
        .stderr_limit = .limited(lsof_max),
        .timeout = .{ .duration = .{ .raw = .{ .nanoseconds = lsof_timeout_ms * std.time.ns_per_ms }, .clock = .awake } },
    }) catch return false;
    defer alloc.free(result.stdout);
    defer alloc.free(result.stderr);
    if (result.term != .exited or result.term.exited != 0) return false;
    ports.len = 0;
    listeners.len = 0;
    var lines = std.mem.splitScalar(u8, result.stdout, '\n');
    var found = false;
    var current_pid: ?std.posix.pid_t = null;
    while (lines.next()) |line| {
        if (line.len < 2) continue;
        if (line[0] == 'p') {
            current_pid = std.fmt.parseInt(std.posix.pid_t, line[1..], 10) catch null;
            continue;
        }
        if (line[0] != 'n') continue;
        found = true;
        if (current_pid) |pid| listeners.add(pid);
        const name = line[1..];
        const sep: []const u8 = if (ports.len > 0) ", " else "";
        if (ports.len + sep.len + name.len > ports.buf.len) continue;
        if (std.mem.indexOf(u8, ports.buf[0..ports.len], name) != null) continue;
        @memcpy(ports.buf[ports.len..][0..sep.len], sep);
        @memcpy(ports.buf[ports.len + sep.len ..][0..name.len], name);
        ports.len += sep.len + name.len;
    }
    return found;
}

/// Whether `pgid` has any live process outside the listening server's own
/// subtree (such as a foreground `sleep`, `curl`, or test runner running
/// alongside a backgrounded server). Fails safe (returns true, deferring to
/// `agent.bash_timeout`) on `ps` errors, truncation, or overflow so a valid
/// command is never falsely killed; returns false if `ps` is absent.
fn hasSiblingWork(alloc: std.mem.Allocator, io: std.Io, pgid: std.posix.pid_t, listeners: []const std.posix.pid_t) bool {
    if (listeners.len == 0) return false;
    const result = std.process.run(alloc, io, .{
        .argv = &.{ "ps", "-e", "-o", "pid=,ppid=,pgid=,stat=" },
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(4096),
        .timeout = .{ .duration = .{ .raw = .{ .nanoseconds = lsof_timeout_ms * std.time.ns_per_ms }, .clock = .awake } },
    }) catch |err| return err != error.FileNotFound;
    defer alloc.free(result.stdout);
    defer alloc.free(result.stderr);
    if (result.term != .exited or result.term.exited != 0) return true;

    var procs: [256]Proc = undefined;
    var count: usize = 0;
    var lines = std.mem.splitScalar(u8, result.stdout, '\n');
    while (lines.next()) |line| {
        var fields = std.mem.tokenizeAny(u8, line, " \t\r");
        const pid_s = fields.next() orelse continue;
        const ppid_s = fields.next() orelse continue;
        const pgid_s = fields.next() orelse continue;
        const stat_s = fields.next() orelse continue;
        // Skip zombies: an unreaped exited child is not active foreground work.
        if (stat_s.len > 0 and stat_s[0] == 'Z') continue;
        const row_pgid = std.fmt.parseInt(std.posix.pid_t, pgid_s, 10) catch continue;
        if (row_pgid != pgid) continue;
        const pid = std.fmt.parseInt(std.posix.pid_t, pid_s, 10) catch continue;
        const ppid = std.fmt.parseInt(std.posix.pid_t, ppid_s, 10) catch continue;
        if (count >= procs.len) return true;
        procs[count] = .{ .pid = pid, .ppid = ppid };
        count += 1;
    }
    return hasForegroundSibling(pgid, procs[0..count], listeners);
}

/// Pure component check over the processes in `pgid`: removing the shell
/// `pgid` splits its children into independent job subtrees. Returns true
/// when any non-shell process belongs to a subtree containing no listener.
/// When `pgid` itself is a listener (e.g. `exec uvicorn --workers 2`), every
/// process in the group belongs to that server, so returns false.
fn hasForegroundSibling(pgid: std.posix.pid_t, procs: []const Proc, listeners: []const std.posix.pid_t) bool {
    if (procs.len == 0 or listeners.len == 0) return false;
    if (containsPid(listeners, pgid)) return false;
    var in_server: [256]bool = @splat(false);
    const n = @min(procs.len, in_server.len);
    for (procs[0..n], 0..) |p, i| {
        if (p.pid != pgid and containsPid(listeners, p.pid)) in_server[i] = true;
    }
    var changed = true;
    var pass: usize = 0;
    while (changed and pass < n) : (pass += 1) {
        changed = false;
        for (procs[0..n], 0..) |child, ci| {
            if (child.pid == pgid or child.ppid == pgid) continue;
            for (procs[0..n], 0..) |parent, pi| {
                if (parent.pid == pgid or parent.pid != child.ppid) continue;
                if (in_server[ci] and !in_server[pi]) {
                    in_server[pi] = true;
                    changed = true;
                } else if (in_server[pi] and !in_server[ci]) {
                    in_server[ci] = true;
                    changed = true;
                }
            }
        }
    }
    for (procs[0..n], 0..) |p, i| {
        if (p.pid != pgid and !in_server[i]) return true;
    }
    return false;
}

/// Where a child of the workspace starts. The agent's workspace is the
/// process's own directory (`Dir.cwd()`, `AT_FDCWD`), which Darwin's
/// `posix_spawn_file_actions_addfchdir_np` refuses as a bad descriptor: the
/// child inherits it instead.
fn childCwd(workspace: root.Workspace) std.process.Child.Cwd {
    return if (workspace.dir.handle == std.Io.Dir.cwd().handle) .inherit else .{ .dir = workspace.dir };
}

/// Whether the workspace holds what `found` would lose, asked of git in
/// the workspace (bounded in time and output): uncommitted changes to
/// tracked files, a file `git clean`'s dry run with the same flags lists,
/// or a stash entry. False when git cannot tell: not a repository, no git,
/// or too slow to answer.
fn somethingToLose(alloc: std.mem.Allocator, workspace: root.Workspace, env: *const std.process.Environ.Map, found: Discard) bool {
    var clean_argv: [6][]const u8 = .{ "git", "clean", "-n", "", "", "" };
    var clean_len: usize = 3;
    inline for (.{ .{ "dirs", "-d" }, .{ "ignored", "-x" }, .{ "only_ignored", "-X" } }) |flag| {
        if (@field(found.clean, flag[0])) {
            clean_argv[clean_len] = flag[1];
            clean_len += 1;
        }
    }
    const argv: []const []const u8 = switch (found.loses) {
        .changes => &.{ "git", "status", "--porcelain", "--untracked-files=no" },
        .untracked => clean_argv[0..clean_len],
        .stash => &.{ "git", "stash", "list" },
    };
    const result = gitProbe(alloc, workspace, env, argv) catch |err| return err == error.StreamTooLong;
    defer alloc.free(result.stdout);
    defer alloc.free(result.stderr);
    if (result.term != .exited or result.term.exited != 0) return false;
    return std.mem.trim(u8, result.stdout, " \t\r\n").len > 0;
}

/// Compact `git status --short` output for the hand-off ledger when the
/// workspace root is a git repository, or null if not a repository, clean,
/// or git fails. Caller owns the returned slice.
pub fn gitStatusShort(alloc: std.mem.Allocator, workspace: root.Workspace) std.mem.Allocator.Error!?[]u8 {
    _ = workspace.dir.statFile(workspace.io, ".git", .{}) catch return null;
    var env = try childEnv(alloc, workspace);
    defer env.deinit();
    const result = gitProbe(alloc, workspace, &env, &.{ "git", "status", "--short" }) catch return null;
    defer alloc.free(result.stdout);
    defer alloc.free(result.stderr);
    if (result.term != .exited or result.term.exited != 0) return null;
    const trimmed = std.mem.trim(u8, result.stdout, " \t\r\n");
    if (trimmed.len == 0) return null;
    return try alloc.dupe(u8, trimmed);
}

/// One bounded git question in the workspace (`git_probe_max`,
/// `git_probe_timeout_ms`); the caller frees both outputs.
fn gitProbe(alloc: std.mem.Allocator, workspace: root.Workspace, env: *const std.process.Environ.Map, argv: []const []const u8) std.process.RunError!std.process.RunResult {
    return std.process.run(alloc, workspace.io, .{
        .argv = argv,
        .cwd = childCwd(workspace),
        .environ_map = env,
        .stdout_limit = .limited(git_probe_max),
        .stderr_limit = .limited(64 * 1024),
        .timeout = .{ .duration = .{ .raw = .{ .nanoseconds = git_probe_timeout_ms * std.time.ns_per_ms }, .clock = .awake } },
    });
}

/// `discardsWork`'s view of the real workspace: a path exists when it can
/// be reached from the workspace directory; a word names a commit when
/// `git rev-parse` resolves it there. A failed question answers no.
const WorkspaceLookup = struct {
    alloc: std.mem.Allocator,
    workspace: root.Workspace,
    env: *const std.process.Environ.Map,

    fn lookup(self: *const WorkspaceLookup) Lookup {
        return .{ .context = self, .exists = exists, .names_commit = namesCommit };
    }
    fn exists(context: *const anyopaque, path: []const u8) bool {
        const self: *const WorkspaceLookup = @ptrCast(@alignCast(context));
        self.workspace.dir.access(self.workspace.io, path, .{}) catch return false;
        return true;
    }
    fn namesCommit(context: *const anyopaque, dir: []const u8, word: []const u8) bool {
        const self: *const WorkspaceLookup = @ptrCast(@alignCast(context));
        const rev = std.fmt.allocPrint(self.alloc, "{s}^{{commit}}", .{word}) catch return false;
        defer self.alloc.free(rev);
        const argv = [_][]const u8{ "git", "-C", if (dir.len == 0) "." else dir, "rev-parse", "--verify", "--quiet", "--end-of-options", rev };
        const result = gitProbe(self.alloc, self.workspace, self.env, &argv) catch return false;
        defer self.alloc.free(result.stdout);
        defer self.alloc.free(result.stderr);
        return result.term == .exited and result.term.exited == 0;
    }
};

extern "c" fn waitid(idtype: c_int, id: c_uint, info: *std.c.siginfo_t, options: c_int) c_int;

/// Blocks until `pid` has exited without reaping it (`WNOWAIT`), so its exit
/// status is locked in and its PGID remains pinned until `Child.wait`.
fn waitExitedNoReap(pid: std.posix.pid_t) void {
    const p_pid: c_int = 1; // P_PID on Linux and Darwin
    var info = std.mem.zeroes(std.c.siginfo_t);
    const nowait: c_int = if (builtin.os.tag.isDarwin()) 0x20 else 0x01000000;
    const options: c_int = 4 | nowait; // WEXITED | WNOWAIT
    while (waitid(p_pid, @intCast(pid), &info, options) != 0) { // checked: a child's pid, positive
        if (std.c._errno().* != @backingInt(std.posix.E.INTR)) return;
    }
}

/// Whether `pid` has exited, without reaping it (`WNOWAIT`): `Child.wait`
/// still reaps it and frees its pipes.
fn exited(pid: std.posix.pid_t) bool {
    const p_pid: c_int = 1; // P_PID on Linux and Darwin
    var info = std.mem.zeroes(std.c.siginfo_t);
    // <sys/wait.h>'s values, which std.c names only for Linux.
    const nowait: c_int = if (builtin.os.tag.isDarwin()) 0x20 else 0x01000000;
    const options: c_int = 4 | 1 | nowait; // WEXITED | WNOHANG | WNOWAIT
    if (waitid(p_pid, @intCast(pid), &info, options) != 0) return true; // checked: a child's pid, positive
    // With WNOHANG and nothing to report the kernel fills nothing; `si_signo` leads on both.
    const signo: *const c_int = @ptrCast(@alignCast(&info));
    return signo.* == @backingInt(std.posix.SIG.CHLD);
}

/// Keeps the first `head_lines` and last `tail_lines` of an output longer
/// than both, with a marked count of the lines between.
fn elide(alloc: std.mem.Allocator, text: *std.ArrayList(u8), lines: usize) std.mem.Allocator.Error!void {
    if (lines <= head_lines + tail_lines) return;
    var head_end: usize = 0;
    for (0..head_lines) |_| head_end = std.mem.indexOfScalarPos(u8, text.items, head_end, '\n').? + 1; // checked: `lines` counts this text's lines, more than head and tail together
    // The tail starts after the newline that ends line `lines - tail_lines`.
    var tail_start = text.items.len;
    if (text.items[tail_start - 1] == '\n') tail_start -= 1;
    for (0..tail_lines) |_| tail_start = std.mem.lastIndexOfScalar(u8, text.items[0..tail_start], '\n').?; // checked: `lines` counts this text's lines, more than head and tail together
    tail_start += 1;
    var note: [48]u8 = undefined;
    const marker = std.fmt.bufPrint(&note, note_prefix ++ "{d}" ++ omitted_suffix ++ "\n", .{lines - head_lines - tail_lines}) catch unreachable; // checked: 48 bytes hold the note for any count
    try text.replaceRange(alloc, head_end, tail_start - head_end, marker);
}

fn countLines(text: []const u8) usize {
    if (text.len == 0) return 0;
    const trailing: usize = if (text[text.len - 1] == '\n') 1 else 0;
    return std.mem.count(u8, text, "\n") + 1 - trailing;
}

fn capture(alloc: std.mem.Allocator, reader: *std.Io.Reader) std.mem.Allocator.Error![]u8 {
    const buffered = reader.buffered();
    return alloc.dupe(u8, buffered[0..@min(buffered.len, max_output)]);
}

// ----- tests -----

/// The workspace file a command *authors* through the shell, where that is
/// plain to see: `cat`/`tee` fed by a heredoc, `echo`/`printf` into a file,
/// `sed -i`/`perl -pi`, or a script opening a file to write. "" when the file
/// is not named; null for a program's output saved to a file, a write under
/// `/tmp` or a variable, and anything after a `cd`. Every segment of every
/// line is looked at, heredoc bodies only for scripts. A heuristic for the
/// agent's file-tool rule, never a sandbox.
pub fn authoredWrite(command: []const u8, workspace_root: []const u8) ?[]const u8 {
    const scratch_named = std.mem.indexOf(u8, command, "/tmp") != null or std.mem.indexOf(u8, command, "TMPDIR") != null or
        std.mem.indexOf(u8, command, "tempfile") != null or std.mem.indexOf(u8, command, "mktemp") != null;
    var lines = std.mem.splitScalar(u8, command, '\n');
    var delimiter: ?[]const u8 = null;
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (delimiter) |word| {
            if (std.mem.eql(u8, line, word)) {
                delimiter = null;
            } else if (opensForWrite(line)) |target| {
                if (inWorkspace(target, workspace_root, scratch_named)) return target;
            }
            continue;
        }
        var segments: Segments = .{ .line = line };
        while (segments.next()) |segment| {
            const head = std.mem.trimStart(u8, segment, " \t(");
            if (std.mem.startsWith(u8, head, "cd ")) return null;
            const heredoc = heredocAt(segment);
            if (heredoc) |at| delimiter = heredocWord(segment[at + 2 ..]);
            if (inPlace(head)) |target| if (inWorkspace(target, workspace_root, scratch_named)) return target;
            if (opensForWrite(segment)) |target| if (inWorkspace(target, workspace_root, scratch_named)) return target;
            if (redirectTarget(segment)) |r| {
                const authored = std.mem.startsWith(u8, head, "echo ") or std.mem.startsWith(u8, head, "printf ") or
                    (heredoc != null and (std.mem.startsWith(u8, head, "cat") or std.mem.startsWith(u8, head, "tee")));
                if (authored and inWorkspace(r.target, workspace_root, false)) return r.target;
            }
        }
    }
    return null;
}

/// A git command that would throw away the user's work, and what it loses.
pub const Discard = struct {
    /// The command as written, for the refusal to quote.
    command: []const u8,
    loses: Loses,
    /// For `.untracked`: the `git clean` flags that widen what it removes,
    /// for the dry run that asks whether it would remove anything.
    clean: CleanFlags = .{},

    pub const Loses = enum {
        /// Tracked files' uncommitted changes: refused when
        /// `git status --porcelain --untracked-files=no` is non-empty.
        changes,
        /// Files `git clean` would delete: refused when its dry run lists one.
        untracked,
        /// Stashed changes: refused when `git stash list` is non-empty.
        stash,
    };
    pub const CleanFlags = struct { dirs: bool = false, ignored: bool = false, only_ignored: bool = false };
};

/// What `discardsWork` asks of the workspace, the seam that keeps it free
/// of I/O: whether a path exists (relative to the workspace root, or
/// absolute), and whether a word names a commit in the repository at `dir`
/// (relative to the root, empty for the root).
pub const Lookup = struct {
    context: *const anyopaque,
    exists: *const fn (context: *const anyopaque, path: []const u8) bool,
    names_commit: *const fn (context: *const anyopaque, dir: []const u8, word: []const u8) bool,
};

/// The first git command in `command` that would discard work:
/// `git checkout` of paths (`--`, `.`, a word that exists, unless it is
/// the only one and names a commit, as git reads it), or with `-f`; `git switch -f` or
/// `--discard-changes`; `git restore` other than only `--staged`;
/// `git reset --hard`; `git clean` forced and not a dry run;
/// `git stash drop`/`clear`. Every command of every line is looked at,
/// heredoc bodies and quoted text excepted, after `cd` or `git -C` into
/// the workspace; one outside it is not checked, nor anything after a
/// `git stash` or `git commit -a` that already kept the changes. Null
/// otherwise. Pure: whether there is anything to lose is the caller's
/// question. A heuristic, never a sandbox: a command inside `sh -c '…'` or
/// a script is not seen.
pub fn discardsWork(command: []const u8, workspace_root: []const u8, lookup: Lookup) ?Discard {
    var place: Place = .{};
    var kept: Kept = .{};
    var commands: Commands = .{ .text = command };
    while (commands.next()) |stage| {
        const simple = std.mem.trim(u8, stage, " \t\r({})");
        var words: Words = .{ .text = simple };
        const first = commandWord(&words) orelse continue;
        if (std.mem.eql(u8, first, "cd")) {
            place.enter(words.next(), workspace_root);
            continue;
        }
        if (!std.mem.eql(u8, first, "git") and !std.mem.endsWith(u8, first, "/git")) continue;
        if (gitDiscards(&words, &place, &kept, workspace_root, lookup)) |found| {
            var d = found;
            d.command = simple;
            return d;
        }
    }
    return null;
}

/// What an earlier command of the same line already kept: a `git stash`
/// takes the tracked changes (and the untracked files with `-u` or `-a`);
/// a `git commit -a` commits the tracked ones.
const Kept = struct { changes: bool = false, untracked: bool = false };

/// Where a command runs, as far as the text tells: a directory beneath the
/// workspace root (`sub`, "" for the root itself) or outside it. A target
/// the text does not settle (`$VAR`) stays where it was, so its commands
/// are still checked.
const Place = struct {
    buf: [std.fs.max_path_bytes]u8 = undefined,
    len: usize = 0,
    outside: bool = false,

    fn sub(self: *const Place) []const u8 {
        return self.buf[0..self.len];
    }

    /// The place after `cd target` from here.
    fn enter(self: *Place, target: ?[]const u8, workspace_root: []const u8) void {
        const to = target orelse {
            self.outside = true; // a bare `cd` goes home
            return;
        };
        if (to.len == 0 or to[0] == '$') return;
        if (to[0] == '~' or std.mem.eql(u8, to, "-")) {
            self.outside = true;
            return;
        }
        var rest = to;
        if (std.fs.path.isAbsolute(to)) {
            if (!root.within(workspace_root, to)) {
                self.outside = true;
                return;
            }
            self.len = 0;
            self.outside = false;
            rest = to[workspace_root.len..];
        } else if (self.outside) return;
        var parts = std.mem.splitScalar(u8, rest, '/');
        while (parts.next()) |part| {
            if (part.len == 0 or std.mem.eql(u8, part, ".")) continue;
            if (std.mem.eql(u8, part, "..")) {
                if (self.len == 0) {
                    self.outside = true;
                    return;
                }
                self.len = std.mem.lastIndexOfScalar(u8, self.sub(), '/') orelse 0;
                continue;
            }
            const sep: usize = @intFromBool(self.len > 0);
            if (self.len + sep + part.len > self.buf.len) return;
            if (sep == 1) self.buf[self.len] = '/';
            @memcpy(self.buf[self.len + sep ..][0..part.len], part);
            self.len += sep + part.len;
        }
    }
};

/// What `git` with the rest of `words` would discard, or null; notes in
/// `kept` what a stash or a commit kept for the commands after it. Global
/// options are skipped; `-C dir` moves the command like a `cd`.
fn gitDiscards(words: *Words, from: *const Place, kept: *Kept, workspace_root: []const u8, lookup: Lookup) ?Discard {
    var place = from.*;
    const sub = while (words.next()) |word| {
        if (std.mem.eql(u8, word, "-C")) {
            place.enter(words.next(), workspace_root);
        } else if (std.mem.eql(u8, word, "-c") or std.mem.eql(u8, word, "--git-dir") or
            std.mem.eql(u8, word, "--work-tree") or std.mem.eql(u8, word, "--namespace"))
        {
            _ = words.next();
        } else if (word.len == 0 or word[0] != '-') break word;
    } else return null;
    if (place.outside) return null;
    var args: GitArgs = .{ .words = words };
    const changes: ?Discard = if (kept.changes) null else .{ .command = "", .loses = .changes };

    if (std.mem.eql(u8, sub, "checkout")) {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        var after_dashes = false;
        var force = false;
        var creates = false;
        var named: usize = 0;
        // The first word when it exists: a path, unless it is the only
        // word and names a commit, which git switches to and keeps the work.
        var first_path: ?[]const u8 = null;
        while (args.next()) |arg| {
            if (after_dashes) return changes;
            if (std.mem.eql(u8, arg, "--")) {
                after_dashes = true;
            } else if (std.mem.eql(u8, arg, "-b") or std.mem.eql(u8, arg, "-B") or std.mem.eql(u8, arg, "--orphan")) {
                // A new branch keeps the work tree; the word after is its name.
                creates = true;
                _ = args.next();
            } else if (std.mem.eql(u8, arg, "--force") or shortFlag(arg, 'f', "bB")) {
                force = true;
            } else if (arg.len > 0 and arg[0] != '-' and !creates) {
                if (std.mem.eql(u8, arg, ".") or arg[0] == ':') return changes;
                named += 1;
                const path = if (place.len == 0 or std.fs.path.isAbsolute(arg)) arg else std.fmt.bufPrint(&buf, "{s}/{s}", .{ place.sub(), arg }) catch arg;
                if (lookup.exists(lookup.context, path)) {
                    if (named > 1) return changes;
                    first_path = arg;
                }
            }
        }
        if (first_path) |word| {
            if (named > 1 or !lookup.names_commit(lookup.context, place.sub(), word)) return changes;
        }
        return if (force) changes else null;
    }
    if (std.mem.eql(u8, sub, "switch")) {
        while (args.next()) |arg| {
            if (std.mem.eql(u8, arg, "--force") or std.mem.eql(u8, arg, "--discard-changes") or shortFlag(arg, 'f', "cC")) return changes;
        }
        return null;
    }
    if (std.mem.eql(u8, sub, "restore")) {
        var staged = false;
        var worktree = false;
        while (args.next()) |arg| {
            if (std.mem.eql(u8, arg, "--")) break;
            if (std.mem.eql(u8, arg, "-s")) {
                _ = args.next();
                continue;
            }
            if (std.mem.eql(u8, arg, "--staged") or shortFlag(arg, 'S', "s")) staged = true;
            if (std.mem.eql(u8, arg, "--worktree") or shortFlag(arg, 'W', "s")) worktree = true;
        }
        return if (staged and !worktree) null else changes;
    }
    if (std.mem.eql(u8, sub, "reset")) {
        while (args.next()) |arg| if (std.mem.eql(u8, arg, "--hard")) return changes;
        return null;
    }
    if (std.mem.eql(u8, sub, "clean")) {
        var force = false;
        var dry = false;
        var flags: Discard.CleanFlags = .{};
        while (args.next()) |arg| {
            if (std.mem.eql(u8, arg, "--")) break;
            if (std.mem.eql(u8, arg, "-e") or std.mem.eql(u8, arg, "--exclude")) {
                _ = args.next();
                continue;
            }
            if (std.mem.eql(u8, arg, "--force") or shortFlag(arg, 'f', "e")) force = true;
            if (std.mem.eql(u8, arg, "--dry-run") or shortFlag(arg, 'n', "e")) dry = true;
            if (shortFlag(arg, 'd', "e")) flags.dirs = true;
            if (shortFlag(arg, 'x', "e")) flags.ignored = true;
            if (shortFlag(arg, 'X', "e")) flags.only_ignored = true;
        }
        if (!force or dry or kept.untracked) return null;
        return .{ .command = "", .loses = .untracked, .clean = flags };
    }
    if (std.mem.eql(u8, sub, "stash")) {
        var untracked = false;
        var verb: ?[]const u8 = null;
        while (args.next()) |arg| {
            if (arg.len > 0 and arg[0] == '-') {
                if (std.mem.eql(u8, arg, "--include-untracked") or std.mem.eql(u8, arg, "--all") or shortFlag(arg, 'u', "m") or shortFlag(arg, 'a', "m")) untracked = true;
                if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--message")) _ = args.next();
                continue;
            }
            // The first word is the verb; the rest are its message or paths.
            if (verb != null) continue;
            verb = arg;
            if (std.mem.eql(u8, arg, "drop") or std.mem.eql(u8, arg, "clear")) return .{ .command = "", .loses = .stash };
            if (!std.mem.eql(u8, arg, "push") and !std.mem.eql(u8, arg, "save")) return null;
        }
        // A stash that saved: what it took is kept for the commands after it.
        kept.changes = true;
        if (untracked) kept.untracked = true;
        return null;
    }
    if (std.mem.eql(u8, sub, "commit")) {
        while (args.next()) |arg| {
            if (std.mem.eql(u8, arg, "--all") or shortFlag(arg, 'a', "mFcCt")) kept.changes = true;
            if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "-F") or std.mem.eql(u8, arg, "-c") or std.mem.eql(u8, arg, "-C")) _ = args.next();
        }
        return null;
    }
    return null;
}

/// Whether `arg` is a group of short flags (`-xfd`) holding `flag` before
/// any of `valued`, the flags whose value the rest of the group is
/// (`-sSTABLE` is `-s STABLE`, never `-S`).
fn shortFlag(arg: []const u8, flag: u8, valued: []const u8) bool {
    if (arg.len < 2 or arg[0] != '-' or arg[1] == '-') return false;
    for (arg[1..]) |c| {
        if (c == flag) return true;
        if (std.mem.indexOfScalar(u8, valued, c) != null) return false;
    }
    return false;
}

/// The first word of a simple command that names what it runs: leading
/// `VAR=value` assignments and `sudo`, `command`, `exec`, `env`, `nohup`,
/// `time` are skipped.
fn commandWord(words: *Words) ?[]const u8 {
    const wrappers = [_][]const u8{ "sudo", "command", "exec", "env", "nohup", "time" };
    outer: while (words.next()) |word| {
        if (std.mem.indexOfScalar(u8, word, '=')) |eq| if (eq > 0 and (std.ascii.isAlphabetic(word[0]) or word[0] == '_')) continue;
        for (wrappers) |wrapper| if (std.mem.eql(u8, word, wrapper)) continue :outer;
        return word;
    }
    return null;
}

/// A command's arguments: its words without redirections (`> out`,
/// `2>&1`, `<in`).
const GitArgs = struct {
    words: *Words,

    fn next(self: *GitArgs) ?[]const u8 {
        while (self.words.next()) |word| {
            const op = std.mem.trimStart(u8, word, "0123456789&");
            if (op.len == 0 or (op[0] != '>' and op[0] != '<')) return word;
            // An operator alone takes the next word as its target.
            if (std.mem.trim(u8, op, "<>&|").len == 0 and op[op.len - 1] != '&') _ = self.words.next();
        }
        return null;
    }
};

/// The words of a simple command, split at blanks outside quotes and
/// escapes; a word wholly inside one pair of quotes loses them, so
/// `'a b.py'` is `a b.py`.
const Words = struct {
    text: []const u8,
    at: usize = 0,

    fn next(self: *Words) ?[]const u8 {
        while (self.at < self.text.len and std.ascii.isWhitespace(self.text[self.at])) self.at += 1;
        if (self.at >= self.text.len) return null;
        const start = self.at;
        var quote: u8 = 0;
        while (self.at < self.text.len) : (self.at += 1) {
            const c = self.text[self.at];
            if (quote == '\'') {
                if (c == '\'') quote = 0;
            } else if (c == '\\') {
                self.at = @min(self.at + 1, self.text.len - 1);
            } else if (quote == '"') {
                if (c == '"') quote = 0;
            } else if (c == '\'' or c == '"') {
                quote = c;
            } else if (std.ascii.isWhitespace(c)) break;
        }
        const word = std.mem.trimEnd(u8, self.text[start..self.at], ")}");
        if (word.len >= 2 and (word[0] == '\'' or word[0] == '"') and word[word.len - 1] == word[0] and
            std.mem.indexOfScalar(u8, word[1 .. word.len - 1], word[0]) == null) return word[1 .. word.len - 1];
        return word;
    }
};

/// A command line's simple commands: split at newlines, `;`, `&&`, `||`,
/// pipes, and a background `&`, all outside quotes and escapes, so a
/// quoted message that spans lines stays one word; `>&`, `&>`, and `|&`
/// stay with their redirection. A heredoc's body is skipped, so text fed
/// to a command is never read as one.
const Commands = struct {
    text: []const u8,
    at: usize = 0,

    fn next(self: *Commands) ?[]const u8 {
        const text = self.text;
        if (self.at >= text.len) return null;
        const start = self.at;
        var quote: u8 = 0;
        var heredoc: ?[]const u8 = null;
        var i = start;
        while (i < text.len) : (i += 1) {
            const c = text[i];
            if (quote == '\'') {
                if (c == '\'') quote = 0;
                continue;
            }
            if (c == '\\') {
                i += 1;
                continue;
            }
            if (quote == '"') {
                if (c == '"') quote = 0;
                continue;
            }
            switch (c) {
                '\'', '"' => quote = c,
                '<' => if (i + 1 < text.len and text[i + 1] == '<' and !(i + 2 < text.len and text[i + 2] == '<')) {
                    if (heredocWord(text[i + 2 ..])) |word| {
                        if (std.ascii.isAlphabetic(word[0]) or word[0] == '_') heredoc = word;
                    }
                    i += 1;
                },
                '\n', ';' => {
                    self.at = i + 1;
                    if (heredoc) |word| if (c == '\n') self.skipBody(word) else self.skipToBody(word);
                    return text[start..i];
                },
                '&', '|' => {
                    const before: u8 = if (i > start) text[i - 1] else ' ';
                    const after: u8 = if (i + 1 < text.len) text[i + 1] else ' ';
                    if (c == '&' and (before == '>' or before == '<' or after == '>')) continue;
                    const pair = after == c or (c == '|' and after == '&');
                    self.at = i + if (pair) @as(usize, 2) else 1;
                    // A heredoc opened on this line still has its body after the newline.
                    if (heredoc) |word| self.skipToBody(word);
                    return text[start..i];
                },
                else => {},
            }
        }
        self.at = text.len;
        return text[start..];
    }

    /// Skips the rest of the line a heredoc opened on (its other commands
    /// are rare and left unchecked), then the body.
    fn skipToBody(self: *Commands, word: []const u8) void {
        const nl = std.mem.indexOfScalarPos(u8, self.text, self.at, '\n') orelse {
            self.at = self.text.len;
            return;
        };
        self.at = nl + 1;
        self.skipBody(word);
    }

    /// Skips lines up to and including the one that is `word` alone.
    fn skipBody(self: *Commands, word: []const u8) void {
        while (self.at < self.text.len) {
            const end = std.mem.indexOfScalarPos(u8, self.text, self.at, '\n') orelse self.text.len;
            const line = std.mem.trim(u8, self.text[self.at..end], " \t\r");
            self.at = @min(end + 1, self.text.len);
            if (std.mem.eql(u8, line, word)) return;
        }
    }
};

/// A line's commands, split at `;`, `&&`, and `||` outside quotes; a
/// pipeline stays one segment.
const Segments = struct {
    line: []const u8,
    at: usize = 0,

    fn next(self: *Segments) ?[]const u8 {
        if (self.at >= self.line.len) return null;
        const start = self.at;
        var quote: u8 = 0;
        var i = start;
        while (i < self.line.len) : (i += 1) {
            const c = self.line[i];
            if (quote != 0) {
                if (c == quote) quote = 0;
                continue;
            }
            if (c == '\'' or c == '"') {
                quote = c;
                continue;
            }
            const pair = i + 1 < self.line.len and self.line[i + 1] == c and (c == '&' or c == '|');
            if (c == ';' or pair) {
                self.at = i + if (pair) @as(usize, 2) else 1;
                return self.line[start..i];
            }
        }
        self.at = self.line.len;
        return self.line[start..];
    }
};

/// Where a heredoc's `<<` stands in `segment` (not a `<<<` here-string).
fn heredocAt(segment: []const u8) ?usize {
    const at = std.mem.indexOf(u8, segment, "<<") orelse return null;
    if (at + 2 < segment.len and segment[at + 2] == '<') return null;
    return at;
}

/// Whether a write's target lands in the workspace: relative and not
/// climbing out, or absolute beneath the root. An unnamed target counts
/// unless the command names a temp directory.
fn inWorkspace(target: []const u8, workspace_root: []const u8, scratch_named: bool) bool {
    if (target.len == 0) return !scratch_named;
    if (target[0] == '$' or target[0] == '~') return false;
    if (std.fs.path.isAbsolute(target)) return root.within(workspace_root, target);
    return !(std.mem.eql(u8, target, "..") or std.mem.startsWith(u8, target, "../"));
}

/// The file an in-place edit (`sed -i`, `perl -pi`) of the segment `head`
/// changes: its last word, or "" when that is not a path.
fn inPlace(head: []const u8) ?[]const u8 {
    const sed = std.mem.startsWith(u8, head, "sed ") and std.mem.indexOf(u8, head, " -i") != null;
    const perl = std.mem.startsWith(u8, head, "perl ") and (std.mem.indexOf(u8, head, " -pi") != null or std.mem.indexOf(u8, head, " -i") != null);
    if (!sed and !perl) return null;
    const trimmed = std.mem.trimEnd(u8, head, " \t|");
    const space = std.mem.lastIndexOfScalar(u8, trimmed, ' ') orelse return "";
    const word = std.mem.trim(u8, trimmed[space + 1 ..], "'\"");
    return if (word.len == 0 or word[0] == '-' or std.mem.indexOfScalar(u8, word, '/') == null and std.mem.indexOfScalar(u8, word, '.') == null) "" else word;
}

/// The file a script line opens to write (`open(…, 'w')`, `.write_text(`):
/// its literal path, or "" when the path is a variable.
fn opensForWrite(line: []const u8) ?[]const u8 {
    if (std.mem.indexOf(u8, line, ".write_text(")) |at| {
        const path = std.mem.lastIndexOf(u8, line[0..at], "Path(") orelse return "";
        return literal(line[path + "Path(".len ..]);
    }
    const at = std.mem.indexOf(u8, line, "open(") orelse return null;
    const rest = line[at..];
    const writes = std.mem.indexOf(u8, rest, "'w'") != null or std.mem.indexOf(u8, rest, "\"w\"") != null or
        std.mem.indexOf(u8, rest, "'a'") != null or std.mem.indexOf(u8, rest, "\"a\"") != null;
    if (!writes) return null;
    return literal(rest["open(".len..]);
}

/// The quoted string `text` starts with, or "".
fn literal(text: []const u8) []const u8 {
    if (text.len == 0 or (text[0] != '\'' and text[0] != '"')) return "";
    const close = std.mem.indexOfScalarPos(u8, text, 1, text[0]) orelse return "";
    return text[1..close];
}

/// The word that ends a heredoc opened by `rest` (what follows `<<`).
fn heredocWord(rest: []const u8) ?[]const u8 {
    var r = rest;
    if (r.len > 0 and r[0] == '-') r = r[1..];
    r = std.mem.trimStart(u8, r, " \t");
    if (r.len > 0 and (r[0] == '\'' or r[0] == '"')) r = r[1..];
    var end: usize = 0;
    while (end < r.len and (std.ascii.isAlphanumeric(r[end]) or r[end] == '_')) end += 1;
    return if (end == 0) null else r[0..end];
}

/// The first file `line` redirects into or tees to, outside quotes, and
/// where its operator stands.
fn redirectTarget(line: []const u8) ?struct { target: []const u8, at: usize } {
    var quote: u8 = 0;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const c = line[i];
        if (quote != 0) {
            if (c == quote) quote = 0;
            continue;
        }
        if (c == '\'' or c == '"') {
            quote = c;
            continue;
        }
        const tee = c == 't' and std.mem.startsWith(u8, line[i..], "tee ") and (i == 0 or line[i - 1] == ' ' or line[i - 1] == '|');
        if (c != '>' and !tee) continue;
        var j = i + 1;
        if (tee) {
            j = i + 4;
            while (true) {
                while (j < line.len and line[j] == ' ') j += 1;
                if (j < line.len and line[j] == '-') {
                    while (j < line.len and line[j] != ' ') j += 1;
                } else break;
            }
        } else {
            // `2>&1`, `>&2`, `&>`: a descriptor, not a file.
            if (j < line.len and line[j] == '>') j += 1;
            if (j < line.len and line[j] == '&') continue;
        }
        while (j < line.len and line[j] == ' ') j += 1;
        var end = j;
        if (end < line.len and (line[end] == '\'' or line[end] == '"')) {
            const q = line[end];
            j += 1;
            end = std.mem.indexOfScalarPos(u8, line, j, q) orelse line.len;
        } else {
            while (end < line.len and line[end] != ' ' and line[end] != ';' and line[end] != '&' and line[end] != '|' and line[end] != ')') end += 1;
        }
        const target = line[j..end];
        if (target.len == 0 or std.mem.startsWith(u8, target, "/dev/") or std.mem.endsWith(u8, target, ".log")) continue;
        return .{ .target = target, .at = i };
    }
    return null;
}

const testing = std.testing;

const Fixture = struct {
    tmp: testing.TmpDir,
    ws: root.Workspace,
    root_path: [:0]u8,

    fn init(alloc: std.mem.Allocator) !Fixture {
        var tmp = testing.tmpDir(.{});
        const root_path = try tmp.dir.realPathFileAlloc(testing.io, ".", alloc);
        return .{ .tmp = tmp, .ws = .{ .io = testing.io, .dir = tmp.dir, .root = root_path }, .root_path = root_path };
    }
    fn deinit(self: *Fixture, alloc: std.mem.Allocator) void {
        self.tmp.cleanup();
        alloc.free(self.root_path);
    }
};

test "bash runs a command in the workspace and reports its output" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var result = try run(fixture.ws, alloc, "{\"command\":\"echo hello\"}");
    defer result.deinit(alloc);
    try testing.expectEqualStrings("hello\n", result.text);
    try testing.expect(!result.is_error);
    try testing.expect(!result.truncated);
    // A clean run's row says so: its status, then the output's length.
    try testing.expectEqualStrings("exit 0 · 1 line", result.summary.?);
    try testing.expectEqual(@as(?u8, 0), result.exit_code);
}

test "bash runs from the process's own directory, the agent's workspace" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var ws = fixture.ws;
    ws.dir = .cwd();
    var result = try run(ws, alloc, "{\"command\":\"echo here\"}");
    defer result.deinit(alloc);
    try testing.expectEqualStrings("here\n", result.text);
    try testing.expect(!result.is_error);
}

test "bash folds stderr into stdout, in order" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var result = try run(fixture.ws, alloc, "{\"command\":\"echo out; echo err >&2; echo done\"}");
    defer result.deinit(alloc);
    try testing.expectEqualStrings("out\nerr\ndone\n", result.text);
    try testing.expect(!result.is_error);
}

test "bash reports a non-zero exit as an error result" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var result = try run(fixture.ws, alloc, "{\"command\":\"exit 7\"}");
    defer result.deinit(alloc);
    try testing.expect(result.is_error);
    try testing.expect(std.mem.indexOf(u8, result.text, "exit code 7") != null);
    try testing.expectEqualStrings("exit 7 · 0 lines", result.summary.?);
    try testing.expectEqual(@as(?u8, 7), result.exit_code);
}

test "bash says when a clean run printed nothing but blank lines" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var result = try run(fixture.ws, alloc, "{\"command\":\"printf '\\\\n\\\\n'\"}");
    defer result.deinit(alloc);
    try testing.expectEqualStrings("\n\n[bash: no output, exit 0]", result.text);
    try testing.expect(!result.is_error);
    try testing.expectEqualStrings("exit 0 · no output", result.summary.?);

    // A failing command with no output keeps its exit note alone.
    var failed = try run(fixture.ws, alloc, "{\"command\":\"false\"}");
    defer failed.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, failed.text, "no output") == null);
    try testing.expectEqualStrings("exit 1 · 0 lines", failed.summary.?);
}

test "bash runs in the workspace directory" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "here.txt", .data = "x" });
    var result = try run(fixture.ws, alloc, "{\"command\":\"ls\"}");
    defer result.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, result.text, "here.txt") != null);
}

test "bash bounds the output and marks it truncated" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    // `yes` writes without end; the cap stops the read and the child is killed.
    var result = try run(fixture.ws, alloc, "{\"command\":\"yes aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}");
    defer result.deinit(alloc);
    try testing.expect(result.truncated);
    try testing.expect(result.text.len <= max_output);
    try testing.expect(std.mem.startsWith(u8, result.summary.?, "output truncated at "));
}

test "a long output keeps its head and its tail with the omitted count between" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var result = try run(fixture.ws, alloc, "{\"command\":\"seq 1 500\"}");
    defer result.deinit(alloc);
    try testing.expect(std.mem.startsWith(u8, result.text, "1\n2\n"));
    try testing.expect(std.mem.indexOf(u8, result.text, "\n40\n[bash: 380 lines omitted]\n421\n") != null);
    try testing.expect(std.mem.endsWith(u8, result.text, "\n500\n"));

    // At the bound nothing is omitted.
    var whole = try run(fixture.ws, alloc, "{\"command\":\"seq 1 120\"}");
    defer whole.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, whole.text, "omitted") == null);
}

test "bash rejects an empty or oversized command as a result" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var empty = try run(fixture.ws, alloc, "{\"command\":\"\"}");
    defer empty.deinit(alloc);
    try testing.expect(empty.is_error);
    var bad = try run(fixture.ws, alloc, "not json");
    defer bad.deinit(alloc);
    try testing.expect(bad.is_error);
}

test "a requested cancellation stops the command and reaps the child" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    defer interrupt.clear();
    interrupt.request();
    const started = std.Io.Clock.awake.now(testing.io);
    var result = try run(fixture.ws, alloc, "{\"command\":\"sleep 30\"}");
    defer result.deinit(alloc);
    const elapsed_ns = started.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
    try testing.expect(result.is_error);
    try testing.expect(std.mem.indexOf(u8, result.text, "cancelled") != null);
    // If the child were not killed, this would wait for the full sleep.
    try testing.expect(elapsed_ns < 10 * std.time.ns_per_s);
}

test "a cancelled command's text ends in the note; its summary counts only the output" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    defer interrupt.clear();
    interrupt.request();
    var silent = try run(fixture.ws, alloc, "{\"command\":\"sleep 30\"}");
    defer silent.deinit(alloc);
    try testing.expectEqualStrings("\n[bash: cancelled]", silent.text);
    try testing.expect(silent.summary == null);
    interrupt.clear();

    // Cancels a beat after the command has printed, so the wait in between
    // has read the pipe, as a Ctrl-C after its output would.
    const Ticker = struct {
        dir: std.Io.Dir,
        seen: bool = false,
        fn tick(context: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (self.seen) return interrupt.request();
            _ = self.dir.statFile(testing.io, "printed", .{}) catch return;
            self.seen = true;
        }
    };
    var ticker: Ticker = .{ .dir = fixture.tmp.dir };
    var ws = fixture.ws;
    ws.tick = .{ .context = &ticker, .call = Ticker.tick };
    var printed = try run(ws, alloc, "{\"command\":\"echo one; echo two; touch printed; sleep 30\"}");
    defer printed.deinit(alloc);
    try testing.expect(printed.is_error);
    try testing.expectEqualStrings("one\ntwo\n\n[bash: cancelled]", printed.text);
    try testing.expectEqualStrings("2 lines of output", printed.summary.?);
}

test "a cancelled command that ignores TERM, and its background job, are gone within the grace" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    defer interrupt.clear();
    // Cancels once the background job's pid is on disk, so the job exists,
    // and notes when: the grace runs from the cancel, not from the shell's
    // start, which a loaded machine can delay by seconds.
    const Ticker = struct {
        dir: std.Io.Dir,
        cancelled: ?std.Io.Timestamp = null,
        fn tick(context: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (self.cancelled != null) return;
            const st = self.dir.statFile(testing.io, "bg.pid", .{}) catch return;
            if (st.size == 0) return;
            self.cancelled = std.Io.Clock.awake.now(testing.io);
            interrupt.request();
        }
    };
    var ticker: Ticker = .{ .dir = fixture.tmp.dir };
    var ws = fixture.ws;
    ws.tick = .{ .context = &ticker, .call = Ticker.tick };
    var result = try run(ws, alloc, "{\"command\":\"trap '' TERM; sleep 100 & echo $! > bg.pid; sleep 1000\"}");
    defer result.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, result.text, "cancelled") != null);
    const cancelled = ticker.cancelled orelse return error.TestUnexpectedResult;
    const elapsed_ns = cancelled.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
    try testing.expect(elapsed_ns < (grace_ms + 3000) * std.time.ns_per_ms);
    const text = try fixture.tmp.dir.readFileAlloc(testing.io, "bg.pid", alloc, .limited(32));
    defer alloc.free(text);
    const job = try std.fmt.parseInt(std.posix.pid_t, std.mem.trim(u8, text, " \n"), 10);
    // KILL is delivered at once; its reap by init may lag, so wait for it, bounded.
    var gone = false;
    for (0..200) |_| {
        std.posix.kill(job, @fromBackingInt(@intCast(0))) catch {
            gone = true;
            break;
        };
        testing.io.sleep(.fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(gone);
}

test "a background job left holding the output is stopped once the shell exits, and the run stands" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const started = std.Io.Clock.awake.now(testing.io);
    var result = try run(fixture.ws, alloc, "{\"command\":\"(sleep 100; echo late) & echo $! > bg.pid; echo done\"}");
    defer result.deinit(alloc);
    const elapsed_ns = started.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
    try testing.expect(elapsed_ns < (drain_ms + grace_ms + 3000) * std.time.ns_per_ms);
    try testing.expect(std.mem.startsWith(u8, result.text, "done\n"));
    try testing.expect(std.mem.indexOf(u8, result.text, "still held its output, and was stopped") != null);
    try testing.expect(!result.is_error);
    const text = try fixture.tmp.dir.readFileAlloc(testing.io, "bg.pid", alloc, .limited(32));
    defer alloc.free(text);
    const job = try std.fmt.parseInt(std.posix.pid_t, std.mem.trim(u8, text, " \n"), 10);
    var gone = false;
    for (0..200) |_| {
        std.posix.kill(job, @fromBackingInt(@intCast(0))) catch {
            gone = true;
            break;
        };
        testing.io.sleep(.fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(gone);
}

test "a row with a note and a status keeps them apart" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var result = try run(fixture.ws, alloc, "{\"command\":\"(sleep 100) & echo done; exit 3\"}");
    defer result.deinit(alloc);
    try testing.expect(result.is_error);
    try testing.expectEqualStrings("a background process was stopped · exit 3 · 1 line", result.summary.?);
}

test "a quiet command listening on TCP is stopped as a server in the foreground" {
    const alloc = testing.allocator;
    const tools = std.process.run(alloc, testing.io, .{ .argv = &.{ "/bin/sh", "-c", "command -v lsof && command -v python3" } }) catch return error.SkipZigTest;
    defer alloc.free(tools.stdout);
    defer alloc.free(tools.stderr);
    if (tools.term != .exited or tools.term.exited != 0) return error.SkipZigTest;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const started = std.Io.Clock.awake.now(testing.io);
    var result = try run(fixture.ws, alloc, "{\"command\":\"echo up; python3 -c \\\"import socket, time; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); time.sleep(60)\\\"\"}");
    defer result.deinit(alloc);
    const elapsed_ns = started.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
    try testing.expect(elapsed_ns < 20 * std.time.ns_per_s);
    try testing.expect(result.is_error);
    try testing.expect(std.mem.startsWith(u8, result.text, "up\n"));
    try testing.expect(std.mem.indexOf(u8, result.text, "listening on 127.0.0.1:") != null);
    try testing.expect(std.mem.indexOf(u8, result.text, "so it was stopped as a server in the foreground") != null);
    try testing.expect(std.mem.startsWith(u8, result.summary.?, "a server in the foreground, stopped after "));
}

/// Polls `jobs` until `done` says so or about 10 s pass.
fn pollUntil(jobs: *Jobs, context: anytype, comptime done: fn (@TypeOf(context), *Jobs) bool) !void {
    for (0..200) |_| {
        jobs.poll();
        if (done(context, jobs)) return;
        try testing.io.sleep(.fromMilliseconds(50), .awake);
    }
    return error.TestTimedOut;
}

fn haveTools(alloc: std.mem.Allocator) bool {
    const tools = std.process.run(alloc, testing.io, .{ .argv = &.{ "/bin/sh", "-c", "command -v lsof && command -v python3" } }) catch return false;
    defer alloc.free(tools.stdout);
    defer alloc.free(tools.stderr);
    return tools.term == .exited and tools.term.exited == 0;
}

test "a typed command's server runs on as a job, its output still read, until it is stopped" {
    const alloc = testing.allocator;
    if (!haveTools(alloc)) return error.SkipZigTest;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var jobs = Jobs.init(alloc, testing.io);
    defer jobs.deinit();
    // `print` with no flush: the job's environment unbuffers Python.
    var result = try runTyped(fixture.ws, &jobs, "python3 -c \"import socket, time; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); print('serving'); time.sleep(1); print('later'); time.sleep(60)\"");
    defer result.deinit(alloc);
    try testing.expect(!result.is_error);
    try testing.expect(result.exit_code == null);
    try testing.expect(std.mem.startsWith(u8, result.text, "serving\n"));
    try testing.expect(std.mem.indexOf(u8, result.text, "still running in the background as job 1 (pid ") != null);
    try testing.expect(std.mem.indexOf(u8, result.text, "listening on 127.0.0.1:") != null);
    try testing.expect(std.mem.startsWith(u8, result.summary.?, "running in the background as job 1 · http://127.0.0.1:"));
    try testing.expectEqual(@as(usize, 1), jobs.list.items.len);
    const Later = struct {
        fn done(_: void, j: *Jobs) bool {
            return std.mem.indexOf(u8, j.list.items[0].output(), "later") != null;
        }
    };
    try pollUntil(&jobs, {}, Later.done);
    try testing.expect(std.mem.indexOf(u8, jobs.list.items[0].output(), "serving") == null);
    const job = jobs.take(1).?;
    const pid = job.child.id.?;
    jobs.release(job);
    try testing.expectError(error.ProcessNotFound, std.posix.kill(pid, @fromBackingInt(@intCast(0))));
    try testing.expect(jobs.take(1) == null);
}

test "a job that exits on its own is reported with its status" {
    const alloc = testing.allocator;
    if (!haveTools(alloc)) return error.SkipZigTest;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var jobs = Jobs.init(alloc, testing.io);
    defer jobs.deinit();
    var result = try runTyped(fixture.ws, &jobs, "python3 -c \"import socket, time, sys; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); time.sleep(2); sys.exit(3)\"");
    defer result.deinit(alloc);
    try testing.expect(!result.is_error);
    const Ended = struct {
        fn done(_: void, j: *Jobs) bool {
            return j.list.items[0].status != .running;
        }
    };
    try pollUntil(&jobs, {}, Ended.done);
    const job = jobs.takeEnded().?;
    defer jobs.release(job);
    try testing.expectEqual(@as(u8, 3), job.status.ended.?.exited);
    try testing.expect(jobs.takeEnded() == null);
}

test "a typed command's & job holding the output runs on as a job" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var jobs = Jobs.init(alloc, testing.io);
    defer jobs.deinit();
    var result = try runTyped(fixture.ws, &jobs, "echo started; sleep 30 &");
    defer result.deinit(alloc);
    try testing.expect(!result.is_error);
    try testing.expectEqualStrings("running in the background as job 1 · 1 line", result.summary.?);
    try testing.expect(!jobs.list.items[0].shell_runs);
    const started = std.Io.Clock.awake.now(testing.io);
    jobs.release(jobs.take(1).?);
    try testing.expect(started.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds < 3 * std.time.ns_per_s);
}

test "a full job list stops a typed server as a model's" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var jobs = Jobs.init(alloc, testing.io);
    defer jobs.deinit();
    for (0..max_jobs) |_| {
        var kept = try runTyped(fixture.ws, &jobs, "sleep 30 &");
        kept.deinit(alloc);
    }
    try testing.expectEqual(max_jobs, jobs.list.items.len);
    var result = try runTyped(fixture.ws, &jobs, "sleep 30 &");
    defer result.deinit(alloc);
    try testing.expectEqualStrings("a background process was stopped · 0 lines", result.summary.?);
    try testing.expectEqual(max_jobs, jobs.list.items.len);
}

test "a listener's address reads as a URL a browser opens" {
    var buf: [96]u8 = undefined;
    const cases = [_][2][]const u8{
        .{ "*:8000", "http://localhost:8000" },
        .{ "127.0.0.1:5173, [::1]:5173", "http://127.0.0.1:5173" },
        .{ "[::1]:3000", "http://[::1]:3000" },
        .{ "[::]:8080", "http://localhost:8080" },
        .{ "0.0.0.0:9000", "http://localhost:9000" },
    };
    for (cases) |case| {
        var ports: Ports = .{};
        @memcpy(ports.buf[0..case[0].len], case[0]);
        ports.len = case[0].len;
        try testing.expectEqualStrings(case[1], ports.url(&buf).?);
    }
    const none: Ports = .{};
    try testing.expect(none.url(&buf) == null);
}

test "the tick can request cancellation mid-command" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    defer interrupt.clear();
    const Ticker = struct {
        calls: usize = 0,
        fn tick(context: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.calls += 1;
            interrupt.request();
        }
    };
    var ticker: Ticker = .{};
    var ws = fixture.ws;
    ws.tick = .{ .context = &ticker, .call = Ticker.tick };
    const started = std.Io.Clock.awake.now(testing.io);
    var result = try run(ws, alloc, "{\"command\":\"sleep 30\"}");
    defer result.deinit(alloc);
    const elapsed_ns = started.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
    // The tool reached back into the driver while the command ran…
    try testing.expect(ticker.calls > 0);
    // …and the interrupt it set stopped the command at once.
    try testing.expect(result.is_error);
    try testing.expect(std.mem.indexOf(u8, result.text, "cancelled") != null);
    try testing.expect(elapsed_ns < 10 * std.time.ns_per_s);
}

test "an authored workspace write is seen; output, temp files, and reads are not" {
    const ws = "/w/proj";
    const seen = struct {
        fn f(command: []const u8) ?[]const u8 {
            return authoredWrite(command, ws);
        }
    }.f;
    try testing.expectEqualStrings("index.html", seen("cat > index.html << 'EOF'\n<p>a > b</p>\nEOF").?);
    try testing.expectEqualStrings("notes/ports.txt", seen("mkdir -p notes && printf '1, 2\\n' > notes/ports.txt").?);
    try testing.expectEqualStrings("a b.md", seen("echo hi | tee -a \"a b.md\"").?);
    try testing.expectEqualStrings("src/x.zig", seen("sed -i '' 's/a/b/' src/x.zig").?);
    try testing.expectEqualStrings("", seen("python3 - <<'PY'\np='s.zig'\nopen(p,'w').write(s)\nPY").?);
    try testing.expectEqualStrings("s.py", seen("python3 -c \"open('s.py','w').write('x')\"").?);
    try testing.expectEqualStrings("/w/proj/a.txt", seen("echo x > /w/proj/a.txt").?);
    // Every segment counts, not only the first redirect.
    try testing.expectEqualStrings("src/a.py", seen("make > b.txt\ncat > src/a.py <<EOF\nx\nEOF").?);
    try testing.expectEqualStrings("src/x", seen("sed -i s/a/b/ src/x; echo ok > /tmp/f").?);

    try testing.expect(seen("ls -la >> out.txt 2>&1") == null);
    try testing.expect(seen("python3 - <<'PY' > out.txt\nprint(1)\nPY") == null);
    try testing.expect(seen("make test 2>&1 | tail -5") == null);
    try testing.expect(seen("grep -rn \"sed -i\" scripts/") == null);
    try testing.expect(seen("git log -S \"sed -i\"") == null);
    try testing.expect(seen("grep -n 'a > b' x.txt") == null);
    try testing.expect(seen("cat <<EOF\nwrite > here\nEOF") == null);
    try testing.expect(seen("cat > /tmp/x.txt <<'EOF'\nx\nEOF") == null);
    try testing.expect(seen("cat > \"$TMPDIR/n\" <<EOF\nx\nEOF") == null);
    try testing.expect(seen("cd /tmp && cat > x.txt <<'EOF'\nx\nEOF") == null);
    try testing.expect(seen("sed -i '' s/a/b/ /tmp/x") == null);
    try testing.expect(seen("python3 -c \"open('/tmp/o','w')\"") == null);
    try testing.expect(seen("echo x > /w/proj2/x") == null);
    try testing.expect(seen("echo x > ../x") == null);
}

/// Paths and commits a test says exist, for `discardsWork`.
const FakePaths = struct {
    names: []const []const u8,
    commits: []const []const u8 = &.{},

    fn lookup(self: *const FakePaths) Lookup {
        return .{ .context = self, .exists = exists, .names_commit = namesCommit };
    }
    fn exists(context: *const anyopaque, path: []const u8) bool {
        const self: *const FakePaths = @ptrCast(@alignCast(context));
        for (self.names) |name| if (std.mem.eql(u8, name, path)) return true;
        return false;
    }
    fn namesCommit(context: *const anyopaque, dir: []const u8, word: []const u8) bool {
        const self: *const FakePaths = @ptrCast(@alignCast(context));
        _ = dir;
        for (self.commits) |name| if (std.mem.eql(u8, name, word)) return true;
        return false;
    }
};

test "a git command that discards uncommitted work is seen, in any segment" {
    const paths: FakePaths = .{
        .names = &.{ "src/stats.py", "src/a b.py", "sub/x.txt", "/w/proj/abs.txt", "a/b/x", "a/y", "sub/deeper/z", "docs" },
        .commits = &.{ "main", "HEAD~1", "docs" },
    };
    const loses = struct {
        fn f(p: *const FakePaths, command: []const u8) ?Discard.Loses {
            return if (discardsWork(command, "/w/proj", p.lookup())) |found| found.loses else null;
        }
    }.f;
    const refused = [_][]const u8{
        "git checkout -- src/stats.py",
        "git checkout -- .",
        "git checkout -- missing.py",
        "git checkout .",
        "git checkout src/stats.py",
        "git checkout HEAD~1 src/stats.py",
        "git checkout main -- src",
        "git checkout :/",
        "git checkout -f main",
        "git checkout --force main",
        "git switch -f main",
        "git switch --discard-changes main",
        "git restore src/stats.py",
        "git restore .",
        "git restore --worktree src/stats.py",
        "git restore --staged --worktree src/stats.py",
        "git restore -SW src/stats.py",
        "git restore --source=HEAD~1 src/stats.py",
        "git reset --hard",
        "git reset --hard HEAD~1",
        "git reset --hard origin/main > /dev/null 2>&1",
        "git checkout -f -b x",
        "git restore -sSTABLE src/stats.py",
        // Compound commands, wrappers, and quoting.
        "cd sub && git reset --hard",
        "cd sub && git checkout x.txt",
        "cd /w/proj/sub; git checkout x.txt",
        "cd a && cd b && git checkout x",
        "cd a/b && cd .. && git checkout y",
        "cd sub && git -C deeper checkout z",
        "make test || git checkout -- .",
        "git status; git reset --hard",
        "git stash list | git reset --hard",
        "ls\ngit reset --hard",
        "cat <<EOF\ngit reset --hard\nEOF\ngit reset --hard",
        "git commit -m wip && git checkout -- .",
        "FOO=1 git reset --hard",
        "sudo git reset --hard",
        "/usr/bin/git reset --hard",
        "git -C sub reset --hard",
        "git -c core.pager=cat reset --hard",
        "git --no-pager checkout -- .",
        "git checkout -- \"src/a b.py\"",
        "git checkout 'src/stats.py'",
        "git checkout /w/proj/abs.txt",
        // A branch named like a path is a path when other words follow,
        // or after `--`.
        "git checkout docs src/stats.py",
        "git checkout -- docs",
        "git checkout main docs",
        "cd \"$(git rev-parse --show-toplevel)\" && git reset --hard",
    };
    for (refused) |command| {
        if (loses(&paths, command) != .changes) {
            std.debug.print("not refused: {s}\n", .{command});
            return error.TestUnexpectedResult;
        }
    }
    const cleans = [_][]const u8{
        "git clean -f",
        "git clean -fd",
        "git clean -xfd",
        "git clean -d -x --force",
        "git clean -fdenode_modules",
        "cd /w/proj && git clean -fd",
        "(cd sub; git clean -fd)",
        "git stash && git clean -fd",
    };
    for (cleans) |command| {
        if (loses(&paths, command) != .untracked) {
            std.debug.print("not refused as a clean: {s}\n", .{command});
            return error.TestUnexpectedResult;
        }
    }
    // The dry run that asks asks with the same reach.
    const wide = discardsWork("git clean -xfd", "/w/proj", paths.lookup()).?.clean;
    try testing.expect(wide.dirs and wide.ignored and !wide.only_ignored);
    try testing.expectEqual(Discard.Loses.stash, loses(&paths, "git stash drop").?);
    try testing.expectEqual(Discard.Loses.stash, loses(&paths, "git stash drop stash@{1}").?);
    try testing.expectEqual(Discard.Loses.stash, loses(&paths, "git stash clear").?);
    // The refusal quotes the command it found.
    try testing.expectEqualStrings("git reset --hard", discardsWork("cd sub && git reset --hard", "/w/proj", paths.lookup()).?.command);
    try testing.expectEqualStrings("git clean -fd", discardsWork("(cd sub; git clean -fd)", "/w/proj", paths.lookup()).?.command);

    const allowed = [_][]const u8{
        "git checkout -b x",
        "git checkout -b fix origin/main",
        "git checkout -B fix",
        "git checkout main",
        "git checkout -q main",
        // The only word, both a path and a commit: git switches branches.
        "git checkout docs",
        "git checkout --",
        "git switch main",
        "git switch -c new",
        "git restore --staged src/stats.py",
        "git restore -S .",
        "git reset",
        "git reset --soft HEAD~1",
        "git reset HEAD src/stats.py",
        "git reset --mixed",
        "git stash",
        "git stash pop",
        "git stash push -m 'wip'",
        "git stash list",
        "git stash show -p",
        "git clean -n",
        "git clean -nd",
        "git clean -fn",
        "git clean -f --dry-run",
        "git status --porcelain",
        "git diff",
        "git log --grep \"reset --hard\"",
        "git commit -m \"git checkout -- .\"",
        "echo git reset --hard",
        "echo \"git reset --hard\"",
        "grep -rn 'git reset --hard' docs",
        "cd /elsewhere && git reset --hard",
        "cd .. && git clean -fd",
        "cd ~ && git reset --hard",
        "cd sub && git checkout src/stats.py",
        "git -C /elsewhere reset --hard",
        "git -C .. checkout -- .",
        "gitk --all",
        "legit reset --hard",
        // The refusal's own advice, and work already kept by a commit.
        "git stash && git reset --hard origin/main && git stash pop",
        "git stash push -m wip && git checkout -- .",
        "git commit -am wip && git checkout -- .",
        "git stash -u && git clean -fd",
        // Text that is not a command: a heredoc's body, a quoted message.
        "cat > /tmp/undo.sh <<'EOF'\ngit checkout -- .\nEOF",
        "git commit -F - <<EOF\ngit restore src/stats.py\nEOF",
        "cat <<EOF; echo hi\ngit reset --hard\nEOF",
        "git commit -m \"Summary\ngit reset --hard was the cause\"",
        "echo \"x \\\"; git checkout -- .\"",
    };
    for (allowed) |command| {
        if (loses(&paths, command)) |l| {
            std.debug.print("refused ({t}): {s}\n", .{ l, command });
            return error.TestUnexpectedResult;
        }
    }
}

/// A git repository in the fixture with one committed file, or null when
/// the machine has no git.
fn gitFixture(alloc: std.mem.Allocator, fixture: *Fixture) !bool {
    var made = try run(fixture.ws, alloc, "{\"command\":\"git init -q . && printf 'one\\\\n' > a.txt && git add a.txt && git -c user.email=t@example.com -c user.name=t commit -qm init\"}");
    defer made.deinit(alloc);
    return !made.is_error;
}

/// A command as the loop runs a model's: refused when it would discard
/// work, run otherwise.
fn asModel(ws: root.Workspace, alloc: std.mem.Allocator, command: []const u8) !root.Result {
    if (try discardRefusal(alloc, ws, command)) |refusal| return refusal;
    const arguments = try std.json.Stringify.valueAlloc(alloc, .{ .command = command }, .{});
    defer alloc.free(arguments);
    return run(ws, alloc, arguments);
}

test "bash refuses a discarding git command only when the workspace has uncommitted changes" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);

    // Not a repository: nothing to lose, so git runs and answers itself.
    // The fixture sits inside this repository's cache, so this one is made
    // under the system's temp directory.
    {
        const made = std.process.run(alloc, testing.io, .{ .argv = &.{ "mktemp", "-d" } }) catch return error.SkipZigTest;
        defer alloc.free(made.stdout);
        defer alloc.free(made.stderr);
        const path = std.mem.trim(u8, made.stdout, " \n");
        if (made.term != .exited or made.term.exited != 0 or !std.fs.path.isAbsolute(path)) return error.SkipZigTest;
        var dir = try std.Io.Dir.openDirAbsolute(testing.io, path, .{});
        defer {
            dir.close(testing.io);
            std.Io.Dir.cwd().deleteTree(testing.io, path) catch {};
        }
        try dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "x" });
        var bare = try asModel(.{ .io = testing.io, .dir = dir, .root = path }, alloc, "git checkout -- a.txt");
        defer bare.deinit(alloc);
        try testing.expect(std.mem.indexOf(u8, bare.text, "not run") == null);
    }

    if (!try gitFixture(alloc, &fixture)) return error.SkipZigTest;
    // A clean tree: the reset runs.
    var clean = try asModel(fixture.ws, alloc, "git reset --hard");
    defer clean.deinit(alloc);
    try testing.expect(!clean.is_error);
    try testing.expect(std.mem.indexOf(u8, clean.text, "not run") == null);

    // An uncommitted change: refused, and the change is still there.
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "the user's work\n" });
    var refused = try asModel(fixture.ws, alloc, "git status --short && git checkout -- a.txt");
    defer refused.deinit(alloc);
    try testing.expect(refused.is_error);
    try testing.expect(std.mem.startsWith(u8, refused.text, "bash: not run: `git checkout -- a.txt` would throw away uncommitted changes"));
    try testing.expect(std.mem.indexOf(u8, refused.text, "`git stash`, then the command, then `git stash pop`") != null);
    try testing.expect(std.mem.indexOf(u8, refused.text, "`git diff` shows the changes") != null);
    const kept = try fixture.tmp.dir.readFileAlloc(testing.io, "a.txt", alloc, .limited(64));
    defer alloc.free(kept);
    try testing.expectEqualStrings("the user's work\n", kept);
    // The bare path form is seen through the real workspace.
    var by_path = try asModel(fixture.ws, alloc, "git checkout a.txt");
    defer by_path.deinit(alloc);
    try testing.expect(std.mem.startsWith(u8, by_path.text, "bash: not run:"));
    // A branch of the same name makes it a switch, which keeps the change.
    var branch = try run(fixture.ws, alloc, "{\"command\":\"git branch a.txt\"}");
    defer branch.deinit(alloc);
    var switched = try asModel(fixture.ws, alloc, "git checkout a.txt");
    defer switched.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, switched.text, "not run") == null);
    const carried = try fixture.tmp.dir.readFileAlloc(testing.io, "a.txt", alloc, .limited(64));
    defer alloc.free(carried);
    try testing.expectEqualStrings("the user's work\n", carried);
    // What keeps the work still runs.
    var staged = try asModel(fixture.ws, alloc, "git restore --staged a.txt");
    defer staged.deinit(alloc);
    try testing.expect(!staged.is_error);

    // The tool itself runs what it is given: a command the user types (`!`)
    // is the user's own call.
    var typed = try run(fixture.ws, alloc, "{\"command\":\"git checkout -- a.txt && cat a.txt\"}");
    defer typed.deinit(alloc);
    try testing.expectEqualStrings("one\n", typed.text);
}

test "an untracked file is not tracked work, but a forced clean that would delete one is refused" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    if (!try gitFixture(alloc, &fixture)) return error.SkipZigTest;
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "notes.txt", .data = "mine\n" });
    // A reset never touches an untracked file: it runs.
    var reset = try asModel(fixture.ws, alloc, "git reset --hard");
    defer reset.deinit(alloc);
    try testing.expect(!reset.is_error);
    // A clean would delete it.
    var clean = try asModel(fixture.ws, alloc, "git clean -fd");
    defer clean.deinit(alloc);
    try testing.expect(std.mem.startsWith(u8, clean.text, "bash: not run: `git clean -fd` would delete untracked files"));
    // An ignored file is out of a plain clean's reach, within `-x`'s.
    var ignore = try asModel(fixture.ws, alloc, "rm notes.txt && echo .env > .gitignore && git add .gitignore && git -c user.email=t@example.com -c user.name=t commit -qm ignore && echo secret > .env");
    defer ignore.deinit(alloc);
    try testing.expect(!ignore.is_error);
    var plain = try asModel(fixture.ws, alloc, "git clean -f");
    defer plain.deinit(alloc);
    try testing.expect(!plain.is_error);
    var wide = try asModel(fixture.ws, alloc, "git clean -fdx");
    defer wide.deinit(alloc);
    try testing.expect(std.mem.startsWith(u8, wide.text, "bash: not run:"));
    // The advice in one call: stash, the command, pop.
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "work\n" });
    var chained = try asModel(fixture.ws, alloc, "git -c user.email=t@example.com -c user.name=t stash -q && git reset -q --hard && git stash pop -q && cat a.txt");
    defer chained.deinit(alloc);
    try testing.expectEqualStrings("work\n", chained.text);
}

test "bash refuses dropping a stash only when there is one" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    if (!try gitFixture(alloc, &fixture)) return error.SkipZigTest;
    // No stash: git answers for itself.
    var none = try asModel(fixture.ws, alloc, "git stash drop");
    defer none.deinit(alloc);
    try testing.expect(std.mem.indexOf(u8, none.text, "not run") == null);

    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "stashed\n" });
    var stashed = try asModel(fixture.ws, alloc, "git -c user.email=t@example.com -c user.name=t stash -q");
    defer stashed.deinit(alloc);
    try testing.expect(!stashed.is_error);
    // A clean tree, but the stash holds the work.
    var drop = try asModel(fixture.ws, alloc, "git stash drop");
    defer drop.deinit(alloc);
    try testing.expect(drop.is_error);
    try testing.expect(std.mem.startsWith(u8, drop.text, "bash: not run: `git stash drop` would delete stashed changes"));
    var pop = try asModel(fixture.ws, alloc, "git stash pop -q && cat a.txt");
    defer pop.deinit(alloc);
    try testing.expectEqualStrings("stashed\n", pop.text);
}

test "the child runs with no editor, pager, credential prompt, or ssh question" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    var result = try run(fixture.ws, alloc, "{\"command\":\"sh -c 'echo $GIT_PAGER'; echo $PAGER $GIT_EDITOR $GIT_SEQUENCE_EDITOR $GIT_TERMINAL_PROMPT $SSH_ASKPASS $SSH_ASKPASS_REQUIRE\"}");
    defer result.deinit(alloc);
    try testing.expectEqualStrings("cat\ncat true true 0 /usr/bin/false force\n", result.text);

    // The parent's values never win over the host's.
    var parent = std.process.Environ.Map.init(alloc);
    defer parent.deinit();
    try parent.put("PATH", fallback_path);
    try parent.put("GIT_PAGER", "less");
    try parent.put("GIT_EDITOR", "vim");
    var ws = fixture.ws;
    ws.environ = &parent;
    var forced = try run(ws, alloc, "{\"command\":\"echo $GIT_PAGER $GIT_EDITOR\"}");
    defer forced.deinit(alloc);
    try testing.expectEqualStrings("cat true\n", forced.text);

    // A commit without a message aborts at once instead of waiting on an editor.
    // ssh's own questions go to askpass, which answers none: a key's
    // passphrase fails at once (from a terminal, the read would stop).
    var keygen = try run(fixture.ws, alloc, "{\"command\":\"ssh-keygen -q -t ed25519 -N secret -C t -f k && ssh-keygen -y -f k\"}");
    defer keygen.deinit(alloc);
    if (std.mem.indexOf(u8, keygen.text, "not found") == null) {
        try testing.expect(keygen.is_error);
        try testing.expect(std.mem.indexOf(u8, keygen.text, "passphrase") != null);
    }

    if (!try gitFixture(alloc, &fixture)) return error.SkipZigTest;
    try fixture.tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "two\n" });
    const started = std.Io.Clock.awake.now(testing.io);
    var commit = try run(fixture.ws, alloc, "{\"command\":\"git -c user.email=t@example.com -c user.name=t commit -a\"}");
    defer commit.deinit(alloc);
    try testing.expect(started.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds < 20 * std.time.ns_per_s);
    try testing.expect(commit.is_error);
    try testing.expect(std.mem.indexOf(u8, commit.text, "empty commit message") != null);
}

test "orphan background process with redirected stdio is reaped on clean exit with zero idle delay" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);

    // Normal command pays no grace_ms delay and gets no orphan note.
    const fast_start = std.Io.Clock.awake.now(testing.io);
    var plain = try run(fixture.ws, alloc, "{\"command\":\"echo ok\"}");
    defer plain.deinit(alloc);
    const fast_ns = fast_start.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
    try testing.expect(!plain.is_error);
    try testing.expectEqualStrings("ok\n", plain.text);
    try testing.expect(fast_ns < grace_ms * std.time.ns_per_ms);

    // Background daemon with redirected stdio is killed when the shell exits.
    var orphan = try run(fixture.ws, alloc, "{\"command\":\"sleep 60 >/dev/null 2>&1 & echo $! > bg.pid; echo done\"}");
    defer orphan.deinit(alloc);
    try testing.expect(!orphan.is_error);
    try testing.expect(std.mem.startsWith(u8, orphan.text, "done\n"));
    try testing.expect(std.mem.indexOf(u8, orphan.text, "stopped a background process left running") != null);
    const text = try fixture.tmp.dir.readFileAlloc(testing.io, "bg.pid", alloc, .limited(32));
    defer alloc.free(text);
    const pid = try std.fmt.parseInt(std.posix.pid_t, std.mem.trim(u8, text, " \n"), 10);
    var gone = false;
    for (0..200) |_| {
        std.posix.kill(pid, @fromBackingInt(@intCast(0))) catch {
            gone = true;
            break;
        };
        testing.io.sleep(.fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(gone);
}

test "hasForegroundSibling distinguishes foreground servers from background servers with sibling work" {
    // Foreground server: sh(10) -> python(11, listener).
    try testing.expect(!hasForegroundSibling(10, &.{ .{ .pid = 10, .ppid = 1 }, .{ .pid = 11, .ppid = 10 } }, &.{11}));
    // Foreground dev wrapper: sh(10) -> npm(11) -> {vite(12, listener), esbuild(13)}.
    try testing.expect(!hasForegroundSibling(10, &.{
        .{ .pid = 10, .ppid = 1 },
        .{ .pid = 11, .ppid = 10 },
        .{ .pid = 12, .ppid = 11 },
        .{ .pid = 13, .ppid = 11 },
    }, &.{12}));
    // Exec'd shell listening directly (including multi-worker children).
    try testing.expect(!hasForegroundSibling(10, &.{.{ .pid = 10, .ppid = 1 }}, &.{10}));
    try testing.expect(!hasForegroundSibling(10, &.{
        .{ .pid = 10, .ppid = 1 },
        .{ .pid = 11, .ppid = 10 },
        .{ .pid = 12, .ppid = 10 },
    }, &.{10}));
    // Background server + foreground sleep: sh(10) -> server(11, listener) and sh(10) -> sleep(12).
    try testing.expect(hasForegroundSibling(10, &.{
        .{ .pid = 10, .ppid = 1 },
        .{ .pid = 11, .ppid = 10 },
        .{ .pid = 12, .ppid = 10 },
    }, &.{11}));
    // Subshell-backgrounded server (reparented to 1) + foreground test runner.
    try testing.expect(hasForegroundSibling(10, &.{
        .{ .pid = 10, .ppid = 1 },
        .{ .pid = 11, .ppid = 1 },
        .{ .pid = 12, .ppid = 10 },
        .{ .pid = 13, .ppid = 12 },
    }, &.{11}));
}

test "backgrounded TCP listener with quiet foreground sleep is not killed as a foreground server" {
    const alloc = testing.allocator;
    if (!haveTools(alloc)) return error.SkipZigTest;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    // Sleep longer than server_quiet_ms (300 ms in tests) while the server is backgrounded.
    var result = try run(fixture.ws, alloc, "{\"command\":\"python3 -c \\\"import socket, time; s = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(); time.sleep(60)\\\" >/dev/null 2>&1 & PID=$!; sleep 1; kill $PID; echo finished\"}");
    defer result.deinit(alloc);
    try testing.expect(!result.is_error);
    try testing.expect(std.mem.indexOf(u8, result.text, "server in the foreground") == null);
    try testing.expect(std.mem.indexOf(u8, result.text, "finished") != null);
}

test "effectiveTimeout clamps model requests to [1, host_timeout] and bash enforces shorter timeout" {
    try testing.expectEqual(@as(usize, 300), effectiveTimeout(300, null));
    try testing.expectEqual(@as(usize, 60), effectiveTimeout(300, 60));
    try testing.expectEqual(@as(usize, 300), effectiveTimeout(300, 900));
    try testing.expectEqual(@as(usize, 600), effectiveTimeout(600, null));
    try testing.expectEqual(@as(usize, 600), effectiveTimeout(600, 900));
    try testing.expectEqual(@as(usize, 900), effectiveTimeout(1200, 1200));
    try testing.expectEqual(@as(usize, 1), effectiveTimeout(300, 0));
    try testing.expectEqual(@as(usize, 1), effectiveTimeout(300, -5));
    try testing.expectEqual(@as(usize, 1), effectiveTimeout(0, null));

    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);
    const started = std.Io.Clock.awake.now(testing.io);
    var result = try run(fixture.ws, alloc, "{\"command\":\"sleep 10\",\"timeout\":1}");
    defer result.deinit(alloc);
    const elapsed_ns = started.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
    try testing.expect(result.is_error);
    try testing.expect(elapsed_ns < 8 * std.time.ns_per_s);
    try testing.expect(std.mem.indexOf(u8, result.text, "timed out after 1 s") != null);
    try testing.expectEqualStrings("timed out after 1 s · 0 lines", result.summary.?);
}

test "static destructive-command guard blocks out-of-workspace deletes, sudo, and disk hazards while allowing workspace and /tmp" {
    const ws = "/Users/alef/Code/nuclis";
    const home = "/Users/alef";
    const scratch = [_][]const u8{"/private/var/folders/x/T"};

    // Blocked: out-of-workspace rm/rmdir, cd escapes, home/tilde, sudo, dd, mkfs, diskutil, recursive chmod/chown outside workspace.
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("rm -rf ../other", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("rm ~/Downloads/foo.zim", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("rm -f $HOME/file.txt", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("cd .. && rm -rf sibling", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("rmdir /Users/alef/Documents/old", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.privilege, destructiveCommand("sudo rm -rf ./build", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.disk, destructiveCommand("dd if=/dev/zero of=/dev/disk2", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.disk, destructiveCommand("mkfs.ext4 /dev/sdb1", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.disk, destructiveCommand("diskutil eraseDisk APFS Test disk2", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.recursive_perm, destructiveCommand("chmod -R 777 ../sibling", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.recursive_perm, destructiveCommand("chown -R user:staff /etc/hosts", ws, &scratch, home).?.kind);
    // Wrapper flags, partial quotes, subshells, command substitutions, `cd -P`, `~user`, and normalized `dd`.
    try testing.expectEqual(Destructive.Kind.privilege, destructiveCommand("env -i sudo id", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("/usr/bin/env -i rm -rf ../sibling", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("echo $(rm -rf ../sibling)", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("rm -rf \"/Users/alef\"/Downloads/a", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("rm -rf ~alef/Downloads/a", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("cd -P / && rm -rf etc", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.disk, destructiveCommand("dd if=/dev/zero of=/tmp/../dev/disk2", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.recursive_perm, destructiveCommand("chmod --reference=a -R ../sibling", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.privilege, destructiveCommand("env -- sudo id", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("command -- rm -rf ../sibling", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("echo \"'$(rm -rf ../sibling)'\"", ws, &scratch, home).?.kind);
    try testing.expectEqual(Destructive.Kind.outside_delete, destructiveCommand("(true && cd /tmp/a); rm -rf ../sibling", ws, &scratch, home).?.kind);

    // Allowed: workspace paths, /tmp, $TMPDIR scratch, /dev/null dd, non-recursive or in-workspace chmod.
    try testing.expect(destructiveCommand("rm -rf ./build", ws, &scratch, home) == null);
    try testing.expect(destructiveCommand("rm -rf /tmp/nuclis-test-foo", ws, &scratch, home) == null);
    try testing.expect(destructiveCommand("cd /tmp && rm -rf foo", ws, &scratch, home) == null);
    try testing.expect(destructiveCommand("rm -rf /private/var/folders/x/T/sub", ws, &scratch, home) == null);
    try testing.expect(destructiveCommand("dd if=/dev/zero of=/dev/null bs=1k count=1", ws, &scratch, home) == null);
    try testing.expect(destructiveCommand("chmod -R +x ./scripts", ws, &scratch, home) == null);
}

test "yolo mode lifts static guard and minimal env filter while keeping fixed_env" {
    const alloc = testing.allocator;
    var fixture = try Fixture.init(alloc);
    defer fixture.deinit(alloc);

    // Normal mode blocks `rm -rf ../outside-nope` before spawning.
    var blocked = try run(fixture.ws, alloc, "{\"command\":\"rm -rf ../outside-nope\"}");
    defer blocked.deinit(alloc);
    try testing.expect(blocked.is_error);
    try testing.expect(std.mem.indexOf(u8, blocked.text, "bash: refused: deleting") != null);

    // Parent env secret is filtered in normal mode, forwarded in yolo mode, while fixed_env still holds.
    var parent = std.process.Environ.Map.init(alloc);
    defer parent.deinit();
    try parent.put("PATH", fallback_path);
    try parent.put("CHROME_PATH", "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser");
    try parent.put("MY_SECRET_TOKEN", "top-secret-42");
    try parent.put("GIT_EDITOR", "vim");

    var safe_ws = fixture.ws;
    safe_ws.environ = &parent;
    var safe_env = try run(safe_ws, alloc, "{\"command\":\"printf '%s|%s|%s' \\\"$MY_SECRET_TOKEN\\\" \\\"$GIT_EDITOR\\\" \\\"$CHROME_PATH\\\"\"}");
    defer safe_env.deinit(alloc);
    try testing.expectEqualStrings("|true|/Applications/Brave Browser.app/Contents/MacOS/Brave Browser", safe_env.text);

    var yolo_ws = fixture.ws;
    yolo_ws.environ = &parent;
    yolo_ws.yolo = true;
    var yolo_env = try run(yolo_ws, alloc, "{\"command\":\"printf '%s|%s' \\\"$MY_SECRET_TOKEN\\\" \\\"$GIT_EDITOR\\\"\"}");
    defer yolo_env.deinit(alloc);
    try testing.expectEqualStrings("top-secret-42|true", yolo_env.text);

    // Static guard is bypassed in yolo mode (`rm -f` of a non-existent parent path runs and exits 0).
    var yolo_rm = try run(yolo_ws, alloc, "{\"command\":\"rm -f ../nuclis-nonexistent-yolo-probe\"}");
    defer yolo_rm.deinit(alloc);
    try testing.expect(!yolo_rm.is_error);
}

test "hasPermissionError detects kernel sandbox denial messages" {
    try testing.expect(hasPermissionError("rm: /Users/alef/Downloads/a: Operation not permitted\n"));
    try testing.expect(hasPermissionError("open: Permission denied\n"));
    try testing.expect(hasPermissionError("error.EPERM\n"));
    try testing.expect(!hasPermissionError("exit code 1\n"));
}

test "hasNestedSandboxError detects Chromium Seatbelt and Keychain denials" {
    try testing.expect(hasNestedSandboxError("sandbox initialization failed: Operation not permitted\n"));
    try testing.expect(hasNestedSandboxError("aperitif: Failed to initialize sandbox\n"));
    try testing.expect(hasNestedSandboxError("ERROR:login_database_async_helper.cc:100] Encryption is not available.\n"));
    try testing.expect(hasNestedSandboxError("ERROR:os_crypt_mac.mm] Encryption is not available.\n"));
    try testing.expect(!hasNestedSandboxError("Encryption is not available.\n"));
    try testing.expect(!hasNestedSandboxError("rm: /Users/alef/Downloads/a: Operation not permitted\n"));
}

test "scanSubstitutions handles unclosed backticks and trailing escapes without panicking" {
    try testing.expect(destructiveCommand("`\\`", "/ws", &.{}, "/Users/test") == null);
    try testing.expect(destructiveCommand("`\\", "/ws", &.{}, "/Users/test") == null);
    try testing.expect(destructiveCommand("echo `foo\\", "/ws", &.{}, "/Users/test") == null);
    try testing.expect(destructiveCommand("echo $(foo\\", "/ws", &.{}, "/Users/test") == null);
    try testing.expect(destructiveCommand("echo `rm -rf /`", "/ws", &.{}, "/Users/test") != null);
}

test "Safe Auto OS sandbox blocks sibling writes and appends EPERM note while allowing workspace and /tmp" {
    const alloc = testing.allocator;
    if (builtin.os.tag.isDarwin() and !sandbox.seatbeltAvailable(alloc, testing.io)) return error.SkipZigTest;
    var parent = testing.tmpDir(.{});
    defer parent.cleanup();
    try parent.dir.createDirPath(testing.io, "ws");
    try parent.dir.createDirPath(testing.io, "sibling");
    var ws_dir = try parent.dir.openDir(testing.io, "ws", .{});
    defer ws_dir.close(testing.io);
    const ws_root = try ws_dir.realPathFileAlloc(testing.io, ".", alloc);
    defer alloc.free(ws_root);
    const parent_root = try parent.dir.realPathFileAlloc(testing.io, ".", alloc);
    defer alloc.free(parent_root);
    const sibling_file = try std.fs.path.join(alloc, &.{ parent_root, "sibling", "escape.txt" });
    defer alloc.free(sibling_file);

    const ws: root.Workspace = .{ .io = testing.io, .dir = ws_dir, .root = ws_root, .sandbox = .auto };

    // Workspace write + remove succeeds under the OS sandbox.
    var ok = try run(ws, alloc, "{\"command\":\"echo hi > a.txt && rm a.txt && echo ok\"}");
    defer ok.deinit(alloc);
    try testing.expect(!ok.is_error);
    try testing.expectEqualStrings("ok\n", ok.text);

    // Shell here-documents (macOS /bin/sh creates temp files in /var/tmp -> /private/var/tmp) succeed.
    var hd = try run(ws, alloc, "{\"command\":\"cat <<'EOF'\\nheredoc-ok\\nEOF\"}");
    defer hd.deinit(alloc);
    try testing.expect(!hd.is_error);
    try testing.expectEqualStrings("heredoc-ok\n", hd.text);

    // Sibling write outside workspace is blocked by the kernel (Seatbelt or Landlock) with EPERM note.
    // Note: on Linux kernels without Landlock, spawnSandboxed returns null and skips kernel enforcement.
    const cmd = try std.fmt.allocPrint(alloc, "{{\"command\":\"touch '{s}'\"}}", .{sibling_file});
    defer alloc.free(cmd);
    var escaped = try run(ws, alloc, cmd);
    defer escaped.deinit(alloc);
    if (builtin.os.tag.isDarwin()) {
        try testing.expect(escaped.is_error);
        try testing.expect(std.mem.indexOf(u8, escaped.text, sandbox_eperm_note) != null);

        // Nested-sandbox / Keychain diagnostics fire even when a trailing shell
        // step masks the child's exit code.
        var nested = try run(ws, alloc, "{\"command\":\"echo 'aperitif: Failed to initialize sandbox'; true\"}");
        defer nested.deinit(alloc);
        try testing.expect(!nested.is_error);
        try testing.expect(std.mem.indexOf(u8, nested.text, sandbox_nested_note) != null);
    } else if (escaped.is_error) {
        try testing.expect(std.mem.indexOf(u8, escaped.text, sandbox_eperm_note) != null);
    }
}
