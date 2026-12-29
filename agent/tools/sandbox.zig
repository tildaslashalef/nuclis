//! OS-enforced "Safe Auto" sandbox for model-invoked `bash` commands.
//!
//! Policy contract across macOS (Seatbelt `sandbox-exec`) and Linux (Landlock
//! syscalls, zero external dependencies):
//! - Full read/write/delete inside the canonical workspace root, `/tmp`,
//!   `$TMPDIR`, and package/build cache directories (`~/Library/Caches`,
//!   `~/.cache`, `~/.npm`, `~/.golang`, `~/go/pkg`, `~/.cargo/registry`,
//!   `~/.cargo/git`, `~/.rustup/tmp`, `~/.rustup/downloads`); write-data only
//!   on `/dev/null`, `/dev/tty`, `/dev/zero` (never executable `$PATH`
//!   prefixes).
//! - Strictly read-only on user data directories (`~/Downloads`, `~/Documents`,
//!   `~/Desktop`, `~/Pictures`, `~/Movies`, `~/Music`), sibling directories
//!   under `dirname(workspace)` (except when the parent is `/`, `$HOME`, an
//!   ancestor of `$HOME`, or a temp root), and user dotfiles/config roots
//!   (`~/.zshrc`, `~/.zshenv`, `~/.bashrc`, `~/.gitconfig`, `~/.config`,
//!   `~/.nuclis`, `~/.agents`, `~/.local/bin`, `~/Library` except
//!   `~/Library/Caches`).
//! - On macOS Seatbelt: credentials (`~/.ssh`, `~/.gnupg`, `~/.aws`,
//!   `~/.config/forgejo`, `~/.config/gh`, `~/.config/gcloud`,
//!   `~/Library/Keychains`, `~/.npmrc`, `~/.pypirc`, `~/.netrc`,
//!   `~/.git-credentials`, `~/.docker/config.json`, `~/.kube/config`) are
//!   unreadable and unwritable; new app directories under `$HOME` can be
//!   created and written while deletes (`unlink`/`rmdir`) and hard links
//!   (`file-link`) outside workspace, temp, and caches are blocked.
//! - On Linux Landlock: allow-list write/create/delete/truncate enforcement
//!   keeps everything outside workspace, temp, and existing caches strictly
//!   read-only at the kernel level (failing closed on `restrict_self` or
//!   workspace rule error, degrading gracefully on older kernels without
//!   Landlock).
const std = @import("std");
const builtin = @import("builtin");
const root = @import("root.zig");

/// Inputs to OS sandbox policy generation. Paths should be canonical absolute
/// paths when available; invalid or control-character paths are ignored.
pub const Policy = struct {
    workspace_root: []const u8,
    home: ?[]const u8 = null,
    tmpdir: ?[]const u8 = null,
};

/// Whether `path` is safe to embed in a Seatbelt SBPL string literal: absolute,
/// non-empty, and free of ASCII control characters (including NUL, CR, LF).
pub fn isSafeSbplPath(path: []const u8) bool {
    if (path.len == 0 or path[0] != '/') return false;
    for (path) |b| if (b < 0x20 or b == 0x7f) return false;
    return true;
}

/// Writes `path` as an escaped SBPL double-quoted string literal (`\` and `"`).
pub fn writeSbplString(w: *std.Io.Writer, path: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (path) |b| switch (b) {
        '\\' => try w.writeAll("\\\\"),
        '"' => try w.writeAll("\\\""),
        else => try w.writeByte(b),
    };
    try w.writeByte('"');
}

/// Whether `parent = dirname(workspace)` should be marked strictly read-only
/// to protect sibling repositories without locking out `$HOME` or temp roots.
pub fn shouldRestrictParent(parent: []const u8, home: ?[]const u8, tmpdir: ?[]const u8) bool {
    if (!isSafeSbplPath(parent) or parent.len <= 1) return false;
    if (home) |h| {
        if (std.mem.eql(u8, parent, h) or root.within(parent, h)) return false;
    }
    const temp_roots = [_][]const u8{
        "/tmp",
        "/private/tmp",
        "/var/tmp",
        "/private/var/tmp",
        "/var/folders",
        "/private/var/folders",
    };
    for (temp_roots) |t| if (std.mem.eql(u8, parent, t)) return false;
    if (tmpdir) |t| {
        const trimmed = std.mem.trimEnd(u8, t, "/");
        if (trimmed.len > 0 and std.mem.eql(u8, parent, trimmed)) return false;
    }
    return true;
}

const protected_home_dirs = [_][]const u8{
    "Downloads",
    "Documents",
    "Desktop",
    "Pictures",
    "Movies",
    "Music",
    "Library",
    ".config",
    ".nuclis",
    ".agents",
    ".local/bin",
};

const protected_home_files = [_][]const u8{
    ".zshrc",
    ".zshenv",
    ".zprofile",
    ".zlogin",
    ".bashrc",
    ".bash_profile",
    ".bash_login",
    ".profile",
    ".gitconfig",
};

// Package/build caches only (never executable `$PATH` prefixes such as
// `/opt/homebrew`, `/usr/local`, `~/.local/opt`, `~/go/bin`, or `~/.cargo/bin`).
const cache_home_dirs = [_][]const u8{
    "Library/Caches",
    ".cache",
    ".npm",
    ".golang",
    "go/pkg",
    ".cargo/registry",
    ".cargo/git",
    ".rustup/tmp",
    ".rustup/downloads",
};

const secret_home_dirs = [_][]const u8{
    ".ssh",
    ".gnupg",
    ".aws",
    ".config/forgejo",
    ".config/gh",
    ".config/gcloud",
    "Library/Keychains",
};

const secret_home_files = [_][]const u8{
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".git-credentials",
    ".docker/config.json",
    ".kube/config",
};

/// Generates a macOS Seatbelt SBPL profile for `policy`. Caller owns the
/// returned slice. Seatbelt evaluates rules last-match-wins:
/// 1. `(allow default)`
/// 2. `(deny file-write-unlink file-link)` globally
/// 3. `(deny file-write* ...)` on user data, dotfiles, and `~/Library`
/// 4. `(allow file-write* file-write-unlink file-link ...)` on temp roots and caches;
///    `(allow file-write-data ...)` on `/dev/null`, `/dev/tty`, `/dev/zero`
/// 5. `(deny file-write* file-write-unlink file-link (subpath parent))` for sibling repos
/// 6. `(allow file-write* file-write-unlink file-link (subpath workspace))`
/// 7. `(deny file-read* file-write* file-write-unlink file-link ...)` on credentials LAST
pub fn buildSeatbeltProfile(alloc: std.mem.Allocator, policy: Policy) std.mem.Allocator.Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    const w = &out.writer;

    const home: ?[]const u8 = if (policy.home) |h| blk: {
        const trimmed = std.mem.trimEnd(u8, h, "/");
        break :blk if (isSafeSbplPath(trimmed) and trimmed.len > 1) trimmed else null;
    } else null;
    const tmpdir: ?[]const u8 = if (policy.tmpdir) |t| blk: {
        const trimmed = std.mem.trimEnd(u8, t, "/");
        break :blk if (isSafeSbplPath(trimmed) and trimmed.len > 1) trimmed else null;
    } else null;
    const ws = std.mem.trimEnd(u8, policy.workspace_root, "/");

    w.writeAll("(version 1)\n(allow default)\n(deny file-write-unlink file-link)\n") catch return error.OutOfMemory;

    if (home) |h| {
        w.writeAll("(deny file-write*\n") catch return error.OutOfMemory;
        for (protected_home_dirs) |rel| try writeHomeRule(alloc, w, "subpath", h, rel);
        for (protected_home_files) |rel| try writeHomeRule(alloc, w, "literal", h, rel);
        w.writeAll(")\n") catch return error.OutOfMemory;
    }

    w.writeAll("(allow file-write* file-write-unlink file-link\n") catch return error.OutOfMemory;
    for ([_][]const u8{ "/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp", "/private/var/folders" }) |dir| {
        try writeRule(w, "subpath", dir);
    }
    if (tmpdir) |t| try writeRule(w, "subpath", t);
    if (home) |h| {
        for (cache_home_dirs) |rel| try writeHomeRule(alloc, w, "subpath", h, rel);
    }
    w.writeAll(")\n(allow file-write-data\n") catch return error.OutOfMemory;
    for ([_][]const u8{ "/dev/null", "/dev/tty", "/dev/zero" }) |dev| {
        try writeRule(w, "literal", dev);
    }
    w.writeAll(")\n") catch return error.OutOfMemory;

    if (isSafeSbplPath(ws)) {
        if (std.fs.path.dirname(ws)) |parent| {
            if (shouldRestrictParent(parent, home, tmpdir)) {
                w.writeAll("(deny file-write* file-write-unlink file-link\n") catch return error.OutOfMemory;
                try writeRule(w, "subpath", parent);
                w.writeAll(")\n") catch return error.OutOfMemory;
            }
        }
        w.writeAll("(allow file-write* file-write-unlink file-link\n") catch return error.OutOfMemory;
        try writeRule(w, "subpath", ws);
        w.writeAll(")\n") catch return error.OutOfMemory;
    }

    if (home) |h| {
        w.writeAll("(deny file-read* file-write* file-write-unlink file-link\n") catch return error.OutOfMemory;
        for (secret_home_dirs) |rel| try writeHomeRule(alloc, w, "subpath", h, rel);
        for (secret_home_files) |rel| try writeHomeRule(alloc, w, "literal", h, rel);
        w.writeAll(")\n") catch return error.OutOfMemory;
    }

    return out.toOwnedSlice();
}

fn writeRule(w: *std.Io.Writer, kind: []const u8, path: []const u8) std.mem.Allocator.Error!void {
    w.print("    ({s} ", .{kind}) catch return error.OutOfMemory;
    writeSbplString(w, path) catch return error.OutOfMemory;
    w.writeAll(")\n") catch return error.OutOfMemory;
}

fn writeHomeRule(alloc: std.mem.Allocator, w: *std.Io.Writer, kind: []const u8, home: []const u8, rel: []const u8) std.mem.Allocator.Error!void {
    const full = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ home, rel });
    defer alloc.free(full);
    try writeRule(w, kind, full);
}

/// Cached probe for macOS nested-sandbox detection: 0 unknown, 1 available, 2 unavailable.
var seatbelt_state: std.atomic.Value(u8) = .init(0);

/// Whether `/usr/bin/sandbox-exec` can apply a Seatbelt profile in this process
/// (false inside an outer Seatbelt sandbox or when `sandbox-exec` is missing).
pub fn seatbeltAvailable(alloc: std.mem.Allocator, io: std.Io) bool {
    if (!builtin.os.tag.isDarwin()) return false;
    const cached = seatbelt_state.load(.acquire);
    if (cached != 0) return cached == 1;
    const result = std.process.run(alloc, io, .{
        .argv = &.{ "/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true" },
        .stdout_limit = .limited(256),
        .stderr_limit = .limited(512),
        .timeout = .{ .duration = .{ .raw = .{ .nanoseconds = 2000 * std.time.ns_per_ms }, .clock = .awake } },
    }) catch |err| {
        // Cache permanent absence only; do not cache transient OOM or Timeout.
        if (err == error.FileNotFound) seatbelt_state.store(2, .release);
        return false;
    };
    defer alloc.free(result.stdout);
    defer alloc.free(result.stderr);
    const ok = result.term == .exited and result.term.exited == 0;
    seatbelt_state.store(if (ok) 1 else 2, .release);
    return ok;
}

/// Resolves a canonical path best-effort; falls back to a copy of `raw` if it
/// is absolute and safe, else null. Caller owns the returned slice.
fn canonicalBestEffort(alloc: std.mem.Allocator, io: std.Io, raw: ?[]const u8) std.mem.Allocator.Error!?[]u8 {
    const path = raw orelse return null;
    if (path.len == 0 or path[0] != '/') return null;
    if (std.Io.Dir.cwd().realPathFileAlloc(io, path, alloc)) |real| {
        const dup = alloc.dupe(u8, real) catch |err| {
            alloc.free(real);
            return err;
        };
        alloc.free(real);
        return dup;
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return try alloc.dupe(u8, path),
    }
}

/// Spawns `/bin/sh -c <script>` inside the OS Safe Auto sandbox (macOS Seatbelt
/// or Linux Landlock). Returns `null` when the OS sandbox is unavailable in the
/// current environment (nested Seatbelt sandbox on macOS, or pre-Landlock Linux
/// kernel) so the caller falls back cleanly to unsandboxed `std.process.spawn`.
pub fn spawnSandboxed(
    alloc: std.mem.Allocator,
    io: std.Io,
    workspace: root.Workspace,
    cwd: std.process.Child.Cwd,
    script: []const u8,
    env: *const std.process.Environ.Map,
) !?std.process.Child {
    const home = try canonicalBestEffort(alloc, io, env.get("HOME"));
    defer if (home) |h| alloc.free(h);
    const tmpdir = try canonicalBestEffort(alloc, io, env.get("TMPDIR"));
    defer if (tmpdir) |t| alloc.free(t);
    const policy: Policy = .{
        .workspace_root = workspace.root,
        .home = home,
        .tmpdir = tmpdir,
    };

    if (builtin.os.tag.isDarwin()) {
        if (!seatbeltAvailable(alloc, io)) return null;
        const profile = try buildSeatbeltProfile(alloc, policy);
        defer alloc.free(profile);
        const argv = [_][]const u8{ "/usr/bin/sandbox-exec", "-p", profile, "/bin/sh", "-c", script };
        return try std.process.spawn(io, .{
            .argv = &argv,
            .cwd = cwd,
            .environ_map = env,
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .pipe,
            .expand_arg0 = .no_expand,
            .pgid = 0,
        });
    } else if (builtin.os.tag == .linux) {
        return try spawnLandlock(alloc, workspace, script, env, policy);
    }
    return null;
}

// ----- Linux Landlock -----

const landlock_create_ruleset_version: usize = 1 << 0;
const landlock_rule_path_beneath: usize = 1;

const landlock_access_fs_write_file: u64 = 1 << 1;
const landlock_access_fs_remove_dir: u64 = 1 << 4;
const landlock_access_fs_remove_file: u64 = 1 << 5;
const landlock_access_fs_make_dir: u64 = 1 << 7;
const landlock_access_fs_make_reg: u64 = 1 << 8;
const landlock_access_fs_make_sock: u64 = 1 << 9;
const landlock_access_fs_make_fifo: u64 = 1 << 10;
const landlock_access_fs_make_sym: u64 = 1 << 12;
const landlock_access_fs_refer: u64 = 1 << 13;
const landlock_access_fs_truncate: u64 = 1 << 14;

const LandlockRulesetAttr = extern struct {
    handled_access_fs: u64,
};

const LandlockPathBeneathAttr = extern struct {
    allowed_access: u64 align(1),
    parent_fd: i32 align(1),
};

/// Returns the Landlock handled write/create/delete access mask for `abi`, or 0
/// when `abi < 1`.
pub fn landlockHandledMask(abi: i32) u64 {
    if (abi < 1) return 0;
    var mask: u64 = landlock_access_fs_write_file |
        landlock_access_fs_remove_dir |
        landlock_access_fs_remove_file |
        landlock_access_fs_make_dir |
        landlock_access_fs_make_reg |
        landlock_access_fs_make_sock |
        landlock_access_fs_make_fifo |
        landlock_access_fs_make_sym;
    if (abi >= 2) mask |= landlock_access_fs_refer;
    if (abi >= 3) mask |= landlock_access_fs_truncate;
    return mask;
}

/// File-only subset of `landlockHandledMask` (passing directory-only bits on a
/// regular or device file fails with `EINVAL`).
pub fn landlockFileMask(abi: i32) u64 {
    if (abi < 1) return 0;
    var mask: u64 = landlock_access_fs_write_file;
    if (abi >= 3) mask |= landlock_access_fs_truncate;
    return mask;
}

fn spawnLandlock(
    alloc: std.mem.Allocator,
    workspace: root.Workspace,
    script: []const u8,
    env: *const std.process.Environ.Map,
    policy: Policy,
) !?std.process.Child {
    if (builtin.os.tag != .linux) return null;
    const linux = std.os.linux;

    const abi_rc = linux.syscall3(.landlock_create_ruleset, 0, 0, landlock_create_ruleset_version);
    const abi_signed: isize = @bitCast(abi_rc);
    if (abi_signed < 1) return null;
    const abi: i32 = @intCast(@min(abi_signed, 64)); // checked: `1 <= abi_signed <= 64`

    const handled = landlockHandledMask(abi);
    const file_mask = landlockFileMask(abi);
    var attr: LandlockRulesetAttr = .{ .handled_access_fs = handled };
    const rs_rc = linux.syscall3(.landlock_create_ruleset, @intFromPtr(&attr), @sizeOf(LandlockRulesetAttr), 0);
    const rs_signed: isize = @bitCast(rs_rc);
    if (rs_signed < 0) return null;
    const ruleset_fd: i32 = @intCast(rs_signed); // checked: non-negative kernel fd
    defer _ = linux.close(ruleset_fd);

    if (!addLandlockDir(alloc, ruleset_fd, policy.workspace_root, handled)) return error.SystemResources;
    for ([_][]const u8{ "/tmp", "/var/tmp" }) |dir| _ = addLandlockDir(alloc, ruleset_fd, dir, handled);
    if (policy.tmpdir) |t| _ = addLandlockDir(alloc, ruleset_fd, t, handled);
    if (policy.home) |h| {
        const trimmed = std.mem.trimEnd(u8, h, "/");
        if (trimmed.len > 1) {
            for ([_][]const u8{ ".cache", ".npm", ".golang", "go/pkg", ".cargo/registry", ".cargo/git", ".rustup/tmp", ".rustup/downloads" }) |rel| {
                const full = std.fmt.allocPrint(alloc, "{s}/{s}", .{ trimmed, rel }) catch continue;
                defer alloc.free(full);
                _ = addLandlockDir(alloc, ruleset_fd, full, handled);
            }
        }
    }
    for ([_][]const u8{ "/dev/null", "/dev/tty", "/dev/zero" }) |dev| addLandlockFile(alloc, ruleset_fd, dev, file_mask);

    // Prepare null-terminated argv and envp BEFORE fork so the child runs only
    // async-signal-safe syscalls with zero allocations or locks.
    const script_z = try alloc.dupeSentinel(u8, script, 0);
    defer alloc.free(script_z);
    const argv_ptrs = [_:null]?[*:0]const u8{ "/bin/sh", "-c", script_z.ptr };

    var env_strs: std.ArrayList([:0]u8) = .empty;
    defer {
        for (env_strs.items) |s| alloc.free(s);
        env_strs.deinit(alloc);
    }
    var env_it = env.iterator();
    while (env_it.next()) |entry| {
        const pair = try std.fmt.allocPrintSentinel(alloc, "{s}={s}", .{ entry.key_ptr.*, entry.value_ptr.* }, 0);
        errdefer alloc.free(pair);
        try env_strs.append(alloc, pair);
    }
    const envp = try alloc.allocSentinel(?[*:0]const u8, env_strs.items.len, null);
    defer alloc.free(envp);
    for (env_strs.items, 0..) |s, i| envp[i] = s.ptr;

    var stdout_pipe: [2]i32 = undefined;
    var stderr_pipe: [2]i32 = undefined;
    if (@as(isize, @bitCast(linux.pipe2(&stdout_pipe, .{ .CLOEXEC = true }))) < 0) return error.SystemResources;
    errdefer {
        _ = linux.close(stdout_pipe[0]);
        _ = linux.close(stdout_pipe[1]);
    }
    if (@as(isize, @bitCast(linux.pipe2(&stderr_pipe, .{ .CLOEXEC = true }))) < 0) return error.SystemResources;
    errdefer {
        _ = linux.close(stderr_pipe[0]);
        _ = linux.close(stderr_pipe[1]);
    }
    const devnull_rc = linux.open("/dev/null", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    const devnull_signed: isize = @bitCast(devnull_rc);
    if (devnull_signed < 0) return error.SystemResources;
    const devnull_fd: i32 = @intCast(devnull_signed); // checked: non-negative fd
    defer _ = linux.close(devnull_fd);

    const cwd_fd: ?i32 = if (workspace.dir.handle != std.Io.Dir.cwd().handle) workspace.dir.handle else null;

    const pid = std.c.fork();
    if (pid < 0) return error.SystemResources;
    if (pid == 0) {
        _ = linux.setpgid(0, 0);
        // Change working directory before `dup2` can overwrite any low `cwd_fd <= 2`.
        if (cwd_fd) |fd| {
            if (@as(isize, @bitCast(linux.fchdir(fd))) < 0) linux.exit_group(126);
        }
        // Move any source fd in {0, 1, 2} above 2 so `dup2(src, dst)` always
        // has `src != dst` (clearing O_CLOEXEC and preventing aliasing).
        const in_fd = liftStdioFd(devnull_fd);
        const out_fd = liftStdioFd(stdout_pipe[1]);
        const err_fd = liftStdioFd(stderr_pipe[1]);
        if (in_fd < 0 or out_fd < 0 or err_fd < 0) linux.exit_group(126);
        if (@as(isize, @bitCast(linux.dup2(in_fd, 0))) < 0) linux.exit_group(126);
        if (@as(isize, @bitCast(linux.dup2(out_fd, 1))) < 0) linux.exit_group(126);
        if (@as(isize, @bitCast(linux.dup2(err_fd, 2))) < 0) linux.exit_group(126);
        // Fail closed: never exec `/bin/sh` unsandboxed if Landlock fails to apply.
        if (@as(isize, @bitCast(linux.prctl(@backingInt(linux.PR.SET_NO_NEW_PRIVS), 1, 0, 0, 0))) < 0) linux.exit_group(126);
        if (@as(isize, @bitCast(linux.syscall2(.landlock_restrict_self, @intCast(ruleset_fd), 0))) < 0) linux.exit_group(126); // checked: non-negative fd
        _ = linux.execve("/bin/sh", &argv_ptrs, envp.ptr);
        linux.exit_group(127);
    }

    _ = linux.close(stdout_pipe[1]);
    _ = linux.close(stderr_pipe[1]);
    _ = linux.setpgid(pid, pid);

    return .{
        .id = pid,
        .thread_handle = {},
        .stdin = null,
        .stdout = .{ .handle = stdout_pipe[0], .flags = .{ .nonblocking = false } },
        .stderr = .{ .handle = stderr_pipe[0], .flags = .{ .nonblocking = false } },
        .request_resource_usage_statistics = false,
    };
}

fn liftStdioFd(fd: i32) i32 {
    if (builtin.os.tag != .linux) return fd;
    if (fd >= 3) return fd;
    const linux = std.os.linux;
    const rc = linux.fcntl(fd, linux.F.DUPFD_CLOEXEC, 3);
    const signed: isize = @bitCast(rc);
    if (signed < 0) return -1;
    return @intCast(signed); // checked: non-negative kernel fd >= 3
}

fn addLandlockDir(alloc: std.mem.Allocator, ruleset_fd: i32, path: []const u8, access: u64) bool {
    if (builtin.os.tag != .linux) return false;
    if (path.len == 0 or path[0] != '/') return false;
    const linux = std.os.linux;
    const path_z = alloc.dupeSentinel(u8, path, 0) catch return false;
    defer alloc.free(path_z);
    const fd_rc = linux.open(path_z.ptr, .{ .PATH = true, .DIRECTORY = true, .CLOEXEC = true }, 0);
    const fd_signed: isize = @bitCast(fd_rc);
    if (fd_signed < 0) return false;
    const fd: i32 = @intCast(fd_signed); // checked: non-negative fd
    defer _ = linux.close(fd);
    var attr: LandlockPathBeneathAttr = .{ .allowed_access = access, .parent_fd = fd };
    const rc = linux.syscall4(.landlock_add_rule, @intCast(ruleset_fd), landlock_rule_path_beneath, @intFromPtr(&attr), 0); // checked: non-negative fd
    return @as(isize, @bitCast(rc)) >= 0;
}

fn addLandlockFile(alloc: std.mem.Allocator, ruleset_fd: i32, path: []const u8, access: u64) void {
    if (builtin.os.tag != .linux) return;
    if (path.len == 0 or path[0] != '/') return;
    const linux = std.os.linux;
    const path_z = alloc.dupeSentinel(u8, path, 0) catch return;
    defer alloc.free(path_z);
    const fd_rc = linux.open(path_z.ptr, .{ .PATH = true, .CLOEXEC = true }, 0);
    const fd_signed: isize = @bitCast(fd_rc);
    if (fd_signed < 0) return;
    const fd: i32 = @intCast(fd_signed); // checked: non-negative fd
    defer _ = linux.close(fd);
    var attr: LandlockPathBeneathAttr = .{ .allowed_access = access, .parent_fd = fd };
    _ = linux.syscall4(.landlock_add_rule, @intCast(ruleset_fd), landlock_rule_path_beneath, @intFromPtr(&attr), 0); // checked: non-negative fd
}

// ----- tests -----

const testing = std.testing;

test "SBPL path validation and string escaping" {
    try testing.expect(isSafeSbplPath("/Users/alef/Code/nuclis"));
    try testing.expect(!isSafeSbplPath(""));
    try testing.expect(!isSafeSbplPath("relative/path"));
    try testing.expect(!isSafeSbplPath("/tmp/bad\nline"));
    try testing.expect(!isSafeSbplPath("/tmp/bad\x00nul"));

    var w: std.Io.Writer.Allocating = .init(testing.allocator);
    defer w.deinit();
    try writeSbplString(&w.writer, "/tmp/a\"b\\c");
    try testing.expectEqualStrings("\"/tmp/a\\\"b\\\\c\"", w.written());
}

test "shouldRestrictParent protects sibling repos without locking out HOME or temp roots" {
    try testing.expect(shouldRestrictParent("/Users/alef/Code", "/Users/alef", "/var/folders/x/T"));
    try testing.expect(!shouldRestrictParent("/", "/Users/alef", null));
    try testing.expect(!shouldRestrictParent("/Users/alef", "/Users/alef", null));
    try testing.expect(!shouldRestrictParent("/Users", "/Users/alef", null));
    try testing.expect(!shouldRestrictParent("/tmp", "/Users/alef", null));
    try testing.expect(!shouldRestrictParent("/private/tmp", "/Users/alef", null));
    try testing.expect(!shouldRestrictParent("/private/var/folders", "/Users/alef", null));
    try testing.expect(!shouldRestrictParent("/var/folders/x/T", "/Users/alef", "/var/folders/x/T/"));
}

test "buildSeatbeltProfile enforces exact last-match-wins ordering" {
    const alloc = testing.allocator;
    const sbpl = try buildSeatbeltProfile(alloc, .{
        .workspace_root = "/Users/alef/Code/nuclis",
        .home = "/Users/alef",
        .tmpdir = "/private/var/folders/x/T",
    });
    defer alloc.free(sbpl);

    const deny_unlink = std.mem.indexOf(u8, sbpl, "(deny file-write-unlink file-link)").?;
    try testing.expect(std.mem.indexOf(u8, sbpl, "(subpath \"/private/var/tmp\")") != null);
    const deny_downloads = std.mem.indexOf(u8, sbpl, "(subpath \"/Users/alef/Downloads\")").?;
    const allow_caches = std.mem.indexOf(u8, sbpl, "(subpath \"/Users/alef/Library/Caches\")").?;
    const deny_parent = std.mem.indexOf(u8, sbpl, "(subpath \"/Users/alef/Code\")").?;
    const allow_ws = std.mem.indexOf(u8, sbpl, "(subpath \"/Users/alef/Code/nuclis\")").?;
    const deny_ssh = std.mem.indexOf(u8, sbpl, "(subpath \"/Users/alef/.ssh\")").?;
    try testing.expect(std.mem.indexOf(u8, sbpl, "/opt/homebrew") == null);
    try testing.expect(std.mem.indexOf(u8, sbpl, "/usr/local") == null);

    try testing.expect(deny_unlink < deny_downloads);
    try testing.expect(deny_downloads < allow_caches);
    try testing.expect(allow_caches < deny_parent);
    try testing.expect(deny_parent < allow_ws);
    try testing.expect(allow_ws < deny_ssh);
}

test "landlock masks scale cleanly with ABI version" {
    try testing.expectEqual(@as(u64, 0), landlockHandledMask(0));
    try testing.expect((landlockHandledMask(1) & landlock_access_fs_remove_file) != 0);
    try testing.expect((landlockHandledMask(1) & landlock_access_fs_refer) == 0);
    try testing.expect((landlockHandledMask(2) & landlock_access_fs_refer) != 0);
    try testing.expect((landlockHandledMask(2) & landlock_access_fs_truncate) == 0);
    try testing.expect((landlockHandledMask(3) & landlock_access_fs_truncate) != 0);
    try testing.expect((landlockFileMask(1) & landlock_access_fs_remove_file) == 0);
    try testing.expect((landlockFileMask(3) & landlock_access_fs_truncate) != 0);
}
