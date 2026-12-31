//! Open models of a kind the server keeps one (`Slot`) or a bounded number
//! (`Pool`) of, keyed by checkpoint directory; opening another closes the
//! least recently used unheld slot. Each counts its files, and once open the
//! device memory it created (`deviceBytes`, when the model has one), against
//! the server's memory budget (`memory.zig`) and is pinned there while a
//! request holds it across GPU items (`hold`). Only the GPU worker opens,
//! uses, and closes models; other tasks only read which ones are open.
//! `Opening` opens a model of any kind (a slot's or a pool's) on the worker,
//! outside a request.
const std = @import("std");
const gpu = @import("gpu.zig");
const memory = @import("memory.zig");

/// Options shared by `Slot` and `Pool` constructors.
pub const OpenOptions = struct { metal: bool };

/// `Model` is the opened thing; `open` and `close` are its constructor and
/// destructor on the worker.
pub fn Slot(comptime Model: type, comptime kind: memory.Kind) type {
    return struct {
        const Self = @This();

        pub const Open = *const fn (gpa: std.mem.Allocator, io: std.Io, directory: []const u8, options: Options) anyerror!*Model;
        pub const Close = *const fn (model: *Model, io: std.Io) void;
        pub const Options = OpenOptions;

        gpa: std.mem.Allocator,
        open_fn: Open,
        close_fn: Close,
        options: Options,
        /// The server's; null in tests that need no limit.
        budget: ?*memory.Budget = null,
        /// Guards `current`'s identity for readers on other tasks.
        mutex: std.Io.Mutex = .init,
        current: ?Current = null,
        /// Requests holding the model across items: the budget may not close
        /// it, and no other may replace it, while any does.
        held: u32 = 0,

        const Current = struct {
            /// Owned: the checkpoint directory and the name it was opened by.
            directory: []u8,
            name: []u8,
            model: *Model,
            bytes: u64,
        };

        pub const Acquired = struct {
            model: *Model,
            /// Time spent opening it for this call; zero when it was open.
            load_ns: u64,
        };

        pub fn init(gpa: std.mem.Allocator, open_fn: Open, close_fn: Close, options: Options) Self {
            return .{ .gpa = gpa, .open_fn = open_fn, .close_fn = close_fn, .options = options };
        }

        /// GPU worker only, after the worker stopped.
        pub fn deinit(self: *Self, io: std.Io) void {
            self.close(io);
        }

        /// GPU worker only: the model of `directory`, opened (closing the
        /// open one) when it is not open. `bytes` is what it counts.
        pub fn acquire(self: *Self, io: std.Io, directory: []const u8, name: []const u8, bytes: u64) !Acquired {
            if (self.current) |c| if (std.mem.eql(u8, c.directory, directory)) {
                if (self.budget) |b| b.touch(io, directory);
                return .{ .model = c.model, .load_ns = 0 };
            };
            if (self.held > 0) return error.Pinned;
            const started = std.Io.Clock.awake.now(io);
            if (self.budget) |b| {
                // Asked before anything closes, as the other pools do.
                const leaving: ?[]const u8 = if (self.current) |c| c.directory else null;
                try b.canFit(io, bytes, leaving);
                try b.reserve(io, bytes -| if (leaving) |key| b.bytesOf(io, key) else 0, leaving);
            }
            const owned_directory = try self.gpa.dupe(u8, directory);
            errdefer self.gpa.free(owned_directory);
            const owned_name = try self.gpa.dupe(u8, name);
            errdefer self.gpa.free(owned_name);
            self.close(io);
            const model = try self.open_fn(self.gpa, io, directory, self.options);
            errdefer self.close_fn(model, io);
            // The device memory it created once open counts too (a voice's
            // caches and converted weights), beside its files.
            const counted = bytes + if (@hasDecl(Model, "deviceBytes")) model.deviceBytes() else 0;
            if (self.budget) |b| {
                try b.add(io, kind, directory, name, bytes, .{ .context = self, .close = closeKey });
                b.resize(io, directory, counted) catch |err| {
                    b.remove(io, directory);
                    return err;
                };
                b.measure(io, name, memory.basis(&.{bytes}), counted);
            }
            self.mutex.lockUncancelable(io);
            self.current = .{ .directory = owned_directory, .name = owned_name, .model = model, .bytes = counted };
            self.mutex.unlock(io);
            return .{ .model = model, .load_ns = @intCast(@max(0, started.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) }; // checked: clamped non-negative; one load, below 584 years
        }

        /// GPU worker only: one more request uses the open model across
        /// items (true), or one fewer (false); the budget never closes it
        /// while any does. Each `true` is paired with a `false`.
        pub fn hold(self: *Self, io: std.Io, held: bool) void {
            const c = self.current orelse return;
            if (held) self.held += 1 else self.held -= 1;
            if (self.held == @intFromBool(held)) if (self.budget) |b| b.pin(io, c.directory, held);
        }

        /// GPU worker only: closes the open model, if any, and leaves the budget.
        pub fn close(self: *Self, io: std.Io) void {
            self.mutex.lockUncancelable(io);
            const current = self.current;
            self.current = null;
            self.mutex.unlock(io);
            const c = current orelse return;
            std.debug.assert(self.held == 0); // checked: a held model is pinned, which the budget never closes
            if (self.budget) |b| b.remove(io, c.directory);
            self.close_fn(c.model, io);
            self.gpa.free(c.directory);
            self.gpa.free(c.name);
        }

        /// The budget's closer.
        fn closeKey(context: *anyopaque, io: std.Io, key: []const u8) void {
            const self: *Self = @ptrCast(@alignCast(context));
            if (self.current) |c| if (std.mem.eql(u8, c.directory, key)) self.close(io);
        }

        /// Any task: whether `directory` is open.
        pub fn isOpen(self: *Self, io: std.Io, directory: []const u8) bool {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            return if (self.current) |c| std.mem.eql(u8, c.directory, directory) else false;
        }

        /// Any task: the name the open model was opened by, in `arena`.
        pub fn openName(self: *Self, io: std.Io, arena: std.mem.Allocator) !?[]const u8 {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            return if (self.current) |c| try arena.dupe(u8, c.name) else null;
        }
    };
}

/// Up to `cap` open models of one kind (e.g. two transcription models so a
/// live streaming recognizer and a file recognizer stay open side by side),
/// each independently held across GPU items and counted in `budget`.
pub fn Pool(comptime Model: type, comptime kind: memory.Kind, comptime cap: usize) type {
    return struct {
        const Self = @This();
        pub const capacity = cap;

        pub const Open = *const fn (gpa: std.mem.Allocator, io: std.Io, directory: []const u8, options: Options) anyerror!*Model;
        pub const Close = *const fn (model: *Model, io: std.Io) void;
        pub const Options = OpenOptions;

        gpa: std.mem.Allocator,
        open_fn: Open,
        close_fn: Close,
        options: Options,
        /// The server's; null in tests that need no limit.
        budget: ?*memory.Budget = null,
        /// Guards `slots`'s identity and `used` order for readers on other tasks.
        mutex: std.Io.Mutex = .init,
        slots: [capacity]?Entry = @splat(null),
        tick: u64 = 0,

        const Entry = struct {
            /// Owned: the checkpoint directory and the name it was opened by.
            directory: []u8,
            name: []u8,
            model: *Model,
            bytes: u64,
            used: u64,
            /// Requests holding this model across GPU items.
            held: u32 = 0,
        };

        pub const Acquired = struct {
            model: *Model,
            /// Time spent opening it for this call; zero when it was open.
            load_ns: u64,
        };

        pub fn init(gpa: std.mem.Allocator, open_fn: Open, close_fn: Close, options: Options) Self {
            return .{ .gpa = gpa, .open_fn = open_fn, .close_fn = close_fn, .options = options };
        }

        /// GPU worker only, after the worker stopped.
        pub fn deinit(self: *Self, io: std.Io) void {
            for (0..capacity) |i| self.closeSlot(io, i);
        }

        /// GPU worker only: the model of `directory`, opened (into an empty
        /// slot, else closing the least recently used unheld slot) if it is
        /// not open. Returns `error.Pinned` when every slot is held by another
        /// model.
        pub fn acquire(self: *Self, io: std.Io, directory: []const u8, name: []const u8, bytes: u64) !Acquired {
            self.tick += 1;
            for (&self.slots) |*slot| if (slot.*) |*e| if (std.mem.eql(u8, e.directory, directory)) {
                self.mutex.lockUncancelable(io);
                e.used = self.tick;
                self.mutex.unlock(io);
                if (self.budget) |b| b.touch(io, directory);
                return .{ .model = e.model, .load_ns = 0 };
            };
            const index = self.victim() orelse return error.Pinned;
            const started = std.Io.Clock.awake.now(io);
            if (self.budget) |b| {
                const leaving: ?[]const u8 = if (self.slots[index]) |e| e.directory else null;
                try b.canFit(io, bytes, leaving);
                try b.reserve(io, bytes -| if (leaving) |key| b.bytesOf(io, key) else 0, leaving);
            }
            const owned_directory = try self.gpa.dupe(u8, directory);
            errdefer self.gpa.free(owned_directory);
            const owned_name = try self.gpa.dupe(u8, name);
            errdefer self.gpa.free(owned_name);
            self.closeSlot(io, index);
            const model = try self.open_fn(self.gpa, io, directory, self.options);
            errdefer self.close_fn(model, io);
            const counted = bytes + if (@hasDecl(Model, "deviceBytes")) model.deviceBytes() else 0;
            if (self.budget) |b| {
                try b.add(io, kind, directory, name, bytes, .{ .context = self, .close = closeKey });
                b.resize(io, directory, counted) catch |err| {
                    b.remove(io, directory);
                    return err;
                };
                b.measure(io, name, memory.basis(&.{bytes}), counted);
            }
            self.mutex.lockUncancelable(io);
            self.slots[index] = .{ .directory = owned_directory, .name = owned_name, .model = model, .bytes = counted, .used = self.tick };
            self.mutex.unlock(io);
            return .{ .model = model, .load_ns = @intCast(@max(0, started.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) }; // checked: clamped non-negative; one load, below 584 years
        }

        /// GPU worker only: one more request uses `directory`'s open model
        /// across items (true), or one fewer (false); the budget never closes
        /// it while any does. Each `true` is paired with a `false`.
        pub fn hold(self: *Self, io: std.Io, directory: []const u8, held: bool) void {
            for (&self.slots) |*slot| if (slot.*) |*e| if (std.mem.eql(u8, e.directory, directory)) {
                if (held) e.held += 1 else e.held -= 1;
                if (e.held == @intFromBool(held)) if (self.budget) |b| b.pin(io, e.directory, held);
                return;
            };
        }

        /// GPU worker only: whether `directory` is open or a slot is free to
        /// open it (empty or unheld).
        pub fn canAcquire(self: *const Self, directory: []const u8) bool {
            for (self.slots) |slot| if (slot) |e| if (std.mem.eql(u8, e.directory, directory)) return true;
            return self.victim() != null;
        }

        /// GPU worker only: requests holding any slot across items.
        pub fn totalHeld(self: *const Self) u32 {
            var total: u32 = 0;
            for (self.slots) |slot| if (slot) |e| {
                total += e.held;
            };
            return total;
        }

        /// GPU worker only: closes slot `index`, if open, and leaves the budget.
        fn closeSlot(self: *Self, io: std.Io, index: usize) void {
            self.mutex.lockUncancelable(io);
            const entry = self.slots[index];
            self.slots[index] = null;
            self.mutex.unlock(io);
            const e = entry orelse return;
            std.debug.assert(e.held == 0); // checked: a held model is pinned, which the budget never closes
            if (self.budget) |b| b.remove(io, e.directory);
            self.close_fn(e.model, io);
            self.gpa.free(e.directory);
            self.gpa.free(e.name);
        }

        /// The budget's closer.
        fn closeKey(context: *anyopaque, io: std.Io, key: []const u8) void {
            const self: *Self = @ptrCast(@alignCast(context));
            for (self.slots, 0..) |slot, i| if (slot) |e| if (std.mem.eql(u8, e.directory, key)) return self.closeSlot(io, i);
        }

        /// An empty slot, else the least recently used unheld slot, else null.
        fn victim(self: *const Self) ?usize {
            var best: ?usize = null;
            for (self.slots, 0..) |slot, i| {
                const e = slot orelse return i;
                if (e.held > 0) continue;
                if (best == null or e.used < self.slots[best.?].?.used) best = i; // checked: `best` only holds indices of non-null slots
            }
            return best;
        }

        /// Any task: whether `directory` is open.
        pub fn isOpen(self: *Self, io: std.Io, directory: []const u8) bool {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            for (self.slots) |slot| if (slot) |e| if (std.mem.eql(u8, e.directory, directory)) return true;
            return false;
        }

        /// Any task: the most recently used open model's name, in `arena`.
        pub fn openName(self: *Self, io: std.Io, arena: std.mem.Allocator) !?[]const u8 {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            var best: ?Entry = null;
            for (self.slots) |slot| if (slot) |e| {
                if (best) |b| if (e.used <= b.used) continue;
                best = e;
            };
            return if (best) |e| try arena.dupe(u8, e.name) else null;
        }

        /// Any task: every open model's name, most recently used first, in `arena`.
        pub fn openNames(self: *Self, io: std.Io, arena: std.mem.Allocator) ![]const []const u8 {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            var entries: [capacity]Entry = undefined;
            var n: usize = 0;
            for (self.slots) |slot| if (slot) |e| {
                entries[n] = e;
                n += 1;
            };
            std.mem.sortUnstable(Entry, entries[0..n], {}, struct {
                fn newer(_: void, a: Entry, b: Entry) bool {
                    return a.used > b.used;
                }
            }.newer);
            const out = try arena.alloc([]const u8, n);
            for (entries[0..n], out) |e, *o| o.* = try arena.dupe(u8, e.name);
            return out;
        }
    };
}

/// An executor item that opens a model on the worker, outside any request
/// (`nuclis serve --model`, `--pin`): it calls `open(target, io, args...)`,
/// whose result it drops, and keeps the error in `failed`. `open` is a
/// slot's or a pool's `acquire`, or the language model's `ensure`.
pub fn Opening(comptime open: anytype) type {
    const params = @typeInfo(@TypeOf(open)).@"fn".param_types;
    return struct {
        const Self = @This();

        item: gpu.Item = .{ .run = run },
        target: params[0].?, // checked: comptime; a generic `open` fails to compile here
        /// The arguments after `io`; borrowed until the item ran.
        args: @Tuple(rest: {
            var types: [params.len - 2]type = undefined;
            for (params[2..], &types) |p, *t| t.* = p.?; // checked: comptime, as above
            break :rest &types;
        }),
        failed: ?anyerror = null,

        fn run(item: *gpu.Item, io: std.Io) gpu.Item.After {
            const self: *Self = @alignCast(@fieldParentPtr("item", item));
            _ = @call(.auto, open, .{ self.target, io } ++ self.args) catch |err| {
                self.failed = err;
            };
            return .done;
        }
    };
}

// ----- tests: a model that is a counter -----

const Counter = struct {
    var opened: usize = 0;
    var closed: usize = 0;
    value: u32,

    fn open(gpa: std.mem.Allocator, io: std.Io, directory: []const u8, options: Slot(Counter, .speech).Options) anyerror!*Counter {
        _ = io;
        _ = options;
        if (std.mem.eql(u8, directory, "/broken")) return error.InvalidCheckpoint;
        const c = try gpa.create(Counter);
        c.* = .{ .value = @intCast(directory.len) };
        opened += 1;
        return c;
    }

    fn close(c: *Counter, io: std.Io) void {
        _ = io;
        closed += 1;
        std.testing.allocator.destroy(c);
    }
};

test "one model at a time, counted in the budget, held models never closed" {
    const io = std.testing.io;
    var budget: memory.Budget = .init(std.testing.allocator, 100);
    defer budget.deinit();
    var slot: Slot(Counter, .speech) = .init(std.testing.allocator, Counter.open, Counter.close, .{ .metal = false });
    slot.budget = &budget;
    defer slot.deinit(io);
    Counter.opened = 0;
    Counter.closed = 0;
    const a = try slot.acquire(io, "/m/a", "a", 60);
    try std.testing.expect(slot.isOpen(io, "/m/a"));
    try std.testing.expectEqual(a.model, (try slot.acquire(io, "/m/a", "a", 60)).model);
    try std.testing.expectEqual(@as(usize, 1), Counter.opened);
    // Another directory replaces it, within the budget.
    _ = try slot.acquire(io, "/m/bb", "bb", 70);
    try std.testing.expectEqual(@as(usize, 1), Counter.closed);
    try std.testing.expectEqual(@as(u64, 70), budget.resident(io));
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    try std.testing.expectEqualStrings("bb", (try slot.openName(io, arena_state.allocator())).?);
    // Held, another model's room cannot come from it, nor may another replace it.
    slot.hold(io, true);
    slot.hold(io, true);
    try std.testing.expectError(error.Pinned, budget.reserve(io, 40, null));
    try std.testing.expectError(error.Pinned, slot.acquire(io, "/m/a", "a", 60));
    slot.hold(io, false);
    try std.testing.expectError(error.Pinned, budget.reserve(io, 40, null));
    slot.hold(io, false);
    try budget.reserve(io, 40, null);
    try std.testing.expect(!slot.isOpen(io, "/m/bb"));
    try std.testing.expectEqual(@as(u64, 0), budget.resident(io));
    // A model that fails to open leaves nothing behind; too large is refused first.
    try std.testing.expect(std.meta.isError(slot.acquire(io, "/broken", "x", 10)));
    try std.testing.expectError(error.ModelTooLarge, slot.acquire(io, "/m/c", "c", 101));
    try std.testing.expectEqual(@as(u64, 0), budget.resident(io));
    try std.testing.expectEqual(@as(?[]const u8, null), try slot.openName(io, arena_state.allocator()));
}

test "a kept model is replaced by another of its kind when the swap fits" {
    const io = std.testing.io;
    var budget: memory.Budget = .init(std.testing.allocator, 100);
    defer budget.deinit();
    try budget.keep(&.{"a"});
    var slot: Slot(Counter, .speech) = .init(std.testing.allocator, Counter.open, Counter.close, .{ .metal = false });
    slot.budget = &budget;
    defer slot.deinit(io);
    _ = try slot.acquire(io, "/m/a", "a", 60);
    _ = try slot.acquire(io, "/m/b", "b", 70);
    try std.testing.expect(slot.isOpen(io, "/m/b"));
    try std.testing.expectEqual(@as(u64, 70), budget.resident(io));
}

test "an opening opens through the worker and keeps the error" {
    const io = std.testing.io;
    var slot: Slot(Counter, .speech) = .init(std.testing.allocator, Counter.open, Counter.close, .{ .metal = false });
    defer slot.deinit(io);
    var executor: gpu.Executor = .init(4);
    var worker = try io.concurrent(gpu.Executor.run, .{ &executor, io });
    const Open = Opening(Slot(Counter, .speech).acquire);
    var good: Open = .{ .target = &slot, .args = .{ "/m/a", "a", 1 } };
    var bad: Open = .{ .target = &slot, .args = .{ "/broken", "x", 1 } };
    try executor.submit(io, &good.item);
    good.item.done.waitUncancelable(io);
    try executor.submit(io, &bad.item);
    bad.item.done.waitUncancelable(io);
    executor.stop(io);
    worker.await(io);
    try std.testing.expectEqual(@as(?anyerror, null), good.failed);
    try std.testing.expectEqual(@as(?anyerror, error.InvalidCheckpoint), bad.failed);
}

test "pool: two models stay open side by side, each held independently, LRU unheld evicted" {
    const io = std.testing.io;
    var budget: memory.Budget = .init(std.testing.allocator, 150);
    defer budget.deinit();
    var pool: Pool(Counter, .transcription, 2) = .init(std.testing.allocator, Counter.open, Counter.close, .{ .metal = false });
    pool.budget = &budget;
    defer pool.deinit(io);
    Counter.opened = 0;
    Counter.closed = 0;

    // Two models open simultaneously without evicting each other.
    _ = try pool.acquire(io, "/m/a", "a", 60);
    pool.hold(io, "/m/a", true);
    _ = try pool.acquire(io, "/m/b", "b", 50);
    try std.testing.expect(pool.isOpen(io, "/m/a") and pool.isOpen(io, "/m/b"));
    try std.testing.expectEqual(@as(u64, 110), budget.resident(io));
    try std.testing.expectEqual(@as(usize, 2), Counter.opened);

    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const names = try pool.openNames(io, arena_state.allocator());
    try std.testing.expectEqual(@as(usize, 2), names.len);
    try std.testing.expectEqualStrings("b", names[0]);
    try std.testing.expectEqualStrings("a", names[1]);
    try std.testing.expectEqualStrings("b", (try pool.openName(io, arena_state.allocator())).?);

    // While `a` is held and `b` is not, opening `c` evicts `b` and keeps `a`.
    try std.testing.expect(pool.canAcquire("/m/c"));
    _ = try pool.acquire(io, "/m/c", "c", 40);
    try std.testing.expect(pool.isOpen(io, "/m/a") and !pool.isOpen(io, "/m/b") and pool.isOpen(io, "/m/c"));
    try std.testing.expectEqual(@as(u64, 100), budget.resident(io));

    // When both slots are held, a third model is refused with Pinned.
    pool.hold(io, "/m/c", true);
    try std.testing.expect(!pool.canAcquire("/m/b"));
    try std.testing.expect(pool.canAcquire("/m/a") and pool.canAcquire("/m/c"));
    try std.testing.expectError(error.Pinned, pool.acquire(io, "/m/b", "b", 50));
    pool.hold(io, "/m/a", false);
    pool.hold(io, "/m/c", false);
    try std.testing.expectEqual(@as(u32, 0), pool.totalHeld());
}
