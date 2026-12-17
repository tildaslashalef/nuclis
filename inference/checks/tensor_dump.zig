//! Decode one or more tensors (or selected rows) from a GGUF file or shard set
//! to little-endian F32 via nuclis's own CPU decoders.
//!
//! Bring-up fixture helper (`zig build dump-tensor`); never linked into `nuclis`.
//! Supports either one `--tensor` / `--out` pair (with optional `--rows r0,r1,…`
//! for giant lookup tables such as engram embeddings) or a `--manifest` JSON
//! array so a multi-shard file is mapped once for a batch of tensors.
const std = @import("std");
const inference = @import("inference");

const usage =
    \\usage:
    \\  tensor-dump <model.gguf> --tensor <name> --out <file.f32> [--rows r0,r1,...]
    \\  tensor-dump <model.gguf> --manifest <manifest.json>
    \\
;

/// Upper bound on one decoded output (512 MiB of F32 = 128M elements), preventing
/// accidental whole-table dumps of giant embedding shards.
pub const max_output_bytes: u64 = 512 * 1024 * 1024;

pub const Request = struct {
    tensor: []const u8,
    out: []const u8,
    rows: ?[]const u64 = null,
};

pub const Summary = struct {
    tensor: []const u8,
    encoding: []const u8,
    columns: usize,
    total_rows: u64,
    rows_written: u64,
    elements_written: u64,
};

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 4) {
        std.debug.print("{s}", .{usage});
        return error.InvalidArguments;
    }

    const model_path = args[1];
    var manifest_path: ?[]const u8 = null;
    var tensor_name: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var rows_arg: ?[]const u8 = null;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (i + 1 >= args.len) {
            std.debug.print("{s}", .{usage});
            return error.InvalidArguments;
        }
        if (std.mem.eql(u8, args[i], "--manifest")) {
            manifest_path = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--tensor")) {
            tensor_name = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--out")) {
            out_path = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--rows")) {
            rows_arg = args[i + 1];
        } else {
            std.debug.print("unknown flag: {s}\n{s}", .{ args[i], usage });
            return error.InvalidArguments;
        }
        i += 1;
    }

    var requests: []const Request = &.{};
    if (manifest_path) |mp| {
        if (tensor_name != null or out_path != null or rows_arg != null) {
            std.debug.print("--manifest cannot be combined with --tensor/--out/--rows\n", .{});
            return error.InvalidArguments;
        }
        const json_bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, mp, arena, .limited(16 << 20));
        requests = try std.json.parseFromSliceLeaky([]const Request, arena, json_bytes, .{});
    } else {
        const name = tensor_name orelse {
            std.debug.print("{s}", .{usage});
            return error.InvalidArguments;
        };
        const out = out_path orelse {
            std.debug.print("{s}", .{usage});
            return error.InvalidArguments;
        };
        const rows = if (rows_arg) |text| try parseRows(arena, text) else null;
        const single = try arena.alloc(Request, 1);
        single[0] = .{ .tensor = name, .out = out, .rows = rows };
        requests = single;
    }

    var mapped = try inference.weights.Mapped.open(init.gpa, init.io, model_path);
    defer mapped.deinit(init.io);
    const view = mapped.view();

    for (requests) |req| {
        const tensor = findTensor(mapped.document, req.tensor) orelse {
            std.debug.print("tensor not found: {s}\n", .{req.tensor});
            return error.TensorNotFound;
        };
        const summary = try dumpToFile(init.gpa, init.io, view, tensor, req.rows, req.out, max_output_bytes);
        std.debug.print("{s}\t{s}\tcols={d}\trows={d}/{d}\t-> {s}\n", .{
            summary.tensor,
            summary.encoding,
            summary.columns,
            summary.rows_written,
            summary.total_rows,
            req.out,
        });
    }
}

fn findTensor(doc: inference.gguf.Document, name: []const u8) ?*const inference.gguf.Tensor {
    for (doc.tensors) |*t| if (std.mem.eql(u8, t.name, name)) return t;
    return null;
}

/// Parse a comma-separated list of non-negative row indices.
pub fn parseRows(alloc: std.mem.Allocator, text: []const u8) ![]u64 {
    if (text.len == 0) return error.InvalidRows;
    var out: std.ArrayList(u64) = .empty;
    errdefer out.deinit(alloc);
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part| {
        if (part.len == 0) return error.InvalidRows;
        const idx = std.fmt.parseInt(u64, part, 10) catch return error.InvalidRows;
        try out.append(alloc, idx);
    }
    return out.toOwnedSlice(alloc);
}

const Plan = struct {
    raw: []const u8,
    columns: usize,
    total_rows: u64,
    total_rows_usize: usize,
    row_bytes: usize,
    rows_to_write: u64,
    elements_to_write: u64,
};

fn prepareDump(
    view: inference.weights.View,
    tensor: *const inference.gguf.Tensor,
    rows: ?[]const u64,
    byte_limit: u64,
) !Plan {
    const columns_u64 = if (tensor.dimensions.len > 0) tensor.dimensions[0] else 1;
    if (columns_u64 == 0 or tensor.elements == 0 or tensor.elements % columns_u64 != 0) return error.InvalidShape;
    const columns = std.math.cast(usize, columns_u64) orelse return error.InvalidShape;
    const total_rows = tensor.elements / columns_u64;
    const raw = try view.bytes(tensor);
    const total_rows_usize = std.math.cast(usize, total_rows) orelse return error.InvalidShape;
    if (total_rows_usize == 0 or raw.len % total_rows_usize != 0) return error.InvalidShape;
    const row_bytes = raw.len / total_rows_usize;

    const rows_to_write: u64 = if (rows) |rs| rs.len else total_rows;
    const elements_to_write = std.math.mul(u64, rows_to_write, columns_u64) catch return error.OutputTooLarge;
    const out_bytes = std.math.mul(u64, elements_to_write, 4) catch return error.OutputTooLarge;
    if (out_bytes > byte_limit) return error.OutputTooLarge;

    if (rows) |rs| {
        for (rs) |r| if (r >= total_rows) return error.RowOutOfBounds;
    }

    try inference.quant.validateRow(tensor.encoding_id, row_bytes, columns);
    return .{
        .raw = raw,
        .columns = columns,
        .total_rows = total_rows,
        .total_rows_usize = total_rows_usize,
        .row_bytes = row_bytes,
        .rows_to_write = rows_to_write,
        .elements_to_write = elements_to_write,
    };
}

fn dumpToFile(
    alloc: std.mem.Allocator,
    io: std.Io,
    view: inference.weights.View,
    tensor: *const inference.gguf.Tensor,
    rows: ?[]const u64,
    out_path: []const u8,
    byte_limit: u64,
) !Summary {
    // Validate before touching the filesystem so bad requests never create or clobber `out_path`.
    const plan = try prepareDump(view, tensor, rows, byte_limit);
    if (std.fs.path.dirname(out_path)) |dir_name| {
        if (dir_name.len > 0) {
            // `createDirPath` fails on symlinked parents like macOS `/tmp`; only create when absent.
            std.Io.Dir.cwd().access(io, dir_name, .{}) catch try std.Io.Dir.cwd().createDirPath(io, dir_name);
        }
    }
    const file = try std.Io.Dir.cwd().createFile(io, out_path, .{});
    defer file.close(io);
    var buffer: [64 * 1024]u8 = undefined;
    var writer = file.writer(io, &buffer);
    const summary = try writePlan(alloc, tensor, plan, rows, &writer.interface);
    try writer.interface.flush();
    return summary;
}

/// Decode all rows (or `rows` in the order listed) of `tensor` into little-endian
/// F32 on `writer`, validating bounds and `byte_limit` before writing any bytes.
pub fn dumpTensor(
    alloc: std.mem.Allocator,
    view: inference.weights.View,
    tensor: *const inference.gguf.Tensor,
    rows: ?[]const u64,
    writer: *std.Io.Writer,
    byte_limit: u64,
) !Summary {
    const plan = try prepareDump(view, tensor, rows, byte_limit);
    return writePlan(alloc, tensor, plan, rows, writer);
}

fn writePlan(
    alloc: std.mem.Allocator,
    tensor: *const inference.gguf.Tensor,
    plan: Plan,
    rows: ?[]const u64,
    writer: *std.Io.Writer,
) !Summary {
    if (plan.rows_to_write > 0) {
        const scratch = try alloc.alloc(f32, plan.columns);
        defer alloc.free(scratch);

        if (rows) |rs| {
            for (rs) |r| {
                const r_usize: usize = @intCast(r); // checked: r < plan.total_rows == plan.total_rows_usize <= maxInt(usize)
                try inference.quant.row(tensor.encoding_id, plan.raw[r_usize * plan.row_bytes ..][0..plan.row_bytes], scratch);
                for (scratch) |v| try writer.writeInt(u32, @bitCast(v), .little);
            }
        } else {
            for (0..plan.total_rows_usize) |r| {
                try inference.quant.row(tensor.encoding_id, plan.raw[r * plan.row_bytes ..][0..plan.row_bytes], scratch);
                for (scratch) |v| try writer.writeInt(u32, @bitCast(v), .little);
            }
        }
    }

    const enc_name = if (inference.encoding.layout(tensor.encoding_id)) |l| l.name else "unknown";
    return .{
        .tensor = tensor.name,
        .encoding = enc_name,
        .columns = plan.columns,
        .total_rows = plan.total_rows,
        .rows_written = plan.rows_to_write,
        .elements_written = plan.elements_to_write,
    };
}

test "parseRows parses comma-separated indices and rejects invalid input" {
    const a = std.testing.allocator;
    const rows = try parseRows(a, "0,42,160003085");
    defer a.free(rows);
    try std.testing.expectEqualSlices(u64, &.{ 0, 42, 160003085 }, rows);
    try std.testing.expectError(error.InvalidRows, parseRows(a, ""));
    try std.testing.expectError(error.InvalidRows, parseRows(a, "1,,2"));
    try std.testing.expectError(error.InvalidRows, parseRows(a, "-1"));
    try std.testing.expectError(error.InvalidRows, parseRows(a, "abc"));
}

test "dumpTensor decodes full BF16 tensor and selective rows with bounds checks" {
    const a = std.testing.allocator;
    // 3 rows x 4 columns in BF16 (encoding id 30, 2 bytes/element).
    const values = [_]f32{
        1.0,  -2.0, 0.5,  3.5,
        4.0,  -0.5, 2.25, -8.0,
        0.25, 6.0,  -1.0, 1.5,
    };
    var raw: [values.len * 2]u8 = undefined;
    for (values, 0..) |v, i| {
        const bits: u32 = @bitCast(v);
        std.mem.writeInt(u16, raw[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    const dims = [_]u64{ 4, 3 };
    const tensor: inference.gguf.Tensor = .{
        .name = "test.bf16",
        .dimensions = &dims,
        .encoding_id = 30,
        .offset = 0,
        .elements = 12,
        .bytes = raw.len,
        .shard = 0,
    };
    const view: inference.weights.View = .{ .file = &raw, .data_offset = 0 };

    // Whole tensor dump.
    var full_out: std.Io.Writer.Allocating = .init(a);
    defer full_out.deinit();
    const s1 = try dumpTensor(a, view, &tensor, null, &full_out.writer, 1024);
    try std.testing.expectEqual(@as(usize, 4), s1.columns);
    try std.testing.expectEqual(@as(u64, 3), s1.rows_written);
    try std.testing.expectEqual(@as(usize, values.len * 4), full_out.written().len);
    for (values, 0..) |want, i| {
        const got: f32 = @bitCast(std.mem.readInt(u32, full_out.written()[i * 4 ..][0..4], .little));
        try std.testing.expectEqual(want, got);
    }

    // Selected rows in non-monotonic order (including duplicate row).
    var sel_out: std.Io.Writer.Allocating = .init(a);
    defer sel_out.deinit();
    const pick = [_]u64{ 2, 0, 2 };
    const s2 = try dumpTensor(a, view, &tensor, &pick, &sel_out.writer, 1024);
    try std.testing.expectEqual(@as(u64, 3), s2.rows_written);
    const want_sel = [_]f32{
        0.25, 6.0,  -1.0, 1.5,
        1.0,  -2.0, 0.5,  3.5,
        0.25, 6.0,  -1.0, 1.5,
    };
    for (want_sel, 0..) |want, i| {
        const got: f32 = @bitCast(std.mem.readInt(u32, sel_out.written()[i * 4 ..][0..4], .little));
        try std.testing.expectEqual(want, got);
    }

    // Bounds & byte-limit guards fire before writing anything.
    var err_out: std.Io.Writer.Allocating = .init(a);
    defer err_out.deinit();
    const oob = [_]u64{3};
    try std.testing.expectError(error.RowOutOfBounds, dumpTensor(a, view, &tensor, &oob, &err_out.writer, 1024));
    try std.testing.expectEqual(@as(usize, 0), err_out.written().len);
    try std.testing.expectError(error.OutputTooLarge, dumpTensor(a, view, &tensor, null, &err_out.writer, 32));
    try std.testing.expectEqual(@as(usize, 0), err_out.written().len);

    // Empty row selection writes 0 bytes without allocating scratch.
    const empty_rows = [_]u64{};
    const s3 = try dumpTensor(a, view, &tensor, &empty_rows, &err_out.writer, 1024);
    try std.testing.expectEqual(@as(u64, 0), s3.rows_written);
    try std.testing.expectEqual(@as(usize, 0), err_out.written().len);

    // Unsupported encoding and bad shape fail cleanly before writing.
    var bad_enc = tensor;
    bad_enc.encoding_id = 255;
    try std.testing.expectError(error.UnsupportedTensorEncoding, dumpTensor(a, view, &bad_enc, null, &err_out.writer, 1024));
    var bad_shape = tensor;
    bad_shape.elements = 0;
    try std.testing.expectError(error.InvalidShape, dumpTensor(a, view, &bad_shape, null, &err_out.writer, 1024));
}
