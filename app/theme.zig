//! The terminal themes by their configuration name (`agent.theme`), as the
//! configuration stores them. The palettes are the terminal toolkit's
//! (`term.theme.Name`), which the executable maps to by name; a test there
//! holds the two lists equal, so adding a theme is adding it to both.
const std = @import("std");

pub const Name = enum {
    @"gruvbox-dark",
};

pub const default_name: Name = .@"gruvbox-dark";

test "the default theme is a listed name" {
    try std.testing.expectEqual(Name.@"gruvbox-dark", std.meta.stringToEnum(Name, @tagName(default_name)).?);
}
