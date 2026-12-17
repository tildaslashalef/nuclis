//! Shared application state: configuration, the catalogue and model
//! registry, paths under the data root, the completer, wire formats, and the
//! web tools.
//!
//! It imports `inference` only, through its public root, never a family's
//! internals, plus `build_options` for the version; never the terminal kit,
//! the downloader, or a package above it. What a command prints is the
//! executable's: results here are data. `agent`, `server`, and `cli` build
//! on it. Wiring lives in the root `build.zig`.

pub const config = @import("config.zig");
pub const theme = @import("theme.zig");
pub const catalog = @import("catalog.zig");
pub const catalogue_pick = @import("catalogue_pick.zig");
pub const registry = @import("registry.zig");
pub const paths = @import("paths.zig");
pub const completer = @import("completer.zig");
pub const engine = @import("engine.zig");
pub const interrupt = @import("interrupt.zig");
pub const errors = @import("errors.zig");
pub const timing = @import("timing.zig");
pub const input = @import("input.zig");
pub const data_url = @import("data_url.zig");
pub const layout = @import("layout.zig");
pub const memory = @import("memory.zig");
pub const expert_counts = @import("expert_counts.zig");
pub const inventory = @import("inventory.zig");
pub const web = @import("web/root.zig");

pub const decision = struct {
    pub const catalog = @import("decision/catalog.zig");
    pub const request = @import("decision/request.zig");
    pub const response = @import("decision/response.zig");
    pub const tiny = @import("decision/tiny.zig");
};

pub const embedding = struct {
    pub const catalog = @import("embedding/catalog.zig");
    pub const request = @import("embedding/request.zig");
    pub const response = @import("embedding/response.zig");
};

pub const audio = struct {
    pub const catalog = @import("audio/catalog.zig");
    pub const transcript = @import("audio/transcript.zig");
    pub const voices = @import("audio/voices.zig");
    pub const wav = @import("audio/wav.zig");
};

test {
    _ = config;
    _ = theme;
    _ = catalog;
    _ = catalogue_pick;
    _ = registry;
    _ = paths;
    _ = completer;
    _ = completer.cache;
    _ = engine;
    _ = interrupt;
    _ = errors;
    _ = timing;
    _ = input;
    _ = data_url;
    _ = layout;
    _ = memory;
    _ = expert_counts;
    _ = inventory;
    _ = web;
    _ = web.client;
    _ = web.tools;
    _ = @import("web/fake.zig");
    _ = decision.catalog;
    _ = decision.request;
    _ = decision.response;
    _ = decision.tiny;
    _ = embedding.catalog;
    _ = embedding.request;
    _ = embedding.response;
    _ = audio.catalog;
    _ = audio.transcript;
    _ = audio.voices;
    _ = audio.wav;
}
