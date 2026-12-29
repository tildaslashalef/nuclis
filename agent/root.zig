//! The headless agent: the loop, its tools, sessions, events, and diffs.
//!
//! It imports `app` and `inference` only, never `term` or `server`: a
//! front end (the chat surface in `cli`, or `server`) renders the events it
//! emits. Wiring lives in the root `build.zig`. `tools/bash.zig` calls libc
//! (`waitid`), so the module links it.

pub const ahead = @import("ahead.zig");
pub const clip = @import("clip.zig");
pub const diff = @import("diff.zig");
pub const event = @import("event.zig");
pub const handoff = @import("handoff.zig");
pub const history = @import("history.zig");
pub const loop = @import("loop.zig");
pub const peek = @import("peek.zig");
pub const print = @import("print.zig");
pub const record = @import("record.zig");
pub const resume_mod = @import("resume.zig");
pub const session = @import("session.zig");
pub const skills = @import("skills.zig");
pub const system_prompt = @import("system_prompt.zig");
pub const text = @import("text.zig");
pub const tools = @import("tools/root.zig");

// Zig compiles only what is referenced: every file is named so its tests run.
test {
    _ = ahead;
    _ = clip;
    _ = diff;
    _ = event;
    _ = handoff;
    _ = history;
    _ = loop;
    _ = peek;
    _ = print;
    _ = record;
    _ = resume_mod;
    _ = session;
    _ = skills;
    _ = system_prompt;
    _ = text;
    _ = tools;
}
