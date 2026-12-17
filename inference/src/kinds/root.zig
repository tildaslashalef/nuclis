//! Model kinds: the contract each kind of model's families implement and
//! the registry built over them. `chat` is the decoder kind the engine
//! generates with; `decision` answers typed questions, `embedding` writes
//! one vector per input, `speech` turns text into samples, and
//! `transcription` samples into text. Their families are listed in
//! `families.zig`.
pub const chat = @import("chat.zig");
pub const decision = @import("decision.zig");
pub const embedding = @import("embedding.zig");
pub const speech = @import("speech.zig");
pub const transcription = @import("transcription.zig");

test {
    _ = chat;
    _ = decision;
    _ = embedding;
    _ = speech;
    _ = transcription;
}
