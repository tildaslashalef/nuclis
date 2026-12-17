//! Model kinds: the contract each kind of model's families implement and
//! the registry built over them. `chat` is the decoder kind the engine
//! generates with; its families are listed in `families.zig`.
pub const chat = @import("chat.zig");

test {
    _ = chat;
}
