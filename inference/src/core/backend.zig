//! Where a forward runs: the F32 CPU reference, or Metal. Every kind and
//! family that offers a choice of backend names this one type, so a caller
//! picks a backend once and passes it to any of them.
pub const Backend = enum { cpu, metal };
