//! Qwen4-35B-A3B (`qwen4_moe`, NVFP4 routed experts, FP8 PLE) on one GB10 (sm_121a), DFlash2 drafts; text only (the
//! checkpoint's MTP head and vision tower are not loaded).
pub mod ffi;
pub mod load;
pub mod model;
pub mod dflash;
pub mod spec;
pub mod graph;
pub mod serve;
