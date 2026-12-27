//! Shared inference primitives. Model architectures and scheduling live in consumers.

#[cfg(feature = "vulkan")]
pub mod attention;
#[cfg(feature = "candle")]
pub mod candle;
pub mod gguf;
#[cfg(feature = "vulkan")]
pub mod gpu;
#[cfg(feature = "vision")]
pub mod input;
pub mod noise;
pub mod q4;
