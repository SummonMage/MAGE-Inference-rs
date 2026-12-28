//! Shared inference runtime and compute primitives.
pub mod runtime;

#[cfg(feature = "vulkan")]
pub mod attention;
#[cfg(feature = "candle")]
pub mod candle;
#[cfg(feature = "candle09")]
pub mod candle09;
#[cfg(feature = "vulkan")]
#[path = "candle09/dispatch.rs"]
pub mod dispatch;
pub mod gguf;
#[cfg(feature = "candle")]
pub mod gemm;
#[cfg(feature = "vulkan")]
pub mod gpu;
#[cfg(feature = "vision")]
pub mod input;
pub mod memory;
pub mod noise;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod q4;
#[cfg(feature = "vulkan")]
pub mod resident;
