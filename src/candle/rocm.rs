//! Synchronous host-Candle / HIP bridge. One handle per inference thread.
use candle_core_010::{Device, Error, Result, Tensor};
use std::{cell::RefCell, ffi::c_void, ptr::null_mut};

#[path = "kernels.rs"]
mod kernels;
pub use kernels::{DenseCache, attention, vae_conv};

type Handle = *mut c_void;

#[link(name = "amdhip64")]
unsafe extern "C" {
    fn hipMalloc(ptr: *mut *mut f32, size: usize) -> i32;
    fn hipFree(ptr: *mut f32) -> i32;
    #[link_name = "hipMemcpy"]
    fn hip_memcpy(dst: *mut f32, src: *const f32, size: usize, kind: i32) -> i32;
}

unsafe fn copy(dst: *mut f32, src: *const f32, size: usize, kind: i32) -> i32 {
    // SAFETY: callers supply the same buffers and direction required by hipMemcpy.
    let status = unsafe { hip_memcpy(dst, src, size, kind) };
    if status == 0 {
        match kind {
            1 => crate::runtime::trace::transfer(size as u64, 0, false),
            2 => crate::runtime::trace::transfer(0, size as u64, false),
            _ => (),
        }
    }
    status
}

#[link(name = "rocblas")]
unsafe extern "C" {
    fn rocblas_create_handle(handle: *mut Handle) -> i32;
    fn rocblas_destroy_handle(handle: Handle) -> i32;
    fn rocblas_sgemm(
        handle: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: *const f32,
        c: *mut f32,
        ldc: i32,
    ) -> i32;
}

fn check(code: i32, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Msg(format!("ROCm {op} failed: status {code}")))
    }
}

#[derive(Default)]
struct Buffer {
    data: *mut f32,
    bytes: usize,
    _lease: Option<crate::memory::Reservation<'static>>,
}

impl Buffer {
    fn reserve(&mut self, len: usize) -> Result<()> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| Error::Msg("buffer overflow".into()))?;
        if self.bytes < bytes {
            *self = Self::default();
            let lease = crate::runtime::Session::current()
                .map_err(Error::Msg)?
                .budget()
                .reserve(bytes as u64)
                .map_err(|e| Error::Msg(e.to_string()))?;
            let mut data = null_mut();
            // SAFETY: the output pointer is valid, and ownership transfers on success.
            check(unsafe { hipMalloc(&mut data, bytes) }, "allocation")?;
            *self = Self {
                data,
                bytes,
                _lease: Some(lease),
            };
        }
        Ok(())
    }

    fn upload(&mut self, x: &Tensor) -> Result<()> {
        use candle_core_010::{CpuStorage, Storage};
        let (storage, layout) = x.storage_and_layout();
        let (Storage::Cpu(CpuStorage::F32(values)), Some((start, end))) =
            (&*storage, layout.contiguous_offsets())
        else {
            return Err(Error::Msg("expected contiguous CPU F32 input".into()));
        };
        let data = &values[start..end];
        self.reserve(data.len())?;
        // SAFETY: the synchronous upload fits the reservation and borrows the source.
        check(
            unsafe { copy(self.data, data.as_ptr(), size_of_val(data), 1) },
            "upload",
        )
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.data.is_null() {
            // SAFETY: each allocation has a single owner.
            unsafe { hipFree(self.data) };
        }
    }
}

thread_local! {
    static STATE: RefCell<Option<Context>> = const { RefCell::new(None) };
}

#[derive(Default)]
struct Context {
    handle: Handle,
    overflow: Buffer,
    input: Buffer,
    output: Buffer,
}

impl Drop for Context {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: the handle was created and used only on this thread.
            unsafe { rocblas_destroy_handle(self.handle) };
        }
    }
}

pub(super) fn projection_budget() -> Result<usize> {
    let session = crate::runtime::Session::current().map_err(Error::Msg)?;
    if !matches!(session.backend(), "auto" | "rocm")
        || std::env::var_os("ARCANA_Q4_PACKED_ONLY").is_some()
        || (session.backend() == "auto"
            && std::env::var_os("ARCANA_Q4_ROCM").as_deref() != Some("1".as_ref()))
    {
        return Ok(0);
    }
    // Leave space for the rocBLAS handle and scratch allocations.
    let gib = session.gib() as usize;
    Ok(gib.saturating_mul(1 << 30).saturating_sub(256 << 20))
}

impl Context {
    fn multiply(
        &mut self,
        weight: *const f32,
        x: &Tensor,
        m: usize,
        n: usize,
        k: usize,
        len: usize,
    ) -> Result<Tensor> {
        self.input.upload(&x.contiguous()?)?;
        self.output.reserve(len)?;
        // SAFETY: weight is m x k and x is n x k. Use column-major Wᵀ X
        // to compute row-major X Wᵀ. All operations use the default stream.
        check(
            unsafe {
                rocblas_sgemm(
                    self.handle,
                    112,
                    111,
                    m as i32,
                    n as i32,
                    k as i32,
                    &1.,
                    weight,
                    k as i32,
                    self.input.data,
                    k as i32,
                    &0.,
                    self.output.data,
                    m as i32,
                )
            },
            "projection",
        )?;
        let mut result = vec![0f32; len];
        // SAFETY: both allocations cover len elements, and the copy synchronizes.
        check(
            unsafe { copy(result.as_mut_ptr(), self.output.data, len * 4, 2) },
            "download",
        )?;
        Tensor::from_vec(result, (n, m), &Device::Cpu)
    }
}
