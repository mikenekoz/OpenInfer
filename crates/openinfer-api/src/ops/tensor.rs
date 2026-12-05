//! Tensor descriptors passed to kernels.

use std::fmt;

use crate::dtype::DType;
use crate::memory::DeviceRegion;

/// Maximum rank, `OPENINFER_MAX_DIMS` in the C ABI.
pub const MAX_DIMS: usize = 8;

// `data` is a C `void*` stored as u64; that is only layout-compatible on 64-bit targets.
const _: () = assert!(std::mem::size_of::<usize>() == 8, "OpenInfer requires a 64-bit target");

/// Describes one tensor for a kernel call. Layout-identical to `oi_tensor_t`, so a slice of
/// descriptors is handed to C as is.
///
/// A descriptor is only an address plus a shape: it does not keep the memory alive. Whoever
/// builds an execution plan keeps the regions alive for as long as the plan exists.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TensorDesc {
    data: u64,
    shape: [i64; MAX_DIMS],
    stride: [i64; MAX_DIMS],
    ndim: i32,
    dtype: i32,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TensorError {
    #[error("tensor rank {0} exceeds the maximum of {MAX_DIMS}")]
    TooManyDims(usize),
    #[error("tensor shape {0:?} has a negative dimension")]
    NegativeDim(Vec<i64>),
    #[error("{strides} strides for {dims} dimensions")]
    StrideCount { strides: usize, dims: usize },
    #[error("tensor strides {0:?} have a negative entry")]
    NegativeStride(Vec<i64>),
    #[error("tensor of shape {shape:?} ({dtype}) is too large")]
    Overflow { shape: Vec<i64>, dtype: DType },
    #[error("tensor needs bytes [{offset}, {offset} + {bytes}) but the region has {region_len} bytes")]
    OutOfBounds { offset: u64, bytes: u64, region_len: u64 },
}

impl TensorDesc {
    /// A contiguous (row-major) tensor at `offset` bytes into `region`.
    /// Fails if the tensor does not fit inside the region.
    pub fn on_device(region: &DeviceRegion, offset: u64, shape: &[i64], dtype: DType) -> Result<Self, TensorError> {
        let desc = Self::contiguous(region.ptr().wrapping_add(offset), shape, dtype)?;
        let bytes = desc.storage_bytes();
        match offset.checked_add(bytes) {
            Some(end) if end <= region.len() => Ok(desc),
            _ => Err(TensorError::OutOfBounds { offset, bytes, region_len: region.len() }),
        }
    }

    /// A contiguous tensor at a raw address, without bounds checking.
    ///
    /// # Safety
    /// `data` must point to at least `dtype.storage_bytes(numel)` bytes that stay valid for as
    /// long as the descriptor is used.
    pub unsafe fn from_raw(data: u64, shape: &[i64], dtype: DType) -> Result<Self, TensorError> {
        Self::contiguous(data, shape, dtype)
    }

    /// A tensor with explicit strides (in elements) at a raw address, without bounds checking.
    ///
    /// # Safety
    /// Every element the shape and strides reach must lie in memory that stays valid for as
    /// long as the descriptor is used.
    pub unsafe fn from_raw_strided(
        data: u64,
        shape: &[i64],
        strides: &[i64],
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let mut desc = Self::contiguous(data, shape, dtype)?;
        if strides.len() != shape.len() {
            return Err(TensorError::StrideCount { strides: strides.len(), dims: shape.len() });
        }
        if strides.iter().any(|&s| s < 0) {
            return Err(TensorError::NegativeStride(strides.to_vec()));
        }
        desc.stride[..strides.len()].copy_from_slice(strides);
        Ok(desc)
    }

    fn contiguous(data: u64, shape: &[i64], dtype: DType) -> Result<Self, TensorError> {
        if shape.len() > MAX_DIMS {
            return Err(TensorError::TooManyDims(shape.len()));
        }
        if shape.iter().any(|&d| d < 0) {
            return Err(TensorError::NegativeDim(shape.to_vec()));
        }
        let overflow = || TensorError::Overflow { shape: shape.to_vec(), dtype };
        let mut desc = TensorDesc {
            data,
            shape: [0; MAX_DIMS],
            stride: [0; MAX_DIMS],
            ndim: shape.len() as i32,
            dtype: dtype.code(),
        };
        let mut stride: i64 = 1;
        for (i, &d) in shape.iter().enumerate().rev() {
            desc.shape[i] = d;
            desc.stride[i] = stride;
            stride = stride.checked_mul(d.max(1)).ok_or_else(overflow)?;
        }
        dtype.storage_bytes(stride as u64).ok_or_else(overflow)?;
        Ok(desc)
    }

    /// Device (or host) address of the first element.
    pub fn data(&self) -> u64 {
        self.data
    }

    pub fn shape(&self) -> &[i64] {
        &self.shape[..self.ndim as usize]
    }

    /// Strides in elements.
    pub fn strides(&self) -> &[i64] {
        &self.stride[..self.ndim as usize]
    }

    pub fn dtype(&self) -> DType {
        // descriptors are only built from a DType
        DType::from_code(self.dtype).expect("valid dtype code")
    }

    pub fn numel(&self) -> u64 {
        self.shape().iter().map(|&d| d as u64).product()
    }

    /// Bytes covered by the tensor (packed types rounded up).
    pub fn storage_bytes(&self) -> u64 {
        self.dtype().storage_bytes(self.numel()).expect("checked at construction")
    }
}

impl fmt::Debug for TensorDesc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TensorDesc({:#x}, {:?}, {})", self.data, self.shape(), self.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn region(len: u64) -> DeviceRegion {
        let keep: Arc<dyn Send + Sync> = Arc::new(());
        unsafe { DeviceRegion::from_raw_parts(0x10000, len, crate::memory::MemTag::Activations, keep) }
    }

    #[test]
    fn layout_matches_c_struct() {
        // void* + 8 * i64 + 8 * i64 + i32 + i32
        assert_eq!(std::mem::size_of::<TensorDesc>(), 8 + 64 + 64 + 4 + 4);
        assert_eq!(std::mem::align_of::<TensorDesc>(), 8);
    }

    #[test]
    fn contiguous_strides() {
        let t = TensorDesc::on_device(&region(1 << 20), 256, &[2, 3, 4], DType::BF16).unwrap();
        assert_eq!(t.data(), 0x10000 + 256);
        assert_eq!(t.shape(), &[2, 3, 4]);
        assert_eq!(t.strides(), &[12, 4, 1]);
        assert_eq!(t.numel(), 24);
        assert_eq!(t.storage_bytes(), 48);
        let s = TensorDesc::on_device(&region(16), 0, &[], DType::F32).unwrap();
        assert_eq!(s.numel(), 1); // scalar
    }

    #[test]
    fn bounds_are_checked() {
        let r = region(96);
        assert!(TensorDesc::on_device(&r, 0, &[2, 3, 4], DType::F32).is_ok()); // exactly 96 bytes
        assert_eq!(
            TensorDesc::on_device(&r, 1, &[2, 3, 4], DType::F32),
            Err(TensorError::OutOfBounds { offset: 1, bytes: 96, region_len: 96 })
        );
        assert!(TensorDesc::on_device(&r, u64::MAX, &[1], DType::F32).is_err());
        // packed: 7 elements of 4 bits need 4 bytes
        assert_eq!(TensorDesc::on_device(&region(4), 0, &[7], DType::I4).unwrap().storage_bytes(), 4);
    }

    #[test]
    fn bad_shapes() {
        let r = region(1 << 20);
        assert_eq!(TensorDesc::on_device(&r, 0, &[1; 9], DType::F32), Err(TensorError::TooManyDims(9)));
        assert!(matches!(TensorDesc::on_device(&r, 0, &[2, -1], DType::F32), Err(TensorError::NegativeDim(_))));
        assert!(matches!(TensorDesc::on_device(&r, 0, &[i64::MAX, 4], DType::F32), Err(TensorError::Overflow { .. })));
    }
}
