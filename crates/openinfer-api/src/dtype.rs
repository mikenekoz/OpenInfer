//! Data types.
//!
//! Two layers:
//! - [`DType`]: the runtime type tag carried by tensors, weights and kernel metadata. Its
//!   numeric value is the kernel C ABI code `OI_DTYPE_*`
//!   (see `backends/cuda/include/openinfer/kernel_abi.h`).
//! - [`Element`]: maps a Rust type to its [`DType`] at compile time, for typed host-side access
//!   (weight conversion, test data, sampled ids, ...). FP8 and the 4-bit types have no Rust
//!   element type and exist only as [`DType`].
//!
//! 4-bit types (`F4E2M1`, `I4`, `U4`) are packed two elements per byte, element `2k` in the low
//! nibble and element `2k + 1` in the high nibble. Shapes and strides are always counted in
//! elements; use [`DType::storage_bytes`] to get byte sizes.

use std::fmt;
use std::str::FromStr;

/// Runtime data type. The discriminant is the C ABI code: once released it never changes;
/// new types are only appended.
#[repr(i32)]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DType {
    F32 = 1,
    F16 = 2,
    BF16 = 3,
    F8E4M3 = 4,
    F8E5M2 = 5,
    I8 = 6,
    U8 = 7,
    I32 = 8,
    I64 = 9,
    Bool = 10,
    /// FP4 (1 sign, 2 exponent, 1 mantissa bits), the element type of NVFP4 / MXFP4. Packed.
    F4E2M1 = 11,
    /// Signed 4-bit integer (e.g. GPTQ / AWQ weights). Packed.
    I4 = 12,
    /// Unsigned 4-bit integer. Packed.
    U4 = 13,
    /// Power-of-two scale (8 exponent bits, no sign or mantissa), the MX block-scale type.
    F8E8M0 = 14,
}

impl DType {
    /// Every value, ordered by code.
    pub const ALL: [DType; 14] = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::F8E4M3,
        DType::F8E5M2,
        DType::I8,
        DType::U8,
        DType::I32,
        DType::I64,
        DType::Bool,
        DType::F4E2M1,
        DType::I4,
        DType::U4,
        DType::F8E8M0,
    ];

    /// C ABI code (`OI_DTYPE_*`).
    pub const fn code(self) -> i32 {
        self as i32
    }

    pub const fn from_code(code: i32) -> Option<DType> {
        Some(match code {
            1 => DType::F32,
            2 => DType::F16,
            3 => DType::BF16,
            4 => DType::F8E4M3,
            5 => DType::F8E5M2,
            6 => DType::I8,
            7 => DType::U8,
            8 => DType::I32,
            9 => DType::I64,
            10 => DType::Bool,
            11 => DType::F4E2M1,
            12 => DType::I4,
            13 => DType::U4,
            14 => DType::F8E8M0,
            _ => return None,
        })
    }

    /// Bits per element.
    pub const fn bits(self) -> u32 {
        match self {
            DType::F4E2M1 | DType::I4 | DType::U4 => 4,
            DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 | DType::I8 | DType::U8 | DType::Bool => 8,
            DType::F16 | DType::BF16 => 16,
            DType::F32 | DType::I32 => 32,
            DType::I64 => 64,
        }
    }

    /// Whether several elements share one byte.
    pub const fn is_packed(self) -> bool {
        self.bits() < 8
    }

    /// Bytes per element, or `None` for packed types.
    pub const fn element_bytes(self) -> Option<u64> {
        if self.is_packed() {
            None
        } else {
            Some(self.bits() as u64 / 8)
        }
    }

    /// Bytes needed to store `numel` contiguous elements (packed types round up to whole bytes).
    /// `None` on overflow.
    pub const fn storage_bytes(self, numel: u64) -> Option<u64> {
        match numel.checked_mul(self.bits() as u64) {
            Some(bits) => Some(bits.div_ceil(8)),
            None => None,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(
            self,
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::F8E4M3
                | DType::F8E5M2
                | DType::F4E2M1
                | DType::F8E8M0
        )
    }

    /// Short name, matching kernel name suffixes and config values, e.g. `"bf16"`.
    pub const fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::F8E4M3 => "f8e4m3",
            DType::F8E5M2 => "f8e5m2",
            DType::I8 => "i8",
            DType::U8 => "u8",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::Bool => "bool",
            DType::F4E2M1 => "f4e2m1",
            DType::I4 => "i4",
            DType::U4 => "u4",
            DType::F8E8M0 => "f8e8m0",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownDType(pub String);

impl fmt::Display for UnknownDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown data type {:?}", self.0)
    }
}

impl std::error::Error for UnknownDType {}

impl FromStr for DType {
    type Err = UnknownDType;

    /// Accepts short names (`bf16`) as well as HuggingFace / safetensors / PyTorch spellings
    /// (`bfloat16`, `BF16`, `F8_E4M3`, `float8_e8m0fnu`, ...). Case and `_` are ignored.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let k = s.to_ascii_lowercase().replace('_', "");
        Ok(match k.as_str() {
            "f32" | "float32" | "float" => DType::F32,
            "f16" | "float16" | "half" => DType::F16,
            "bf16" | "bfloat16" => DType::BF16,
            "f8e4m3" | "f8e4m3fn" | "float8e4m3fn" => DType::F8E4M3,
            "f8e5m2" | "float8e5m2" => DType::F8E5M2,
            "i8" | "int8" => DType::I8,
            "u8" | "uint8" => DType::U8,
            "i32" | "int32" => DType::I32,
            "i64" | "int64" => DType::I64,
            "bool" => DType::Bool,
            "f4e2m1" | "fp4" | "float4e2m1" | "float4e2m1fn" => DType::F4E2M1,
            "i4" | "int4" => DType::I4,
            "u4" | "uint4" => DType::U4,
            "f8e8m0" | "e8m0" | "float8e8m0" | "float8e8m0fnu" => DType::F8E8M0,
            _ => return Err(UnknownDType(s.to_owned())),
        })
    }
}

/// An element type with a Rust representation.
///
/// # Safety
/// Implementors must have `size_of::<Self>() * 8 == Self::DTYPE.bits()` and the same memory
/// layout as on the device, so host and device buffers can be copied byte for byte.
pub unsafe trait Element: Copy + Send + Sync + 'static {
    const DTYPE: DType;
}

macro_rules! impl_element {
    ($($t:ty => $d:ident),* $(,)?) => {
        $(unsafe impl Element for $t { const DTYPE: DType = DType::$d; })*
    };
}

impl_element! {
    f32 => F32,
    half::f16 => F16,
    half::bf16 => BF16,
    i8 => I8,
    u8 => U8,
    i32 => I32,
    i64 => I64,
    bool => Bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_roundtrip() {
        for d in DType::ALL {
            assert_eq!(DType::from_code(d.code()), Some(d));
        }
        assert_eq!(DType::from_code(0), None);
        assert_eq!(DType::from_code(DType::ALL.len() as i32 + 1), None);
    }

    #[test]
    fn name_roundtrip() {
        for d in DType::ALL {
            assert_eq!(d.name().parse::<DType>(), Ok(d));
        }
        assert_eq!("bfloat16".parse::<DType>(), Ok(DType::BF16));
        assert_eq!("F8_E4M3".parse::<DType>(), Ok(DType::F8E4M3));
        assert_eq!("float8_e8m0fnu".parse::<DType>(), Ok(DType::F8E8M0));
        assert_eq!("int4".parse::<DType>(), Ok(DType::I4));
        assert!("fp6".parse::<DType>().is_err());
    }

    #[test]
    fn packed_sizes() {
        for d in [DType::F4E2M1, DType::I4, DType::U4] {
            assert!(d.is_packed());
            assert_eq!(d.element_bytes(), None);
            assert_eq!(d.storage_bytes(0), Some(0));
            assert_eq!(d.storage_bytes(1), Some(1)); // rounds up to a whole byte
            assert_eq!(d.storage_bytes(2), Some(1));
            assert_eq!(d.storage_bytes(7), Some(4));
        }
        assert_eq!(DType::BF16.element_bytes(), Some(2));
        assert_eq!(DType::BF16.storage_bytes(3), Some(6));
        assert_eq!(DType::F8E8M0.storage_bytes(3), Some(3));
        assert_eq!(DType::I64.storage_bytes(u64::MAX), None);
    }

    #[test]
    fn element_sizes_match() {
        fn check<T: Element>() {
            assert_eq!(std::mem::size_of::<T>() as u32 * 8, T::DTYPE.bits(), "{}", T::DTYPE);
        }
        check::<f32>();
        check::<half::f16>();
        check::<half::bf16>();
        check::<i8>();
        check::<u8>();
        check::<i32>();
        check::<i64>();
        check::<bool>();
    }

    /// Codes must match `OI_DTYPE_*` in the C ABI header.
    #[test]
    fn codes_match_c_abi_header() {
        let header = include_str!("../../../backends/cuda/include/openinfer/kernel_abi.h");
        let mut seen = 0;
        for line in header.lines() {
            let mut it = line.split_whitespace();
            let (Some("#define"), Some(name), Some(value)) = (it.next(), it.next(), it.next())
            else {
                continue;
            };
            let Some(suffix) = name.strip_prefix("OI_DTYPE_") else { continue };
            if suffix == "INVALID" {
                continue;
            }
            let code: i32 = value.parse().unwrap();
            let d: DType = suffix
                .parse()
                .unwrap_or_else(|_| panic!("{name} in the header has no matching DType"));
            assert_eq!(d.code(), code, "{name}");
            seen += 1;
        }
        assert_eq!(seen, DType::ALL.len(), "header and DType define different numbers of types");
    }
}
