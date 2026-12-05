//! Kernel attrs: the layout is declared on the Python side, values are packed here.
//!
//! A schema is an ordered list of fields. It is laid out like the equivalent C struct: each
//! field at the next offset aligned to its own alignment, the total size rounded up to the
//! largest alignment. The kernel author writes the matching struct in C++.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::fmt;

/// Scalar field types and their C equivalents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrScalar {
    /// `int32_t`
    I32,
    /// `int64_t`
    I64,
    /// `uint32_t`
    U32,
    /// `float`
    F32,
    /// `double`
    F64,
    /// `bool` (1 byte)
    Bool,
}

impl AttrScalar {
    pub const fn size(self) -> usize {
        match self {
            AttrScalar::Bool => 1,
            AttrScalar::I32 | AttrScalar::U32 | AttrScalar::F32 => 4,
            AttrScalar::I64 | AttrScalar::F64 => 8,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            AttrScalar::I32 => "i32",
            AttrScalar::I64 => "i64",
            AttrScalar::U32 => "u32",
            AttrScalar::F32 => "f32",
            AttrScalar::F64 => "f64",
            AttrScalar::Bool => "bool",
        }
    }
}

/// A field type: a scalar or a fixed-length array of scalars (`T name[N]` in C).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrType {
    Scalar(AttrScalar),
    Array(AttrScalar, usize),
}

impl AttrType {
    fn elem(self) -> AttrScalar {
        match self {
            AttrType::Scalar(s) | AttrType::Array(s, _) => s,
        }
    }

    pub fn size(self) -> usize {
        match self {
            AttrType::Scalar(s) => s.size(),
            AttrType::Array(s, n) => s.size() * n,
        }
    }

    pub fn align(self) -> usize {
        self.elem().size()
    }
}

impl fmt::Display for AttrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AttrType::Scalar(s) => f.write_str(s.name()),
            AttrType::Array(s, n) => write!(f, "{}[{n}]", s.name()),
        }
    }
}

/// A value as it arrives from Python: loosely typed, checked and converted when packed.
#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    List(Vec<AttrValue>),
}

macro_rules! impl_from {
    ($($t:ty => $v:ident as $as:ty),*) => {
        $(impl From<$t> for AttrValue { fn from(x: $t) -> Self { AttrValue::$v(x as $as) } })*
    };
}
impl_from!(i32 => Int as i64, i64 => Int as i64, u32 => Int as i64, f32 => Float as f64, f64 => Float as f64);

impl From<bool> for AttrValue {
    fn from(x: bool) -> Self {
        AttrValue::Bool(x)
    }
}

impl<T: Into<AttrValue>> From<Vec<T>> for AttrValue {
    fn from(v: Vec<T>) -> Self {
        AttrValue::List(v.into_iter().map(Into::into).collect())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AttrError {
    #[error("attrs field {0:?} is declared twice")]
    DuplicateField(String),
    #[error("attrs field {0:?} has no value")]
    Missing(String),
    #[error("attrs value {0:?} matches no declared field")]
    Unknown(String),
    #[error("attrs field {field:?} expects {expected}, got {got}")]
    TypeMismatch { field: String, expected: String, got: String },
    #[error("attrs field {field:?}: value {value} does not fit in {ty}")]
    OutOfRange { field: String, value: String, ty: &'static str },
}

/// The layout of one kernel's attrs struct.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct AttrSchema {
    fields: Vec<(String, AttrType)>,
    offsets: Vec<usize>,
    size: usize,
}

impl AttrSchema {
    /// Fields in declaration order (= C struct member order).
    pub fn new<S: Into<String>>(fields: impl IntoIterator<Item = (S, AttrType)>) -> Result<Self, AttrError> {
        let fields: Vec<(String, AttrType)> = fields.into_iter().map(|(n, t)| (n.into(), t)).collect();
        let mut offsets = Vec::with_capacity(fields.len());
        let (mut cursor, mut max_align) = (0usize, 1usize);
        for (i, (name, ty)) in fields.iter().enumerate() {
            if fields[..i].iter().any(|(n, _)| n == name) {
                return Err(AttrError::DuplicateField(name.clone()));
            }
            cursor = cursor.next_multiple_of(ty.align());
            offsets.push(cursor);
            cursor += ty.size();
            max_align = max_align.max(ty.align());
        }
        let size = cursor.next_multiple_of(max_align);
        Ok(Self { fields, offsets, size })
    }

    /// No attrs: kernels receive a null pointer and length 0.
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn fields(&self) -> impl Iterator<Item = (&str, AttrType)> {
        self.fields.iter().map(|(n, t)| (n.as_str(), *t))
    }

    /// `sizeof` of the equivalent C struct.
    pub fn size(&self) -> usize {
        self.size
    }

    /// `offsetof` of a field.
    pub fn offset_of(&self, field: &str) -> Option<usize> {
        self.fields.iter().position(|(n, _)| n == field).map(|i| self.offsets[i])
    }

    /// Pack values into the C layout. Every declared field needs a value; padding is zero.
    pub fn pack<K: AsRef<str>>(&self, values: impl IntoIterator<Item = (K, AttrValue)>) -> Result<AttrBytes, AttrError> {
        let mut values: BTreeMap<String, AttrValue> =
            values.into_iter().map(|(k, v)| (k.as_ref().to_owned(), v)).collect();
        let mut out = AttrBytes::zeroed(self.size);
        for ((name, ty), &offset) in self.fields.iter().zip(&self.offsets) {
            let value = values.remove(name).ok_or_else(|| AttrError::Missing(name.clone()))?;
            let dst = &mut out.as_mut_bytes()[offset..offset + ty.size()];
            match *ty {
                AttrType::Scalar(s) => write_scalar(name, s, &value, dst)?,
                AttrType::Array(s, n) => {
                    let items = match &value {
                        AttrValue::List(items) if items.len() == n => items,
                        other => return Err(mismatch(name, &ty.to_string(), other)),
                    };
                    for (item, chunk) in items.iter().zip(dst.chunks_exact_mut(s.size())) {
                        write_scalar(name, s, item, chunk)?;
                    }
                }
            }
        }
        if let Some(name) = values.into_keys().next() {
            return Err(AttrError::Unknown(name));
        }
        Ok(out)
    }
}

fn describe(v: &AttrValue) -> String {
    match v {
        AttrValue::Int(_) => "an integer".into(),
        AttrValue::Float(_) => "a float".into(),
        AttrValue::Bool(_) => "a bool".into(),
        AttrValue::List(items) => format!("a list of {}", items.len()),
    }
}

fn mismatch(field: &str, expected: &str, got: &AttrValue) -> AttrError {
    AttrError::TypeMismatch { field: field.to_owned(), expected: expected.to_owned(), got: describe(got) }
}

fn write_scalar(field: &str, ty: AttrScalar, value: &AttrValue, dst: &mut [u8]) -> Result<(), AttrError> {
    let out_of_range = |v: &dyn fmt::Display| AttrError::OutOfRange {
        field: field.to_owned(),
        value: v.to_string(),
        ty: ty.name(),
    };
    match (ty, value) {
        (AttrScalar::I32, &AttrValue::Int(v)) => {
            dst.copy_from_slice(&i32::try_from(v).map_err(|_| out_of_range(&v))?.to_ne_bytes())
        }
        (AttrScalar::U32, &AttrValue::Int(v)) => {
            dst.copy_from_slice(&u32::try_from(v).map_err(|_| out_of_range(&v))?.to_ne_bytes())
        }
        (AttrScalar::I64, &AttrValue::Int(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        // integers are accepted for float fields, as in Python
        (AttrScalar::F32, &AttrValue::Float(v)) => {
            let x = v as f32;
            if v.is_finite() && x.is_infinite() {
                return Err(out_of_range(&v));
            }
            dst.copy_from_slice(&x.to_ne_bytes())
        }
        (AttrScalar::F32, &AttrValue::Int(v)) => dst.copy_from_slice(&(v as f32).to_ne_bytes()),
        (AttrScalar::F64, &AttrValue::Float(v)) => dst.copy_from_slice(&v.to_ne_bytes()),
        (AttrScalar::F64, &AttrValue::Int(v)) => dst.copy_from_slice(&(v as f64).to_ne_bytes()),
        (AttrScalar::Bool, &AttrValue::Bool(v)) => dst[0] = v as u8,
        (_, other) => return Err(mismatch(field, ty.name(), other)),
    }
    Ok(())
}

/// Packed attrs, stored 8-byte aligned so kernels can read them through a struct pointer.
#[derive(Clone, PartialEq, Eq)]
pub struct AttrBytes {
    words: Vec<u64>,
    len: usize,
}

impl AttrBytes {
    fn zeroed(len: usize) -> Self {
        Self { words: vec![0; len.div_ceil(8)], len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Pointer for the C ABI; null when there are no attrs.
    pub fn as_ptr(&self) -> *const c_void {
        if self.len == 0 {
            std::ptr::null()
        } else {
            self.words.as_ptr().cast()
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: words holds at least len initialized bytes
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }

    fn as_mut_bytes(&mut self) -> &mut [u8] {
        // SAFETY: as above, uniquely borrowed
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.len) }
    }
}

impl fmt::Debug for AttrBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AttrBytes({:02x?})", self.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use AttrScalar::*;
    use AttrType::{Array, Scalar};

    #[test]
    fn c_layout() {
        // struct { bool a; double b; int32_t c[3]; float d; bool e; }
        let s = AttrSchema::new([
            ("a", Scalar(Bool)),
            ("b", Scalar(F64)),
            ("c", Array(I32, 3)),
            ("d", Scalar(F32)),
            ("e", Scalar(Bool)),
        ])
        .unwrap();
        assert_eq!(s.offset_of("a"), Some(0));
        assert_eq!(s.offset_of("b"), Some(8));
        assert_eq!(s.offset_of("c"), Some(16));
        assert_eq!(s.offset_of("d"), Some(28));
        assert_eq!(s.offset_of("e"), Some(32));
        assert_eq!(s.size(), 40);
        assert_eq!(AttrSchema::new([("x", Scalar(Bool))]).unwrap().size(), 1);
        assert_eq!(AttrSchema::empty().size(), 0);
    }

    #[test]
    fn pack_rmsnorm() {
        let s = AttrSchema::new([("eps", Scalar(F32)), ("weight_offset_one", Scalar(I32))]).unwrap();
        let b = s.pack([("weight_offset_one", 1.into()), ("eps", 1e-6f32.into())]).unwrap();
        assert_eq!(b.len(), 8);
        assert_eq!(b.as_ptr() as usize % 8, 0);
        assert_eq!(&b.as_bytes()[..4], &1e-6f32.to_ne_bytes());
        assert_eq!(&b.as_bytes()[4..], &1i32.to_ne_bytes());
    }

    #[test]
    fn pack_arrays_and_conversions() {
        let s = AttrSchema::new([("sections", Array(I32, 3)), ("theta", Scalar(F64)), ("on", Scalar(Bool))]).unwrap();
        let b = s
            .pack([("sections", vec![11, 11, 10].into()), ("theta", 10_000_000.into()), ("on", true.into())])
            .unwrap();
        let bytes = b.as_bytes();
        assert_eq!(&bytes[0..4], &11i32.to_ne_bytes());
        assert_eq!(&bytes[8..12], &10i32.to_ne_bytes());
        assert_eq!(&bytes[16..24], &1e7f64.to_ne_bytes()); // int accepted for a float field
        assert_eq!(bytes[24], 1);
        assert!(AttrSchema::empty().pack(Vec::<(&str, AttrValue)>::new()).unwrap().as_ptr().is_null());
    }

    #[test]
    fn pack_errors() {
        let s = AttrSchema::new([("n", Scalar(I32)), ("v", Array(F32, 2))]).unwrap();
        let ok_v = || ("v", AttrValue::from(vec![1.0f32, 2.0]));
        assert_eq!(s.pack([ok_v()]), Err(AttrError::Missing("n".into())));
        assert_eq!(s.pack([("n", 1.into()), ok_v(), ("m", 2.into())]), Err(AttrError::Unknown("m".into())));
        assert!(matches!(s.pack([("n", (1i64 << 40).into()), ok_v()]), Err(AttrError::OutOfRange { .. })));
        assert!(matches!(s.pack([("n", 1.5.into()), ok_v()]), Err(AttrError::TypeMismatch { .. })));
        assert!(matches!(s.pack([("n", 1.into()), ("v", vec![1.0f32].into())]), Err(AttrError::TypeMismatch { .. })));
        let f = AttrSchema::new([("x", Scalar(F32))]).unwrap();
        assert!(matches!(f.pack([("x", 1e300.into())]), Err(AttrError::OutOfRange { .. })));
        let u = AttrSchema::new([("x", Scalar(U32))]).unwrap();
        assert!(matches!(u.pack([("x", (-1).into())]), Err(AttrError::OutOfRange { .. })));
        assert_eq!(
            AttrSchema::new([("x", Scalar(I32)), ("x", Scalar(F32))]),
            Err(AttrError::DuplicateField("x".into()))
        );
    }
}
