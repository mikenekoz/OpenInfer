//! The GPU test harness shared by the kernel tests: compile ops from examples/qwen3_5/kernel,
//! upload and download data, launch, compare with CPU references.

use std::path::PathBuf;
use std::sync::Arc;

use half::{bf16, f16};
use openinfer_api::dtype::DType;
use openinfer_api::memory::{DeviceRegion, MemTag};
use openinfer_api::ops::{AttrSchema, AttrValue, OpDecl, TensorDesc};
use openinfer_core::device::{backend, DeviceArena, HostArena, Stream};
use openinfer_core::ops::{Compiler, OpDef, OpRegistry};

pub const KERNELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/qwen3_5/kernel");

/// A float element type under test.
pub trait Float: Copy {
    const DTYPE: DType;
    const TOL: f32;
    fn from_f32(x: f32) -> Self;
    fn to_f32(self) -> f32;
}

impl Float for f32 {
    const DTYPE: DType = DType::F32;
    const TOL: f32 = 1e-5;
    fn from_f32(x: f32) -> Self {
        x
    }
    fn to_f32(self) -> f32 {
        self
    }
}

impl Float for f16 {
    const DTYPE: DType = DType::F16;
    const TOL: f32 = 2e-3;
    fn from_f32(x: f32) -> Self {
        f16::from_f32(x)
    }
    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }
}

impl Float for bf16 {
    const DTYPE: DType = DType::BF16;
    const TOL: f32 = 1.6e-2;
    fn from_f32(x: f32) -> Self {
        bf16::from_f32(x)
    }
    fn to_f32(self) -> f32 {
        bf16::to_f32(self)
    }
}

pub struct Gpu {
    pub compiler: Compiler,
    pub reg: OpRegistry,
    pub dev: Arc<DeviceArena>,
    pub host: Arc<HostArena>,
    pub stream: Stream,
}

impl Gpu {
    pub fn new() -> Self {
        let cache = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("op-cache");
        Self {
            compiler: Compiler::detect().unwrap().with_cache_dir(cache),
            reg: OpRegistry::new(),
            dev: DeviceArena::with_capacity(0, 256 << 20).unwrap(),
            host: HostArena::reserve(256 << 20).unwrap(),
            stream: Stream::new(0).unwrap(),
        }
    }

    pub fn op(&mut self, file: &str, name: &str, inputs: &[DType], outputs: &[DType], attrs: AttrSchema) -> Arc<OpDef> {
        self.op_linked(file, name, inputs, outputs, attrs, &[])
    }

    pub fn op_linked(
        &mut self,
        file: &str,
        name: &str,
        inputs: &[DType],
        outputs: &[DType],
        attrs: AttrSchema,
        link: &[&str],
    ) -> Arc<OpDef> {
        let decl = OpDecl {
            name: name.into(),
            source: PathBuf::from(format!("{KERNELS}/{file}")),
            inputs: inputs.into(),
            outputs: outputs.into(),
            attrs,
            inplace: vec![],
            link: link.iter().map(|s| s.to_string()).collect(),
        };
        self.reg.register(decl, &self.compiler).unwrap()
    }

    pub fn upload_bytes(&self, bytes: &[u8], shape: &[i64], dtype: DType) -> (DeviceRegion, TensorDesc) {
        let d = self.dev.carve(bytes.len().max(1) as u64, MemTag::Activations).unwrap();
        let h = self.host.carve(bytes.len().max(1) as u64, MemTag::Staging).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), h.as_ptr(), bytes.len());
            backend::memcpy(d.ptr(), h.as_ptr() as u64, bytes.len() as u64).unwrap();
        }
        let t = TensorDesc::on_device(&d, 0, shape, dtype).unwrap();
        (d, t)
    }

    pub fn upload_i32(&self, values: &[i32], shape: &[i64]) -> (DeviceRegion, TensorDesc) {
        let bytes: Vec<u8> = values.iter().flat_map(|i| i.to_ne_bytes()).collect();
        self.upload_bytes(&bytes, shape, DType::I32)
    }

    pub fn upload<T: Float>(&self, values: &[f32], shape: &[i64]) -> (DeviceRegion, TensorDesc) {
        let v: Vec<T> = values.iter().map(|&x| T::from_f32(x)).collect();
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v.as_slice())) };
        self.upload_bytes(bytes, shape, T::DTYPE)
    }

    pub fn empty(&self, shape: &[i64], dtype: DType) -> (DeviceRegion, TensorDesc) {
        let n: i64 = shape.iter().product();
        let d = self.dev.carve(dtype.storage_bytes(n as u64).unwrap().max(1), MemTag::Activations).unwrap();
        let t = TensorDesc::on_device(&d, 0, shape, dtype).unwrap();
        (d, t)
    }

    pub fn download<T: Copy>(&self, d: &DeviceRegion, n: usize) -> Vec<T> {
        let bytes = (n * std::mem::size_of::<T>()) as u64;
        let h = self.host.carve(bytes.max(1), MemTag::Staging).unwrap();
        unsafe {
            backend::memcpy(h.as_ptr() as u64, d.ptr(), bytes).unwrap();
            std::slice::from_raw_parts(h.as_ptr().cast::<T>(), n).to_vec()
        }
    }

    pub fn run<K: AsRef<str>>(
        &self,
        op: &Arc<OpDef>,
        attrs: impl IntoIterator<Item = (K, AttrValue)>,
        inputs: &[TensorDesc],
        outputs: &[TensorDesc],
    ) {
        op.check(inputs, outputs).unwrap();
        let inst = op.instantiate(0, attrs).unwrap();
        let mut outputs = outputs.to_vec();
        unsafe { inst.launch(inputs, &mut outputs, None, &self.stream).unwrap() };
        self.stream.synchronize().unwrap();
    }
}

/// Deterministic values in [-2, 2), rounded to T so the reference sees what the kernel sees.
pub fn values<T: Float>(n: usize, seed: u64) -> Vec<f32> {
    values_in::<T>(n, seed, -2.0, 2.0)
}

/// Deterministic values in [lo, hi), rounded to T.
pub fn values_in<T: Float>(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            T::from_f32(lo + u * (hi - lo)).to_f32()
        })
        .collect()
}

pub fn assert_close<T: Float>(what: &str, got: &[T], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g.to_f32() - w).abs() / (1.0 + w.abs());
        assert!(err <= T::TOL, "{what} ({}): element {i}: got {} want {w}", T::DTYPE, g.to_f32());
    }
}

pub fn no_attrs() -> Vec<(&'static str, AttrValue)> {
    Vec::new()
}
