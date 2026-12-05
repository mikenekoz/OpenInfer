//! Kernel loader tests.
//!
//! - With a tiny CPU kernel package (tests/fixtures/test_ops.c, built here with the system C
//!   compiler): loading, error paths, attrs packing, init / workspace / destroy. Kernels run on
//!   host memory, so these tests pass with or without the `cuda` feature.
//! - With the `cuda` feature: the Qwen3.5 kernel package end to end, if it has been built
//!   (`scripts/remote.sh kernels`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use openinfer_api::dtype::DType;
use openinfer_api::memory::{HostRegion, MemTag};
use openinfer_api::ops::{AttrScalar::*, AttrSchema, AttrType, AttrValue, OpDecl, TensorDesc};
use openinfer_core::device::{HostArena, Stream};
use openinfer_core::ops::{OpError, OpRegistry};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// Build a variant of the fixture package once per test process.
fn fixture(variant: &str) -> PathBuf {
    static BUILT: Mutex<Option<HashMap<String, PathBuf>>> = Mutex::new(None);
    let mut built = BUILT.lock().unwrap();
    let built = built.get_or_insert_with(HashMap::new);
    if let Some(p) = built.get(variant) {
        return p.clone();
    }
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("test_ops_{variant}_{}.so", std::process::id()));
    let mut cmd = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cmd.args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&out)
        .arg(format!("{ROOT}/crates/openinfer-core/tests/fixtures/test_ops.c"))
        .arg(format!("-I{ROOT}/backends/cuda/include"));
    if variant != "ok" {
        cmd.arg(format!("-D{variant}"));
    }
    let status = cmd.status().expect("failed to run the C compiler");
    assert!(status.success(), "failed to build the fixture package");
    built.insert(variant.to_owned(), out.clone());
    out
}

fn decl(package: &Path, name: &str, inputs: &[DType], outputs: &[DType], attrs: AttrSchema) -> OpDecl {
    OpDecl {
        name: name.into(),
        package: package.into(),
        inputs: inputs.into(),
        outputs: outputs.into(),
        attrs,
    }
}

fn add_decl(package: &Path) -> OpDecl {
    decl(package, "add_f32", &[DType::F32, DType::F32], &[DType::F32], AttrSchema::empty())
}

fn affine_schema() -> AttrSchema {
    AttrSchema::new([
        ("use_bias", AttrType::Scalar(Bool)),
        ("scale", AttrType::Scalar(F64)),
        ("offsets", AttrType::Array(I32, 3)),
        ("bias", AttrType::Scalar(F32)),
    ])
    .unwrap()
}

/// An f32 tensor in pinned host memory.
fn host_f32(arena: &Arc<HostArena>, values: &[f32]) -> (HostRegion, TensorDesc) {
    let r = arena.carve(values.len() as u64 * 4, MemTag::Staging).unwrap();
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), r.as_ptr().cast(), values.len());
        let t = TensorDesc::from_raw(r.as_ptr() as u64, &[values.len() as i64], DType::F32).unwrap();
        (r, t)
    }
}

fn read_f32(r: &HostRegion, n: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(r.as_ptr().cast::<f32>(), n).to_vec() }
}

fn no_attrs() -> Vec<(&'static str, AttrValue)> {
    Vec::new()
}

#[test]
fn layouts_match_the_c_compiler() {
    let lib = unsafe { libloading::Library::new(fixture("ok")) }.unwrap();
    unsafe {
        let tensor = lib.get::<unsafe extern "C" fn() -> usize>(b"fixture_sizeof_tensor\0").unwrap();
        let affine = lib.get::<unsafe extern "C" fn() -> usize>(b"fixture_sizeof_affine_attrs\0").unwrap();
        assert_eq!(tensor(), std::mem::size_of::<TensorDesc>());
        assert_eq!(affine(), affine_schema().size());
    }
}

#[test]
fn register_and_launch() {
    let pkg = fixture("ok");
    let mut reg = OpRegistry::new();
    let add = reg.register(add_decl(&pkg)).unwrap();
    // the same declaration again resolves to the same definition
    assert!(Arc::ptr_eq(&add, &reg.register(add_decl(&pkg)).unwrap()));
    assert_eq!(reg.len(), 1);
    assert!(reg.get(&pkg, "add_f32").is_some());

    let host = HostArena::reserve(1 << 16).unwrap();
    let (_a, ta) = host_f32(&host, &[1.0, 2.0, 3.0]);
    let (_b, tb) = host_f32(&host, &[10.0, 20.0, 30.0]);
    let (c, tc) = host_f32(&host, &[0.0; 3]);
    add.check(&[ta, tb], &[tc]).unwrap();

    let op = add.instantiate(0, no_attrs()).unwrap();
    assert_eq!(op.workspace_bytes(&[ta, tb]), 0);
    let stream = Stream::new(0).unwrap();
    unsafe { op.launch(&[ta, tb], &mut [tc], None, &stream).unwrap() };
    stream.synchronize().unwrap();
    assert_eq!(read_f32(&c, 3), [11.0, 22.0, 33.0]);
}

#[test]
fn attrs_reach_the_kernel() {
    let pkg = fixture("ok");
    let mut reg = OpRegistry::new();
    let affine = reg.register(decl(&pkg, "affine_f32", &[DType::F32], &[DType::F32], affine_schema())).unwrap();
    let op = affine
        .instantiate(
            0,
            [
                ("use_bias", true.into()),
                ("scale", 2.into()),
                ("offsets", vec![100, 200, 300].into()),
                ("bias", 0.5.into()),
            ],
        )
        .unwrap();

    let host = HostArena::reserve(1 << 16).unwrap();
    let (_x, tx) = host_f32(&host, &[1.0, 2.0, 3.0, 4.0]);
    let (y, ty) = host_f32(&host, &[0.0; 4]);
    let stream = Stream::new(0).unwrap();
    unsafe { op.launch(&[tx], &mut [ty], None, &stream).unwrap() };
    assert_eq!(read_f32(&y, 4), [102.5, 204.5, 306.5, 108.5]);

    // missing attrs are reported before the kernel ever runs
    let err = affine.instantiate(0, [("scale", AttrValue::from(1.0))]).unwrap_err();
    assert!(matches!(err, OpError::Attr { .. }), "{err}");
}

#[test]
fn init_workspace_destroy() {
    let pkg = fixture("ok");
    let lib = unsafe { libloading::Library::new(&pkg) }.unwrap();
    let destroyed = unsafe { *lib.get::<unsafe extern "C" fn() -> i32>(b"fixture_destroyed_count\0").unwrap() };

    let mut reg = OpRegistry::new();
    let schema = AttrSchema::new([("start", AttrType::Scalar(I32))]).unwrap();
    let counter = reg.register(decl(&pkg, "counter_i32", &[DType::F32], &[DType::I32], schema)).unwrap();
    let op = counter.instantiate(0, [("start", 41.into())]).unwrap();

    let host = HostArena::reserve(1 << 16).unwrap();
    let (_x, tx) = host_f32(&host, &[0.0; 10]);
    assert_eq!(op.workspace_bytes(&[tx]), 40);

    let out = host.carve(4, MemTag::Staging).unwrap();
    let mut tout = [unsafe { TensorDesc::from_raw(out.as_ptr() as u64, &[1], DType::I32) }.unwrap()];
    let stream = Stream::new(0).unwrap();
    let read = || unsafe { *out.as_ptr().cast::<i32>() };
    unsafe { op.launch(&[tx], &mut tout, None, &stream).unwrap() };
    assert_eq!(read(), 41);
    unsafe { op.launch(&[tx], &mut tout, None, &stream).unwrap() };
    assert_eq!(read(), 42);

    let before = unsafe { destroyed() };
    drop(op);
    assert_eq!(unsafe { destroyed() }, before + 1);
}

#[test]
fn dtype_and_arity_are_checked() {
    let pkg = fixture("ok");
    let mut reg = OpRegistry::new();
    let add = reg.register(add_decl(&pkg)).unwrap();
    let host = HostArena::reserve(1 << 16).unwrap();
    let (_a, ta) = host_f32(&host, &[1.0]);
    let r = host.carve(16, MemTag::Staging).unwrap();
    let ti = unsafe { TensorDesc::from_raw(r.as_ptr() as u64, &[1], DType::I32) }.unwrap();

    let err = add.check(&[ta, ti], &[ta]).unwrap_err();
    assert!(matches!(err, OpError::DType { index: 1, expected: DType::F32, got: DType::I32, .. }), "{err}");
    let err = add.check(&[ta], &[ta]).unwrap_err();
    assert!(matches!(err, OpError::Arity { what: "input", expected: 2, got: 1, .. }), "{err}");

    let op = add.instantiate(0, no_attrs()).unwrap();
    let stream = Stream::new(0).unwrap();
    let err = unsafe { op.launch(&[ta], &mut [ta], None, &stream) }.unwrap_err();
    assert!(matches!(err, OpError::Arity { .. }), "{err}");
    // the kernel's own guard rejects the wrong dtype and the code comes back as an error
    let err = unsafe { op.launch(&[ta, ti], &mut [ta], None, &stream) }.unwrap_err();
    assert!(matches!(err, OpError::Launch { code: 1, .. }), "{err}");
}

#[test]
fn resolution_errors() {
    let pkg = fixture("ok");
    let mut reg = OpRegistry::new();

    let err = reg.register(decl(&pkg, "mul_f32", &[], &[], AttrSchema::empty())).unwrap_err();
    match &err {
        OpError::NotFound { available, .. } => assert_eq!(available, "add_f32, affine_f32, counter_i32"),
        _ => panic!("{err}"),
    }

    reg.register(add_decl(&pkg)).unwrap();
    let mut other = add_decl(&pkg);
    other.inputs = vec![DType::F16, DType::F16];
    assert!(matches!(reg.register(other), Err(OpError::ConflictingDecl { .. })));

    let missing = decl(Path::new("/nonexistent/libx.so"), "x", &[], &[], AttrSchema::empty());
    assert!(matches!(reg.register(missing), Err(OpError::Load { .. })));
}

#[test]
fn malformed_packages_are_rejected() {
    let mut reg = OpRegistry::new();
    let err = reg.register(add_decl(&fixture("BAD_VERSION"))).unwrap_err();
    assert!(matches!(err, OpError::AbiVersion { found: 999, expected: 1, .. }), "{err}");
    let err = reg.register(add_decl(&fixture("DUP_NAME"))).unwrap_err();
    assert!(matches!(err, OpError::BadPackage { .. }) && err.to_string().contains("twice"), "{err}");
    let err = reg.register(add_decl(&fixture("NULL_RUN"))).unwrap_err();
    assert!(matches!(err, OpError::BadPackage { .. }) && err.to_string().contains("no run"), "{err}");
}

/// The Qwen3.5 kernel package on a real GPU: rmsnorm then argmax, through the Rust loader.
#[cfg(feature = "cuda")]
#[test]
fn qwen35_kernels_on_gpu() {
    use half::bf16;
    use openinfer_core::device::{backend, DeviceArena};

    let pkg = PathBuf::from(format!("{ROOT}/models/qwen3_5/kernels/build/libqwen35_kernels.so"));
    if !pkg.exists() {
        eprintln!("skipped: {} not built (run scripts/remote.sh kernels)", pkg.display());
        return;
    }
    let mut reg = OpRegistry::new();
    let rms_attrs = AttrSchema::new([("eps", AttrType::Scalar(F32)), ("weight_offset_one", AttrType::Scalar(I32))]).unwrap();
    let rmsnorm = reg.register(decl(&pkg, "rmsnorm_bf16", &[DType::BF16, DType::BF16], &[DType::BF16], rms_attrs)).unwrap();
    let argmax = reg.register(decl(&pkg, "argmax_bf16", &[DType::BF16], &[DType::I32], AttrSchema::empty())).unwrap();

    let (rows, h) = (4usize, 2560usize);
    let x: Vec<bf16> = (0..rows * h).map(|i| bf16::from_f32(((i * 7919) % 1000) as f32 / 500.0 - 1.0)).collect();
    let w: Vec<bf16> = (0..h).map(|i| bf16::from_f32((i % 13) as f32 / 26.0 - 0.25)).collect();

    let dev = DeviceArena::with_capacity(0, 16 << 20).unwrap();
    let host = HostArena::reserve(1 << 20).unwrap();
    let upload = |data: &[bf16], shape: &[i64]| {
        let bytes = data.len() as u64 * 2;
        let d = dev.carve(bytes, MemTag::Activations).unwrap();
        let h = host.carve(bytes, MemTag::Staging).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), h.as_ptr().cast(), data.len());
            backend::memcpy(d.ptr(), h.as_ptr() as u64, bytes).unwrap();
        }
        let t = TensorDesc::on_device(&d, 0, shape, DType::BF16).unwrap();
        (d, t)
    };
    let (_dx, tx) = upload(&x, &[rows as i64, h as i64]);
    let (_dw, tw) = upload(&w, &[h as i64]);
    let dy = dev.carve((rows * h * 2) as u64, MemTag::Activations).unwrap();
    let ty = TensorDesc::on_device(&dy, 0, &[rows as i64, h as i64], DType::BF16).unwrap();
    let di = dev.carve((rows * 4) as u64, MemTag::Activations).unwrap();
    let ti = TensorDesc::on_device(&di, 0, &[rows as i64], DType::I32).unwrap();

    rmsnorm.check(&[tx, tw], &[ty]).unwrap();
    argmax.check(&[ty], &[ti]).unwrap();
    let norm = rmsnorm.instantiate(0, [("eps", AttrValue::from(1e-6)), ("weight_offset_one", 1.into())]).unwrap();
    let amax = argmax.instantiate(0, no_attrs()).unwrap();

    let stream = Stream::new(0).unwrap();
    unsafe {
        norm.launch(&[tx, tw], &mut [ty], None, &stream).unwrap();
        amax.launch(&[ty], &mut [ti], None, &stream).unwrap();
    }
    stream.synchronize().unwrap();

    let out = host.carve((rows * h * 2 + rows * 4) as u64, MemTag::Staging).unwrap();
    let (y, ids) = unsafe {
        backend::memcpy(out.as_ptr() as u64, dy.ptr(), (rows * h * 2) as u64).unwrap();
        backend::memcpy(out.as_ptr().add(rows * h * 2) as u64, di.ptr(), (rows * 4) as u64).unwrap();
        (
            std::slice::from_raw_parts(out.as_ptr().cast::<bf16>(), rows * h).to_vec(),
            std::slice::from_raw_parts(out.as_ptr().add(rows * h * 2).cast::<i32>(), rows).to_vec(),
        )
    };

    for r in 0..rows {
        let xr = &x[r * h..(r + 1) * h];
        let ms = xr.iter().map(|v| (v.to_f32() as f64).powi(2)).sum::<f64>() / h as f64;
        let inv = 1.0 / (ms as f32 + 1e-6).sqrt();
        for i in 0..h {
            let want = xr[i].to_f32() * inv * (w[i].to_f32() + 1.0);
            let got = y[r * h + i].to_f32();
            assert!((got - want).abs() <= 1.6e-2 * (1.0 + want.abs()), "row {r} col {i}: {got} vs {want}");
        }
        let yr = &y[r * h..(r + 1) * h];
        let best = (0..h).fold(0, |b, i| if yr[i].to_f32() > yr[b].to_f32() { i } else { b });
        assert_eq!(ids[r] as usize, best, "argmax of row {r}");
    }
}
