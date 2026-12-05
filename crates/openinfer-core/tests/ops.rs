//! Op loader and registry tests with tiny CPU ops (tests/fixtures/ops/*.c, one op per file,
//! built here with the system C compiler): loading, error paths, attrs packing, init /
//! workspace / destroy. Ops run on host memory, so these tests pass with or without the
//! `cuda` feature. Compiling real CUDA ops with nvcc is tested in example_kernels.rs.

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

fn source(op: &str) -> PathBuf {
    PathBuf::from(format!("{ROOT}/crates/openinfer-core/tests/fixtures/ops/{op}.c"))
}

/// Build a fixture op (with optional -D defines) once per test process.
fn fixture(op: &str, define: Option<&str>) -> PathBuf {
    static BUILT: Mutex<Option<HashMap<String, PathBuf>>> = Mutex::new(None);
    let key = format!("{op}_{}", define.unwrap_or("ok"));
    let mut built = BUILT.lock().unwrap();
    let built = built.get_or_insert_with(HashMap::new);
    if let Some(p) = built.get(&key) {
        return p.clone();
    }
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("fixture_{key}_{}.so", std::process::id()));
    let mut cmd = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    cmd.args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&out)
        .arg(source(op))
        .arg(format!("-I{ROOT}/backends/cuda/include"));
    if let Some(d) = define {
        cmd.arg(format!("-D{d}"));
    }
    let status = cmd.status().expect("failed to run the C compiler");
    assert!(status.success(), "failed to build fixture {key}");
    built.insert(key, out.clone());
    out
}

fn decl(op: &str, name: &str, inputs: &[DType], outputs: &[DType], attrs: AttrSchema) -> OpDecl {
    OpDecl { name: name.into(), source: source(op), inputs: inputs.into(), outputs: outputs.into(), attrs, inplace: vec![] }
}

fn add_decl() -> OpDecl {
    decl("add", "add_f32", &[DType::F32, DType::F32], &[DType::F32], AttrSchema::empty())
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
    let add = unsafe { libloading::Library::new(fixture("add", None)) }.unwrap();
    let affine = unsafe { libloading::Library::new(fixture("affine", None)) }.unwrap();
    unsafe {
        let tensor = add.get::<unsafe extern "C" fn() -> usize>(b"fixture_sizeof_tensor\0").unwrap();
        let affine = affine.get::<unsafe extern "C" fn() -> usize>(b"fixture_sizeof_affine_attrs\0").unwrap();
        assert_eq!(tensor(), std::mem::size_of::<TensorDesc>());
        assert_eq!(affine(), affine_schema().size());
    }
}

#[test]
fn register_and_launch() {
    let lib = fixture("add", None);
    let mut reg = OpRegistry::new();
    let add = reg.register_library(add_decl(), &lib).unwrap();
    // the same declaration again resolves to the same definition
    assert!(Arc::ptr_eq(&add, &reg.register_library(add_decl(), &lib).unwrap()));
    assert_eq!(reg.len(), 1);
    assert_eq!(add.library(), lib.canonicalize().unwrap());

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
    let mut reg = OpRegistry::new();
    let affine = reg
        .register_library(decl("affine", "affine_f32", &[DType::F32], &[DType::F32], affine_schema()), &fixture("affine", None))
        .unwrap();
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
    let path = fixture("counter", None);
    let lib = unsafe { libloading::Library::new(&path) }.unwrap();
    let destroyed = unsafe { *lib.get::<unsafe extern "C" fn() -> i32>(b"fixture_destroyed_count\0").unwrap() };

    let mut reg = OpRegistry::new();
    let schema = AttrSchema::new([("start", AttrType::Scalar(I32))]).unwrap();
    let counter = reg.register_library(decl("counter", "counter_i32", &[DType::F32], &[DType::I32], schema), &path).unwrap();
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
    let mut reg = OpRegistry::new();
    let add = reg.register_library(add_decl(), &fixture("add", None)).unwrap();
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
fn every_op_keeps_its_own_functions() {
    // add and affine both export oi_run; each op must call its own
    let mut reg = OpRegistry::new();
    let add = reg.register_library(add_decl(), &fixture("add", None)).unwrap();
    let affine = reg
        .register_library(decl("affine", "affine_f32", &[DType::F32], &[DType::F32], affine_schema()), &fixture("affine", None))
        .unwrap();
    let host = HostArena::reserve(1 << 16).unwrap();
    let (_a, ta) = host_f32(&host, &[1.0, 2.0, 3.0]);
    let (y, ty) = host_f32(&host, &[0.0; 3]);
    let stream = Stream::new(0).unwrap();
    let add = add.instantiate(0, no_attrs()).unwrap();
    let affine = affine
        .instantiate(0, [("use_bias", false.into()), ("scale", 10.into()), ("offsets", vec![0, 0, 0].into()), ("bias", 0.into())])
        .unwrap();
    unsafe { add.launch(&[ta, ta], &mut [ty], None, &stream).unwrap() };
    assert_eq!(read_f32(&y, 3), [2.0, 4.0, 6.0]);
    unsafe { affine.launch(&[ta], &mut [ty], None, &stream).unwrap() };
    assert_eq!(read_f32(&y, 3), [10.0, 20.0, 30.0]);
}

#[test]
fn registration_rules() {
    let lib = fixture("add", None);
    let mut reg = OpRegistry::new();
    reg.register_library(add_decl(), &lib).unwrap();

    // the name is only a label: the same library can be declared under another name
    let mut again = add_decl();
    again.name = "plus_f32".into();
    let plus = reg.register_library(again, &lib).unwrap();
    assert_eq!(plus.name(), "plus_f32");
    assert_eq!(reg.len(), 2);

    // the same name and library with another signature is a conflict
    let mut other = add_decl();
    other.inputs = vec![DType::F16, DType::F16];
    assert!(matches!(reg.register_library(other, &lib), Err(OpError::ConflictingDecl { .. })));
    // ... and so is another inplace declaration
    let mut other = add_decl();
    other.inplace = vec![(0, 0)];
    assert!(matches!(reg.register_library(other, &lib), Err(OpError::ConflictingDecl { .. })));

    let err = reg.register_library(add_decl(), Path::new("/nonexistent/x.so")).unwrap_err();
    assert!(matches!(err, OpError::Load { .. }), "{err}");
}

#[test]
fn malformed_libraries_are_rejected() {
    let mut reg = OpRegistry::new();
    let err = reg.register_library(add_decl(), &fixture("add", Some("BAD_VERSION"))).unwrap_err();
    assert!(matches!(err, OpError::AbiVersion { found: 999, expected: 1, .. }), "{err}");
    let err = reg.register_library(add_decl(), &fixture("add", Some("NO_RUN"))).unwrap_err();
    assert!(matches!(err, OpError::BadLibrary { .. }) && err.to_string().contains("missing oi_run"), "{err}");
}
