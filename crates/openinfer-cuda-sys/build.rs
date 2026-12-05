//! With the `cuda` feature, compile the C++ shim in backends/cuda/runtime and link libcudart.
//! The shim only needs the CUDA runtime headers, so a plain C++ compiler is enough (no nvcc).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "cuda")]
    build_shim();
}

#[cfg(feature = "cuda")]
fn build_shim() {
    use std::env;
    use std::path::PathBuf;

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let cuda = env::var("CUDA_HOME")
        .or_else(|_| env::var("CUDA_PATH"))
        .unwrap_or_else(|_| "/usr/local/cuda".to_owned());
    let cuda = PathBuf::from(cuda);

    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../backends/cuda");
    let src = root.join("runtime/runtime.cpp");
    let include = root.join("include");
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-changed={}", include.join("openinfer/runtime.h").display());

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file(&src)
        .include(&include)
        .include(cuda.join("include"))
        .warnings(true)
        .compile("openinfer_cuda_runtime");

    println!("cargo:rustc-link-search=native={}", cuda.join("lib64").display());
    println!("cargo:rustc-link-lib=dylib=cudart");
}
