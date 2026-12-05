# OpenInfer

用于真实 serving、同时便于扩展的 LLM 推理框架：内核只提供少量原语，其余一切都是可以递归组合、随时替换的组件。

设计文档见 [docs/design.md](docs/design.md)。

## 目录结构

```
crates/
  openinfer-api/      原语接口 + 组合机制（最需要一次定对）
  openinfer-core/     框架本体：内核机制、组装器、内置组件、服务
  openinfer-python/   PyO3 绑定（Python 模块 openinfer._core）
python/openinfer/     Python 包
crates/openinfer-cuda-sys/  CUDA 运行时 shim 的 FFI 声明（cuda feature）
backends/cuda/        CUDA 后端（框架不带算子）
  include/openinfer/kernel_abi.h   算子 C ABI
  include/openinfer/runtime.h      运行时 shim C 接口（设备、显存、stream、event）
  runtime/            运行时 shim 实现，由 Rust 编译期链接
models/qwen3_5/kernels/  Qwen3.5 模型自带的算子包，独立编译成 .so，运行时加载
scripts/remote.sh     同步到 GPU 机器并执行命令
docs/                 设计文档
```

## 构建

```bash
# Rust（不开 cuda feature 时用主机内存模拟设备，Mac 上也能编译测试）
cargo test --workspace --exclude openinfer-python
cargo test -p openinfer-core --features cuda   # 需要 CUDA

# Python 包（开发模式）
pip install maturin
maturin develop

# 算子包
cmake -S models/qwen3_5/kernels -B models/qwen3_5/kernels/build && cmake --build models/qwen3_5/kernels/build
models/qwen3_5/kernels/build/test_kernels models/qwen3_5/kernels/build/libqwen35_kernels.so

# 在 GPU 机器上编译并测试算子包
scripts/remote.sh kernels
```
