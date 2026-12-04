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
kernels/cuda/         官方基础算子包，独立编译成 .so
  include/openinfer/kernel_abi.h   算子 C ABI
docs/                 设计文档
```

## 构建

```bash
# Rust
cargo build

# Python 包（开发模式）
pip install maturin
maturin develop

# 算子包
cmake -S kernels/cuda -B kernels/cuda/build && cmake --build kernels/cuda/build
```
