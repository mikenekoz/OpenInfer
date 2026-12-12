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
examples/qwen3_5/     Qwen3.5 示例，按用户文件夹的样子组织：kernel/*.cu（一个文件一个算子）+ qwen3_5.py
scripts/remote.sh     同步到 GPU 机器并执行命令
docs/                 设计文档
```

## 构建

```bash
# 提交前检查：格式（rustfmt.toml）与 Clippy
cargo fmt --all --check
cargo clippy --workspace --all-targets

# Rust（不开 cuda feature 时用主机内存模拟设备，Mac 上也能编译测试）
cargo test --workspace --exclude openinfer-python
cargo test -p openinfer-core --features cuda   # 需要 CUDA：含示例算子经 nvcc 编译后的数值测试

# Python 包：uv 管理环境，maturin develop 编译扩展，然后跑 pytest
scripts/test-python.sh
OPENINFER_FEATURES=cuda scripts/test-python.sh   # GPU 机器上

# 示例：一个模型一个文件，启动 OpenAI 兼容服务（需要 GPU 机器）
python examples/qwen3_5/Qwen3.5-4B.py CHECKPOINT [PORT]
python examples/qwen3_5/Qwen3.5-35B-A3B.py CHECKPOINT [PORT]

# 在 GPU 机器上跑全部测试
scripts/remote.sh cargo test --workspace --features openinfer-core/cuda
OPENINFER_FEATURES=cuda scripts/remote.sh scripts/test-python.sh
```

## 许可证

[Apache License 2.0](LICENSE)。
