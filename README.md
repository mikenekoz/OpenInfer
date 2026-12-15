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
examples/qwen3/       最小的模型示例：Qwen3-0.6B，一个文件，一层两个算子（推荐写法）
examples/qwen3_5/     Qwen3.5 示例，按用户文件夹的样子组织：kernel/*.cu（一个文件一个算子）+ qwen3_5.py
examples/third_party_component/  第三方 Rust 组件示例：一个前缀索引，以及带上它的发行版 wheel
scripts/remote.sh     同步到 GPU 机器并执行命令
docs/                 设计文档
```

## 用法

```python
import openinfer as oi

engine = oi.Engine(                                  # 只是描述：不碰 GPU，写错当场报错
    graph, "/models/Qwen3.5-4B", memory=13 << 30, max_seq_len=4096, max_rows=16,
    kv=oi.KVManager(state_units=48, index=oi.HashIndex()),
    executor=oi.Serial(decode_buckets=[1, 2, 4, 8, 16]),
)
engine.serve(port=8000)                              # 起 OpenAI 兼容服务
with engine.start() as e:                            # 或在当前进程里同步运行
    e.generate(prompts, 16)
engine.save("run.json")                              # 或存档：python -m openinfer serve run.json
```

没写的部分用默认组件；`python -m openinfer components` 列出全部组件和参数。自己写的 Rust 组件用 `oi.Component("名字", 参数=...)` 选用，见 [docs/design.md](docs/design.md) 第 2.3、4 节。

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
