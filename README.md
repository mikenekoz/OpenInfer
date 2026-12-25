# OpenInfer

**中文** | [English](README.en.md)

OpenInfer 是一个用 Rust 写的 LLM 推理框架，通过 Python 接口定义模型和配置引擎。

框架本身不内置算子。用户提供模型定义和 CUDA 算子，框架负责算子编译（`nvcc`）、权重加载与重排、静态显存规划、Paged KV Cache 与前缀复用、Continuous Batching、CUDA Graph 录制，以及 OpenAI 兼容的 HTTP 服务。

架构与设计细节见 [docs/design.md](docs/design.md)。

## 安装与运行

实际运行模型需要 Linux、NVIDIA GPU、CUDA 13 工具链（`nvcc`）、Rust 和 [uv](https://docs.astral.sh/uv/)，目前从源码构建：

```bash
uv sync --group dev
uv run --no-sync maturin develop --uv --release --features cuda
```

没有 GPU 的机器（比如 macOS）去掉 `--features cuda` 也能编译安装，可以用来写模型、跑图追踪和检查配置，但不能执行推理。

启动一个示例模型：

```bash
uv run --no-sync python examples/qwen3_5/Qwen3.5-4B.py /models/Qwen3.5-4B 8000
```

请求 OpenAI 兼容接口：

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "你好"}]}'
```

## 接入模型

新增模型不需要改框架代码，一般放在单独的目录里：

```text
my-model/
  model.py        # 算子声明、模型定义、引擎配置
  kernel/*.cu     # CUDA 算子实现
```

下面的片段取自 [examples/qwen3/Qwen3-0.6B.py](examples/qwen3/Qwen3-0.6B.py)。

### 1. 算子实现与注册

每个 `.cu` 导出一个 `oi_run`，负责把计算提交到传入的 CUDA stream 上。可选的 `oi_workspace`、`oi_init`、`oi_prepare`、`oi_destroy` 见 [kernel_abi.h](backends/cuda/include/openinfer/kernel_abi.h)。

```c
#include <openinfer/kernel_abi.h>

OI_EXPORT int32_t oi_run(
    const oi_context_t* ctx,
    const oi_tensor_t* inputs, int32_t n_inputs,
    oi_tensor_t* outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,
    void* workspace, size_t workspace_bytes,
    void* stream);
```

在 Python 里用 `oi.register_op` 绑定源文件、类型签名、链接库和输出形状推导（源文件路径相对于当前 `.py` 文件）：

```python
import openinfer as oi

BF16, F32, I32 = oi.bf16, oi.f32, oi.i32

mlp = oi.register_op(
    "mlp", source="kernel/mlp.cu",
    inputs=[BF16, BF16, BF16], outputs=[BF16],
    link=["cublasLt"],
    shape=lambda x, *rest: [x],
)

full_attention = oi.register_op(
    "full_attention", source="kernel/full_attention.cu",
    inputs=[BF16, BF16, BF16, BF16, I32, I32, I32, I32, I32],
    outputs=[BF16, BF16, BF16], writes=[1, 2],  # 输出 1、2 为就地读写的 KV cache
    link=["cublasLt"],
    shape=lambda x, *rest: [x],
)
```

### 2. 定义模型

写法和 PyTorch 类似：在 `__init__` 里声明权重和缓存，在 `forward` 里连接算子。`forward` 只在 `oi.trace` 时执行一次用来录成计算图，之后推理全程在 Rust 里跑，不再经过 Python。

```python
def weight(shape, *names):
    parts = [oi.src(name) for name in names]
    return oi.Parameter(shape, BF16, source=parts[0] if len(parts) == 1 else oi.concat(parts, dim=0))


class Layer(oi.Module):
    def __init__(self, layer: int, kv: oi.CacheGroup):
        p = f"model.layers.{layer}"
        attn, ffn = f"{p}.self_attn", f"{p}.mlp"
        self.attn_norm = weight([HIDDEN], f"{p}.input_layernorm.weight")
        self.qkv = weight([(HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN],
                          f"{attn}.q_proj.weight", f"{attn}.k_proj.weight", f"{attn}.v_proj.weight")
        self.o = weight([HIDDEN, HEADS * HEAD_DIM], f"{attn}.o_proj.weight")
        self.qk_norm = weight([2 * HEAD_DIM], f"{attn}.q_norm.weight", f"{attn}.k_norm.weight")
        self.mlp_norm = weight([HIDDEN], f"{p}.post_attention_layernorm.weight")
        self.gate_up = weight([2 * INTERMEDIATE, HIDDEN], f"{ffn}.gate_proj.weight", f"{ffn}.up_proj.weight")
        self.down = weight([HIDDEN, INTERMEDIATE], f"{ffn}.down_proj.weight")

        self.kv = kv
        block = [BLOCK, KV_HEADS, HEAD_DIM]
        self.cache = kv.entry(layers=[layer], k=oi.CachePart(block, BF16), v=oi.CachePart(block, BF16))

    def forward(self, h, step: oi.Step):
        pages = step.paged(self.kv)
        h = add(h, full_attention(
            norm(h, self.attn_norm), self.qkv, self.o, self.qk_norm,
            step.positions, step.cu_seqlens_q, step.seq_lens, pages.block_table, pages.write_slots,
            out=[self.cache.k, self.cache.v]))
        return add(h, mlp(norm(h, self.mlp_norm), self.gate_up, self.down))


class Qwen3(oi.Module):
    def __init__(self):
        kv = oi.CacheGroup.paged("kv", block_size=BLOCK)
        self.embed = weight([VOCAB, HIDDEN], "model.embed_tokens.weight")
        self.layers = oi.ModuleList(Layer(i, kv) for i in range(LAYERS))
        self.norm = weight([HIDDEN], "model.norm.weight")

    def forward(self, step: oi.Step):
        h = embedding(step.token_ids, self.embed)
        for layer in self.layers:
            h = layer(h, step)
        logits = linear_f32(norm(gather_rows(h, step.sample_indices), self.norm), self.embed)
        return {"oi.next_ids": argmax(logits)}
```

和 PyTorch 的主要区别：

- 激活张量没有显式的 batch 维。单步里 `B` 个请求的所有 token 拍平拼在一起，激活形状统一为 `[T, ...]`。
- 动态输入从 `step` 上按需读取：

  | 字段 | 形状 | 说明 |
  |---|---|---|
  | `step.token_ids` / `step.positions` | `[T]` | token id 及各自在序列中的位置 |
  | `step.cu_seqlens_q` | `[B+1]` | 第 `b` 个请求在当前步对应的 token 区间 `[cu_seqlens_q[b], cu_seqlens_q[b+1])` |
  | `step.seq_lens` | `[B]` | 每个请求包含当前步在内的总长度 |
  | `step.sample_indices` | `[B]` | 每个请求参与采样的行下标，`-1` 表示当前步不采样 |
  | `step.paged(kv).block_table` | `[B, max_blocks]` | 每个请求的 KV 块表 |
  | `step.paged(kv).write_slots` | `[T]` | 每个 token 写入 KV cache 的槽位，`-1` 表示跳过写入 |
  | `step.input(name, shape, dtype)` | 含 `T` 或 `B` | 模型自己的输入，值随请求给出（如图片向量、多轴位置） |
  | `step.sample.*` | `[B]` | 采样参数（`temperature`、`top_p`、`top_k`、`min_p`、`seed`） |

- `forward` 返回字典，必须包含 `oi.next_ids`。其他具名 key 可用于导出中间结果做精度对齐。
- 权重加载支持用 `oi.src(...)` 做 `slice`、`reshape`、`permute`、`cast` 以及 `oi.concat` 拼接，不做算术运算。
- Mamba、线性注意力这类循环状态通过 `oi.CacheGroup.state(...)` 声明，可参考 [examples/qwen3_5/qwen3_5.py](examples/qwen3_5/qwen3_5.py)。上面的例子只用了 `argmax`（仅 greedy），带温度/top-p 等参数的采样算子写法也在 `qwen3_5.py` 的 `sample_tokens` 里。

### 3. 构建与启动引擎

```python
max_seq_len = 4096
graph = oi.trace(Qwen3(), inputs=oi.StepInputs(max_blocks=max_seq_len // BLOCK))
engine = oi.Engine(graph, checkpoint, memory=6 << 30, max_seq_len=max_seq_len, max_rows=16)
```

构造 `oi.Engine` 时不会碰 GPU，但会做完图和配置校验。之后按需要选择启动方式：

```python
# OpenAI 兼容 HTTP 服务
engine.serve(port=8000, served_model_name="my-model")

# 当前进程内直接推理（输入输出均为 token id），退出上下文时释放显存
with engine.start() as e:
    print(e.generate([[1, 2, 3]], max_new_tokens=16))

# 导出运行配置，之后可以直接用 CLI 启动，不需要 model.py
engine.save("run.json", port=8000)
```

```bash
python -m openinfer serve run.json --port 9000
```

`run.json` 只存图结构和配置，算子源码和 checkpoint 记录的是路径，原文件需要保留在对应位置。

## 算子编写注意事项

建议把算子写粗一些，比如整个 attention 层一个 `.cu`、整个 MLP 一个 `.cu`，Python 侧只负责传输入、权重和缓存。公共代码抽到 `.cuh` 里 `#include`，不要为了复用把一层拆成很多小算子。`examples/qwen3/kernel` 是按这种粒度写的，`examples/qwen3_5` 较早，还是细粒度拼装的写法。

decode 阶段会录制成 CUDA Graph 反复重放，算子实现需要满足以下约束：

- `oi_run` 只能往传入的 `stream` 上提交异步任务，不能同步、不能动态分配显存、不能做阻塞拷贝；中间缓冲通过 `oi_workspace` 申请。
- 形状和 `attrs` 在录图时会固化，每步会变的参数（长度、块表、位置等）必须从显存张量读。
- 主机侧准备（如 cuBLASLt 算法选择）放在 `oi_prepare` 里，框架在录图前调用。
- 录图时可能补齐 padding 行，`write_slots == -1` 时直接跳过写入。

## 引擎参数与组件

`oi.Engine` 常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `memory` | 必填 | 引擎可用的总显存字节数，扣除权重和激活后全部给 KV cache |
| `max_seq_len` | 必填 | 单请求最大长度（含输出），要求 `max_blocks * block_size >= max_seq_len` |
| `max_rows` | `64` | 单步最大并发请求数 |
| `max_tokens` | `2048` | 单步最大 token 数，超长 prompt 自动分块 prefill |

调度、缓存、执行组件默认按内置配置走，需要调整时直接替换对应参数：

```python
engine = oi.Engine(
    graph, checkpoint, memory=6 << 30, max_seq_len=4096, max_rows=16,
    scheduler=oi.SplitScheduler(decode_streak=8),
    kv=oi.KVManager(index=oi.HashIndex()),              # 前缀缓存，oi.NoIndex() 关闭
    executor=oi.Serial(decode_buckets=[1, 2, 4, 8, 16]),  # 为这些 batch 大小录制 CUDA Graph
)
```

运行 `python -m openinfer components` 可以列出当前构建里的全部组件和默认参数。

## 多个计算：图片输入等

一个部署可以由几部分组成，比如视觉编码器、文本模型和 CPU 上的预处理。`oi.Stage` 是调用一次跑一次的图，`oi.host` 是在单独进程里跑的 Python 函数；`run` 决定每个请求怎么走，各部分放在哪些卡上由 `ranks=` 指定：

```python
async def run(p, req):
    if not req.media:
        return p.lm.generate(req.tokens)
    x = await p.prepare(req.tokens, req.media)
    media = [p.vision(**image).at(first) for image, first in zip(x.images, x.firsts)]   # 立刻返回句柄
    return p.lm.generate(x.tokens, media=media, position_offset=x.position_offset)

oi.serve(run, prepare=oi.host(prepare, workers=2), vision=vision, lm=lm, port=8000)
```

完整的例子见 [Qwen3.5-4B-vision.py](examples/qwen3_5/Qwen3.5-4B-vision.py)，设计见 [docs/stages.md](docs/stages.md)。

## 调试与性能分析

框架不校验算子精度。对齐数值时，可以在 `forward` 里多返回几个中间张量，用 `engine.start()` 跑一步后从 `e.last_outputs()` 取出来和 HuggingFace 逐层比较，例子见 [compare_hf.py](examples/qwen3_5/compare_hf.py)。

看整体耗时可以给引擎加上 `oi.Trace`，生成的 trace 文件拖进 [ui.perfetto.dev](https://ui.perfetto.dev) 能看到调度、每步、每层到每个算子的时间：

```python
trace = oi.Trace("trace.json", steps=(16, 8), gpu="op")  # 跳过 16 步，录 8 步；gpu 可选 step / layer / op
engine = oi.Engine(graph, checkpoint, memory=6 << 30, max_seq_len=4096, trace=trace)
```

终端里可以直接汇总：

```bash
python -m openinfer.summary trace.json
```

看单个算子内部性能直接用 NVIDIA `ncu`，算子编译时默认带 `-lineinfo`，可以对应到源码行。

## 扩展组件

自定义策略以 Rust 组件的形式实现（实现 trait 并注册名称），不需要改框架代码，Python 侧用 `oi.Component("name", ...)` 选用。目前开放了前缀索引的扩展点，其他组件会在有第二个实现时开放。完整示例（含独立 wheel 打包）见 [examples/third_party_component](examples/third_party_component)，机制见设计文档 2.3 和第 4 节。

## 仓库结构与测试

```text
crates/
  openinfer-api/        核心 trait 与组件组合机制
  openinfer-core/       执行器、缓存、调度及内置组件
  openinfer-server/     HTTP 服务、tokenizer、聊天模板
  openinfer-python/     PyO3 绑定（openinfer._core）
  openinfer-cuda-sys/   CUDA shim 的 FFI 声明
python/openinfer/       Python 包
backends/cuda/          算子 C ABI（kernel_abi.h）与 CUDA shim
examples/               模型与组件示例
docs/                   设计文档
```

测试只覆盖框架本身，不覆盖示例算子：

```bash
cargo fmt --all --check && cargo clippy --workspace --all-targets
cargo test --workspace                            # 无 GPU 环境用主机内存模拟设备
scripts/test-python.sh

# GPU 环境
cargo test --workspace --exclude openinfer-python --features openinfer-core/cuda
OPENINFER_FEATURES=cuda scripts/test-python.sh
```

## License

[Apache License 2.0](LICENSE)
