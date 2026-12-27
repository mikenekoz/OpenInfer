# OpenInfer

**中文** | [English](README.en.md)

OpenInfer 是一个用 Rust 写的 LLM 推理框架，通过 Python 接口定义模型和配置引擎。

框架本身不内置算子。用户提供模型定义和 CUDA 算子，框架负责算子编译（`nvcc`）、权重加载与重排、静态显存规划、Paged KV Cache 与前缀复用、Continuous Batching、CUDA Graph 录制，以及 OpenAI 兼容的 HTTP 服务。

从[用户指南与 Python API](docs/guide.md)开始，跟着示例运行 Qwen3.5、接入模型或启动 HTTP 服务。[离线 HTML 版](docs/guide.html) 可直接在浏览器中打开，支持全文搜索。架构与设计细节见 [docs/design.md](docs/design.md)。

## 安装与运行

实际运行模型需要 Linux、NVIDIA GPU、CUDA 13 工具链（`nvcc`）、Rust 和 [uv](https://docs.astral.sh/uv/)，目前从源码构建：

```bash
uv sync --group dev
uv run --no-sync maturin develop --uv --release --features cuda
```

没有 GPU 的机器（比如 macOS）去掉 `--features cuda` 也能编译安装，可以用来写模型、跑图追踪和检查配置，但不能执行推理。

启动一个示例模型：

```bash
uv run --no-sync python examples/qwen3_5/Qwen3.5-4B.py /models/Qwen3.5-4B --port 8000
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
  model.py        # 模型定义、引擎配置
  kernel/*.cu     # CUDA 算子：声明和实现
```

下面以 Qwen3-0.6B 为例，只列出关键片段。能直接运行的完整例子见 `examples/`。

### 1. 写算子

一个算子就是一个 `.cu` 文件。`OI_OP` 声明它收什么、返回什么，`OI_ATTRS` 声明它的参数，`oi_run` 把计算提交到传入的 CUDA stream 上。可选的 `oi_workspace`、`oi_init`、`oi_prepare`、`oi_destroy` 见 [kernel_abi.h](backends/cuda/include/openinfer/kernel_abi.h)。

```cpp
#include <openinfer/kernel_abi.h>

OI_OP("T x[N, H], T weight[H], T bias[H] -> T y[N, H]")
OI_ATTRS {
    float eps;
};

OI_EXPORT int32_t oi_run(
    const oi_context_t* ctx,
    const oi_tensor_t* inputs, int32_t n_inputs,
    oi_tensor_t* outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,        // const oi_attrs*
    void* workspace, size_t workspace_bytes,
    void* stream);
```

Python 里只写文件名（相对于当前 `.py` 文件）：

```python
import openinfer as oi

layer_norm = oi.op("kernel/layer_norm.cu")
...
y = layer_norm(x, self.weight, self.bias, eps=1e-6)
```

声明只写这一次。框架直接读源码里的这行字，据此推出输出形状，并在录图时检查每次调用；写错了会立刻指出是哪个输入、哪个长度对不上，不需要 GPU 也不需要编译。`oi_run` 里不用再检查一遍。

| 写法 | 意思 |
|---|---|
| `bf16 x[N, 64]` | 类型、名字、形状。同一个字母处处是同一个长度，数字必须相等 |
| `T x[N], T y[N]` | 大写字母的类型由调用决定，处处相同。只有输出用到的，由 `oi.op(path, U=oi.f32)` 指定 |
| `y[N, H / 2]`、`offsets[B + 1]`、`top[B, top_n]` | 长度可以算，也可以用整数参数。`/` 必须除得尽，`//` 向下取整 |
| `x[..., H]` | 前面任意几维 |
| `T y[N] over x` | 输出可以直接写在输入 `x` 的显存上 |
| `strided T x[N, H]` | 行与行之间可以有间隔（切片） |
| `cache T k[S, H]` | 模型的缓存。写在输出里就是要写入的缓存，调用时用 `out=[...]` 传 |
| `OI_OP("...", "link cublasLt")` | 链接库 |
| `OI_OP("...", "comm")` | 通信算子，调用时要给 `comm=` |

完整说明：`python -c "import openinfer.ops; help(openinfer.ops)"`。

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

建议把算子写粗一些：`examples/qwen3_5` 里一层就是两个算子，注意力（或 Gated DeltaNet）一个 `.cu`，MLP 一个 `.cu`，各自带上前面的 norm 和后面的残差加法。Python 侧只负责传输入、权重和缓存，一层怎么算从头到尾在一个文件里读完。公共代码抽到 `.cuh` 里 `#include`，不要为了复用把一层拆成很多小算子。

每个入口都可以按形状录制和重放 CUDA Graph。算子需要满足以下约束。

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
| `max_tokens` | `2048` | 单步最大 token 数，允许分块的入口通过 scan 自动分块 |

调度、缓存、执行组件默认按内置配置走，需要调整时直接替换对应参数：

```python
engine = oi.Engine(
    graph, checkpoint, memory=6 << 30, max_seq_len=4096, max_rows=16,
    scheduler=oi.SplitScheduler(loop_streak=8),
    kv=oi.KVManager(index=oi.HashIndex()),              # 前缀缓存，oi.NoIndex() 关闭
    executor=oi.Serial(buckets=[1, 2, 4, 8, 16]),  # 为这些 batch 大小录制 CUDA Graph
)
```

运行 `python -m openinfer components` 可以列出当前构建里的全部组件和默认参数。

执行桶可以写成整数 `B` 或 `(T, B)`，整数代表 `(B, B)`。Engine 归档版本为 2，服务程序版本为 3。旧文件请从 Python 定义重新导出。Stage 归档仍为版本 1。

## 按请求编排计算

普通生成只需在 `run(p, req)` 里返回 `oi.generate(p.lm.forward, req.tokens)`。多个入口可以共享同一个模型对象。以下示例省略了层的初始化，`H` 是模型的隐藏维度。

```python
class Model(oi.Module):
    @oi.entry(chunkable=True)
    def read(self, step):
        return self.backbone(step)

    @oi.entry(reuse=oi.Input([oi.T, H], oi.bf16))
    def refine(self, step, hidden):
        return self.head(step, self.refiner(step, hidden))

    @oi.entry
    def advance(self, step):
        return self.refine(step, self.read(step))

def run(p, req):
    h = p.lm.read.scan(req.tokens)
    first = p.lm.refine(h[-128:])
    return p.lm.advance.loop(first)

lm = oi.Engine(Model(), ckpt, memory=20 << 30, max_seq_len=8192)
oi.serve(run, lm=lm)
```

用户定义入口名和调用顺序。框架先记录并校验整个请求，再执行。这里 `scan` 读完整段输入，框架只保留末尾至多 128 行。第二次调用沿用这些行的原位置，产生首个 token。若已满足停止条件，`loop` 不会再执行。每个复用位置的入口接收一个 `[T, ...]` 张量，每个请求所需的保留行数之和不能超过 `max_tokens`，重叠区间只算一次。

上例用 `reuse` 声明 `hidden` 的形状和数据类型。框架从方法签名读取 `step` 后唯一的参数名，无需类型注解。若隐藏维度取决于模型配置，可写成 `@oi.entry(reuse=lambda m: oi.Input([oi.T, m.cfg.hidden], oi.bf16))`。框架每次追踪该入口时调用一次这个函数，传入当前模型实例。

迁移旧模型时，删除装饰器的 `positions` 参数，把原来写在参数注解里的 `oi.Input(...)` 移到 `reuse=`。已有归档可以直接加载。

### 入口的缓存策略

`oi.generate` 对声明了 `chunkable=True` 的入口使用 `scan`，其余入口整段调用。默认情况下，`scan` 允许跨请求复用前缀，整段调用使用私有缓存。可以在入口上单独指定缓存行为。

- `@oi.entry(prefix_cache=True)` 让整段调用也能跳过已缓存的前缀。比如输入有 10 个 token，命中前 8 个时，入口只执行一次，处理位置 8、9。完整输入仍须放得进 `max_tokens`。只有前缀计算与后续 token 无关、入口能从中间接着算并写全所需缓存时，才能这样声明。
- `@oi.entry(chunkable=True, prefix_cache=False)` 允许分块，同一请求的各块继续使用自己的缓存。其他请求不会复用它。
- `@oi.entry(reuse=oi.Input([oi.T, H], oi.bf16), rewrite_kv=True)` 让上例中的 `refine` 通过 `step.paged(kv).write_slots` 原位更新所选位置，序列长度不变。框架从首次改写所在的页开始为请求保留私有页。省略 `rewrite_kv` 时写槽为 `-1`。

每个入口独立声明分页写入。算子可以使用 `write_slots`，也可以通过 `block_table` 寻址并用 `out=[...]` 声明写入的缓存。仅读取块表不会发布前缀。

如果两个入口写入等价的缓存，在直接接收首个采样结果的 `loop` 入口上声明 `prefix_cache=True`，生成的新页就能延续共享前缀。模型同时使用定长状态时，处理输入的入口需要 `ckpt_slots` 保存检查点。专用于 `loop` 的入口可只用 `out_slots` 更新当前状态，省去 `ckpt_slots`。`oi.KVManager(index=oi.NoIndex())` 会对整个 Engine 关闭前缀复用。

### 图像和视频

以下片段展示 [Qwen 示例](examples/qwen3_5/Qwen3.5-4B.py) 处理一份媒体输入的路径。`vision` 是[示例模块](examples/qwen3_5/vision.py)，`layout` 由 `vision.prompt_layout(cfg, tokenizer)` 创建。媒体探测需要 Pillow 和 PyAV。

```python
def run(p, req):
    if not req.media:
        return oi.generate(p.lm.forward, req.tokens)
    medium = req.media[0]
    spec = vision.probe(cfg, medium)
    cut = p.decode(medium, spec)
    features = [
        p.vision(patches=cut["patches"][s:e], hw=cut["hw"][s:e])
        for s, e in vision.group_items(cfg, spec)
    ]
    x = layout(req.tokens, [spec], [features])
    media = [call.inputs["out"].at(call.first) for call in x.calls]
    return oi.generate(p.lm.forward, x.tokens, media=media, is_media=x.is_media,
                       position_offset=vision.position_offset(x))

cut, describe = vision.cutter(cfg)
oi.serve(run, decode=oi.host(cut, out=describe, workers=2), vision=stage, lm=lm)
```

`out` 在建计划时用元数据声明输出形状和类型。此时可以切片、读取形状、绑定位置。等计划通过校验，CPU 进程才解码，框架按依赖关系提交无状态的 Stage 调用。每个帧组对应一个调用，合批保留组边界。

### 单机多 rank

一个模型也可以占多张卡。给 `Engine` 一个建图函数，它会为每张卡各调用一次；通信算子和计算算子一样用 `oi.op` 加载（在 `OI_OP` 中声明 `"comm"`，示例实现见 [examples/comm/](examples/comm/collectives.py)），单卡分支由模型自行直接返回输入：

```python
all_reduce = oi.op("kernel/all_reduce.cu")

def reduce_tp(x, tp):
    return x if tp.size == 1 else all_reduce(x, comm=tp)

def build(groups):
    return oi.trace(Model(cfg, tp=groups["tp"]), oi.StepInputs(max_blocks=256))

lm = oi.Engine(build, ckpt, ranks=[[0, 1]], groups={"tp": 2}, memory=20 << 30, max_seq_len=8192)
```

本地调试用 `with lm.start(devices=[0, 1]) as e`。调用 `e.step()` 后，`e.info(rank=1)` 和 `e.last_outputs(rank=1)` 分别返回该 rank 的执行信息和命名输出。`rank` 按副本内的顺序编号。用 `oi.per_rank([x0, x1])` 传入各自的输入。多 rank Stage 的结果可以直接交给下游，也可以用 `h.on(1)` 选择一片。详见 [Stage 与跨 rank 传值](docs/stages.md)。

[Pass-Q 示例](examples/pass_q/README.md) 用 `oi.stream("link", after=previous_output)` 在副流上传递 Q。框架根据数据依赖和显式等待安排事件与缓冲区复用。

把一部分层放到另一张卡时，可以设置 `model.ranks = [0]`，再 `oi.split_layers(model.layers, 2)`，或者逐个写 `layer.ranks = [1]`。放置推导出跨卡搬运时，通过 `transfer=oi.Transfer(send="kernel/send.cu", recv="kernel/recv.cu")` 提供收发源码；无需跨卡自动搬运的模型可以省略 `transfer`。

[Ring Attention](examples/ring_attention/ring.py) 使用两个用户入口分配和交换 token。即使最后一块只有一个 token，框架仍按计划执行指定的入口。

完整的例子见 [Qwen3.5-4B.py](examples/qwen3_5/Qwen3.5-4B.py)。

## 调试与性能分析

框架不校验算子精度。对齐数值时，可以在 `forward` 里多返回几个中间张量，用 `engine.start()` 跑一步后从 `e.last_outputs()` 取出来和 HuggingFace 逐层比较（示例模型的 `trace(..., debug=True)` 就会多返回每层的输出）。端到端的对比见 [check_qwen3_5.py](scripts/check_qwen3_5.py)。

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

自定义策略以 Rust 组件的形式实现（实现 trait 并注册名称），不需要改框架代码，Python 侧用 `oi.Component("name", ...)` 选用。目前开放了前缀索引的扩展点，其他组件会在有第二个实现时开放。写法见 [custom_component.rs](crates/openinfer-core/tests/custom_component.rs)。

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
examples/               示例：Qwen3.5-4B 多模态、ring attention、Pass-Q 与共享通信算子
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
