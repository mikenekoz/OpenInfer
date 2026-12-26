# Stage：用户摆放计算，框架管理资源

> 文中提到的 `check_media.py`、`check_isolation.py` 已从示例里清掉，需要时在提交 3a84f37 里找；端到端的对比现在是 `scripts/check_qwen3_5.py`。

> 状态：2026-12-25 讨论定下方向，同日实现了自定义输入、`Stage` 与句柄、`oi.start`、`oi.host`、`oi.serve`，以及跨 rank（每个副本一张卡）。**还没做**：一个副本多张卡（TP）、prefill 与 decode 分离、Stage 之间流式传数据。标注「建议」的内容还没有确认。
>
> 实现时有几处和讨论时的草图不同，列在 3.6。

## 1. 起因

M0 只有文本，要接多模态，以后还有 omni。难点不是视觉编码器，它只是另一张图加几个算子。难点是框架现在假设 **token 序列就是请求的全部内容**：

| 环节 | 现在的假设 | 多模态的情况 |
|---|---|---|
| 输入 | 每个 token 查表得到向量 | 一部分向量来自另一张图的输出 |
| 位置 | 位置就是序号（`engine/lower.rs`） | 由模型决定，可能有多个轴 |
| 前缀缓存 | token 相同，内容就相同 | 占位 token 相同，图片可能不同 |
| 生命周期 | 激活只活一步 | 编码结果要跨图、跨步保留，抢占后还要用 |

最难的是生命周期。以 Qwen3.5-4B 为例，按 checkpoint 自带的预处理配置，一张图最多 16384 个 token，而每步默认上限（`max_tokens`）是 2048，至少要分 8 步 prefill。

## 2. 原则

1. **不绑定任何模型。** 框架里不出现预处理、编码器、图片、mRoPE 这些概念，它们都是用户定义的计算和输入。
2. **用户决定什么计算跑在哪些 rank 上、数据怎么流、前向怎么算。** 框架只提供资源管理。
3. **互不干扰。** 图片再多，也不能拖慢纯文本请求。隔离靠摆放实现：不同的 rank 是不同的进程、不同的卡。
4. **摆放在启动时定死。** 一个 py 文件就是一份完整的部署；要扩容，就停掉服务、改文件、重新启动。不做运行中的扩缩容。

| 用户决定 | 框架负责 |
|---|---|
| 有哪些计算（图或 CPU 函数） | 显存、缓存池、stream、通信器 |
| 每个计算放在哪些 rank、几个副本 | 数据的生命周期：谁在用、何时能释放 |
| 数据怎么流、前向怎么算 | 跨 rank 搬运，搬完之前两端都钉住 |
| | 组 batch、准入、抢占、取消、追踪 |

## 3. API

### 3.1 部署文件

```python
import openinfer as oi
from model import build_vision, build_thinker, preprocess     # 都是用户自己写的

CKPT = "/models/Qwen3.5-4B"

vision  = oi.Stage(build_vision(), CKPT, memory=3 << 29, max_items=2048, ranks=[[1]])
thinker = oi.Engine(build_thinker(), CKPT, memory=12 << 30, max_seq_len=4096, ranks=[[0]])

def run(p, req):
    if not req.media:
        return p.lm.generate(req.tokens)
    x = p.prepare(req.tokens, req.media)
    media = [p.vision(**call.inputs).at(call.first) for call in x.calls]
    return p.lm.generate(x.tokens, media=media, is_media=x.is_media)

oi.serve(run, prepare=oi.host(preprocess, workers=2), vision=vision, lm=thinker, port=8000)
```

完整的例子是 `examples/qwen3_5/Qwen3.5-4B.py`。

- `oi.serve(run, 名字=部件, ...)`：部件是 `oi.Stage`、`oi.Engine`、`oi.host`，`run` 里用 `p.名字` 调用。
- 同样的部件可以用 `with oi.start(vision=..., lm=...) as p:` 在当前进程、一张卡上跑，用来调试和对齐（4.1）。
- `req.tokens` 是聊天模板写好并分过词的 prompt，每个图片一个占位符；`req.media` 按顺序给出图片、视频、音频的原始字节。
- 采样参数、停止字符串等自动作用于 `run` 返回的生成，不用传。

### 3.2 三种计算

| | 是什么 | 放在哪里 |
|---|---|---|
| `oi.host` | CPU 函数，在进程池里执行 | 主控所在的机器 |
| `oi.Stage` | 一张图，调用一次跑一次；没有 KV，没有 token 循环 | `ranks` |
| `oi.Engine` | 现有的类：KV、调度器、逐 token 循环 | `ranks`（新增） |

- **`Stage` 与 `Engine` 分成两个类**：KV、调度器、`max_seq_len` 对编码器没有意义，合并后会多出一堆无效参数。
- 预处理写成 `oi.host` 还是写成一张图放到 GPU 上，由用户决定。
- 需要迭代的计算（如扩散模型的去噪）在 `run` 里循环调用同一个 `Stage`。
- 只有一个模型时，现在的写法 `oi.Engine(graph, ...).serve()` 不变。

### 3.3 `ranks`

外层是副本，内层是一个副本内的 rank，和 `CommGroup` 的写法一致。

| 部署 | `vision` | `lm` |
|---|---|---|
| 单卡，共用 | `[[0]]` | `[[0]]` |
| 编码分离 | `[[1]]` | `[[0]]` |
| 扩容 | `[[2], [3]]` | `[[0], [1]]` |
| TP=2（**未实现**，会报错） | `[[2]]` | `[[0, 1]]` |

- 模型代码和 `run` 不随摆放改变。
- rank `r` 默认用第 `r` 张卡，`oi.serve(devices=[...])` 可以改；两个 rank 可以共用一张卡（调试用）。
- 多副本时怎么选：Stage 按输入内容选，同样的输入总到同一个副本，只算一次；Engine 在不比最闲的多 4 个请求以上的副本里，选见过最长相同前缀的那个。有第二种策略时再提取成组件。

### 3.4 `run`：按请求编排

- **Python 只串联计算、传递句柄**，张量不经过它；**Python 不在每步循环里**，逐 token 的循环仍全部在 Rust。
- 返回 `p.<engine>.generate(...)`：token 从 rank 经 Rust 直接发给客户端，不逐个经过 Python。
- 调用 `Stage` 立刻返回句柄；只有 Python 自己要读数据时才用 `handle.numpy()`，它会等数据算好。
- 一次 `Stage` 调用对应一个可复用的单位（如一张图）。多张图就调用多次，框架负责合批，复用也以它为单位。
- 抛 `ValueError` 是客户端的错（HTTP 400，带上错误信息）；其他异常打印在服务端，客户端只收到一个不说明原因的 500。都只影响这一个请求。客户端断开时 `run` 被取消。
- 每个请求的 `run` 有自己的线程，但 Python 同一时刻只运行其中一个，所以耗时的计算要放进 `oi.host`。客户端断开后，`run` 在下一次用到 `p` 时结束。它的进程崩溃（比如图片解码库遇到坏文件）只影响当时那一次调用，会自动补一个新的。
- 带图片的请求体很大，读入之前先按总量限流（`body_memory`，默认 1 GiB），超出返回 503。

### 3.5 模型里读自定义输入

```python
def forward(self, step):
    media = step.input("media", [oi.T, HIDDEN], oi.bf16)
    is_media = step.input("is_media", [oi.T], oi.i32)
    offset = step.input("position_offset", [3, oi.T], oi.i32, default=0, after="last")
    h = merge(embedding(step.token_ids, self.embed), media, is_media)
```

名字由用户取，不能以 `oi.` 开头。框架需要知道的只有一件事：**这个输入沿哪个轴变化**（逐 token 的 `T`，或逐请求的 `B`）。据此它能做三件事：

- 长 prompt 分步 prefill 时，跟着 token 一起切；
- 把内容计入前缀缓存的 key；
- 请求结束之前不释放，抢占后可以重算。

**值可以来自主机，也可以来自显存，模型代码不变。** 请求给数组就上传；给句柄（`image.at(token)`，见第 4 节）就在每步开始前，由框架把本步要用的那几行从显存直接拷进输入区。整步都是默认值时（纯文本、decode）什么都不做，所以声明了 `media` 的模型跑纯文本没有额外开销。

> 原来的方案是另加 `step.rows`：模型拿到一个行池和每个 token 的下标。实现时去掉了：多一套 API、模型要多写一个间接寻址的算子，而省下的只是每步一次很小的显存内拷贝。

**`step.input`（已实现，`engine/inputs.rs`）**：随请求给出，`LocalEngine.submit(..., inputs={名字: 数组或句柄的若干行})`。

- 形状里恰好有一维是 `T`（逐 token，位置任意，如 `[3, T]`、`[T, H]`）或 `B`（逐请求），其余是常数。请求给的数组把 `T` 换成 prompt 长度，或去掉 `B` 这一维。
- 没有值的地方：请求没传这个输入，用 `default`；生成的 token 用 `default`，声明了 `after="last"` 就重复最后一个值；补齐的行用 `default`。
- mRoPE 传"位置减序号"的偏移，纯文本是 0，生成时重复最后一个值正好正确，框架不必认识它。
- 前缀 key：值不全是 `default` 的 token 各有一个 `ExtraSpan`，digest 取自它的值；逐请求的值计入命名空间。所以 key 只取决于实际的值：与值是省略、显式给默认值还是由重复得来无关，也与 prompt 在哪里结束无关，多轮对话照常命中。
- 值留在请求里直到结束，抢占后重算直接用。

验证：`examples/qwen3_5/check_media.py`，用 HF 视觉编码器的输出喂 Qwen3.5-4B（RTX 5060 Ti，transformers 5.14.1）。

- 4 组 prompt（两张同尺寸的图、两图混排、纯文本，图片都跨两步 prefill）：3 组 greedy 24 步与 HF 全部相同；另一组在第 11 个 token 分叉，HF 自己的前两名只差 0.125。
- 图片 token 末层相对 L2 为 5–7%，高于文本的约 3%。以 HF 的 f32 为真值（前 22 层），我们与 HF-bf16 的误差同量级（第 21 层图片 token：HF 2.9–4.0%，我们 2.5–4.2%），是 bf16 固有的。偏移故意置零时末层误差为 46–49%。
- token 相同、图片不同的两个请求互不命中；重发时命中缓存。
- HTTP 还不能带自定义输入，服务里一律取默认值。

### 3.6 与讨论时草图不同的地方

| 草图 | 实现 | 原因 |
|---|---|---|
| `run(req)`，直接调用 `vision(...)` | `run(p, req)`，用 `p.vision(...)` | `Stage` 只是描述，同一个描述可以被 `oi.start` 和 `oi.serve` 使用，不藏全局状态 |
| `oi.serve(run, ...)` 自己找到部件 | 按名字传给 `oi.serve` | 不用猜 `run` 引用了哪些对象；和 `oi.start` 的写法一致 |
| `generate(..., params=req.params)` | 不用传 | HTTP 侧本来就有这些参数 |
| 传建图函数，每个 rank 调一次 | 传图 | 每个副本一张卡时各 rank 的图相同；做 TP 时再支持函数 |
| `step.rows`（行池 + 下标） | 去掉，句柄直接给 `step.input` | 见 3.5 |

## 4. 句柄

句柄是 Stage 之间传递的唯一东西，指向某个 rank 上的一段数据。

- **元数据先于数据**：形状由图的维度表达式直接算出，不必等 GPU 跑完，下游可以提前排计划。
- **内容标识**：由（Stage 的图与权重，各输入的内容）算出 hash，再计入 KV 前缀的 key。`oi.host` 的结果按字节算 hash。
- **复用与去重**：标识相同就是同一个句柄。它在计算开始之前就登记，同时到达的相同请求等同一份结果，不重复计算。
- **谁持有**：`run` 里的引用、正在使用它的请求。都没有了才可以淘汰；`run` 结束时，框架收回只剩它持有的句柄。
- **抢占**：请求一直持有它的句柄，抢占后重算 KV 不需要重跑编码器。
- **取消**：还没开始的计算直接取消；已经在 GPU 上的等它跑完再释放。

### 4.1 已实现的部分（同一张卡，`values.rs`、`stage.rs`、`rank.rs`）

```python
with oi.start(vision=stage, lm=engine) as p:            # 同一进程、同一张卡
    image = p.vision(patches=..., hw=...)               # 立刻返回句柄
    p.lm.submit(tokens, 32, inputs={"media": image.at(5), ...})
```

- **Stage 的图**：输入的第一维是 `P`（每个条目一个值）或 `B`（每次调用一个值）；`oi.CallOffsets()` 给出合批后各次调用的边界。输出的第一维必须是 `P` 或 `B` 的整数倍，这样每次调用才分得清自己的那份，建 Stage 时检查。条目由用户定义：视觉编码器里取合并后的 2×2 块，正好对应一个 token。
- **合批**：先来先跑，一批受 `max_items`、`max_calls` 限制；同一张卡上，引擎每走一步之前各 Stage 先跑一批。
- **存放**：每个 Stage 有自己的输出池（`memory` 减去权重、激活和输入），按 256 KiB 分块。没人持有的结果留着复用，需要地方时先淘汰最久没用的。
- **等待**：句柄没就绪的请求不告诉调度器，不占 batch 和 KV，也不挡后来的请求。
- **背压**：池子被正在运行的请求占满时，只有这个 Stage 停下。
- **不会互相等死**：几个请求各拿到一部分结果、又都在等剩下的，池子就卡住了。这时把别人暂时用不上的结果挪到主机内存，先满足等得最久的那个，之后再挪回来（`Rank::unstick`）。只有已经凑齐、正在被读的结果不能挪。单个请求要的总量超过池子时直接报错。
- **数据按 `(值的标识, 行号)` 计入前缀 key**，不用对图片向量本身算 hash。

实测（RTX 5060 Ti，Qwen3.5-4B 的视觉编码器，`examples/qwen3_5/vision.py`；验证脚本 `check_media.py --part vision|text|both`）：

- 与 HF 的 f32 相比，输出的相对 L2：HF 自己的 bf16 是 9.3–11.1%，我们是 8.8–10.0%，即差距来自 bf16 本身。
- 从图片到文字端到端：4 组（含两图混排与纯文本）greedy 24 步都与 HF 相同，逐个发送与 8 个请求一起发送的结果一致；重复的图片只编码一次。
- 预处理：不缩放时与 HF 的像素完全相同；缩放时（PIL 对 torchvision）最多差 2/255。
- 编码耗时：512² 24 ms，1024² 145 ms，2048² 1.4 s（HF 的 SDPA：25、125、928 ms）。**同一张卡上这段时间 decode 必须等**，要隔离得放到不同的卡。

### 4.2 跨 rank（`openinfer-server` 的 `worker.rs`、`remote.rs`、`ipc.rs`）

- **进程**：主控进程有 HTTP、分词、`run` 和 `oi.host` 的进程池，不碰 GPU；每个 rank 一个进程、一条设备线程。两两之间各有一对启动时建好的 socket，没有地址，也就不需要认证。
- **数据不经过主控**：请求在 rank 0、图片向量在 rank 1 时，主控只让 rank 1 把它“借出”，由 rank 0 直接去取。借出期间 rank 1 不会释放。rank 0 已经有同样的值就直接归还，不再传。
- **消费者一侧**：到达的数据先在主机内存里等，消费者的接收池（`transfer_memory`，默认 256 MiB）有空位才上传。句柄没到齐的请求不进 batch。
- **现在经过主机内存**：显存 → 锁页内存 → socket → 锁页内存 → 显存。一张 1024×1024 的图是 5 MiB。NCCL 或 GPU 直传以后再加，接口不变。
- **一个 rank 出错，整个程序退出**（返回码 1），由外部重启，沿用 `design.md` 7.10。

## 5. “互不干扰”保证什么

**不同 rank 上：** 每个 rank 有自己的进程、队列、显存预算和步循环，互相不等。句柄没就绪的请求不进 batch，也不占 KV，不挡别人。编码器的输出池满了，只让它自己暂停。

**同一个 rank 上做不到隔离：** 共用一张卡，编码时 decode 必须等。带全局注意力的编码器不能把一张图拆开跑，只能靠预处理限制图片大小。

**挪走编码器还不够。** 图片的 token 要在文本模型里 prefill，这一步同样挡住其他请求的 decode，而且比编码更久。实测（RTX 5060 Ti，Qwen3.5-4B，2 个客户端持续发 1024×1024 的新图，同时流式跑一个纯文本请求，`examples/qwen3_5/check_isolation.py`）：

| 单 rank | 纯文本请求相邻 token 的间隔：中位 / 最长 | 图片吞吐 |
|---|---|---|
| 没有图片 | 22 / 23 ms | – |
| 每步最多 2048 token（默认） | 23 / **657 ms** | 1.6 张/秒 |
| 每步最多 256 token | 22 / **169 ms** | 0.9 张/秒 |

- 1024 个 token 的 prefill 要 320 ms，其中矩阵乘法占 46%（已接近这张卡的算力上限），逐 token 串行的 Gated DeltaNet 占 39%；两张图合在一步里就是 600 多毫秒。编码一张 145 ms。
- 每步上限调到 256 后，剩下的停顿基本就是编码那 145 ms，这部分把编码器放到另一张卡就没有了（**这台机器只有一张卡，没有验证**）。
- 上表是 Gated DeltaNet 还逐 token 串行时测的。改成分块并行后，1024 token 的 prefill 从 320 降到 234 ms，每步 2048 token 时最长间隔从 657 降到 483 ms、吞吐 1.9 张/秒；每步 256 时仍是 170 ms（编码占大头），吞吐 1.0 张/秒。
- 剩下的 prefill 有 63% 是矩阵乘法，省不掉；彻底的办法是 prefill 与 decode 分离。两个 rank 共用一张卡没有意义：最长 425 ms，平时的间隔反而从 22 ms 涨到 47 ms。

**出错时：** 预处理抛异常、形状或 dtype 不符，在提交 GPU 之前报错，只影响那一个请求。

**启动时能查出的：** 部件的图与参数、rank 编号与卡数、显存不足；某个 rank 建不起来时，整个程序报错退出。

## 6. 参考：vLLM 的 EPD 分离

[Encoder disaggregation (EPD)，2026-11-11](https://vllm.ai/blog/2026-11-11-encoder-disaggregation-epd)、[前篇，2025-12-15](https://vllm.ai/blog/2025-12-15-vllm-epd)、[官方文档](https://docs.vllm.ai/en/latest/features/disagg_encoder/)。文章外链的设计文档没有看。

**在这套设计里，EPD 只是一种摆法，不是一个功能。**

文章给出的 DeepSeek V4.1 Flash 数据（8 卡 PD 对 12 卡 EPD，按全部卡数折算到每卡；平均输入 4905 token、输出 5.2 token）：

| 并发 | 每卡吞吐 | P90 首字延迟 |
|---|---|---|
| 16 | 低于不分离 | – |
| 32 | 基本持平 | – |
| 64–128 | +6.6–9.5% | −44–47% |

收益取决于负载和资源分配，不是分离本身带来的，所以摆放必须容易改（3.3）。

| 做法 | 我们 |
|---|---|
| 下游只收元数据和内容 hash，不重复预处理 | 采用（第 4 节） |
| 编码结果按内容复用，key 包含输入、模型和输出格式 | 采用，并计入 KV 前缀的 key |
| 失败只影响单个请求 | 采用（第 5 节） |
| 编码结果和 KV 各用一套 connector | 不采用：统一用“句柄 + 租约 + 传输”，以后的 PD 分离走同一条路 |
| E、P、D 是独立部署的实例，由代理串联，可单独扩缩容 | 不采用：一个主控，启动时定死 |

这几篇没有说明缓冲区何时释放、抢占怎么处理、图片只到一部分能否先开始；它们也承认，同时到达的相同冷请求会重复计算。这些正是第 4 节要负责的。

## 7. 代码在哪里

| | |
|---|---|
| 自定义输入 | `openinfer-core` 的 `engine/inputs.rs`；`python/openinfer/graph.py` 的 `Step.input` |
| 句柄背后的数据 | `values.rs`（存放、引用计数、复用、淘汰） |
| Stage | `stage.rs`（检查、合批、执行）；`python/openinfer/stage.py` |
| 同一 rank 共享的东西 | `rank.rs`（一条 stream、数据池、从别的 rank 收数据） |
| 程序 | `openinfer-server` 的 `program.rs`、`worker.rs`、`remote.rs`、`ipc.rs`；`python/openinfer/program.py` |
| 示例 | `examples/qwen3_5/vision.py`、`Qwen3.5-4B.py` |

**还没有：** 副本内多 rank（TP）、prefill 与 decode 分离、Stage 之间流式传数据、Stage 与跨 rank 搬运的追踪。

## 8. 对 `design.md` 的改动

已同步修改：第 1 节（产品形态）、3.2（进程模型）、7.1（`P` 的含义、Python 在请求路径上的位置）、7.3（Encoder 区）、7.9（服务）、第 9 节（路线图）与附录 A。

| 原来 | 现在 |
|---|---|
| Python 不在请求路径上；abc.py 只选择和配置组件 | Python 可以按请求编排，但不在每步循环里 |
| HTTP 由 rank 0 负责；主控只负责等待 | 使用 `oi.serve` 时，HTTP 与 `run` 在主控进程，主控仍不碰 CUDA；`engine.serve()` 不变 |
| rank 进程不执行用户的 Python | 不变；`oi.host` 的函数在单独的进程池里 |
| `P` 是本步的视觉 patch 数 | `P` 是 Stage 本批处理的条目数，含义由用户定 |
| 每一步所有 rank 拿到同一份计划 | 只在同一个副本内成立（做 TP 时） |

## 9. 实施顺序

1. （已完成）自定义输入。
2. （已完成）同一 rank 上多个 Stage，句柄，`oi.host`，`oi.serve`。
3. （已完成）多个 rank，跨 rank 搬运，每个副本一张卡。
4. **prefill 与 decode 分离**：`run` 里写成两个 `Engine`，中间传 KV 的句柄。
5. **副本内多 rank**：TP，每一步的计划由副本的第一个 rank 发给其他 rank。
6. **Stage 之间流式传数据**：omni 的 Thinker → Talker，最难，单独设计。

**验证：**

- 框架测试用玩具模型在 CPU 后端上做，不依赖具体模型。
- Qwen3.5-4B 是第一个真实模型：图片经 HTTP 进、文字出，单 rank 与双 rank（共用一张卡）下，逐个发送和 16 个并发，24 步 greedy 的文字都与 HuggingFace 完全相同（`check_media.py http`）。
- 之后至少再接一个结构差别大的模型，检验通用性：固定切片加普通位置，或音频。
- 隔离的指标：持续压图片时，纯文本请求的首字与逐 token 延迟是否变化（`check_isolation.py`，第 5 节）。
- 开发机只有一张卡：跨 rank 只用两个 rank 共用一张卡验证了正确性，**隔离效果和多卡性能还没有测过**。

## 10. 还没定的

1. **句柄何时搬运**：现在请求一提交，消费者就去要，生产者算完立即发，数据先在消费者的主机内存里等。优点是首字不多等；代价是排队的图片占主机内存（受 `max_pending` 限制）。
2. **图片没好时，前面的文本能否先 prefill**：能缩短首字，但请求会提前占住 KV。第一版不做，等全部句柄就绪再准入。
3. **图内双向注意力的模型**（如 Gemma 3）：一张图必须在同一步里算完。`ExtraSpan.atomic` 已预留，规则还没实现，由用户在传入时声明。
4. **图片不占 token 的交叉注意力模型**（如 Llama 3.2 Vision）：不覆盖。
5. **`oi.host` 要用 GPU 时**（如 NVDEC 硬件解码）：见 `TODO.md`。
6. **图片 URL**：只接受 `data:` URL，服务端不去下载客户端给的地址（否则客户端能借它访问内网）。要支持的话需要白名单。

## 附：讨论中否决的方案

| 方案 | 否决的原因 |
|---|---|
| 框架内置“媒体段、编码器图、编码结果池、多轴位置”四个概念 | 仍然把“编码器 → 文本模型”这条流水线写死在框架里 |
| 把 `run` 也 trace 成静态图，运行时没有 Python | “有没有图片”这类分支很难写 |
| 各部分独立部署、运行中扩缩容 | 需要代理、协议版本和跨实例的故障处理；停机重启已经够用 |
| `Stage` 与 `Engine` 合成一个类 | 编码器会带上一堆无效参数 |
| `ranks=[1, 2]` 用一层列表 | 分不清是 TP=2 还是两个副本 |
