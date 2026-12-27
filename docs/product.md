# OpenInfer 产品形态

> 2026-12-27 · 第一版。代码片段省略用户模型层、权重和算子的具体实现。可运行示例见 [Qwen3.5](../examples/qwen3_5/Qwen3.5-4B.py) 和 [Ring Attention](../examples/ring_attention/ring.py)。

## 1. 产品定位

OpenInfer 是一个与模型架构无关的推理运行时。第一版面向单机，支持一台机器上的多个 rank。用户用 CUDA 写算子，用 Python 组合计算、安排放置、选择资源管理策略。一份部署由一个 Python 程序启动。

有两项决定贯穿整个设计。

1. **取消 Prefill 和 Decode 在框架中的特殊地位。** 用户可以给计算入口起任何名字，声明任意数量的入口。框架不规定阶段的数量、顺序、输入输出，也不根据一次处理的 token 数猜测该执行哪张图。
2. **先构建请求的执行计划，再执行。** 每个请求调用一次普通 Python 函数 `run(p, req)`。函数中的计算调用记录依赖并返回逻辑结果。函数返回后，框架检查完整计划，安排计算、合批、搬运和回收。

用户可以用自己或 AI 针对目标设备编写的算子。框架提供稳定的算子接口、编译和运行环境，不要求接入指定的模型算子库，也不替用户决定并行算法。

## 2. 一个模型交付什么

```text
my-model/
  kernel/       # .cu 算子和共用的头文件
  model.py      # 参数、状态、计算入口
  serve.py      # 请求流程、放置、资源策略、启动
```

这是推荐的组织方式。小模型可以把 Python 写在同一个文件里。用户安装 OpenInfer、准备好权重后，运行 `python serve.py` 就能启动服务，无需修改框架源码。

| 用户决定 | 框架负责 |
|---|---|
| 一个算子怎么算，接受什么形状、类型和步长 | 编译、检查调用、提供工作区和执行流 |
| 如何根据输入元数据确定采样、缩放和分组规则 | 按算子声明和图中的维度关系推导各入口的输出形状 |
| 权重从哪里来，怎么切分和组合，哪些模块共用参数 | 按声明加载、重排，在兼容的图之间共享 |
| 每个入口读写什么，输入能否分块，结果给谁 | 追踪计算图、检查依赖、保留必要的结果 |
| 使用哪些 rank、几个副本、如何并行、哪里通信 | 创建通信组，按放置搬运数据，等待完成后释放 |
| 显存预算、布局、调度和缓存策略 | 规划显存，执行准入、合批、抢占、恢复和取消 |

## 3. 用户怎么写

### 3.1 常见模型只写一个入口

普通的自回归模型可以用同一张图处理输入和后续生成。假设用户在 `model.py` 中用 `@oi.entry(chunkable=True)` 声明了 `Model.forward(step)`，采样头按 `step.sample_indices` 选择需要输出的位置。

```python
import openinfer as oi
from model import Model, config

ckpt = "/models/example"
lm = oi.Engine(Model(config), ckpt, ranks=[[0]], memory=20 << 30, max_seq_len=8192)

def run(p, req):
    return oi.generate(p.lm.forward, req.tokens)

oi.serve(run, lm=lm)
```

`oi.generate` 是 Python 层的便捷函数。读入一条长序列时，无论框架把它分成几块，只有最后一块的末位需要采样。中间块对应的 `step.sample_indices` 为 `-1`，只更新状态，不消耗采样随机数。首个 token 产生后，框架把生成结果逐步送回同一入口。调度器无需识别 `generate` 这个名字。

### 3.2 复杂模型可以有多个入口

考虑一种非对称计算。第一部分读完整段输入，第二部分只看末尾一段，后续每一步都要运行两部分。下面省略用户自己的层实现和权重声明，`cfg.hidden` 是隐藏维度。

```python
import openinfer as oi

mix = oi.op("kernel/mix.cu")

class Model(oi.Module):
    def __init__(self, cfg):
        self.cfg = cfg
        self.backbone = Backbone(cfg, mix)
        self.refiner = Refiner(cfg)
        self.head = SamplingHead(cfg)

    @oi.entry(chunkable=True)
    def read(self, step):
        return self.backbone(step)

    @oi.entry(reuse=lambda m: oi.Input([oi.T, m.cfg.hidden], oi.bf16))
    def refine(self, step, hidden):
        x = self.refiner(step, hidden)
        return self.head(step, x)

    @oi.entry
    def advance(self, step):
        h = self.backbone(step)
        x = self.refiner(step, h)
        return self.head(step, x)
```

三个入口使用同一个模型对象。`read` 和 `advance` 引用同一份 `backbone`。`refine` 接收带有原序列位置的输入，读取已有上下文，只更新自己声明的局部状态。它不会把这段输入再追加到序列末尾。

用户在 `serve.py` 里连接这些入口。

```python
def run(p, req):
    h = p.lm.read.scan(req.tokens)
    first = p.lm.refine(h[-128:])
    return p.lm.advance.loop(first)
```

这里的 128 是这个模型的规则。换成其他模型，可以改成别的范围、传给多个消费者，或者直接省去整个中间步骤。

| 写法 | 用户表达的意图 | 框架可以做什么 |
|---|---|---|
| `f(x)` | 完整执行一次 | 将不同请求的兼容调用合批 |
| `f.scan(x)` | 按顺序处理可分块的输入，跨块延续状态 | 根据当前预算选块长，逻辑上按原顺序拼接输出 |
| `f.loop(first)` | 从首个结果开始，将输出反馈给下一步 | 在运行时驱动循环，动态加入和移出请求 |

上例采用 token 流的输出规则。`first` 已经是第一个生成结果，计入生成上限。若它是 EOS，或用户只要一个 token，就不再运行 `advance`。是否向客户端发送该结果遵循请求的停止规则。Python 不进入逐 token 循环。

### 3.3 视频输入如何在执行前确定 token 数

**模型定义输入形状到输出形状的关系。请求确定本次输入的具体尺寸，调度器决定用几个批次算完。** 只要输出形状能由输入形状推导，构建计划时就能给编码结果安排位置，无需先执行编码器。

以一个按帧组独立编码的视频模型为例。采样和缩放后有 32 帧，每帧为 1024 × 1024 像素。每 2 帧组成一组，空间上按 16 × 16 像素切块，再将相邻的 2 × 2 个块合成一个向量。

| 计划中已知的量 | 计算 | 结果 |
|---|---|---:|
| 帧组数 | 32 ÷ 2 | 16 |
| 每组输出的向量数 | (1024 ÷ 16 ÷ 2) × (1024 ÷ 16 ÷ 2) | 1,024 |
| 视频特征占用的 token 数 | 16 × 1,024 | 16,384 |

这里每个向量占一个 token，时间戳和分隔符由模型另外加入。假设编码器每批最多容纳 4 组，且没有其他限制，16 组可以分 4 批执行。批次划分不改变输出位置。若模型要求跨组联合计算，用户就应把整个视频交给一个入口，框架不能擅自拆组。

下面的请求只带一个视频。`video_spec` 和 `layout` 是用户的 Python 函数，前者读取媒体元数据并确定采样和缩放方案，后者根据各组输出长度和时间戳排布文本。两者都不读取像素或编码结果。

```python
def run(p, req):
    if not req.media:
        return oi.generate(p.lm.forward, req.tokens)
    video = req.media[0]
    spec = video_spec(video)
    frames = p.decode_video(video, spec)
    features = [p.vision(frames=frames[group]) for group in spec.groups]
    tokens, starts = layout(req.tokens, spec, [x.shape[0] for x in features])
    media = [x.at(start) for x, start in zip(features, starts, strict=True)]
    return oi.generate(p.lm.forward, tokens, media=media)
```

`spec.groups` 是采样后各组的帧切片。`decode_video` 是用 `oi.host(decode_video, out=describe)` 注册的 CPU 函数，输出形状由 `spec` 给出。`vision` 是无状态的 `oi.Stage`。执行 `run` 时，Python 遍历已知的切片，`frames[group]` 记录数据依赖，`x.shape[0]` 读取框架推导出的行数。每组只写一次输出长度的计算规则，排布 token 时直接使用推导结果。

等 `run` 返回后，框架才实际解码、执行视觉计算并把结果放到指定位置。前缀缓存沿用绑定位置上的特征标识和行号，避免占位 token 相同、视频内容不同的请求误用缓存。

### 3.4 放置与资源策略单独选择

回到第 3.2 节的多入口模型。假设它已经实现了按 `tp` 分片的构造函数。下面把同一份 `run` 部署成两个副本，每个副本使用两个 rank。

```python
def build(groups):
    return Model(config, tp=groups["tp"])

lm = oi.Engine(
    build, ckpt,
    ranks=[[0, 1], [2, 3]],
    groups={"tp": 2},
    memory=20 << 30,
    max_seq_len=8192,
    kv=oi.KVManager(index=oi.HashIndex()),
)

oi.serve(run, lm=lm, devices=[0, 1, 2, 3])
```

`ranks` 的外层列出副本，内层列出协同工作的 rank。`devices` 把逻辑 rank 映射到物理 GPU。`memory` 是每个 rank 上这个 Engine 的预算。用户也可以通过 `module.ranks` 指定模块在副本内的放置。

策略沿用现有的组件配置方式。比如把 `oi.HashIndex()` 换成 `oi.NoIndex()` 就能关闭前缀索引。显存布局从框架提供的预设中选，算子通过约定的形状和步长访问数据。配置与算子要求冲突时，启动报错并指出具体入口和张量。

## 4. 两次建图各解决什么问题

| 时机 | 产物 | 已知信息 |
|---|---|---|
| 服务启动时 | 每个入口在各 rank 上的计算图 | 算子、参数、状态读写、形状约束、放置及资源上限 |
| 每个请求进入时 | 本次请求的执行计划 | 输入元数据、可推导的输出形状、入口之间的依赖、切片和位置、怎样迭代和返回 |
| 执行过程中 | 每一步实际提交的批次 | 已就绪的数据、可恢复前缀、空闲显存、其他请求和停止条件 |

**计划确定计算依赖，运行时决定执行时机。** 两个请求可以走不同分支，又在同一入口合批。一次只剩一个输入 token 的 `read` 仍然执行 `read`。循环次数可以在运行时确定，计划中只需记录循环体和退出规则。

`run` 可以读取请求已有的信息，使用普通 Python 的条件和循环。调用注册的 CPU 函数或 GPU 入口只会得到逻辑结果。切片、传参、绑定位置都能记录到计划里。用户在 `run` 中对未计算的结果执行 `if`、转 NumPy 或遍历未知长度的列表时，框架应指出依赖尚未求值，不偷偷提前执行。

**形状推导的边界。** 框架可以沿计算图传播已声明的维度关系，无法从任意 Python 函数或 CUDA 实现中猜出输出长度。第 3.3 节的例子要求采样方案能确定帧数、分组和所需的时间戳。媒体头信息不足时，可能还需要读取封包索引。若分组取决于实际像素内容，就不能用估算值安排 token 位置。首版要求影响计划结构的信息在建计划时已知，缺失时明确报错。执行时也要校验实际输出是否符合声明。

## 5. 从一行切片看框架该承担什么

在第 3.2 节中，`h` 逻辑上包含全部输出。假设有 10 万行，每行 4096 个 BF16 元素。保存全部输出约需 781 MiB，末尾 128 行只需 1 MiB。

框架在看到完整计划后，可以发现只有 `refine` 读取 `h[-128:]`。执行 `read` 时仍需完成影响状态的计算，但跨块只需保留最后 128 行输出。用户不用再写一遍 `keep_tail=128`。如果还有另一个消费者读取前面的行，必须一起计算它的需求。

**前缀缓存也要遵守这个约束。** 假设输入长 1000，前 990 个位置有可复用的状态，但缓存里没有对应的中间输出。只算剩下的 10 行，无法得到 `[872, 1000)` 这 128 行。

框架找到不晚于位置 872、能同时恢复所有必要状态的最近恢复点。例如可用快照每 64 个位置一份，最近一份在 832，就从 832 继续计算，只保留最后 128 行。找不到有效恢复点就从头算。重算写入请求私有空间，不能改动其他请求正在复用的数据。

## 6. 共享与隔离

| 资源 | 默认行为 |
|---|---|
| 权重 | 同一 Engine、同一 rank 上，引用同一个参数且分片和布局一致的图只加载一次。不同进程独立计费 |
| 临时显存 | 串行执行的图可以复用同一块空间，按峰值规划。并发执行的图必须考虑生命周期重叠 |
| 只读结果 | 可以有多个消费者。最后一次读取和搬运完成后，空间才可回收或留作缓存 |
| 请求状态 | 框架按请求管理。多个入口可以读写同一组状态，写入有明确先后，已共享的前缀不可原地覆盖 |
| 跨 rank 数据 | 用户声明放置和数据依赖。框架安排搬运，传输完成前保留两端资源 |

使用 `CacheGroup.paged` 和 `CacheGroup.state` 表达分页数据和定长状态，允许模型只使用其中一种或都不用。只读输入沿用值句柄。用户声明哪些数据可复用、哪些状态需要更新，框架从图中收集实际读写关系。不能可靠推导的位置推进和重放语义由用户显式声明。

`@oi.entry` 的 `chunkable` 决定输入能否分块，`prefix_cache` 决定前缀能否跨请求复用。默认允许 `scan` 共享，整段调用默认私有。用户可用 `@oi.entry(prefix_cache=True)` 让整段调用只处理未命中的部分，也可以用 `@oi.entry(chunkable=True, prefix_cache=False)` 让分块计算保持私有。

上例中的 `refine` 如需改写已有的分页缓存，可在 `@oi.entry` 中加上 `rewrite_kv=True`。框架提前为可能改写的页分配私有空间，算子通过 `step.paged(group).write_slots` 写入原位置，序列长度保持不变。

同一请求在入口之间切换时，由运行时统一管理资源。取消后停止提交后续计算，已提交的工作安全结束后再回收。被抢占后若丢失了仍要读取的中间结果，恢复过程必须把它补齐。

## 7. 第一版边界

- 保留 `Stage` 作为无状态、单次执行的简便入口。`Engine` 支持共享参数和状态的多张命名图。两者共用计划和资源管理机制。
- 先支持固定 rank 拓扑内的多入口执行、模块放置、跨 rank 值传递和副本调度。不同 rank 组之间迁移可写状态、改变并行切分时重排状态，单独设计。
- 用普通单入口模型、需要尾段重放的多入口模型、只有循环状态的模型和按帧组编码的视频模型验证接口。框架核心不得出现特定模型名或针对入口名字的分支。
- 每个复用位置的入口接收一个带原始位置的张量。`reuse` 接受 `oi.Input([oi.T, ...], dtype)` 或接收模型实例并返回该规格的函数。入口方法无需参数注解。一个输出可以被多次切片、消费。每个请求保留的总行数上限为 `max_tokens`，同一输出的重叠范围只计一次。
- 入口表、权重和每个 rank 的显存预算在初始化时确定。每次请求选择一个副本，执行一条有状态的生成路径。

实现细节见[架构](design.md)、[程序与 Stage](stages.md)和[实施与验证](plan.md)。
