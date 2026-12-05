# OpenInfer 设计文档

> 状态：主干与第一批待定问题均已确认。标注「建议」的内容在讨论中提出，但尚未最终确认。仍待细化的事项见第 11 节，关键决策及其原因见附录 A。

---

## 1. 定位与目标

OpenInfer 是一个**用于真实 serving 的 LLM 推理框架**，同时要**便于扩展**：在它上面可以方便地替换各个部件，验证系统层面的新想法。例如：“只用 SSD 做 KV pool、不用 DRAM，延迟能不能藏住？要藏住，需要满足什么条件？”验证有效的方案，可以直接用于线上服务。

**优先级**（「建议」）：正确性与稳定性 > 性能 > 可扩展性 > 可观测性 > 迭代速度。

也就是说，生产可用是底线，扩展性不能以牺牲线上的稳定性和性能为代价。例如：扩展点在不使用时必须零开销。

**范围**
- 只做 LLM 推理：KV cache、continuous batching、prefill / decode 是一等概念。
- 部署场景：数据中心多卡 / 多机。
- 硬件：设备抽象按多后端设计，先只实现 CUDA。
- 第一版对外发布：M0 + M1（见第 9 节）。

---

## 2. 核心概念：原语与组件

> **OpenInfer = 内核提供的少量原语 + 由原语和其他组件递归构造出来的组件。全局只有一种组合机制：用户在 Python 里写出配置树，Rust 按注册表构造出对应的对象树，并在构造前统一校验。**

### 2.1 原语（共 7 项）

原语由内核提供，所有组件共同依赖，需要长期稳定。一样东西成为原语的标准是：它必须由框架统一管理，或者承载着不能被组件破坏的不变量。

| 原语 | 负责什么 | 保证的不变量 |
|---|---|---|
| **设备与内存** | 枚举设备；分配显存区域和锁页主机内存 | 所有显存都经由它分配，框架随时知道总量和余量 |
| **stream 与 event** | 创建 stream；记录 / 等待 event；CUDA Graph 捕获与重放 | 跨 stream 的依赖必须显式表达 |
| **块存储** | 在内存区域上按固定大小切块；分配和回收；引用计数；租约；预留空块；为推测解码预留回滚能力 | 引用计数大于 0 或被租用的块不能被释放或覆盖；重复释放会被检测到；空块永不分配 |
| **传输** | 在存储层级之间异步搬运一组块；返回完成事件 | 传输完成之前，源块和目标块都被钉住 |
| **通信组** | 按组名（如 `"tp"`）为一组 rank 创建通信器、IPC 缓冲区 | 通信器由框架创建和销毁，算子只能使用 |
| **算子调用** | 按 Python 侧的算子声明加载算子包、查找算子；构造 `oi_context_t` 并调用算子 | 声明的算子必须在包里找到；建图时检查张量个数与 dtype 符合声明 |
| **追踪** | 区间、瞬时事件、计数器；CPU 和 GPU 时间戳 | 某个类别关闭时，它的打点零开销 |

调度器、KV 管理器、执行器、显存规划器、采样器等都是**组件**，可以被整体替换。每个原语的具体函数签名在 M0 实现时确定。

### 2.2 组件与组合规则

1. **只有一种组合机制**：trait + 工厂函数 + 注册名。组件可以包含组件，任意嵌套，但每一层都用同一种机制（类似 PyTorch 的 `nn.Module`），不会出现每层各有一套插件系统的情况。
2. **配置树与对象树一一对应**：树上任何节点都可以是内置实现，也可以是自己的实现。替换可以发生在任意粒度，包括整个子系统。
3. **trait 按需提取**：一个东西只有在已有、或马上会有第二种实现时，才抽成 trait；在那之前它就是具体结构体。扩展点随需要逐步长出来，不必提前预测。
4. **不变量由原语保证**：组件写错了，会在原语层被发现。
5. **需要提前想清楚的只有三样**：原语、组合机制、算子 C ABI。

### 2.3 组合机制

- **Python 只生成配置树**：`oi.HBM()`、`oi.KVManager(...)` 等是轻量的描述对象，最终得到一棵纯数据的树，每个节点是“注册名 + 参数 + 子节点”。
- **Rust 统一构造**：注册表保存“注册名 → 工厂函数”，从根节点递归构造对象树。
- **注册**：组件用注册宏登记（底层使用 `inventory` 这类 crate），编译进同一个二进制即自动生效，不需要修改框架代码。
- **第三方组件无需 Python 绑定**：可以直接用通用写法 `oi.Component("my_nvme_tier", queue_depth=64)`；想要更好用的接口，再补一个薄的 Python 包装类。
- **校验**：参数用 serde 做类型检查；每个组件声明“需要什么、提供什么”（例如 `需要: rdma`、`提供: 逐层同步点`），组装器在构造前统一检查。
- **配置可存档**：配置树是纯数据，可以保存成文件，用于复现实验或线上配置。

### 2.4 示例

```python
import openinfer as oi

kv = oi.KVManager(                                            # 默认 KV 管理器
    layout    = oi.Paged(block_size=16),
    index     = oi.Radix(),
    tiers     = [oi.HBM(size="4GB"),                          # 小暂存区
                 oi.Component("my_nvme_tier", queue_depth=64)],   # 自己写的组件
    policy    = oi.Component("my_tier_policy", lookahead=2),
    transport = oi.CudaCopy(),
)
```

同一个实验可以在不同粒度上动手：只写一个存储层级；再换掉层级策略，自己控制预取；或者整个 `KVManager` 自己实现，底下照样使用内核的块存储、传输和追踪原语。

---

## 3. 总体架构

```
┌──────────────────────────────────────────────────────────────┐
│ Python：定义模型、写出组件配置树（不在请求路径上）              │
└────────────────────────────┬─────────────────────────────────┘
                             │ PyO3：配置树（纯数据）交给 Rust
┌────────────────────────────▼─────────────────────────────────┐
│ openinfer-core（Rust）                                        │
│  组装器：配置树 → 校验 → 查注册表 → 构造对象树                  │
│  组件：调度器 · KV 管理器 · 执行器 · 采样器 · ……（内置 / 第三方）│
│        NixlTransport / NixlStorage（可选 feature）             │
│  ──────────── openinfer-api：原语 + 组合机制 ────────────      │
│  原语：设备与内存 · stream/event · 块存储 · 传输 · 通信组        │
│        · 算子调用 · 追踪                                       │
│  服务：HTTP / OpenAI 兼容 · tokenizer · 流式输出                │
└──────────────────────────────┬───────────────────────────────┘
                               │ 算子 C ABI（系统唯一的二进制 ABI）
                      ┌────────▼─────────┐
                      │ 算子包 .so        │
                      └──────────────────┘
```

### 3.1 仓库结构

```
crates/
  openinfer-api/      原语接口 + 组合机制 + 已提取的组件 trait（semver 管理）
  openinfer-core/     框架本体：内核机制、组装器、内置组件、服务（按 cargo feature 选择）
  openinfer-python/   PyO3 绑定，生成 openinfer._core
python/openinfer/     Python 包
  openinfer-cuda-sys/ CUDA 运行时 shim 的 FFI 声明
backends/cuda/        CUDA 后端
  include/openinfer/kernel_abi.h   算子 C ABI
  include/openinfer/runtime.h      运行时 shim（设备、显存、stream、event 等非计算调用）
  runtime/            运行时 shim 实现，Rust 编译期链接
models/qwen3_5/kernels/  Qwen3.5 模型自带的算子包，用 CMake 独立编译成 .so
docs/                 设计文档
```

**框架本身不带任何算子**，也不在 Python 侧预先注册任何算子。算子全部由模型作者自己写、自己注册，算子包与模型放在一起，独立编译、运行时加载。

所有 CUDA 相关代码放在 `cuda` feature 之后：关闭该 feature 时，框架中与 GPU 无关的部分（注册表、组合机制、显存规划算法、调度逻辑等）可以在没有 GPU 的机器上编译和测试。

### 3.2 进程与线程模型

- **一个 rank 一个进程，一个进程只用一张卡**：进程启动时按 local rank 选定 GPU，之后不再切换。多 rank 之间靠通信组（NCCL、IPC 缓冲区）协作，不共享进程。
- **进程内只有一个设备线程调用 CUDA**：主线程在 Python 中建图，调用 `engine.serve()` 后转为设备线程，负责执行器驱动循环、算子发射和传输提交。arena、stream、event、算子实例都在这个线程上创建和使用。
- **其他线程不碰 CUDA API**：HTTP 服务、tokenizer、调度器的 CPU 计算等放在其他线程，与设备线程之间通过通道和锁页暂存区交换数据。
- **GPU 并发靠多条 stream，不靠多线程**：一个设备线程可以驱动多条 stream（计算、拷贝等），依赖用 event 显式表达；CPU 调度与 GPU 计算的重叠靠异步提交和双缓冲实现。

---

## 4. 扩展方式

| 扩展对象 | 怎么接入 |
|---|---|
| 各种组件（调度、KV 策略、前缀索引、执行器、采样器、logits 处理器……） | **源码级**：实现 `openinfer-api` 的 trait，放在主仓库，或放在自己的仓库并构建自己的发行版 |
| 传输、存储 | **源码级**同上；需要二进制扩展时，给 **NIXL 写后端插件**，经 `NixlTransport` / `NixlStorage` 组件接入 |
| 算子 | **算子包**：遵循算子 C ABI，由模型作者编写，并在 Python 侧声明每个算子 |

整个系统只有**一套二进制 ABI：算子**。其余边界都是 Rust trait，按 semver 管理。

**第三方发行版示例**

```toml
# my-openinfer/Cargo.toml
[dependencies]
openinfer-core = { version = "0.1", features = ["cuda", "radix", "nccl"] }
my-tier        = { path = "../my-tier" }   # 实现 openinfer_api::StorageTier
```

```rust
// my-tier/src/lib.rs
use openinfer_api::{StorageTier, register_component};

pub struct MyNvmeTier { /* ... */ }
impl StorageTier for MyNvmeTier { /* ... */ }

register_component!("my_nvme_tier", MyNvmeTier::from_config);
```

---

## 5. 算子 C ABI

完整定义见 `backends/cuda/include/openinfer/kernel_abi.h`。

**通用规则**
- 所有 C 结构体的首字段都是 `struct_size`，新字段只能追加在末尾；
- 每个算子包导出 `oi_abi_version()`，加载时做版本协商，不兼容就拒绝加载并给出明确报错。

```c
typedef int32_t (*oi_op_fn)(
    const oi_context_t* ctx,                    // 框架创建的资源：通信器、算子私有状态……
    const oi_tensor_t* inputs,  int32_t n_inputs,
    oi_tensor_t*       outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,
    void* workspace,   size_t workspace_bytes,
    void* stream);

// 每个算子条目可选提供
size_t  workspace(const oi_tensor_t* max_inputs, int32_t n, const void* attrs, size_t len);
int32_t init(const oi_init_args_t* args, void** op_state);   // 建图后调用一次
void    destroy(void* op_state);

// 包入口
uint32_t             oi_abi_version(void);
const oi_op_entry_t* oi_kernel_package(uint32_t abi_version, int32_t* count);
```

- **算子是纯计算**：不分配显存、不创建 stream。workspace 由显存规划器统一分配；通信器、IPC 缓冲区、cuBLAS handle 等资源由框架创建，经 `oi_context_t` 传入。
- **算子包只提供「名字 → 函数」**：条目只有名字和 `run` / `workspace` / `init` / `destroy` 函数，不带任何描述信息。
- **Python 侧的声明是唯一依据**：模型作者注册算子时写明名字、算子包路径、各输入输出的 dtype 和 attrs 的结构，Rust 按声明加载算子包、按名字找到实现。模型没用到的算子不会进入注册表。

  ```python
  rmsnorm = oi.register_op(
      "rmsnorm_bf16",
      package = "models/qwen3_5/kernels/build/libqwen35_kernels.so",
      inputs  = [oi.bf16, oi.bf16], outputs = [oi.bf16],
      attrs   = oi.Attrs(eps=oi.f32, weight_offset_one=oi.i32),
  )
  ```
- **attrs**：按声明的字段顺序、C 结构体的自然对齐规则打包（标量 `i32/i64/u32/f32/f64/bool` 与定长数组）；没有 `struct_size` 头，算子应检查 `attrs_len == sizeof(结构体)`。
- **校验**：声明的算子必须在包里找到；构建执行计划时检查张量个数与 dtype 符合声明；**形状不做校验**。
- **CUDA Graph 约束**：`run` 只能往传入的 stream 上提交工作（不同步、不分配、不做同步拷贝），以便被捕获；每步都会变的值（序列长度、块表、位置等）必须放在显存张量里，形状和 attrs 会被固定进 graph。

---

## 6. 默认组装

> 下表不是规范，只是默认组装里最上层的几个组件槽位。槽位下面需要替换什么，就在那时提取 trait。

| 槽位 | 回答的问题 | 内置实现（计划） |
|---|---|---|
| `Scheduler` | 每一步调度哪些请求、各多少 token | 分开发射（M0）/ 合并式 chunked prefill（M1） |
| `KvLayout` | KV 在显存里怎么放 | paged(block_size) |
| `PrefixIndex` | 哪些块存的是哪段前缀 | none / radix（/ hash） |
| `StorageTier` | KV 存在哪几级 | HBM（/ 主机内存 / NIXL 存储） |
| `TierPolicy` | 级间何时写下、何时预取 | （M3：write-through 等） |
| `Transport` | 字节怎么搬 | cuda_copy / nccl（/ NIXL） |
| `LoadMode` | 整段加载还是逐层加载 | 整段（/ 逐层） |
| `ControlPlane` | 多 rank 时谁做决策 | 中心控制器 |
| `Executor` | 并发槽位、CUDA Graph 分桶、阶段切分 | 串行 N=1（/ 双 micro-batch N=2） |
| `Sampler` | 从 logits 得到下一个 token | greedy / top-k / top-p / min-p 等 |
| `LogitsProcessor`（链） | 采样前对 logits 做什么处理 | 重复惩罚 /（语法掩码：结构化输出） |
| `ParallelPlanner` | 生成 `ParallelConfig` | 手动指定 |

**注意**：`KvLayout` 和 `PrefixIndex` 是两个独立的槽位。分页回答“怎么放”，radix tree 回答“哪些块是哪段前缀”，两者可以组合。

**例：HiCache + Mooncake 只是其中一种组合**

```python
oi.KVManager(
    layout    = oi.Paged(16),
    index     = oi.Radix(),
    tiers     = [oi.HBM(), oi.HostMemory(size="128GB"),
                 oi.NixlStorage(backend="mooncake", master="...")],
    policy    = oi.WriteThrough(),
    transport = oi.NixlTransport(backend="mooncake"),
    load_mode = oi.Layerwise(),
)
```

组装器在构造前校验组合是否合法，例如 Mooncake 后端需要 RDMA，`Layerwise` 需要执行器提供逐层同步点。

---

## 7. 子系统

### 7.1 模型定义与并行
- 模型在 Python 里定义，建图完成后控制权交给 Rust，Python 不在请求路径上。
- **显式并行模块 + `ParallelConfig`**（Megatron 式），同一份模型代码支持不同并行度。
- 模块注册时声明：本 rank 的权重分片、通信算子及其所属通信组、本 rank 的 KV head 范围。
- 通信也是普通算子，经 `oi_context_t` 拿到通信器，可以被 CUDA Graph 捕获。
- 多 rank 时每个 rank 各自运行 Python 构建自己那一片图。「建议」启动时各 rank 上报执行计划的 hash，由控制器比对，防止图不一致导致死锁。

### 7.2 权重加载
- **默认运行时切分**：直接读取 HuggingFace 原始 safetensors，每个 rank 只读自己需要的字节，在 CPU 上完成切分、转置、RoPE 重排、融合。
- **可选预处理缓存**：首次加载时自动生成按显存布局存放的缓存，以后启动时顺序读取、一次拷贝到显存。缓存 key 包括模型、TP 配置、dtype、框架版本，任一变化即失效并重新生成。
- 由于出错时采用崩溃重启（7.10），加载速度直接决定故障时的服务中断时长。

### 7.3 显存规划
- 分配顺序：**权重（固定）→ 激活与 workspace（规划后的峰值）→ 剩余按比例全部给 KV**。
- 建图后静态规划：按最大形状计算大小，按生命周期区间做偏移分配（贪心：按大小降序 + 最佳空隙），复用激活显存。workspace 作为只覆盖单个算子的 tensor 一并规划。
- 地址固定，天然兼容 CUDA Graph。
- 支持 **N 份激活区**，N 由执行器声明。第一版 N=1，接口从 M0 起保留。

### 7.4 KV 子系统
统一原语：**把一组块从位置 A 搬到位置 B**。PD 交接、分层缓存、前缀共享都是这个原语加上不同的策略。

| 部分 | 归属 | 职责 |
|---|---|---|
| 存储 | 块存储原语 + `StorageTier` | 块字节布局、物理块分配回收、kernel 读取的页表 |
| 搬运 | 传输原语 + `Transport` | 异步 `move(src, dst) → 完成事件` |
| 元数据 | 原语 | 序列 → 逻辑块 → (层级, 物理块号)；引用计数；租约（搬运中的块被钉住） |
| 策略 | `PrefixIndex` / `TierPolicy` / `Scheduler` | 分配、驱逐、前缀匹配、交接目标、预取 |

- 块存储预留一个永不分配的**空块**，供 CUDA Graph 补齐时的假请求使用。
- 块存储为推测解码预留**回滚若干 token** 的能力。
- 多 rank 下一个逻辑块 = 各 rank 上的分片；块元数据记录产生时的并行配置（TP 大小、head 范围）。
- 跨实例共享需要块的全局名字（「建议」内容寻址：hash(模型 + 前缀 token)）。

### 7.5 调度与控制约定
- 第一版只实现**中心控制器**。
- **prefill 与 decode**：M0 内置调度器分开发射（与原型一致，便于对照）；`StepPlan` 从一开始就能表达混合 batch；M1 加入合并式调度器作为第二种实现，届时提取 `Scheduler` trait。
- 策略类组件（调度、KV 策略）遵循**事件驱动**约定：输入事件 + 只读状态，输出决策；内核持有权威状态。这是内部约定，不是对外 ABI。
- **时间和随机数都作为输入**：事件带内核打的时间戳，另有周期性 `Tick` 事件；SDK 提供固定种子的 HashMap 和由事件派生种子的随机数。默认确定，先不做强制校验。
- 为将来的多拓扑预留的不变量：每一步所有 rank 拿到同一份计划和块操作；块操作在各 rank 上的执行顺序一致。

### 7.6 执行
- 执行计划 = 线性算子序列。
- **CUDA Graph 分桶**：decode 按桶列表（可配置，如 batch 1、2、4、…、256）在启动时预录制，实际 batch 向上补齐、空位用指向空块的假请求填充；运行时不再录制。prefill 和混合 batch 不使用 graph，直接逐个发射。分桶策略属于执行器，可替换。
- 流水线驱动：CPU 调度与 GPU 计算重叠，用双缓冲的步元数据和 event 衔接。
- **双 micro-batch 重叠**（M4）：阶段切分由执行器决定，默认实现以声明了通信组的算子为边界切分，模型代码无需改动。

### 7.7 采样
- `Sampler` 是组件槽位，内部调用采样算子（由模型的算子包提供 argmax、top-k / top-p 等），每个请求的采样参数以张量形式传入；支持返回 logprobs。
- **结构化输出**：`Sampler` 之前的 `LogitsProcessor` 链中的一种处理器，由语法引擎在 CPU 上计算掩码，与 GPU 前向重叠。
- **推测解码**：跨调度、KV、执行三部分，以后作为这几个组件的组合实现；M0 / M1 不做，块存储预留回滚能力。

### 7.8 统一时间线追踪（M0）
回答“延迟藏住了吗”这类问题，必须能看到时间线，所以追踪是原语之一。
- **打点位置**：每层 / 每个算子的 kernel 起止（GPU 侧用 CUDA event，兼容 CUDA Graph）、每次传输的提交与完成、调度决策、队列长度、KV 块的分配与驱逐。
- **输出**：Perfetto 时间线 + 汇总统计（如每层等待传输的时间、每步 CPU 调度耗时）。
- **开销**：按类别开关，关闭时零开销。
- **事件录制**（M1 之后）：作为追踪的一个类别，录下策略组件收到的事件流，用于本地回放复现问题，默认关闭。
- **扩展**：`openinfer-api` 暴露打点接口，自定义组件可以往同一条时间线上打点。

**示例：SSD 做 KV pool**。实现一个 NVMe 的 `StorageTier`（或使用 NIXL 的 GPUDirect Storage 后端），配置 `tiers=[HBM(小暂存区), NVMe(...)]`，跑负载，看时间线中每层是否在等传输。粗估（Llama-3-8B，每 token KV ≈ 128 KB）：
- decode 时每步从 SSD 读全量 KV 需要 TB/s 级带宽，远超 NVMe，藏不住。可行条件是：每步需要从 SSD 读取的字节数 ÷ SSD 带宽 ≤ 这一步的计算时间（逐层流水时每层都要满足）。也就是说，HBM 要放得下每步的工作集，或者配合稀疏 attention 大幅减少读取量。
- 前缀复用时，从 SSD 读回 KV 很可能比重新计算便宜。

### 7.9 服务
- Rust 实现 HTTP / OpenAI 兼容接口、tokenizer、流式输出，请求路径上没有 GIL。

### 7.10 错误处理与故障恢复
- **组件非法决策或 panic**：debug 与 release 构建下都**直接崩溃**，由外部进程管理器重启。内核一旦发现不变量被破坏就立即停止，不带着可疑状态继续运行。因此**启动速度很重要**（权重预处理缓存、CUDA Graph 录制耗时等是后续优化点）。
- **请求超时与取消**（M0）：客户端断开、超时、主动取消时，从调度器移除请求；仍在 GPU 上执行或传输中的块延迟到该步结束 / 传输完成后再释放。
- **rank 故障**：通过心跳与 NCCL 操作超时检测，检测到即让整个实例退出、由外部重启，不做局部恢复。实例前面的路由层可以把失败请求重新发给其他实例。

### 7.11 构建与分发
- **只发布源码，安装时编译**：框架需要 Rust 工具链，算子包需要 nvcc。
- 安装时检测本机 GPU，**只为本机架构编译**，缩短编译时间并得到原生代码。
- 线上部署时编译发生在构建容器镜像阶段，不影响服务启动速度。
- NIXL 等依赖较重的组件放在可选 cargo feature 后面。

---

## 8. Python 使用示例

```python
import openinfer as oi

gemm = oi.register_op("gemm_bf16_sm90", package="kernels/libllama_kernels.so", ...)  # 模型自己的算子
par = oi.ParallelConfig(tp=4)

class LlamaBlock(oi.Module):
    def __init__(self, cfg, par, layer, arch):
        nh, nkv = cfg.nh // par.tp, max(cfg.nkv // par.tp, 1)
        self.qkv  = oi.QKVParallelLinear(cfg, par, kernel=f"gemm_bf16_{arch}")
        self.attn = oi.ParallelAttention(cfg, par, layer,
                                         kernel=f"gqa_attn_nh{nh}_nkv{nkv}_hs{cfg.hs}_{arch}")
        self.o    = oi.RowParallelLinear(cfg, par, reduce="allreduce_nccl", group="tp")

engine = oi.Engine(
    Llama(cfg, par, arch="sm90"),
    weights   = oi.Weights("model.safetensors", cache=True),
    scheduler = oi.SeparatePD(max_batched_tokens=8192),
    kv        = oi.KVManager(layout=oi.Paged(16), index=oi.Radix(),
                             tiers=[oi.HBM()], transport=oi.CudaCopy()),
    executor  = oi.Serial(graph_buckets=[1, 2, 4, 8, 16, 32, 64, 128, 256]),
    sampler   = oi.TopP(),
    trace     = oi.Trace(categories=["kernel", "transfer"]),
)
engine.serve(port=8000, request_timeout="60s")     # 之后控制权在 Rust
```

---

## 9. 路线图

| 阶段 | 内容 | 验证的是什么 |
|---|---|---|
| **M0 骨架** | 7 项原语 + 组合机制；统一时间线追踪；算子 C ABI + 加载器 + 注册表；Qwen3.5 算子包（含采样算子）；PyO3 建图；权重运行时切分；显存规划（N 可配，跑 N=1）；decode CUDA Graph 分桶；分页 KV；分开发射的调度器；`Sampler`；请求超时与取消；Rust HTTP 服务；单卡跑通 Qwen3.5-4B（含多模态） | 整条链路；结果与 HuggingFace transformers 对齐 |
| **M1 单机多卡** | `ParallelConfig` + 显式并行模块；NCCL 通信算子（验证 `oi_context_t`）；权重分片加载与预处理缓存；前缀索引 none / radix；合并式调度器（提取 `Scheduler` trait）；rank 故障检测 | 资源上下文与并行抽象；第一批提取出的组件 trait |
| M2 PD 分离 | 传输 cuda_copy / nccl / NIXL；P、D 同 TP 的交接 | 传输原语与传输抽象 |
| M3 分层缓存与共享 | 主机内存层级、NIXL 存储层级、全局命名、跨实例前缀共享 | 存储层级抽象 |
| M4 规模化 | EP + 双 micro-batch（N=2）、PP、PD 异构 TP 重切分 | 执行器的并发槽位与阶段切分 |

**第一版对外发布 = M0 + M1。** 原语和组合机制在 M0 定下来；组件 trait 在出现第二种实现时提取。事件录制在 M1 之后加入。

---

## 10. 与现有 C++ 原型的对应关系

原型位于 `../llm`。

| 原型代码 | 在 OpenInfer 中的位置 |
|---|---|
| `tensor/Arena` | 显存规划 |
| `kv/KV_pool` | 拆分：显存基址与页表 → 块存储原语；free list → KV 策略组件；`len_` / slot → 元数据 |
| `runtime/Scheduler` | M0 内置调度器（分开发射） |
| `pending_release_` | 请求取消时的延迟释放 |
| `KvHandoff` / `LocalKvHandoff` | 传输原语 + `CudaCopy` 传输 |
| `KvLease` | 元数据中的租约 |
| `runtime/Engine::prepare` | 步元数据构建 |
| `runtime/PipelineDriver` | 执行驱动 |
| `OpRecord` / `program_` / `bake()` | 执行计划 + CUDA Graph（改为启动时按桶预录制） |
| `launch_argmax_last_token` | `Sampler` 的 greedy 实现 |
| `LLM::load_safetensor` / `bind_parameter_slice` | 权重加载（M1 增加按 rank 分片与预处理缓存） |
| `model/modules/*` | Python 显式并行模块 |
| `kernel/*` | 模型自带的算子包（显式实例化 + C ABI 导出） |
| `tokenizer/*` | Rust 服务层 tokenizer |

---

## 11. 仍待细化的事项

以下事项方向已定，具体细节在实现过程中确定：

1. **原语接口**：7 项原语各自的函数签名，在 M0 实现时确定。
2. **组件的“需要 / 提供”声明**：能力名称的命名与校验规则。
3. **Rust 侧 CUDA 绑定**：「建议」先用 cudarc，封装在原语之后，以后可替换。
4. **启动速度优化**：权重加载、CUDA Graph 预录制耗时（崩溃重启策略下很重要）。
5. **暂时搁置、需要时再做**：带宽延迟可配的仿真存储 / 传输层级、不用 GPU 的离线仿真器、Python 写的策略原型。它们都可以作为普通组件加入，不需要改动骨架。

---

## 附录 A：关键决策记录

| 决策 | 原因 |
|---|---|
| 只做 LLM 推理，面向数据中心多卡 | 让 KV cache 等成为一等概念，资源管理围绕它设计 |
| 生产级 serving，同时便于扩展 | 既要能上线服务，又要能方便地在各个部件上验证新想法 |
| 原语 + 递归组件，单一组合机制 | 可以在任意部件上做改动，又避免“插件的插件” |
| 原语共 7 项（含通信组） | 通信器需要多 rank 协调创建，组件无法自行完成 |
| trait 按需提取 | 扩展点无法提前预测；源码级重构代价低 |
| 组合机制：配置树 + Rust 工厂 | 第三方组件无需 Python 绑定；先整体校验再构造；配置可存档复现 |
| 源码级扩展为主，自建发行版 | 二进制 ABI 维护成本高 |
| 二进制 ABI 只有算子一套 | 算子数量多、编译慢，需要独立分发；传输和存储交给 NIXL |
| 传输 / 存储的二进制扩展走 NIXL | NIXL 已有 UCX、GDS、Mooncake 等后端和插件机制，主流推理框架都在用 |
| 算子 ABI 带 `oi_context_t` 与可选 `init` / `destroy` | 通信器、IPC 缓冲区、cuBLAS handle 等资源需要由框架创建 |
| 框架不带算子；算子由模型作者在 Python 侧声明，算子包只提供「名字 → 函数」 | 声明与模型放在一起，唯一依据清楚；只加载模型用到的算子 |
| 显式并行模块 + `ParallelConfig` | 算子按形状特化，切分后的形状必须显式可见；不引入切分推导器 |
| PyO3 进程内建图，Rust 负责服务 | 开发调试顺手，请求路径上没有 GIL |
| 一个 rank 一个进程、一张卡；进程内只有设备线程调用 CUDA | 各 rank 建图互不抢 GIL；rank 故障时整进程退出；CUDA 当前设备不用来回切换 |
| `KvLayout` 与 `PrefixIndex` 分开 | 分页和 radix tree 回答的是不同问题，可以组合 |
| 采样是组件，结构化输出是 logits 处理器链 | 每个请求参数不同、语法掩码每步变化，不适合固化在模型图或内核中 |
| M0 分开发射 P/D，M1 加合并式调度器 | M0 便于与原型对照；合并式作为第二种实现，触发 trait 提取 |
| decode 按桶预录制 CUDA Graph，prefill 不用 graph | 避免线上录制造成延迟尖峰；prefill 计算密集，发射开销可忽略 |
| 权重默认运行时切分 + 可选预处理缓存 | 开箱即用，同时缩短重启时间 |
| 非法决策 / panic 一律崩溃，外部重启 | 不带着可疑状态继续运行；规则简单 |
| rank 故障整实例重启，不做局部恢复 | 局部恢复复杂度极高，收益有限 |
| 只发源码，安装时为本机架构编译 | 避免分发矩阵；生成原生代码 |
| 双 micro-batch 的阶段切分由执行器决定，默认在通信算子处 | 模型代码无需改动；切法可替换 |
| 策略为事件驱动，时间作为输入 | 支持回放，为将来的 SPMD 留余地 |
| 统一时间线追踪进入 M0 | 很多结论只能从时间线上读出来 |
| 第一版 = M0 + M1 | 先把原语、组合机制和 ABI 定对，再扩展功能 |

**已被推翻的早期方案**：策略做成预编译 .so 并用 pip 分发；策略接口设计成跨 .so 的 C 形态；传输和存储自定 C ABI；预先定好一份完整的维度清单；radix tree 与 paged table 二选一；第一版同时做 PD、跨实例共享、TP/PP/EP 和双 micro-batch。
