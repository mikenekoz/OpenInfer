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

**产品形态**：用户的全部东西就是一个文件夹，不需要拉框架的仓库。

```
my-model/
  kernel/rmsnorm.cu, mla.cu, ...          # 自己写的算子，一个文件一个算子
  abc.py                                  # 注册算子、模型结构与前向、并行、选择 KV / 调度等组件、启动
```

`pip install openinfer` 之后 `python abc.py` 即开始推理：

- **abc.py 只做选择和配置**：并行方式、KV 管理、调度、采样等都从框架内置的组件里选，填参数；不在 abc.py 里写策略。新策略是 Rust 组件，走源码级扩展（第 4 节）。
- **算子由框架编译**：`register_op` 指向算子的源文件，框架调用 nvcc 编译（见第 5 节、7.11），用户不写构建文件，也不写注册代码。
- **多卡由 abc.py 进程拉起**：abc.py 进程是主控，拉起各 rank 进程；abc.py 退出时通知所有 rank 进程退出（见 3.2）。
- **一个部署可以有多个计算**（编码器、文本模型、预处理），由用户决定各放在哪些 rank、数据怎么流，框架只管理资源：`oi.serve(run, ...)`，见 [stages.md](stages.md)。
- **目前只做单机**：一台机器上的多卡。多机以后再扩展，仍由一个 abc.py 指挥整个集群（单控制器，见 7.12）；内核原语不区分单机和多机。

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
| **传输** | 在同一缓存组的两个池之间异步搬运一组块（显存 ↔ 锁页内存，或池内）；完成后交还租约（7.4.7） | 传输完成之前，源块和目标块都被钉住 |
| **通信组** | 让各 rank 互相找到；按组名（如 `"tp"`）为一组 rank 创建通信器（7.12） | 通信器由框架创建和销毁，算子只能使用 |
| **算子调用** | 按 Python 侧的算子声明编译、加载算子（一个源文件一个算子）；构造 `oi_context_t` 并调用算子 | 算子库导出 `oi_run`、ABI 版本一致；建图时检查张量个数与 dtype 符合声明 |
| **追踪** | 区间、瞬时事件、计数器；CPU 和 GPU 时间戳（7.8） | 关闭的打点只做一次原子读与分支，参数不求值；关闭时 GPU 图不变 |

调度器、KV 管理器、执行器、显存规划器、采样器等都是**组件**，可以被整体替换。每个原语的具体函数签名在 M0 实现时确定。

### 2.2 组件与组合规则

1. **只有一种组合机制**：trait + 工厂函数 + 注册名。组件可以包含组件，任意嵌套，但每一层都用同一种机制（类似 PyTorch 的 `nn.Module`），不会出现每层各有一套插件系统的情况。
2. **配置树与对象树一一对应**：树上任何节点都可以是内置实现，也可以是自己的实现（根节点是引擎本身，除外，见 2.3.1）。替换可以发生在任意粒度，包括整个子系统。
3. **trait 按需提取**：一个东西只有在已有、或马上会有第二种实现时，才抽成 trait；在那之前它就是具体结构体。扩展点随需要逐步长出来，不必提前预测。
4. **不变量由原语保证**：组件写错了，会在原语层被发现。
5. **需要提前想清楚的只有三样**：原语、组合机制、算子 C ABI。

### 2.3 组合机制

- **Python 只生成配置树**：`oi.KVManager(...)`、`oi.HashIndex()` 等是轻量的描述对象，最终得到一棵纯数据的树，每个节点是“注册名 + 参数 + 子节点”。
- **Rust 统一构造**：注册表保存“注册名 → 工厂函数”，从根节点递归构造对象树。
- **注册**：组件用注册宏登记（底层是 `inventory`），编译进同一个二进制即自动生效，不需要修改框架代码。
- **第三方组件无需 Python 绑定**：可以直接用通用写法 `oi.Component("my_nvme_tier", queue_depth=64)`；想要更好用的接口，再补一个薄的 Python 包装类。
- **校验**：参数用 serde 做类型检查；每个组件可以对照模型和上限做自己的检查（`validate`），并声明“需要什么、提供什么”；组装器在构造前统一检查。
- **配置可存档**：配置树是纯数据，可以保存成文件，用于复现实验或线上配置。

#### 2.3.1 槽位、组件、节点（`openinfer_api::registry`）

| 概念 | 是什么 |
|---|---|
| **槽位** `SlotKind` | 配置树上的一个位置，如 `engine.kv.index`。由接口的所有者声明一次：名字、构造出什么（`Output`）、父组件给什么（`Ctx`）。只有一种实现时 `Output` 是具体类型，`EXTENSIBLE` 为假；出现第二种实现时换成 trait 对象，**配置格式不变** |
| **组件** `Component` | 槽位的一个实现：槽位内唯一的名字、一行说明、带类型的 `Config`、`validate`、`needs` / `provides`、`children`、`build` |
| **节点** `Slot<S>` | 一个 JSON 对象，保留键 `"component"` 是注册名，其余键是参数；值是节点的参数就是子节点。列表、可选子节点、放在普通结构体里的子节点都可以 |

三个阶段：

1. **解析**（纯计算，不碰设备）：按 `"component"` 查注册表，其余键反序列化成该组件的 `Config`，不认识的键报错，没写的取 serde 默认值。报错带完整路径：`engine.kv.index: unknown component "radx" for slot prefix_index; registered: hash, none`。
2. **检查**：遍历每个节点（包括由默认值补上的），先跑 `validate`，再核对能力。
3. **构造**（设备线程）：父组件的工厂在准备好时调用子节点的 `build`，把该槽位的上下文传进去。子组件只拿得到上下文里有的东西，比如前缀索引拿不到 arena。

约定：

- **根节点不是组件**。`engine` 是普通结构体 `EngineSpec`：引擎是内核的协调者，不是可替换的策略。它的工厂是 `build_engine`，顺序固定为：编译算子 → `executor` 规划 → 切出权重、激活、输入 → `kv` 用剩余显存切池 → 加载权重 → 绑定执行器并录图 → `scheduler`。执行器要先规划才知道占多少显存，又要等池建好才能绑定，所以 `executor` 槽位构造出的是计划（`ExecPlan`），由根来绑定。
- **`validate` 与 `needs` / `provides` 分工**：对照模型和上限的检查（块表宽度、`ckpt_slots`、桶的范围）写在 `validate` 里，字符串表达不了；`needs` / `provides` 只用于组件之间互不知道对方类型的依赖。能力名是 `<领域>.<能力>`，全小写，如 `feature.cuda`、`exec.layer_sync`；用到时才定义，不预先列清单。
- **默认值只在 Rust 一处**。固定的默认值会写进解析后的配置；由别的参数或机器推出来的（`state_units` = 4 × `max_rows`、`decode_buckets`）保持 `null`，意思是“自动”，实际取值在启动日志和 `info()` 里。否则存档后只改 `max_rows`，写死的旧值就会出错。
- **重名报错**：同一槽位里两个组件同名，第一次使用注册表时报错并写出两个 crate；不同槽位可以同名。
- **链接**：一处都没被引用的 crate 不会被链接，它的组件也就不存在，所以发行版里要写 `use my_tier as _;`。写了这一行，组件在 release、fat LTO、thin LTO 的可执行文件与 cdylib 里都在（macOS ld64、GNU ld 2.42 实测）。

#### 2.3.2 存档（`openinfer_core::config`）

`oi.Engine(...)` 描述的、`save()` 写出的、worker 读取的是同一个 JSON：

```json
{"version": 1, "openinfer_version": "0.1.0",
 "model": {"graph": {...}, "cache": {...}, "manifest": {...}, "checkpoint": "/abs/path"},
 "engine": {"memory": 13958643712, "max_seq_len": 4096, "max_tokens": 2048, "max_rows": 16,
            "scheduler": {"component": "split", "decode_streak": 8},
            "kv": {"component": "kv_manager", "state_units": 48, "index": {"component": "hash"},
                   "checkpoints": {"per_request": 2, "spacing": 256}},
            "executor": {"component": "serial", "decode_buckets": null}},
 "trace": null, "serve": {"host": "0.0.0.0", "port": 8000, "model": "Qwen/Qwen3.5-4B", ...}}
```

- 图、缓存声明、权重清单内嵌；算子源文件和 checkpoint 以绝对路径引用，不记录内容哈希。
- `resolve` 是唯一的入口：先看 `version`，再解析、补默认值、检查。它不碰 GPU 和 checkpoint 文件，所以在主进程里、在不带 CUDA 的 wheel 里都能跑，配置写错在加载权重之前就报出来。checkpoint 本身、算子编译、显存够不够，要到真正构造时才知道。
- 用哪张卡、父进程号不属于存档，由 `start(device=)` / `serve(device=)` 和 worker 的命令行参数给出；多 rank 时所有 rank 用同一份 `engine`。
- HTTP 服务不是组件：核心库不依赖服务层，`start()` 也不跑 HTTP。它的设置是可选的顶层 `serve` 块。

### 2.4 示例

```python
import openinfer as oi

kv = oi.KVManager(                                            # 默认 KV 管理器
    layout    = oi.Paged(block_size=16),
    index     = oi.HashIndex(),
    tiers     = [oi.HBM(size="4GB"),                          # 小暂存区
                 oi.Component("my_nvme_tier", queue_depth=64)],   # 自己写的组件
    policy    = oi.Component("my_tier_policy", lookahead=2),
    transport = oi.CudaCopy(),
)
```

（`layout`、`tiers`、`policy`、`transport` 是以后的槽位，M0 已有的见第 6 节。）

同一个实验可以在不同粒度上动手：只写一个存储层级；再换掉层级策略，自己控制预取；或者整个 `KVManager` 自己实现，底下照样使用内核的块存储、传输和追踪原语。

---

## 3. 总体架构

```
┌──────────────────────────────────────────────────────────────┐
│ Python：定义模型、写出组件配置树（不在每步循环里）              │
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
                      │ 算子 .so（每个一个）│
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
examples/qwen3/       Qwen3-0.6B：推荐写法的最小例子，一层两个算子
examples/qwen3_5/     Qwen3.5：按用户文件夹的样子组织（kernel/*.cu + qwen3_5.py）
examples/third_party_component/  第三方 Rust 组件与发行版（第 4 节）
docs/                 设计文档
```

**框架本身不带任何算子**，也不在 Python 侧预先注册任何算子。算子全部由模型作者自己写、自己注册，算子源码与模型放在一起，由框架编译、运行时加载。`examples/` 下的模型就是按「产品形态」组织的示例，也用作端到端测试；框架代码不依赖它们，wheel 里也不包含它们。

所有 CUDA 相关代码放在 `cuda` feature 之后：关闭该 feature 时，框架中与 GPU 无关的部分（注册表、组合机制、显存规划算法、调度逻辑等）可以在没有 GPU 的机器上编译和测试。

### 3.2 进程与线程模型

```
python abc.py
 ├─ 主控进程（abc.py 本身，不碰 GPU）
 │    1. 执行 abc.py：注册算子、构建模型、选择组件
 │    2. engine.serve()：编译算子 → 为每个 rank 建图（JSON）并校验 → 拉起 rank 进程，
 │       把「图 + 组件配置 + rank 号」发过去
 │    3. 等待：Ctrl-C / SIGTERM / abc.py 结束 / 某个 rank 进程异常退出
 │    4. 退出：通知所有 rank 进程停止，超时未退出的强制结束
 └─ rank 进程 × N（python -m openinfer._worker，进入 Rust 后不再回到 Python）
      设备线程：显存分配、权重加载、通信组、CUDA Graph 捕获、执行器
      rank 0 额外负责 HTTP 服务
```

- **主控进程**：只运行用户的 abc.py 和建图，不初始化 CUDA。`engine.serve()` 阻塞到退出。
- **`oi.serve(run, ...)` 时**（[stages.md](stages.md)）：HTTP、分词和用户的 `run` 在主控进程，rank 进程只跑计算，两边用启动时建好的 socket 通信；主控仍不碰 CUDA。上图和本节其余部分说的是单个引擎的 `engine.serve()`。
- **rank 进程不执行用户的 Python 代码**：模型结构由主控 trace 成 JSON 发过去。用户不需要写 `if __name__ == "__main__"`，abc.py 里的副作用也不会在每个 rank 上重复发生。
- **算子只在主控编译一次**，所有 rank 共用；启动时检查各卡架构一致，不一致则报错。
- **退出要可靠**：rank 进程设置 `PR_SET_PDEATHSIG`，主控即使被 `kill -9` 也会随之退出，不留下占着显存的进程；任何一个 rank 进程异常退出，主控就停掉所有 rank 并以错误码退出（见 7.10）。
- **一个 rank 一个进程，一个进程只用一张卡**：rank 进程启动时选定 GPU，之后不再切换。多 rank 之间靠通信组协作，不共享进程。
- **rank 进程内只有一个设备线程调用 CUDA**：负责执行器驱动循环、算子发射和传输提交。arena、stream、event、算子实例都在这个线程上创建和使用。
- **其他线程不碰 CUDA API**：HTTP 服务、tokenizer、调度器的 CPU 计算等放在其他线程，与设备线程之间通过通道和锁页暂存区交换数据。
- **GPU 并发靠多条 stream，不靠多线程**：一个设备线程可以驱动多条 stream（计算、拷贝等），依赖用 event 显式表达；CPU 调度与 GPU 计算的重叠靠异步提交和双缓冲实现。

---

## 4. 扩展方式

| 扩展对象 | 怎么接入 |
|---|---|
| 各种组件（调度、KV 策略、前缀索引、执行器、采样器、logits 处理器……） | **源码级**：实现 `openinfer-api` 的 trait，放在主仓库，或放在自己的仓库并构建自己的发行版 |
| 传输、存储 | **源码级**同上；需要二进制扩展时，给 **NIXL 写后端插件**，经 `NixlTransport` / `NixlStorage` 组件接入 |
| 算子 | **算子源文件**：一个文件一个算子，遵循算子 C ABI，由模型作者编写、框架编译，并在 Python 侧声明 |

整个系统只有**一套二进制 ABI：算子**。其余边界都是 Rust trait，按 semver 管理。

**第三方发行版示例**

组件 crate 实现 trait，再实现 `Component` 并注册：

```rust
// my-index/src/lib.rs
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HashMinConfig { pub min_tokens: u32 }

impl Component for HashMin {
    const NAME: &'static str = "hash_min";
    const DOC: &'static str = "hash, ignoring matches shorter than min_tokens";
    type Slot = PrefixIndexSlot;
    type Config = HashMinConfig;
    fn build(cfg: HashMinConfig, _: &mut BuildEnv<'_>) -> Result<Box<dyn PrefixIndex>, BuildError> { /* ... */ }
}
register_component!(HashMin);
```

发行版 crate 把它和框架编进同一个 `openinfer._core`：

```toml
# dist/Cargo.toml（cdylib，名字是 _core）
openinfer-python = { path = "...", default-features = false }   # 关掉它自己的模块入口，否则 PyInit__core 重复
my-index         = { path = ".." }
```

```rust
// dist/src/lib.rs
use my_index as _;                       // 链接即注册

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> { openinfer_python::init_module(m) }
```

然后用 maturin 打出自己的 `openinfer` wheel（例子里的 `dist/build.sh`），Python 里写 `oi.KVManager(index=oi.Component("hash_min", min_tokens=64))`。完整的例子在 `examples/third_party_component/`。`.py` 文件取自框架仓库，所以目前要在仓库的工作区里构建；让第三方 wheel 只带 `.so`、由官方包去加载它，以后再做。

---

## 5. 算子 C ABI

完整定义见 `backends/cuda/include/openinfer/kernel_abi.h`。

**推荐的粒度：一个算子就是一次层级运算**。整个 full attention 层是一个 `.cu`，整个 MLP 是一个 `.cu`，而不是把投影、归一化、RoPE、点积各写成一个算子再在 Python 里拼。

- Python 只把东西递给算子：输入、权重、KV 缓存、这一步的框架输入。怎么算 q / k / v、怎么缩放点积、怎么投影，是算子内部的事。
- 权重和缓存仍要在 Python 里声明：算子是纯计算，不读文件、不分配显存；从 checkpoint 加载哪些张量、缓存每块存什么，框架要先知道。
- 中间结果放在 `oi_workspace` 申请的空间里，所有节点共用一块。
- 算子之间复用代码用 `.cuh` 头文件（`examples/qwen3_5/kernel/paged_attention.cuh` 同时给独立算子和整层算子用），不靠把算子拆小。
- 框架的时间线只到算子这一级；算子内部的性能用 ncu 分析，编译时已带 `-lineinfo`。
- **框架不测试算子**。算子的精度由写算子的人自己对，比如和 HF 逐层比较（`examples/qwen3_5/compare_hf.py`）。仓库里的测试只测框架：编译与缓存、执行器、录图、缓存池、调度、服务；GPU 上的框架测试（`tests/framework_gpu.rs`）借用示例算子，只是拿它们当用户算子的替身。早期的算子测试已经删除，下文提到它们的地方是当时的记录。
- 多卡时通信仍是单独的算子（7.1），所以层内需要通信的地方要断开。

例子是 `examples/qwen3/Qwen3-0.6B.py`。`examples/qwen3_5/` 早于这条约定，仍是小算子拼成的。

**一个源文件就是一个算子**。框架用 nvcc 单独编译这个文件，得到一个 `.so`，加载后得到这一个算子。没有算子包、没有条目表，也不需要构建文件或注册代码。

```c
// kernel/rmsnorm.cu
#include <openinfer/kernel_abi.h>      // 框架编译时自动加上 include 路径
#include "common.cuh"                  // 同目录的公共头文件也可以 include

// 必须定义
OI_EXPORT int32_t oi_run(
    const oi_context_t* ctx,           // 框架创建的资源：通信器、算子私有状态……
    const oi_tensor_t* inputs,  int32_t n_inputs,
    oi_tensor_t*       outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,
    void* workspace,   size_t workspace_bytes,
    void* stream);

// 可选
OI_EXPORT size_t  oi_workspace(const oi_tensor_t* max_inputs, int32_t n, const void* attrs, size_t len);
OI_EXPORT int32_t oi_init(const oi_init_args_t* args, void** op_state);   // 每个算子实例调用一次
OI_EXPORT void    oi_destroy(void* op_state);
```

```python
rmsnorm = oi.register_op(
    "rmsnorm_bf16",                    # 只是标签，用于报错和追踪
    source  = "kernel/rmsnorm.cu",     # 相对于 abc.py 所在目录
    inputs  = [oi.bf16, oi.bf16], outputs = [oi.bf16],
    attrs   = oi.Attrs(eps=oi.f32, weight_offset_one=oi.i32),
)
add = oi.register_op("add_bf16", source="kernel/add.cu",
                     inputs=[oi.bf16, oi.bf16], outputs=[oi.bf16],
                     inplace={0: 0})    # 输出 0 可以写在输入 0 上（见 7.3）
```

- **函数名固定**：每个算子都导出 `oi_run` / `oi_workspace` / `oi_init` / `oi_destroy`，每个 `.so` 单独以 `RTLD_LOCAL` 加载，不会冲突。`oi_abi_version()` 由头文件定义，加载时检查，不兼容就拒绝加载并给出明确报错。
- **Python 侧的声明是唯一依据**：名字、源文件、各输入输出的 dtype、attrs 的结构都由 `register_op` 给出。名字只是标签，框架不检查它和代码是否一致（写着 gelu、实际是 relu，是作者自己的错）。同一个源文件可以用不同名字注册多次，比如一个文件按运行时 dtype 分派，分别注册成 `rmsnorm_bf16`、`rmsnorm_f16`；它们共用一个编译结果。
- **算子是纯计算**：不分配显存、不创建 stream。workspace 由显存规划器统一分配；需要多 rank 协调的资源（通信器）由框架创建，经 `oi_context_t` 传入。只属于本机一张卡的库句柄（如 cuBLASLt handle）由算子自己在 `oi_init` 里按设备共享一份（引用计数，`oi_destroy` 归还），框架核心因此不链接这些库。
- **链接库**：`register_op(..., link=["cublasLt"])` 声明算子要链接的库（只允许库名字符），计入编译缓存的 key。通信库不写在这里：声明了 `comm=True` 的算子由框架链接当前设备的通信库（7.12）。
- **可选的 `oi_prepare`**：`int32_t oi_prepare(const oi_context_t*, const oi_tensor_t* inputs, int32_t n, const oi_tensor_t* outputs, int32_t m, const void* attrs, size_t len, size_t workspace_bytes)` 只给张量描述（形状、步长、dtype，不读写数据）。执行器在捕获每个 CUDA Graph 桶之前，对每个节点按该桶的形状调用一次，让算子在捕获之外做主机端的准备（如 GEMM 选算法并缓存）；eager 执行的形状由算子在 `oi_run` 里自己准备。不能拿真实数据做预热：图里有写缓存的算子，输入区的旧数据会写坏缓存。
- **C 结构体**：首字段都是 `struct_size`，新字段只能追加在末尾（`oi_tensor_t` 例外：它在热路径上按数组传递，保持紧凑）。
- **attrs**：按声明的字段顺序、C 结构体的自然对齐规则打包（标量 `i32/i64/u32/f32/f64/bool` 与定长数组）；没有 `struct_size` 头，算子应检查 `attrs_len == sizeof(结构体)`。
- **校验**：构建执行计划时检查张量个数与 dtype 符合声明；**形状不做校验**。
- **CUDA Graph 约束**：`oi_run` 只能往传入的 stream 上提交工作（不同步、不分配、不做同步拷贝），以便被捕获；每步都会变的值（序列长度、块表、位置等）必须放在显存张量里，形状和 attrs 会被固定进 graph。

---

## 6. 默认组装

> 下表不是规范，只是默认组装里最上层的几个组件槽位。槽位下面需要替换什么，就在那时提取 trait。

M0 已实现的节点（`openinfer_core::engine::components`；`python -m openinfer components` 列出当前构建里的全部组件）：

| 路径 | 组件 | 参数 | 构造出 | 第三方可实现 |
|---|---|---|---|---|
| `engine`（根，不是组件） | | `memory`、`max_seq_len`、`max_tokens`、`max_rows` | `Engine` | |
| `engine.scheduler` | `split` | `decode_streak` | `SplitScheduler` | 否（M1 提取 `Scheduler` trait） |
| `engine.kv` | `kv_manager` | `state_units`、`index`、`checkpoints` | 缓存池与 `KvManager` | 否 |
| `engine.kv.index` | `none`、`hash` | | `Box<dyn PrefixIndex>` | 是 |
| `engine.executor` | `serial` | `decode_buckets` | `ExecPlan` | 否 |

上限（`max_tokens`、`max_rows`）执行器和调度器都要用，所以放在根上。M0 的采样器在模型图里，不是节点。整个默认组装的规划：

| 槽位 | 回答的问题 | 内置实现（计划） |
|---|---|---|
| `Scheduler` | 每一步调度哪些请求、各多少 token | 分开发射（M0）/ 合并式 chunked prefill（M1） |
| `KvLayout` | KV 在显存里怎么放 | 由模型的缓存声明给出（`CacheSpec`，见 7.4.1）；池的排布 LayerPartMajor / UnitMajor |
| `PrefixIndex` | 请求路径上哪些边界在缓存里 | none / hash（/ radix） |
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
- 模型在 Python 里定义，建图完成后控制权交给 Rust，Python 不在每步循环里。（`oi.serve` 的 `run` 按请求串联各个计算，只传句柄，见 [stages.md](stages.md) 3.4。）
- **显式并行模块 + `ParallelConfig`**（Megatron 式），同一份模型代码支持不同并行度。
- 模块注册时声明：本 rank 的权重分片、通信算子及其所属通信组、本 rank 的 KV head 范围。
- 通信也是普通算子，经 `oi_context_t` 拿到通信器，可以被 CUDA Graph 捕获。
- 多 rank 时由主控进程为每个 rank 各建一张图（各自那一片），一起校验后再发给 rank 进程（见 3.2），因此不会出现各 rank 图不一致导致的死锁。

**建图（trace）**：`oi.trace(module, inputs={...})` 用符号张量运行一次 `forward`，每次算子调用记成一个节点，得到的图以 JSON 交给 Rust（格式定义在 `openinfer_api::graph`，带版本号）。

```python
class Norm(oi.Module):
    def __init__(self, hidden):
        self.weight = oi.Parameter([hidden], oi.bf16)       # 名字取属性路径，如 layers.0.weight
    def forward(self, x):
        return rmsnorm(x, self.weight, eps=1e-6, weight_offset_one=1)

g = oi.trace(model, inputs={"ids": oi.Input([oi.T], oi.i32)})
g.validate(); g.shapes(T=5); g.resolve_ops()
```

- **形状符号由框架定义**：`T`（本步 token 数）、`B`（本步序列数）、`P`（Stage 本批的条目数，含义由用户定，见 [stages.md](stages.md)），执行器每步绑定。模型不声明自己的符号；其余维度都是常数。维度表达式支持 `+ - * //` 和括号。
- **图的内容**：算子声明表（来自 `register_op`）、张量表（输入 / 权重 / 激活 / 视图 / 缓存，缓存见 7.4.4）、节点表、具名输出。一个模型可以导出多张图（文本步、视觉编码器）。
- **激活是 SSA**：每个激活张量只被一个节点写一次；只有用到的权重进入图。
- **视图**：`view`（只用于连续张量）、`slice` 与 `unflatten`（把步长为 1 的最后一维拆成多维，可用于按行跨步的张量，如 `[T, 8192]` 切出的 `[T, 2048]` 拆成 `[T, 16, 128]`）由框架处理，不需要算子；视图总是指向根张量（偏移 + 步长），目前只读，不能作为算子输出。越界在绑定形状时检查。算子在注释里写明接受哪些布局（如“最后一维连续、行可跨步”），在 `oi_run` 里检查。
- **两层校验**：Python 侧在调用时就检查输入个数、dtype、attrs；Rust 侧解析 JSON 时再完整校验一遍（id 顺序、名字唯一、先写后读、dtype 与声明一致、attrs 能打包等），所以手写或改过的 JSON 也安全。

#### 7.1.1 Qwen3.5-4B 文本模型（M0）

目标：单卡跑通完整的文本模型，与 HuggingFace transformers 对齐。视觉编码器、MTP、`Sampler`、tokenizer、HTTP 服务在它之后。

- **新增算子（4 个）**：
  - `linear`：cuBLASLt，`y[M,N] = x[M,K] · W[N,K]ᵀ`，f32 累加，输出 bf16 或 f32（同一个源文件注册两次）；`x` 的行可跨步；workspace 32 MiB（串行的节点共用一块）；按设备共享 handle，按 `(M, N, K, 步长, dtype)` 缓存算法，捕获前经 `oi_prepare` 准备。
  - `rope`：只转每个头的前 `rotary_dim` 维（Qwen3.5：64 / 256），NeoX 式 `rotate_half`，频率与 cos/sin 在 f32 里现算（HF 先把 cos/sin 转成 bf16，这点差异由容差覆盖）；位置接受 `[T]`，也接受以后视觉用的 `[3, T]`（按 `mrope_section` 与 interleaved 规则选轴）；原地写回 q、k。
  - `sigmoid_mul`：全注意力的输出门 `o · sigmoid(gate)`，原地。
  - `rmsnorm_gated`：线性注意力的输出 `rmsnorm(o, w) · silu(z)`，`w` 是普通的乘数（不是 `1 + w`，f32）；照 HF 的顺序：f32 里归一化，转回 bf16，乘 `w`，乘 `silu(z)`，转 bf16。
- **全注意力层**：`input_layernorm` → `q`、`gate`、`k`、`v` 四个 GEMM（`q_proj` 用配方按头拆成 query 与 gate 两个权重）→ q / k 各自按头 `rmsnorm`（`1 + w`）→ `rope` → `kv_write` → `paged_attention`（scale = 1/16）→ `sigmoid_mul` → `o_proj` → 加残差。
- **线性注意力层（Gated DeltaNet）**：`input_layernorm` → `in_proj_qkv`（checkpoint 里就是 q 2048 | k 2048 | v 4096）、`z`、`a`、`b` 四个 GEMM → `gdn_conv`（silu）→ `unflatten` 出按行跨步的 q `[T,16,128]`、k、v `[T,32,128]` → `gdn_gates`（`dt_bias` 由配方转成 f32）→ `gated_delta_rule`（`l2norm_qk`，scale = 1/√128；第 h 个 value 头用第 h/2 个 key 头）→ `rmsnorm_gated` → `out_proj` → 加残差。缓存：一个 state 组，每层 `conv [3, 8192] bf16` 与 `ssm [32, 128, 128] f32`，24 层一份约 49 MiB。
- **MLP**：`gate+up` 由配方拼成 `[18432, 2560]`，一个 GEMM 后接 `silu_mul`，再 `down_proj`。
- **lm_head**：与 embedding 共用同一个 `Parameter`；`gather_rows` 先挑出采样的行，再 final norm，再乘 embedding 的转置，logits 用 **f32**（248320 个候选在 20 附近 bf16 的间隔是 0.125，容易并列；采样也要 f32）。
- **为 M1 的 TP 留好结构**：模型里用 `ColumnLinear(in, parts=[...])` 与 `RowLinear(...)`，每个 part 记下自己的配方、按头还是按通道切；M0 下就是一个本地 GEMM。M1 只改这两个模块：每个 part 各自切片再拼接，`RowLinear` 在加残差之前 allreduce。`conv1d.weight` 与 `in_proj_qkv` 按 q / k / v 三段同步切；KV 头只有 4 个，TP 大于 4 时要复制。各种 norm 的权重整份复制。
- **融合推迟到 M1**：add + rmsnorm、qk_norm + rope + kv_write、更大的投影拼接，都等有了时间线再定。M1 的大头是把逐 token 的 DeltaNet 换成分块算法（2026-12-25 完成）、注意力换成 FlashAttention 式实现。
- **与 HF 对齐**：
  - GPU 机器上另建 uv 环境装 torch 与 transformers（固定 5.27.0）。16 GB 放不下两份模型：HF 跑完把中间结果与 logits 写盘再退出，OpenInfer 读入比对。
  - 模型带调试开关，把指定层的输出作为额外的具名输出导出；Python 侧有最小的同步引擎 `oi.Engine(...).start()`（加载图、配方、checkpoint，提交 token、执行一步，返回 token 与调试输出）。
  - 排查时先让 HF 的 prefill 也走递归算法（两边计算顺序相同），再对照 HF 默认的分块算法。
  - 验收（初值，先在固定的 prompt 集上校准再定死）：逐层隐状态相对 L2 第 0 层 ≤ 5e-3、第 31 层 ≤ 3e-2；teacher-forced logits 的 KL < 1e-3，HF 第一名领先第二名 0.3 以上的位置第一名 100% 相同；答案明确的 prompt 上 greedy 生成一致（分叉只允许发生在 HF 自己也接近的那一步）；OpenInfer 自身：同一个桶 eager 与 CUDA Graph 逐位相同，chunked prefill、前缀命中、混批与单条比在容差内一致且 token 相同。
- **顺序**：框架小改动（`link=`、`oi_prepare`、`unflatten`、`gated_delta_rule` 支持行跨步）→ 4 个算子各自单测（`linear` 先在真机上测通捕获与重放）→ 32 层配方经 `manifest.check()` 校验，没用到的只剩 `model.visual` 与 `mtp` → 第 0 层、第 3 层单独对齐 → 32 层 + lm_head → 调度器与缓存各条路径。
- **已实现（M0）与对齐结果**（RTX 5060 Ti，transformers 5.27.0，5 条 5–103 token 的 prompt；103 token 的那条按 64 的 checkpoint 步长分两步 prefill）：
  - `examples/qwen3_5/`：`qwen3_5.py`（完整文本模型的结构，`Config.from_checkpoint`，`debug=True` 导出各层隐状态与 logits）、`hf_reference.py`（HF 参照，可选递归 prefill、只取前 N 层、f32）、`compare_hf.py`（逐层、logits、teacher forcing、greedy）、`check_engine.py`（引擎各条路径与单条运行比 token）。Python 侧 `oi.Engine`（加载图、配方与 checkpoint，submit / step / generate，`last_outputs` 取调试输出）。
  - 校准：前 4 层对照 HF 的 f32 结果，我们的误差（第 0 层相对 L2 3.0–4.5e-3）与 HF 自己 bf16 的误差（2.8–4.9e-3）同量级，logits 的 KL 还略小；HF 分块与递归算法之间只差约 3e-4。所以与 HF-bf16 之间约 4e-3 的差距是 bf16 舍入位置不同，不是实现错误。
  - 32 层对照 HF-bf16：各层隐状态相对 L2 ≤ 2.8e-2（余弦 ≥ 0.99983）；最后位置 logits 的 KL ≤ 6e-4，teacher forcing 平均 KL ≤ 4.8e-4；greedy 32 步两条完全一致，另三条在第 10、24、30 步分叉：前两处 HF 自己的前两名 logits 完全相等（bf16 并列），第三处只差 0.125（该幅值下 bf16 的一个间隔）。
  - 2026-12-12 在 RTX PRO 6000（Blackwell，96 GB）上用同一组 prompt（`examples/qwen3_5/align_prompts.json`，由 `make_align_prompts.py` 生成）重测：各层隐状态相对 L2 ≤ 2.0e-2，最后位置 KL ≤ 5.8e-4，teacher forcing 平均 KL ≤ 5.3e-4；greedy 三条完全一致，两条分别在第 11、30 步分叉，分叉处 HF 自己的前两名 logits 完全相等；引擎各条路径与单条运行逐 token 相同。换卡后 cuBLAS 选的算法不同，并列时的取舍随之不同。
  - Python 侧的 `step` 只在连续两步既没跑设备、也没抢占时才判定卡住（`Engine::stalled_steps`）：只抢占的一步释放了显存，是进展。
  - 引擎自身：CUDA Graph decode、混批、混批 + CUDA Graph、分块 prefill（每步 48 token）、前缀命中与命中后加长的 prompt，与单条、eager、整段 prefill、无前缀缓存的结果逐 token 相同。

#### 7.1.2 Qwen3.5-35B-A3B：MoE（M0）

结构与 Qwen3.5-4B 相同（3 层 Gated DeltaNet + 1 层全注意力交替），区别在于每层的 MLP 换成稀疏 MoE，且 lm_head 不与 embedding 共用。维度：hidden 2048、40 层、16 个 q 头 / 2 个 KV 头、head_dim 256；每层 256 个专家，每个 token 选 8 个，专家中间维 512；另有一个所有 token 都经过的共享专家（中间维 512），输出乘 `sigmoid(h · w_gate)`。bf16 checkpoint 71.9 GB。

**框架边界**：不新增原语，执行器不改。8 个专家互不相同且不丢 token，路由后的行数正好是 `8T`，是普通的符号形状；只有"哪几行归哪个专家"由数据决定，这部分信息（`offsets [E+1]`）留在显存里，由 kernel 读取。分组 GEMM 按上界发射固定数量的常驻 block，CUDA Graph 每次重放都读当前的分组。不设"MoE 后端"组件槽：小批 / 大批用哪种实现由算子内部按 M 选。

**算子**（E 为本地专家数，一律从权重形状推出，不写死 256）：

| 算子 | 输入 → 输出 | 说明 |
|---|---|---|
| `linear`（复用） | `h [T,H]`, `W_router [E,H]` → `logits [T,E]` bf16 | 与 HF 一样输出 bf16 |
| `moe_route` | `logits` → `ids [T,8]` i32, `weights [T,8]` f32 | 每 token 一个 warp：f32 softmax，top-8（并列取 id 小的），重新归一化 |
| `moe_dispatch` | `h`, `ids` → `x_sorted [8T,H]`, `inv [T,8]` i32, `offsets [E+1]` i32 | 确定性计数排序（专家内按槽位 `8t+k` 升序），同时按行搬运输入；`inv[t,k]` 是该槽位在排序后的行号 |
| `moe_gemm` | `x [M,K]`, `offsets`, `W [E,N,K]` → `y [M,N]` | gate_up 与 down 共用；输入永远连续；不假设 `offsets[E] == M`（尾部可有不用的行） |
| `silu_mul`（复用） | `[8T,2I]` → `[8T,I]` | 保持现有 f32 实现 |
| `moe_combine` | `y_sorted`, `inv`, `weights` → `out [T,H]` | 每个 token 按 k = 0..7 的固定顺序在 f32 里累加，最后转 bf16；无原子操作 |
| `shared_gate_mul` | `shared [T,H]`, `h [T,H]`, `w_gate [1,H]` → `sigmoid(h·w_gate) × shared` | 融合点积与缩放，避开 N=1 的 GEMM 与广播 |

共享专家的主干用现有的 `ColumnLinear(gate, up) → silu_mul → RowLinear(down)`，最后与路由专家的输出相加。不融合成一个大的 `moe_ffn`：dispatch 与 combine 是 M1 接入专家并行通信的边界，分开也便于逐步对齐。

**`moe_gemm` 自己写**，不用 cuBLAS / cuBLASLt / CUTLASS：cuBLAS 的分组接口要在主机上给出每组大小；cuBLASLt 的设备端分组布局不支持 sm_120；CUTLASS 的新版本依赖 wgmma / tcgen05，sm_120 都没有。这张卡上 MoE GEMM 从 T = 1 到 T = 2048 都受显存带宽限制（T = 2048 时每个专家平均 64 行，低于算力拐点约 140 行），要做到的是"每个命中专家的权重只读一次、读得连续"。
- 指令：`mma.sync.m16n8k16` bf16、f32 累加，配合 `cp.async` 与 `ldmatrix`；权重直接用 checkpoint 的 `[E,N,K]` 布局（每个专家是行主序 `[N,K]`），不重排。
- block 映射：每个 block 进来先读 `offsets`，在共享内存里算出每个专家的 tile 数前缀和，再二分查找自己负责的专家；空专家自动跳过，路由集中时负载仍均匀分到各 SM。不需要额外 kernel，也不需要 workspace。
- 按 M 分三档：M ≤ 32 用分组 warp-GEMV（T = 1 时只命中 8 个专家，大 tile 会让多数 SM 闲置）；中等 M 用 16×64 的 tile；prefill 用 64×128。decode 也必须先分组：B = 64 时 512 个（token, 专家）组合只涉及约 222 个不同专家，不分组权重读取量多出约 2.25 倍。
- 实施时先写通用档并通过全部正确性测试，再补另外两档、实测调优。

**精度**：路由 logits 用 bf16（与 HF 一致），softmax 与路由权重用 f32；8 个专家的结果在 f32 里按槽位顺序累加，不照搬 HF 的 bf16 逐个累加。与 4B 一样，同时对照 HF-bf16 与 HF-f32 判断差距来自舍入还是实现。

**对齐方法**：MoE 特有的问题是第 8、9 名专家分数接近时，微小误差就会换掉一个专家。所以先把路由和专家计算分开排查：给两边喂同样的隐状态，比较选出的专家集合并记录第 8、9 名的差距；用调试开关把 HF 的专家选择与权重注入我们的模型，逐项比较 gate_up、激活、down、合并与共享专家的输出；40 层逐层单独比对。之后再做 40 层整体对齐（每层打印专家选择的重合率）与引擎各条路径的一致性检查。

**权重与模型代码**：打包的专家权重（`mlp.experts.gate_up_proj [E,2I,H]`，前 I 行是 gate、后 I 行是 up；`down_proj [E,H,I]`）直接加载，配方机制不用改；专家并行时按第 0 维切分。lm_head 单独绑定顶层的 `lm_head.weight`。`Config` 按 `model_type` 选稠密或 MoE，读 `moe_intermediate_size` 与 `shared_expert_intermediate_size`，各层维度一律从 config 读。

**为 M1 的专家并行留的结构**：模块写成 `SparseMoE(router, dispatcher, experts, shared)`；`GroupedExperts` 带 `expert_range`，专家并行时只加载自己那一段；M1 把 `LocalDispatcher` 换成签名相同、内部做 all-to-all 的 `EPDispatcher`。约定：路由器输出全局专家 id；路由权重在 combine 里乘，不进 down 的 GEMM；合并在 token 所在的卡上按固定顺序做。接收端最多可能收到"所有卡的 token 数 × min(8, 本地专家数)"行，M1 要为接收缓冲区定一个全局上界。

**显存**：MoE 激活在 T = 2048 时峰值约 100–200 MiB，dispatch 的 workspace 约 128 KiB。state 缓存必须显式设置：30 层 Gated DeltaNet，每个 state 单元约 61 MiB，按引擎默认的 `4 × max_rows` 在 max_rows = 64 时要 15 GB；全注意力层的 KV 每 token 20 KiB。

**性能**：只算权重读取，单请求 decode 的上限约 300 tok/s。M0 第一版的底线是单请求 decode ≥ 100 tok/s；三档 kernel 做完后实测 B = 1、16、64 与 2048 token 的 prefill，作为 M1 的基线。prefill 要把 MoE 与 Gated DeltaNet 分开计时，后者目前是逐 token 串行的。

**测试**：路由、分发、分组 GEMM、合并各有 CPU 参考实现，并检查 `offsets` 的不变式（首项 0、末项 8T、单调）与 `inv` 可逆；输出张量与 workspace 预先填 NaN，抓越界读和累加器未清零；路由形态覆盖空专家（开头、中间、末尾）、所有 token 选同样 8 个专家、每段行数取 tile 大小 ±1，以及每一档 kernel；同一张 CUDA Graph 依次换差别很大的路由重放（A → B → A、集中、分散），结果与 eager 逐位相同；路由并列（logits 全 0、第 8 到 10 名相等）选 id 小的；批次无关性在同一档 kernel 内逐位相同，跨档允许 1 个 ULP。

**已实现与对齐结果**（2026-12-12，RTX PRO 6000，transformers 5.27.0，`examples/qwen3_5/align_prompts.json` 的 5 条 prompt）：
- 规划器与权重加载不用改：常量形状 `[257]` 的激活和 3 维参数都能直接 trace、规划和加载。清单检查只剩 `model.visual` 与 `mtp.*` 未用。
- 5 个新算子的 GPU 测试（`tests/moe_kernels.rs`、`tests/moe_gemm.rs`）第一次运行全部通过：与 CPU 参考一致（combine 逐位），NaN 脏缓冲、各种路由形态、批次无关（逐位）、换路由的 CUDA Graph 重放与 eager 逐位相同。
- 逐 block 比对（`hf_moe_blocks.py`，喂同样的输入）：注入同样的路由时，我们对 HF-f32 真值的相对 L2 ≤ 5.5e-3，HF-bf16 自己 ≤ 8.9e-3，每一层都是我们更小；路由在同样输入上大多完全一致，选得不同的 token 在 HF 那里第 8、9 名的概率差都 ≤ 5.9e-4，是真并列。
- 40 层整体对照 HF-bf16：各层隐状态相对 L2 第 0 层 ≤ 8.9e-3，最深处 ≤ 7.2e-2（第 31–33 层）；中间层专家集合完全相同的 token 占 40–90%，重合度 ≥ 0.92。原因如上：并列时换一个专家，误差逐层传下去并放大，这是 MoE 在 bf16 下固有的，稠密模型的 3e-2 阈值不适用。logits：最后位置 KL ≤ 3.7e-3，teacher forcing 平均 KL ≤ 4.8e-3；greedy 4 条完全一致，第 5 条第一个 token 就不同，但 HF 自己在那里两个候选的 logits 完全相等（17.625），它自己两次前向也选得不一样。
- 引擎自身：CUDA Graph decode、前缀命中与命中后加长的 prompt 与单条运行逐 token 相同；混批 3/5、分块 prefill 4/5 相同，分叉处单条运行的前两名 logits 只差 0.144 与 0.058。批大小不同时 cuBLAS 选的算法不同，ULP 级差异在 MoE 里会换掉一个并列的专家，所以 MoE 不再要求这些路径逐 token 相同，只要求分叉在前两名接近处。
- 性能（`examples/qwen3_5/bench.py`，`moe_gemm` 只有通用档，greedy，各请求 prompt 不同）：decode B = 1 为 114 tok/s（达到 ≥ 100 的底线），B = 16 为 690 tok/s，B = 64 为 1418 tok/s；2048 token 的 prefill 为 2655 tok/s。`moe_gemm` 单独计时：M = 512 时约 1.4 TB/s，接近带宽上限；M = 16384 时约 0.65 TB/s。

**实施顺序**：① 核实规划器与权重加载能处理常量形状激活与 3 维参数，改 `Config` 与 lm_head，对 35B checkpoint 做清单检查；② `moe_route`、`moe_dispatch`、`moe_combine`、`shared_gate_mul` 及其测试；③ `moe_gemm` 通用档及其测试；④ 接入模型，注入路由逐 block 对齐，再用真实路由做 40 层整体对齐与引擎路径检查；⑤ 补齐 `moe_gemm` 另外两档并实测性能。

### 7.2 权重加载
- **默认运行时切分**：直接读取 HuggingFace 原始 safetensors，每个 rank 只读自己需要的字节，在 CPU 上完成切分、转置、RoPE 重排、融合。
- **可选预处理缓存**：首次加载时自动生成按显存布局存放的缓存，以后启动时顺序读取、一次拷贝到显存。缓存 key 包括模型、TP 配置、dtype、框架版本，任一变化即失效并重新生成。
- 由于出错时采用崩溃重启（7.10），加载速度直接决定故障时的服务中断时长。

#### 7.2.1 配方：权重从 checkpoint 怎么来

模型作者在 `Parameter` 旁边声明它的来源；rank 进程不运行 Python，所以控制进程按 rank 把它编译成数据（`WeightManifest`），随图下发：

```python
g = oi.src(f"{hf}.mlp.gate_proj.weight").slice(0, lo, hi)          # this rank's rows
u = oi.src(f"{hf}.mlp.up_proj.weight").slice(0, lo, hi)
self.gate_up = oi.Parameter([2 * (hi - lo), 2560], oi.bf16, source=oi.concat([g, u], dim=0))
self.dt_bias = oi.Parameter([32], oi.f32, source=oi.src(f"{hf}.linear_attn.dt_bias").cast(oi.f32))
self.norm = oi.Parameter([2560], oi.bf16, name="model.language_model.norm.weight")  # no source: same name
```

- **内置操作只有 6 种**：取 checkpoint 张量、切片、拼接、reshape、permute、cast。转置、交错 / 反交错（如 Qwen3.5 的 `q_proj` 里 query 与输出门按头交错）、RoPE 重排都由它们组合。**不做算术**：`1 + w` 这类留给 kernel（rmsnorm 的 `weight_offset_one`），预先加好再存成 BF16 会丢精度；配方也不至于长成一门语言。
- **扩展点 `Repack`**：特殊重排与量化（如生成量化数值和 block scales 两个输出）交给注册的 Rust 组件；配方里写组件名、参数、输入和输出个数。M0 不实现，格式先留好。
- **序列化**：扁平的操作表，后面的操作按 `(操作号, 第几个输出)` 引用前面的输出（可共享中间结果、支持多输出）；`targets` 把每个权重名对应到一个输出，按名字与各图的 `Weight` 张量对上，同 `CacheSpec` 一样随图下发。
- **不写 `source`**：读 checkpoint 里与参数同名的张量。
- **名字**：从组装好的整个模型的根算属性路径（`trace(part, root=model)` 时权重和缓存条目都按 `model` 起算，缓存声明也取整个模型的），所以同一个 `Parameter` 在文本图、MTP、视觉、replay 里名字都一样；一个参数有多条路径（如 embedding 与输出层共用）或没有路径时，必须显式写 `name=`。控制进程校验：一个对象只对应一个名字，不同对象不重名。

#### 7.2.2 存放：`WeightStore`

- 一整块连续显存，**最先切出**，装下所有启用的图用到的权重的并集；对每张图校验形状和 dtype；各执行器按名字绑定。共用的权重（如 embedding 与输出层）只占一份。
- 执行器拆成两阶段：**规划**（实例化算子、问 workspace、规划激活区，不切显存）与**绑定并捕获**（用共享的权重、共享的激活区 —— 同一条 stream 上串行执行的图取最大值 —— 共享的输入区、缓存池和 stream，最后捕获 CUDA Graph）。切显存的顺序因此是：权重 → 输入区与激活区 → 剩下的按比例给 KV。

#### 7.2.3 加载流水线

- **先校验，再读数据**：解析所有分片的文件头（偏移、长度用检查过的算术），完整校验配方：每个源张量存在、推导出的形状和 dtype 与每张图一致、每个权重恰好生成一次、目标字节恰好覆盖。报错指明 rank、图、权重、配方里哪一步、checkpoint 张量与分片。
- **按需读取**：用 `pread`，不用 `mmap`。从目标往回推出每个源张量要读的字节区间：按行切分是连续的一段；按列切分（TP 下的行并行权重）是每行一段，**相隔很近的跨步读取合并**（间隔不超过 128 KiB 时按约 4 MiB 一批整块读进来，再在内存里挑出需要的部分，避免成千上万次小读；间隔更大才逐行读），相邻区间合并。
- **有界的暂存**：锁页暂存区 4 块 × 16 MiB，在设备线程上临时分配，加载完释放（`HostArena` 只增不放，不用它）；变换用的普通内存预算 256 MiB；都可配置。能流式处理的变换（切片、拼接、保持外维的 reshape、cast）按块直接写进锁页块；整张 permute 之类先在预算内求值，再分块上传。只有设备线程调用 CUDA，上传和读盘重叠。
- **报告**：没被任何图用到的 checkpoint 张量按前缀汇总（如只跑文本时 `model.visual.* (297)`）。所有拷贝成功完成后，权重才算就绪。

#### 7.2.4 已实现的部分（M0）

- `openinfer_api::weights`：`WeightManifest`（JSON v1、结构校验、`infer` 按顺序推导每个操作的形状和 dtype 并对照目标）。`infer` 的规则与求值、读取完全一致，能通过校验的配方加载时不会再失败：cast 只在 f32 / f16 / bf16 之间（或同类型）；4 bit 等打包类型的 permute 必须保持最后一维不动、且最后一维的长度占整字节，切片与拼接在任何一维上都要落在整字节上（只有一直切到张量末尾的那一段可以在半个字节处结束）。
- `openinfer_core::weights`：`Checkpoint`（目录 + 索引 / 单文件；完整校验文件头；本构建不支持的 dtype 不让整个 checkpoint 打不开，只记下名字和 dtype，配方用到时报错、没用到时计入未使用；`read_box` 按连续段读取并合并相近的跨步读取）、`Evaluator`（任意目标的任意区域，按区域往回推出各输入要读的区域；reshape 映射不了整行时在预算内求值整个输入）、`WeightStore`、`load`（先校验，再按不超过 16 MiB 的整行块求值、经 4 块锁页暂存异步上传）。
- 执行器拆成 `ExecPlan::new`（不切显存）与 `Executor::bind(plan, host, Shared { weights, activations, inputs, caches, stream })`；原来的 `new` / `with_caches` / `with_stream` 保留为单图的简便写法。
- Python：`oi.src` / `oi.concat` 与 `.slice / .reshape / .permute / .transpose / .cast`，`Parameter(source=...)`，`trace(..., root=model)`，`graph.weights` 与 `oi.weight_manifest(*graphs)`（相同的子表达式共用一个操作），`manifest.check(checkpoint)` 只读文件头完成全部校验并报告没用到的张量。
- 还没做：多卡切分的便捷写法、`Repack`、预处理缓存、加载时的多线程求值。

#### 7.2.5 以后

- 预处理缓存：每个 rank 一个文件（文件头 + 清单 + 与显存布局一致的权重字节），顺序读进锁页块再上传。认定 checkpoint 没变默认用（大小、修改时间、safetensors 文件头的 hash），可选内容 hash；读缓存时按块校验 checksum。临时文件写完后原子改名。
- `Repack` 组件与量化 checkpoint、LoRA、不重启更新权重（WeightStore 带代数，与前缀缓存的命名空间联动）。

### 7.3 显存规划
- 分配顺序：**权重（固定）→ 输入区（K 个 slot）→ 激活区（规划后的峰值）→ 剩余按比例全部给 KV**。
- **激活区**（`openinfer_core::memory`）：建图后在 CPU 上静态规划，每个激活张量和每个节点的 workspace 得到固定偏移，所有步、所有 CUDA Graph 桶共用这一份布局。
  - **大小上界**：每个符号的取值范围是 `[1, 最大值]`（最大值来自 abc.py 的配置，如 max_batched_tokens），每个维度用区间运算求上界（`Graph::max_shapes`）。不能直接代入各符号的最大值：`T - B` 代入得 `T_max - B_max`，但 B = 1 的步需要 `T_max - 1`。执行器每步绑定形状后再用 `ActivationPlan::check` 兜底检查。
  - **存活区间**：时刻 0 在第一个节点之前，节点 i 在时刻 i+1，n+1 在最后一个节点之后。激活从写它的节点活到最后一个读它的节点（读它的视图也算），图的输出活到 n+1；workspace 只在所属节点那一刻存活。
  - **布局**：按大小降序贪心，每个放进与它存活区间重叠的已放置 buffer 之间最小的够用空隙（best fit），否则放在最后；256 字节对齐。同时给出下界（任一时刻同时存活字节数的最大值），用来衡量布局的浪费。
  - **原地算子**：`register_op(inplace={输出: 输入})` 声明 kernel 在该输出与该输入是同一块显存时也能算对（两者不同时也必须能算对）。规划器在输入之后没人再读、输入是激活（不是权重、图的输入或视图）、且这个节点的其他输入不指向同一块显存时，让两者共用槽位（并查集合并，区间取并、大小取最大）；否则各占一块，结果相同。图仍是 SSA，对模型代码来说张量不可变。
  - **多张图共用**：在同一条 stream 上串行执行的图（文本步、视觉编码器）各自从偏移 0 规划，激活区取最大值（`shared_size`）。Stage 的输出要跨步保留，放在它自己的按块管理的池里（`values.rs`，[stages.md](stages.md) 4.1）。
  - `Graph.memory_plan(T=, B=, P=)` 在 Python 里查看规划结果（不含 workspace）。
- **输入区**：图的输入（token id、位置、块表……）不进激活区。主机侧的暂存区有 K 个 slot，第 s 步用 `s % K` 号 slot，每个 slot 配一个 event，slot 只在它的步结束后复用（同图形学的 frames in flight），K 默认为 2。设备侧的输入区只有一份：所有拷贝和计算在同一条 stream 上，第 k+1 步拷入设备输入区的操作排在第 k 步的 kernel 之后，不会覆盖；这样输入地址固定，每个 CUDA Graph 桶只需录一个图。以后如果用单独的拷贝 stream 让拷贝与计算重叠，再改为设备侧 K 份。由执行器管理。
- 写 KV cache、更新线性注意力状态这类对跨步状态的修改不属于激活，留给 KV 子系统。
- 地址固定，天然兼容 CUDA Graph。
- 支持 **N 份激活区**，N 由执行器声明：同一份规划结果切 N 次。第一版 N=1。

### 7.4 KV 子系统
统一原语：**把一组块从位置 A 搬到位置 B**。PD 交接、分层缓存、前缀共享都是这个原语加上不同的策略。

| 部分 | 归属 | 职责 |
|---|---|---|
| 存储 | 块存储原语 + `StorageTier` | 块字节布局、物理块分配回收、kernel 读取的页表 |
| 搬运 | 传输原语 + `Transport` | 进程内：异步 `submit(源池, 目标池, 租约对) → Done`（7.4.7）；跨进程、跨机器是 `Transport` 组件（M2） |
| 元数据 | 原语 | 序列 → 逻辑块 → (层级, 物理块号)；引用计数；租约（搬运中的块被钉住） |
| 策略 | `PrefixIndex` / `TierPolicy` / `Scheduler` | 分配、驱逐、前缀匹配、交接目标、预取 |

- 块存储预留一个永不分配的**空块**，供 CUDA Graph 补齐时的假请求使用（只用于按 token 分页的组，见 7.4.4）。
- 块存储为推测解码预留**回滚若干 token** 的能力。
- 多 rank 下一个逻辑块 = 各 rank 上的分片；块元数据记录产生时的并行配置（TP 大小、head 范围）。
- 跨实例共享需要块的全局名字（「建议」内容寻址：hash(模型 + 前缀 token)）。

#### 7.4.1 缓存声明：`CacheSpec`

模型前向中所有跨步保留的数据，由模型作者在 abc.py 里用**一份缓存声明**（`CacheSpec`）完整描述，随图一起以 JSON 交给 Rust。块存储、前缀索引、调度器、传输与分层、执行器都以它为唯一依据。这个抽象面向所有模型，不针对某一种：框架只认两种**粒度**和一种**派生关系**，不认识层的种类，也不解读字节。

| 抽象 | 含义 | 覆盖的例子 |
|---|---|---|
| **Paged 组**（按 token 分页） | 每个 token 一份，按块分配 | MHA / GQA 的 KV；MLA 的 latent；量化 KV + scales；滑窗、attention sink；跨层共享 KV（一个 entry 对应多层）；MTP / 草稿模型的 KV；循环层的 replay 向量 |
| **State 组**（按序列） | 每条序列一份，大小与 token 数无关 | Mamba / Mamba2（SSM + conv）、RWKV、DeltaNet、RetNet、xLSTM 等循环状态 |
| **派生关系**（State 组可选） | 这个 state 能由某个 Paged 组 + 一张 replay 图重新算出 | 任何循环层，只要作者提供 replay 图 |

纯 Transformer 只有 Paged 组；纯 SSM 只有 State 组；混合模型（如 Qwen3.5、Jamba、Nemotron-H）两种都有。

结构是 **组（Group）→ 条目（Entry，通常一层一个）→ 部分（Part，一块不透明的定型缓冲）**。组是分配、槽位表、生命周期、分层和驱逐的单位：组内所有条目共用一张块表，分配一个单元就同时为组内每一层分配了空间。k / v / scales / latent / S / conv 都只是作者给 part 起的名字。

```rust
struct CacheSpec { version: u32, base_block_size: NonZeroU32, groups: Vec<Group> }

struct Group { id: GroupId, name: String, kind: Kind, layout: PoolLayout, entries: Vec<Entry> }

enum Kind {
    /// One unit = `block_size` consecutive tokens.
    Paged { block_size: NonZeroU32, coverage: Coverage },
    /// One unit = the whole state of one sequence at one token position.
    State { checkpoint_align: NonZeroU32, initial: InitSpec, replay: Option<Derivation> },
}

/// Which past tokens must stay present to continue after position p.
enum Coverage { AllPast, Window { past: u32 }, SinkAndWindow { sink: u32, past: u32 } }

/// state(p) = graph(state(base), units of `from` covering [base, p)).
struct Derivation { from: GroupId, graph: String }

struct Entry { id: EntryId, layers: Vec<u32>, parts: Vec<Part> }
struct Part { name: String, unit_shape: Vec<i64>, dtype: DType, align: u32 }

enum PoolLayout { LayerPartMajor, UnitMajor }
```

- **分组由作者显式命名**，不由 Rust 按形状自动归组：形状相同的组（如 MTP 的 KV 和主模型的 KV）生命周期可能不同；形状不同的层也可能需要共用一张表。abc.py 里先声明组，各层在自己的 `__init__` 里登记 part，写法与 `oi.Parameter` 相同。
- **池的排布**按组选择：LayerPartMajor 让每个 (条目, part) 成为一块连续的 `[单元数, ...]`，kernel 最简单，Paged 组默认用它；UnitMajor 让一个单元的全部字节连续，搬运一次 DMA，State 组默认用它（一个单元可能有几十 MB）。字节偏移和步长由 Rust 从声明推出，不写进 JSON。
- 枚举都是 `#[non_exhaustive]`，新的覆盖规则（如稀疏 / 选择性 KV）需要时再加。
- `checkpoint_align` 是 `base_block_size` 的整数倍，保证 checkpoint 总落在块边界上。
- Rust 启动时校验：part 的形状与 dtype、`Derivation` 指向的是 Paged 组、图中每个缓存张量都能对上声明。

#### 7.4.2 State 的恢复方式：启动时选定

一条序列要从前缀位置 p 继续，Paged 组只要有覆盖范围内的块即可；State 组则要拿到 p 处的状态。拿法是 abc.py 里选的**一个启动参数**，运行期间不变：

```python
oi.CacheManager(state_restore=oi.FromCheckpoint(every=1024))   # resume from state checkpoints
oi.CacheManager(state_restore=oi.Replay())                     # recompute state from cached vectors
```

| 模式 | 存什么 | 可用前缀长度 |
|---|---|---|
| `FromCheckpoint` | 每隔若干 token（对齐到 `checkpoint_align`）存一份 state 快照 | Paged 组覆盖到、且正好有 checkpoint 的最大边界 |
| `Replay` | 按 token 存计算 state 的向量（`Derivation.from` 那个 Paged 组），与 KV 同等地位 | Paged 组（含 replay 向量）都覆盖到的最大块边界；从初始状态或本序列的 live state 用 replay 图重算 |

- 模式在启动时确定，所以运行时的恢复规则是确定的；只分配所选模式需要的池（Replay 模式才有 replay 向量组），显存预算一开始就能算清。
- 选 `Replay` 而模型没有声明 `Derivation`，启动时报错。replay 向量里放什么由作者决定，只需满足 `Derivation` 的契约。例如 DeltaNet 若只存 conv 之后的 k / v / β / g，就还原不出 conv state，应存 conv 之前的输入。
- 建图时模式已知，前向图是否写 replay 向量由模型代码按模式决定，图仍然是静态的。
- replay 是一张单独的图，只包含各循环层的 scan，在主图之前、同一条 stream 上发射；不用时零开销。
- 模式枚举 `#[non_exhaustive]`，以后可以加「稀疏 checkpoint + 中间段 replay」这样的组合。

参考数字（Qwen3.5-4B）：KV 32 KiB / token；24 层 DeltaNet 的 state 49.125 MiB / 序列（相当于 1572 个 token 的 KV）；conv 之前的 replay 向量 387 KiB / token，约 130 个 token 就与一份 checkpoint 一样大（这个比例约为 4/3 × head_dim，与层数、头数无关）。所以 Replay 模式用显存换前缀命中粒度（按块，而不是按 checkpoint 间隔），对短距离回滚（推测解码）尤其划算。

#### 7.4.3 池、单元与前缀索引

- **每个 (组, 存储层级) 一个块存储**，单元等大，没有池内碎片。单元状态：Free → Mutable（独占、可写）→ Sealed（不可变，可被多个序列共享、可进前缀索引）；另有 Null。
- **live state 与 checkpoint 在同一个 State 池里**。kernel 每行收 `in_slot` 和 `out_slot`：decode 时 `in == out` 原地更新；从 checkpoint 分叉时 `in != out`，不需要先拷贝。同一个 CUDA Graph 两种情况都能跑。显存在「并发序列」和「缓存的 checkpoint」之间自然流动；准入时保留 live 槽位的余量，可选的 checkpoint 永远不挤占已接纳的序列。
- **只有一个前缀索引，而且它只管拓扑**：`PrefixIndex` 只回答「请求路径上哪些边界（`base_block_size` 的倍数）在缓存里」，返回各边界的 `BoundaryId`；它不认识单元、引用计数和缓存声明。每个边界上存了哪些组的单元（在这里结束的页、在这个位置的 checkpoint）、能不能从这里恢复、淘汰谁，都由 KV 管理器决定。所以 hash、radix 等不同实现共用同一套正确性规则，写新实现只需要回答「怎么找边界」。索引是前缀封闭的：边界按路径顺序加入，只能删叶子。
- **key**：按 `base_block_size` 链式 SHA-256，保留完整 256 位（截断后一旦碰撞，相同的后缀会一直碰撞下去）。命名空间包含权重 digest、与 TP 无关的缓存布局指纹、`base_block_size`、adapter 组合和可选的 salt。多模态内容以（区间、模态、digest）计入它覆盖的每个块。每个请求的 key 在块写满时算一次（`RequestPath`），之后的探查、准入和逐 chunk 发布都复用。
- **可用长度不单调**（48 处没有 checkpoint、64 处有；滑窗在更远处重新满足），从上限往下逐个试，0 总是可行。规则由缓存声明和启动时的恢复模式编译成 `RestoreRules`，`best_resume` 是唯一的实现。
- **探查与获取分开**：`probe` 只看，不持有任何东西，也不更新最近使用时间，供调度器估算。`acquire` 对计划里的每个单元各 retain 一次（失败时全部回滚），这些引用归请求所有，被索引淘汰也不会失效。租约只给正在跑的 GPU 步和传输用。`cap` 是参数（正常生成时为 prompt 长度 − 1，留一个 token 出 logits）。
- **完成后才发布**：新写的块和 checkpoint 在本步 GPU 完成（多 rank 时所有 rank 完成）之前保持 Mutable，完成后才 Sealed 并发布；缓存为每个挂上的单元持有一个引用。同一前缀被两个请求同时算出时，后发布的收到 `Duplicate`，可以换用已缓存的单元。checkpoint 只挂在请求能恢复的位置（`checkpoint_align` 与恢复步长的公倍数），并且它之前的全历史页都在，不留孤儿。当前恢复模式用不到的组（FromCheckpoint 下的 replay 源组、Replay 下的 State 组）不缓存，发布即报错。缓存的引用先于边界建立，单元不能被持有时不会留下空边界。
- **淘汰**：只释放仅被缓存持有、且没有租约的单元。页随整个叶子边界一起走，最久未用的先走（页离开前面的页就没用，所以从路径末尾删），只动路径上有目标组单元的叶子；State 组的 checkpoint 可以单独淘汰。

#### 7.4.4 图与执行

- 图的张量新增一类 `Cache { group, entry, part }`：池在捕获 CUDA Graph 之前切好，地址固定。只读时放在节点的 inputs，被写时放在 outputs；不受 SSA 单写者约束，激活规划器忽略它。算子 ABI 不变。
- 每步的元数据作为框架定义的输入：`positions`、`cu_seqlens_q`、`cached_lens`；每个 Paged 组的 `block_table`、`write_slots`；每个 State 组的 `in_slots`、`out_slots`，以及块内 checkpoint 的位置与目标槽位。kernel 专用的格式由图里的算子从这些输入推导。
- **补齐行没有缓存副作用**：所有写用 -1 屏蔽。Paged 组保留 0 号空块供读（每块很小）；State 组不保留空单元（太大），用 `in_slot = -1` 表示零初始状态或空行。
- checkpoint 由 kernel 在 chunk 中途直接写出（`mid_chunk`，见 7.4.6）：引擎在发射前预留目标单元，GPU 完成后封存发布。调度器不再为了存 checkpoint 切步。
- 推测解码：验证期间不改原来的 state，新状态写到另一个单元；部分接受时从原 state 前进到实际提交的位置（Replay 模式用 replay 图，否则重新前向），并截断 Paged 组的暂存长度。
- 多 rank：各 rank 先算出各组可行的单元数，取最小值后再切池、捕获图；记录哪些组在 rank 之间是复制的（如 TP 大于 KV head 数），搬运时去重。

#### 7.4.6 State checkpoint 放在哪里、怎么写出（M0，2026-12-12 定）

> 这一块需要后续着重优化，设计尽量不写死。当前设计、各项取舍、可配置项、计数器与后续方向集中在 `docs/state-checkpoints.md`，改动时同步更新它。

起因与测试数据见 `docs/prefix-cache-issues.md`：原来每次 prefill 只在 prompt 末尾之前最后一个 64 的倍数处结束一步并存 checkpoint，共享 system prompt、问题不同的请求够不到它，命中为 0；而且这一刀让每个超过 64 token 的 prompt 多走一步 prefill，在 MoE 上要多读一遍大部分专家权重（约 20–40 ms）。一个 checkpoint 很大（35B 约 61 MiB，相当于约 3000 个 token 的 KV），State 池只有几十个单元，所以放在哪里比放多少更重要。

**机制：kernel 在 chunk 中途写出（`mid_chunk`）**
- 每个 State 组新增框架定义的输入 `oi.cache.<g>.ckpt_slots [T]`（i32）：打包后第 t 个 token 算完后，若值不是 -1，就把此刻的 state 写进这个单元；形状与 Paged 组的 `write_slots [T]` 对称，补齐行与 decode 全填 -1，兼容 CUDA Graph。位置 p 的 checkpoint（前 p 个 token 之后的状态）对应 `ckpt_slots[row_start + (p - row_start_pos) - 1]`。
- `gated_delta_rule` 在更新完该 token 的 S 后写出自己那一片 S（f32）；`gdn_conv` 写出到该 token 为止的最后 K−1 个原始输入（不足时取自输入的 conv state 或零）。目标单元与 in / out 单元都不同，原地更新的约定不变。
- 调度器只按 token 预算切 prefill，不再为 checkpoint 切步；`Row.checkpoint_at_end` 换成本行要写的 checkpoint 位置列表（严格递增、落在 `(start, end]` 内、对齐）。原来"一步末尾封存 live state、下一步换到新单元"的路径去掉，live 单元从准入到结束一直归请求私有。
- 引擎在发射前先完成必需的分配（live state、KV 页），再按优先级为 checkpoint 预留单元（每个位置所有 State 组一起预留，任一组拿不到就整体放弃，这一步照常发射）；已在缓存里或本步已有别的请求要写同一（前缀，位置）的跳过。GPU 完成后先发布 KV 页，再封存发布 checkpoint；`Duplicate` 时归还单元。可选的 checkpoint 不计入准入需求，永远不让请求等待或被抢占。

**放置策略**
- 合法位置是 `checkpoint_align`（64）的倍数；KV 页仍按 16 个 token 发布。`every` 不再作为放置间隔。
- 候选按优先级：
  - P0 消息边界提示：服务层给出 system（含工具定义）的结尾，以及多轮对话里最后一条用户消息之前的位置，经 `Submission.checkpoint_hints` 交给引擎（尽力而为，不影响前缀身份）。服务层把要提示的那段消息前缀渲染出来、tokenize，与完整 prompt 的 token 取最长公共前缀得到位置，不把各条消息单独 tokenize 再相加。
  - P0 分叉点：请求的 KV 匹配长度比它能恢复到的 checkpoint 更深时，在 KV 匹配长度（向下取整）处补一个。没有消息结构的请求（completions、RAG 文档与问题同在一条消息）第 2 个请求补上、第 3 个起命中。
  - P1 prompt 末尾：`align_down(L − 1)`，用于同一 prompt 重发与多轮续接。
- 同一请求内相邻 checkpoint 至少相隔 `spacing`（默认 256）个 token（请求恢复所用的那个也算在内），每个请求最多新存 `per_request`（默认 2）个；两者是 `oi.KVManager(checkpoints=oi.StateCheckpoints(...))` 的参数（Rust 侧 `CheckpointPolicy`，归 KV 管理器），由模型入口文件给出。提示随请求常驻，抢占后重新准入时按实际恢复位置重新筛选。decode 不写 checkpoint。

**淘汰**
- 两层：来自提示或分叉点的、以及被真正用来恢复过的 checkpoint 受保护；末尾 checkpoint 先在观察区，被用来恢复一次就升为受保护。层内按"最近一次被用来恢复"的时间做 LRU（只经过前缀而没用它恢复不算）。
- 新 checkpoint 只能挤掉层级不高于自己的；State 池余量很少时暂停写可选 checkpoint。
- 计数器：请求的、预留成功的、因池子紧放弃的、各层被淘汰的 checkpoint 数，以及"KV 命中了但缺 checkpoint 而损失的 token 数"。有数据后再决定是否要更细的分级或按边际收益淘汰。

**不做**：MoE 输出随批次与分块变化（`docs/prefix-cache-issues.md` 问题 2）M0 不处理，以后需要时做成可选的确定性模式（整条链路固定归约顺序，代价大）。

**实施顺序**：① 两个 GDN kernel 支持 `ckpt_slots` 及测试；② 引擎：调度器不再为 checkpoint 切步、发射前预留与完成后发布、分叉点检测、淘汰层级与计数器；③ 服务层计算消息边界提示；④ GPU 上端到端测试与首字延迟对比。

**已实现与实测**（2026-12-12，Qwen3.5-35B-A3B，RTX PRO 6000，`examples/qwen3_5/check_prefix_serving.py`）：
- 接口：`Engine::submit_with_checkpoint_hints(req, hints, now)`，Python `Engine.submit(..., checkpoint_hints=...)`；服务层 `ChatTemplate::branch_points` 渲染「该用户消息之前的对话 + 占位用户消息」与完整渲染取公共前缀，再把这段文本 tokenize 后与完整 prompt 的 token 取公共前缀得到位置。计数器在 `Engine::stats()` / `engine.info()`。
- 放置时，请求恢复所用的 checkpoint 也计入间距：共享 system prompt 的兄弟请求恢复在 448，不会再各自在 512 存一个只省 64 个 token 的末尾 checkpoint。
- kernel：checkpoint 与「只算到该位置」的终态逐位相同，从 checkpoint 恢复后继续算也逐位相同；非法单元号跳过；CUDA Graph 重放时换 checkpoint 单元结果正确。`gated_delta_rule` 里 `ckpt_slots[t]` 要在每个 token 的开头读：放在末尾时每个 token 都要等一次全局内存延迟，prefill 每 token 慢了 10–15%。
- 命中：4 个共享约 510 token system prompt、问题不同的并发请求从命中 0 变为 448；思考模式多轮每轮命中 448；第 2 轮命中与不命中的回复完全相同。从块中途写出的 checkpoint（704）恢复，与从 448 恢复相比，最后位置 logits 对不命中的相对误差为 3.5e-2 与 2.6e-2，KL 2.4e-3 与 1.8e-3，greedy 32 个 token 都与不命中相同：差异来自每步算的 token 数不同（GEMM 形状不同），不是 checkpoint 有误。
- 首字延迟：约 540 token 的冷 prompt 在 HTTP 上为 206 ms（改动前两步 prefill 为 188 ms）；单步 prefill 每 token 约 0.38 ms，与改动前相同。预期中「少切一步省 20–40 ms」没有出现：prefill 的时间主要花在串行的 Gated DeltaNet 上，多一个小步只多几毫秒。
- 多轮对话中每轮只比上一轮多 100–200 个 token 时，受 256 的间距限制，后续轮次只能命中 system prompt 处的 checkpoint，每轮重算之后的历史；这是用 State 池换命中深度的取舍，有计数器数据后再调。

#### 7.4.5 已实现的部分（M0）

**Python 声明**（`openinfer.cache`）：

```python
kv = oi.CacheGroup.paged("full_kv", block_size=16)                 # window= / sink= / layout=
state = oi.CacheGroup.state("delta_state", checkpoint_align=64)    # replay=(paged_group, "graph")

class Attention(oi.Module):
    def __init__(self, kv):
        self.cache = kv.entry(k=oi.CachePart([16, 4, 256], oi.bf16), v=oi.CachePart([16, 4, 256], oi.bf16))
    def forward(self, x, ...):
        kv_write(k, v, slots, out=[self.cache.k, self.cache.v])          # register_op(..., writes=[0, 1])
        return paged_attention(q, self.cache.k, self.cache.v, ...)       # read-only: an ordinary input
```

- 条目名默认取它在被 trace 的模块树里的属性路径（如 `layers.3.cache`），与 `Parameter` 相同；每次 trace 时重新计算、不写回条目，所以同一层单独 trace 和放进模型里 trace 都能得到正确的名字。part 最多 7 维（kernel 看到的张量前面还有一维单元数，总共不超过 8 维）。`oi.trace` 收集模块树里的全部条目，生成缓存声明 `Graph.cache`；`base_block_size` 默认取所有 `block_size` 与 `checkpoint_align` 的最大公约数。
- `register_op(writes=[...])` 声明哪些输出是被写的缓存 part：调用时用 `out=[...]` 传入，不返回；`shape=` 只给其余输出。同一个 part 不能既是输入又在 `out` 里（在 `out` 里时本来就可以读）。
- `Graph.validate()` 在 Rust 侧同时校验图、缓存声明，以及每个缓存张量与声明的 dtype、单元形状是否一致。

**Rust**：
- `openinfer_api::cache`：`CacheSpec`（JSON v1、校验）、`Group::place(units)` 给出每个 (条目, part) 的偏移与单元步长，`units_fitting(bytes)` 给出一段显存能放的单元数。
- `openinfer_core::cache::CachePools::carve(arena, spec, units)`：每组切一块区域（Paged 组记为 `MemTag::Kv`，State 组记为 `MemTag::LinearState`），Paged 组的 0 号单元清零作为空块。单元数目前由调用方给出；按剩余显存分配留给 KV 管理器。
- `BlockStore`：单元的 Free / Mutable / Sealed / Null 状态、持有数、租约。写租约只能加在 Mutable 单元上且独占；有租约的单元在最后一个持有者释放后也不回收，等租约结束。
- `Executor::with_caches(..., Some(pools))`：把图里的缓存张量绑定到池。多张图（文本步、replay 图）可以共用同一份池。

**kernel 看到的缓存张量**：一个 part 是 `[单元数, *单元形状]`，`stride[0]` 是单元步长（可能大于单元大小，因为单元按对齐补齐），其余维度连续。kernel 必须按 `stride[0]` 寻址。示例算子：
- `kv_write`：把本步的 K / V 写进 `slot = unit * block_size + offset`，slot 为 -1 的是补齐行。
- `paged_attention`：GQA 因果注意力；`kv_lens` 包含本步写入的 token。

**前缀匹配**（`openinfer_api::prefix`、`openinfer_core::cache::{index, resume, manager}`）：
- `RequestPath`：请求的 token、多模态区间和块 key，块写满时算一次 key。`NamespaceKey::new` 按 7.4.3 的字段生成命名空间。
- `PrefixIndex` trait：`match_path`（只读）、`intern`（按路径顺序）、`forget`（只删叶子）。内置 `NoneIndex`（不缓存，也不算 hash）和 `HashIndex`（按 key 二分，确定性的 hasher）。
- `RestoreRules` + `best_resume`：按缓存声明和启动参数 `StateRestore::{FromCheckpoint { every }, Replay}` 算出最长可恢复位置，以及每组恢复用的页、checkpoint 或 replay 起点。
- `KvManager`：持有各组的 `BlockStore`、每个边界上各组的单元、索引；`probe` / `acquire` / `release` / `publish` / `evict`。目前只有一个层级（显存）。

每步元数据目前就是普通的图输入，名字由模型自己定（示例用 `slots`、`block_table`、`cu_seqlens`、`kv_lens`、`in_slots`、`out_slots`）。调度器接入时改为 7.5.4 的框架定义输入。

#### 7.4.7 传输原语（M0，2026-12-16）

`openinfer_core::transfer::Transfers`：把一个缓存组的若干单元从一个池搬到另一个池，提交后立即返回。

```rust
let moves = vec![Move { src: host_store.lease(u, false)?, dst: gpu_store.lease(v, true)? }];
let id = transfers.submit(&host_pool, &gpu_pool, moves)?;
for done in transfers.poll()? { /* 归还租约：end_lease(src)、end_lease(dst)，再 seal(v) */ }
```

- **钉住由所有权保证**：提交时交出源单元的读租约和目标单元的写租约，拷贝完成后才在 `Done` 里还回来。租约不能复制，所以搬完之前谁也释放、封存或改写不了这些单元，不依赖调用方自觉。租约还记着自己属于哪个池，把两个池传反、或混入别的池的租约，都会被拒绝。被拒绝时租约随错误一起还回来。
- **池就是位置**：`Pool` 可以在显存（`CachePools::carve`），也可以在锁页内存（`Pool::carve_host`，没有空块，kernel 不读它）。两个池的布局可以不同，但条目和 part 必须完全一致；两边都相邻的片段合并成一次拷贝，对齐留下的空隙不拷。
- **单独一条拷贝 stream**，可以与计算重叠。单元只在写它的 GPU 步完成之后才会被租用（与封存的条件相同），所以拷贝 stream 不需要等计算 stream。
- **不管的事**：搬哪些、什么时候搬、搬到哪一层，是上层组件（`TierPolicy`）的事。PD 交接等跨进程、跨机器的搬运是 M2 的 `Transport` 组件，沿用同一个约定：先交租约，搬完才还。

### 7.5 调度与控制约定
- 第一版只实现**中心控制器**。
- **prefill 与 decode**：M0 内置调度器分开发射（与原型一致，便于对照）；`StepPlan` 从一开始就能表达混合 batch；M1 加入合并式调度器作为第二种实现，届时提取 `Scheduler` trait。

#### 7.5.1 线程与职责

| 部分 | 在哪里 | 负责 |
|---|---|---|
| HTTP / tokenizer / detokenizer | 其他线程 | 解析请求、建 `RequestPath`（块 key 只算一次）、增量解码与流式输出 |
| **控制线程**（rank 0，一个） | CPU | 请求表、KV 管理器、调度器、校验、翻译成张量、补齐；唯一能判定请求结束的地方（EOS、长度、停止字符串都在这里裁定；停止字符串经服务层注入的钩子在提交 token 时判定，见 7.9） |
| 设备线程（每个 rank 一个） | 唯一调用 CUDA 的线程 | 只做 `begin / set / submit / finish`，把结果交回控制线程 |

- **策略与机制分开**：调度器只做逻辑决策（哪些请求、各推进几个 token、抢占谁、在哪里留 checkpoint），看不到物理单元。引擎负责其余一切：校验计划（不合法即崩溃）；先 acquire 前缀、再淘汰；一步所需的各组单元原子分配，不够时淘汰，仍不够就整体放弃这一步，绝不发半步；选桶、补齐、生成张量。所以每个调度实验都继承同一套缓存与补齐的正确性。
- **只有纯 decode 步（T == B）查 CUDA Graph 桶**：`bucket_for` 按「每个符号不超过桶」匹配，prefill `(T=64, B=1)` 会错误命中 decode 桶 `(64, 64)`。prefill 和混合步按实际形状逐个发射。
- 多 rank 时，控制线程把同一份编号的步（含有序的块操作和逻辑单元号）发给每个 rank；设备地址和执行器的 ticket 只在各 rank 本地。

#### 7.5.2 调度器接口

```rust
trait Scheduler {
    fn on_events(&mut self, now: Tick, events: &[TimedEvent], view: &View<'_>); // every event batch
    fn schedule(&mut self, now: Tick, view: &View<'_>) -> Decision;              // when a slot is free
}
struct Decision { preempt: Vec<ReqId>, step: Option<StepPlan> }
struct StepPlan { admit: Vec<(ReqId, Pos /* prefix cap */)>, rows: Vec<Row> }
struct Row { req: ReqId, num_tokens: NonZeroU32, checkpoint_at_end: bool }
```

- 事件：到达、取消（含超时）、步提交、步完成（所有 rank 完成、效果已应用）、`Tick`；带内核时间戳和序号。
- **一行就是「某个请求推进几个 token」**，没有 prefill / decode 标志。起始位置、是否采样、token 从哪里来都由引擎从权威状态推出（推进到生成前沿的行才采样），避免两个数据源。M0 分开发射与 M1 合并式 chunked prefill 只是两种出计划的方式。
- **View**：每个请求三种长度（已知的 token、已排进计划的、GPU 已完成的）、状态（Waiting / Running / Preempted / Draining）、到达时间、优先级、剩余输出；每组预算 `{总数, 空闲, 真正可淘汰}`（按淘汰规则模拟得出：滑窗组的旧祖先页、或同一边界上有被持有的 checkpoint 时，实际腾不出来）；`probe`（可复用长度与 replay 代价）与 `quote`（一步要多少单元），与引擎共用同一份计算。

#### 7.5.3 显存与进度保证

- **启动时**：最长的请求单独运行时，每个组（含分叉、replay 需要的额外单元）都放得下，否则启动报错；超过单请求上限的请求在入口拒绝。
- **准入**：调度器按水位决定是否接纳；准入时 `acquire` 前缀，实际拿到的前缀比 probe 短时重新规划。`demand` 把准入时会被持有的、原本可淘汰的前缀单元也算进去（持有后它们不再可淘汰）。
- **一步放弃时**（单元仍然不够）：撤销这一步的准入，请求恢复原来的状态，引擎发 `Requeued` 事件，调度器把它们按原顺序放回各自队列的最前面。否则调度器以为已经准入，请求就从队列里丢了。
- **抢占**：不够时按后到先抢的顺序重算抢占，最老的可运行请求受保护、不被抢；每抢一个，把它释放的单元（只有它持有的变为空闲，只与缓存共享的变为可淘汰，View 的 `freed_by`）算回可用量，够了就停；被抢的请求先等它在飞的步完成，再释放单元，保留已接受的 token，恢复时重算已知部分，不重复采样、不重复输出。换出到主机内存以后再做。

#### 7.5.4 框架定义的输入

框架定义的输入统一用 `oi.` 前缀，启动时校验 dtype 和形状。模型还可以用 `step.input` 声明自己的输入，值随请求给出（`docs/stages.md` 3.5）；图里它们带 `default`（可选 `after`），名字不能以 `oi.` 开头：

| 输入 | 含义 | 补齐行 |
|---|---|---|
| `oi.token_ids[T]`、`oi.positions[T]` | 打包的 token、绝对位置 | 0 |
| `oi.cu_seqlens_q[B+1]` | 每个请求本步 token 的起止 | 每个补齐行 1 个假 token |
| `oi.seq_lens[B]` | 包含本步 token 的总长度（本步之前的长度 = `seq_lens - q_len`） | 1 |
| `oi.sample_indices[B]` | 每个采样行最后一个 token 的下标，在 lm_head 之前先挑出来 | 不采样 |
| `oi.cache.<g>.block_table[B, M]`、`oi.cache.<g>.write_slots[T]` | Paged 组的块表与写入位置（`unit * block_size + offset`） | 读空块 0，写 -1 |
| `oi.cache.<g>.in_slots[B]`、`oi.cache.<g>.out_slots[B]` | State 组的读写单元，-1 表示零初始状态 / 不写 | -1 |
| `oi.sample.temperature[B]`、`oi.sample.top_p[B]`、`oi.sample.min_p[B]`（f32），`oi.sample.top_k[B]`（i32），`oi.sample.seed[B]`（i64），`oi.sample.top_logprobs[B]`（i32） | 每请求的采样参数（见 7.7）；随机数由 seed 与 `oi.seq_lens` 派生，重新组 batch、分块、抢占都不改变抽样结果 | 不采样 |
| 其他名字 | 模型自己的输入 | `default` |

- **采样器在建图时接在主图后面**：它仍是 abc.py 里可选的组件，logits 不出显存，执行器不用改。单独成图（logits 留在显存给下一张图）等结构化输出时再做。
- **checkpoint**（FromCheckpoint 模式）：由 kernel 在 chunk 中途写进发射前预留的单元，GPU 完成后封存发布（7.4.6）。预留不到就不写：运行中的请求永远不会因为 checkpoint 等单元（否则 State 池很紧时，每个请求都在等新单元，会互相卡死）。

#### 7.5.5 已实现的部分（M0）

- `openinfer_core::engine`：`Engine`（`submit` / `cancel` / `step`，同步，一次一步）、`Device` trait 与 `ExecutorDevice`、`lower`（框架输入与补齐）、`SplitScheduler`（M0：prefill / decode 分开发射、decode 连续步数上限、每行不超过本步剩余的 token 额度（长 prompt 分几步推进，不会堵住队头）、按 stride 切 chunk 并留 checkpoint、后到先抢的重算抢占）。
- `KvManager::evictable(group)`：按淘汰规则只读模拟出的可淘汰单元数，供预算使用。
- `RestoreRules::checkpoint_stride()`：`every` 与恢复步长的最小公倍数。
- `Executor::with_stream`：多个执行器共用一条 stream。
- Python：`oi.StepInputs` / `oi.Step`，模型 `forward(step)` 用到哪个框架输入就创建哪个；示例新增 `gather_rows` 算子，Smoke 模型改用框架输入、输出 `oi.next_ids`。
- 还没做：控制线程与设备线程分开（现在在调用线程上同步执行）、Replay 恢复模式。

#### 7.5.6 流水与以后

- M0 同步：一个请求同一时刻最多一个步在飞，下一步等采样结果回来。
- **一个执行器改动**：同一设备线程上的多个执行器（replay 图、主图）共用一条 stream，图之间按 stream 顺序衔接，不需要 CPU 等待。
- 以后（K 步流水）：暂存区直接交给控制线程填、输出留在显存、非阻塞的 `try_finish`、在设备上把采样结果回填成下一步的输入；块存储要支持按 stream 顺序的租约（现在写租约是独占的，同一序列的下一步拿不到）。
- 重复发布（两个请求同时算出同一前缀）时，请求继续用自己的页，之后的请求获取前缀时用已缓存的那份。
- 策略类组件（调度、KV 策略）遵循**事件驱动**约定：输入事件 + 只读状态，输出决策；内核持有权威状态。这是内部约定，不是对外 ABI。
- **时间和随机数都作为输入**：事件带内核打的时间戳，另有周期性 `Tick` 事件；SDK 提供固定种子的 HashMap 和由事件派生种子的随机数。默认确定，先不做强制校验。
- 为将来的多拓扑预留的不变量：每一步同一个副本的所有 rank 拿到同一份计划和块操作；块操作在各 rank 上的执行顺序一致。

### 7.6 执行
- 执行计划 = 线性算子序列。
- **执行器**（`openinfer_core::exec::Executor`，在设备线程上，`!Send`）：
  - `new`：实例化每个节点的算子，用上界形状问出各节点的 workspace，规划激活区，再从 arena 切出权重、设备输入区和激活区（主机侧切出 K 份输入 / 输出暂存区）；从此每个张量的地址固定（激活 = 激活区基址 + 槽位偏移，视图 = 根张量地址 + 偏移，输入 = 设备输入区基址 + 偏移），最后捕获各 CUDA Graph 桶。权重区只切不填，由调用方（以后是权重加载器）按名字 `weight(name)` 上传。
  - `begin(T/B/P)`：检查各符号在 `[1, 最大值]` 内，取下一个 slot，绑定本步形状；`StepInputs::set(name, &[T])` 写主机暂存区（dtype、字节数都检查）。
  - `submit`：输入拷到设备 → 按顺序发射每个节点 → 图的输出拷回主机 → 在这个 slot 的 event 上 record，不等 GPU。
  - `finish(ticket)`：等这一步完成，按名字读输出。slot 只有在它的步被 `finish` 之后才能复用，所以最多 K 步同时在飞。
  - 拷贝和计算目前都在一条 stream 上，靠 stream 顺序保证正确；发射失败后执行器停止，不再接受新的步。
  - 图的输出必须是连续的（可以是连续的视图，比如最后一行）。
- **CUDA Graph 分桶**：decode 按桶列表（可配置，如 batch 1、2、4、…、256）在启动时预录制，实际 batch 向上补齐、空位用指向空块的假请求填充；运行时不再录制。prefill 和混合 batch 不使用 graph，直接逐个发射。分桶策略属于执行器，可替换。
  - 桶是一组完整的符号取值（`ExecConfig::graph_buckets: Vec<Bindings>`），执行器不区分 decode；decode 的「T = B = n」由上层展开。
  - `Executor::new` 末尾逐个桶捕获（ThreadLocal 模式），图里只有节点的 kernel；输入、输出的拷贝在图外照常发射。某一步的 T/B/P 恰好等于某个桶就重放，否则逐个发射；两条路径的结果逐位一致。
  - 补齐由调用方（引擎的翻译环节，7.5.1）负责：只有它知道假请求该怎么填。执行器提供 `bucket_for(step)` 给出能容纳这一步的最小桶，补出来的行由调用方忽略；只有纯 decode 步才查桶。
  - 捕获时每发射一个节点就查一次捕获状态，某个算子违反规则（同步、分配、阻塞拷贝）时报出是哪个节点、哪个算子；捕获失败会正常结束捕获，不留残余状态。
- 流水线驱动：CPU 调度与 GPU 计算重叠，用双缓冲的步元数据和 event 衔接。
- **双 micro-batch 重叠**（M4）：阶段切分由执行器决定，默认实现以声明了通信组的算子为边界切分，模型代码无需改动。

### 7.7 采样
- `Sampler` 是组件槽位，内部调用采样算子（由模型自己的算子提供 argmax、top-k / top-p 等），每个请求的采样参数以张量形式传入；支持返回 logprobs。
- **M0 的约定**（模型在图里调用自己的采样算子，读 `step.sample.*`，写 `oi.next_ids`）：
  - 顺序与 HF `generate` 一致：temperature → top-k → top-p（在剩下的候选上重新归一化）→ min-p（相对剩下的最大概率）→ 抽样；temperature 为 0 即 greedy；至少留一个候选；并列取较小的 id。
  - 随机数：Philox4x32，key 是 seed（请求没给时服务端在接收时生成并固定），计数器由 `oi.seq_lens` 派生。同一请求在同一位置的抽样与批次组成、分块、抢占无关（GEMM 形状不同造成的 logits 差异除外）。
  - logprobs 取 temperature 和过滤之前的原始 log-softmax；可选输出 `oi.logprobs[B]` 与 `oi.top_logprobs.ids / .values[B, N]`（N 建图时固定，Qwen 示例为 20），`oi.sample.top_logprobs` 为 -1 的行跳过这部分计算。
  - 引擎送进图的输入带类型（i32 / i64 / f32）；启动时检查图的采样能力，只有 argmax 的图收到采样或 logprobs 请求时直接拒绝，不偷偷退回 greedy。
  - 重复 / presence / frequency 惩罚、logit_bias、结构化输出属于以后的 `LogitsProcessor`；M0 只支持 `n = 1`。
- **实现细节**（2026-12-12 与 GPT、Gemini 讨论后定稿）：
  - 框架输入带类型（`HostInput::{I32, I64, F32}`）；两个能力包各自全有或全无，启动时校验 dtype 与符号形状 `[B]`：采样包（`oi.sample.temperature / top_p / top_k / min_p / seed`）、logprobs 包（输入 `oi.sample.top_logprobs`，输出 `oi.logprobs`、`oi.top_logprobs.ids / .values [B, N]`）。凡 `sample_indices` 为 -1 的行（补齐行、不采样的分块）填惰性值（temperature 0、top_logprobs -1）。
  - `DeviceCapabilities { sampling, max_top_logprobs: Option<u32> }`（`Some(0)`：只有选中 token 的 logprob）；以 `Engine::submit` 的校验为准，服务用同一份能力提前返回 400。seed 在核心库里是 u64，送进图时按位转成 i64；请求没给时服务接收时生成，抢占重算沿用。
  - 设备返回 `StepResult { next_ids, logprobs, top: TopLogprobs { ids, values, width } }`，`Output` 多一个 `logprobs: Option<TokenLogprobs { logprob, top }>`；提交前校验采样行的 token id。停止钩子仍是 `(req, token)`，服务在一步结束后把文本、logprob、结束原因组装成一个事件发出。logprobs 每步都拷回（B = 64、N = 20 时约 10 KB），没有行请求时不分配。
  - `sample.cu`：一个算子，输入 logits、五个参数、`seq_lens`（随机数计数器）、`sample_indices`（只判断是否采样）、`top_logprobs`，attr `top_n`，四个输出；不采样的行写 0 后直接返回，没用到的候选位 id 为 -1。
  - 抽样：所有路径在最终候选上按 token id 升序累加、取第一个累计值大于目标的 token；权重 `exp((l - m) / T)` 转成 Q.40 定点、64 位整数累加（与顺序无关，CPU 参考实现可完全复现），目标 `__umul64hi(r64, total)`；每次抽样一次 Philox4x32-10，key = seed 的高低 32 位，counter = `(seq_len, 0, 0, 0)`。
  - 路径：greedy（不要 logprobs）一遍 argmax，与原 `argmax.cu` 逐位相同；常见情况第一遍同时求最大值与 11 位直方图，第二遍把边界桶以上的候选（≤ 2048）收进共享内存排序后一次完成过滤与抽样；候选过多或只开 top-p 时退回 11 + 11 + 10 位的三遍精确 radix；只开 min-p 时按 `exp((l - m) / T) ≥ min_p` 过滤。边界上相等的值按 id 升序取；`-0.0` 归一为 `+0.0`，NaN 当 -inf，有 `+inf` 时在其间均分，一行没有有效 token 时写 -1（引擎让该请求出错）。每行一个 block，不用 workspace。
  - 服务：chat 的 `logprobs: true` 不带 `top_logprobs` 即 `Some(0)`；每个 token 的 bytes 用 `token_bytes`、text 为其有损 UTF-8；EOS、思考标签与思考部分不进 `logprobs.content`；logprob 记录与文本一起暂存、一起放出（一个字符拆成几个 token 时，这几个 token 的记录等字符完整了才放出，`text_offset` 都指向这个字符），文本被停止字符串截断的 token 丢掉其记录；思考标签是停止字符串的边界（标签前暂存的文本归思考部分，停止字符串不跨标签匹配），`</think>` 之后被丢掉的换行既不参与停止字符串匹配、也没有 logprob 记录；`tool_choice: "none"` 时不把 tools 交给模板；值为 -inf 的候选不输出；completions 的 `text_offset` 改为相对整个回答。
- **已实现（M0）**：核心库的带类型输入、`Sampling` / `DeviceCapabilities` / `StepResult` / `TokenLogprobs` 与启动校验（GPT）；`examples/qwen3_5/kernel/sample.cu` 与带 CPU 参考实现的测试（Gemini，7 项 GPU 测试首次即全部通过：Philox 已知答案向量、greedy 与 argmax 逐位相同、与 CPU 参考逐 token 一致、卡方、并列与特殊值含三遍 radix、logprobs、批次无关）；服务侧的 logprob 记录、随机 seed、能力检查、`text_offset` 修正（`RequestOutput::push` / `take`）。Qwen 图末尾换成 `sample_tokens`；RTX PRO 6000 上 temperature 0 的对齐结果与换采样器前逐数相同，引擎各路径一致；同 seed 可复现；单请求 decode greedy 108 tok/s、Qwen 默认采样 107 tok/s、带 20 个 top logprobs 94 tok/s。同一请求单独与混批时可能在近乎并列处分叉（不同桶的 GEMM 形状使 logits 差一个 ULP），算子本身批次无关。
- **结构化输出**：`Sampler` 之前的 `LogitsProcessor` 链中的一种处理器，由语法引擎在 CPU 上计算掩码，与 GPU 前向重叠。
- **推测解码**：跨调度、KV、执行三部分，以后作为这几个组件的组合实现；M0 / M1 不做，块存储预留回滚能力。

### 7.8 统一时间线追踪（M0，2026-12-13 实测并与 GPT、Gemini 讨论三轮后定）
回答“延迟藏住了吗”“一步的时间花在哪”这类问题，必须能看到时间线，所以追踪是原语之一。CPU 线程、GPU stream、每个请求各占一条轨道，用同一个时钟。

**用法**

```python
trace = oi.Trace(
    "out/trace.json",
    steps=(16, 8),          # 跳过 16 步、录 8 步；或 seconds=(delay, duration)，二选一且必选
    gpu="step",             # none | step | layer | op
    categories=None,        # 默认全部：内置的 server engine sched kv exec request，及组件自己的（名字带点）
    max_bytes=256 << 20,
)
engine = oi.Engine(graph, checkpoint, ..., trace=trace)   # 再 start() 或 serve()
```

- 窗口永远有界，没有“一直录”。`start()` 与 `serve()` 用同一份规格（Rust 侧 `CaptureSpec`，在存档的 `trace` 里）。
- GPU 粒度（RTX PRO 6000、Qwen3.5-4B 实测，每步 533 个节点）：

| `gpu=` | 看到什么 | 开销 |
|---|---|---|
| `none` | 只有 CPU 时间线 | 0 |
| `step` | 每步的 H2D、图、D2H 三段 | 图不变，图外多 4 个时间戳与一次 32 字节拷贝：实测每步 +21 μs（35B decode 上约 0.2%） |
| `layer` | 图内每层（`stage`） | 35B decode B=1 每步 +38 μs（+0.38%） |
| `op` | 图内每个节点 | 35B decode B=1 每步 +814 μs（+7.9%）；4B 原型 B=1 +3.4%，B=16 +1.9%，B=64 +2.4%，2048 token prefill +0.3% |

- 输出：Chrome trace JSON（ui.perfetto.dev 打开），另有离线汇总（见下文“输出与汇总”）。
- 保证：关闭的打点只做一次原子读与一次分支，参数不求值；trace 里没有 prompt、没有 token id；超过 `max_bytes` 时截断收尾，文件仍合法；缓冲满了丢弃并计数，不阻塞引擎。

**打点接口（`openinfer_api::trace`）**
- **每个引擎一个 `Tracer`**：开关位、标签表、每线程缓冲都归它。`build_engine` 创建，传给 `ExecutorDevice::new` 与 `Engine::new`（KV 计数器与驱逐区间由引擎打，调度器与 `KvManager` 暂不持有）；组件在构造时从上下文拿到（`BuildEnv::tracer`）。引擎就绪时随能力信息一起交给服务端，tokio 任务带着它跨 `.await`。不用进程级全局开关：`cargo test` 并行跑多个引擎、一个进程里开多个引擎时，全局开关会把各自的时间线混在一起。
- **打点位置在调用处静态声明**，组件只需持有 `Tracer`，不用为每个组件另写一份打点清单：

```rust
use openinfer_api::trace::{self, Category, Track};
use openinfer_api::{trace_begin, trace_counter, trace_end, trace_instant, trace_span};

let _s = trace_span!(self.tracer, trace::ENGINE, "engine.commit", rows = rows.len());   // 到 _s 释放为止
trace_instant!(self.tracer, trace::REQUEST, "request.first_token" on Track::Request(req.trace_id));
trace_begin!(self.tracer, trace::REQUEST, "request" on Track::Request(trace_id), prompt_tokens = len);  // 跨步的区间
trace_end!(self.tracer, trace::REQUEST, "request" on Track::Request(req.trace_id), tokens = req.generated);
trace_instant!(tracer, trace::SERVER, "http.done" on Track::Request(id));   // HTTP 侧只用瞬时打点
// 每个参数都是一条序列；命名轨道（Tracer::tag 登记的名字）区分各缓存组
trace_counter!(self.tracer, trace::KV, "kv.units" on Track::Named(group), free = b.free, evictable = b.evictable);

static STORAGE: Category = Category::external("acme.storage");   // 外部组件的类别，名字带点
trace_instant!(self.tracer, STORAGE, "storage.read", bytes = n);
```

- 语法：`trace_span!(tracer, 类别, "名字", 参数 = 值, ...)`；其余宏在名字后可加 `on 轨道`（默认当前线程），`trace_begin!` / `trace_end!` 必须给轨道。轨道：`Track::Thread`、`Track::Request(id)`（一个请求一条，HTTP 侧与引擎侧共用）、`Track::Named(tag)`。每个打点最多 3 个参数（编译期检查）。
- 同一条轨道上的区间必须嵌套（查看器按轨道维护栈）。请求轨道上唯一的区间是引擎的 `request`（提交到结束）；HTTP 侧用瞬时打点 `http.received`、`http.submitted`、`http.first_content`、`http.done`：客户端断开时 HTTP 侧先结束、引擎稍后才取消，两段区间会交叉。
- 展开后：一次 relaxed 读这个引擎的开关字并测试类别位；关着就跳过，参数与轨道都不求值。开着时先做一次 acquire fence（与开窗时 `set_mask` 的 release 写配对，保证写出线程已看到窗口起点），再在调用处的 `static Site`（类别、名字、参数名、种类）上记事件；记录里只放描述符指针，热路径不分配、不加锁、不驻留字符串。
- 内置类别（server、engine、sched、kv、exec、request）的位固定；外部类别在进程内各占一位，最多 56 个，第一次使用或被采集规格点名时分配。
- 参数只能是标量或预先登记的标签，类型上排除文本进入 trace。
- 区间用 guard，drop 时写一条完整区间；guard 不跨 `.await`。请求生命周期用请求轨道上的异步 begin / end 与瞬时事件。
- **记录与缓冲**：定长 64 字节（开始时间、时长、描述符指针、轨道、3 个标量参数及其类型）；每个线程一个单生产者单消费者的环，满了丢弃并按线程计数，后台线程排空并写出；排空时不持有注册新环的锁，线程第一次打点不会等写盘。
- **关闭开销**：每个关闭的打点 ≤ 3 ns，由 `crates/openinfer-api/tests/trace_overhead.rs`（release 下运行）守住，Apple M 系列上实测约 0.35 ns；每步约 20 处，合计约 20 ns，相对 9 ms 一步可以忽略。另用临时补丁把打点换成空桩，实测一次 decode 对比并记在这里。不提供编译期去除追踪的 cargo feature：只发一个 wheel，没人跑的构建会腐烂。

**GPU 计时**
- **不用 CUDA event**：图里每个 event 节点 +3.0 μs（533 节点一步 +27%），区间也被放大约 3 μs（1.2 μs 的小节点测出 4.1 μs）。**不用 CUPTI**：Colab 上没有 CUDA 13 的 CUPTI；要深挖时用 nsys + NVTX。
- **时间戳 kernel**：shim 的 `oirt_stamp(dst, stream)`，1 个线程读 `%globaltimer`（ns）写到 `dst`。PTX 文本（`.version 7.0`、`.target sm_80`，与框架其余 kernel 的最低架构一致；驱动在加载时 JIT 成本机架构）嵌在 C++ shim 里，用运行时的 `cudaLibraryLoadData` + `cudaLibraryGetKernel` 加载、`cudaLaunchKernel` 发射，不需要 nvcc、不链接 libcuda。2026-12-14 在 RTX PRO 6000（driver 580、sm_120）上实测：`CUDA_MODULE_LOADING` 为 LAZY 与 EAGER 都能加载，能被 CUDA Graph 捕获，图里相邻时间戳间隔 583 ns，无倒退。执行器创建时、捕获任何图之前加载并预热一次（发射一次并同步）；加载失败则执行器创建失败，不悄悄降级。不做成内置算子：时间戳是 stream 原语，校准、拷贝前后与（第 ④ 步的）图内都要用，不需要张量描述符与算子 ABI。假后端立即写入主机单调时钟加一个约 10¹⁸ ns 的固定起点（模拟 `%globaltimer` 的大起点，让符号与下溢错误在 Mac 上就暴露）。
- **`step`**：图外 4 个时间戳——H2D 前、H2D 后、图（或逐个发射）后、输出 D2H 后——随后把 32 字节的时间戳也拷进这个 slot 的锁页区。图本身不动，不打时间戳的步与现在逐字节相同。执行器接口：`StepInputs::submit_stamped()`（`submit()` 不变），`InFlight` 记下是否打了时间戳、走的是图还是逐个发射，`StepOutputs::stamps() -> Option<[u64; 4]>` 与 `used_graph()`；执行器不持有 `Tracer`。
- **何时打**：内置类别 `gpu`（第 6 位），只由规格的 `gpu` 字段打开（`gpu >= step` 时采集打开这一位），不能写进 `categories`。`ExecutorDevice` 每步提交前读一次这一位，决定走 `submit_stamped` 还是 `submit`。`step` 级只要 32 字节、图不变，所以 `ExecutorDevice` 总是具备（`gpu_timing() = Step`），`oi.Trace` 的 `gpu` 默认为 `"step"`。
- **事件**：命名轨道 `gpu stream 0` 上三段区间 `gpu.h2d`、`gpu.graph B=<b>`（逐个发射的步叫 `gpu.eager`，区间含 CPU 的发射间隙）、`gpu.d2h`，参数 `step`（`ExecutorDevice` 自己的步号，也标在 `exec.submit` 上，用来对上 CPU 与 GPU）、`t`、`b`。时长直接用原始时间戳相减，三段首尾严格相接。在 `exec.read` 区间里写出。写出端据 `step` 从 `exec.submit` 到 `gpu.h2d` 画一条 flow 箭头（见“输出与汇总”）。
- `layer` / `op` 档在 `gpu.graph` 里嵌套：每层一个区间，参数 `step`、`group`（组序号，汇总按执行顺序排，不解析名字）、`stage`（层自己的名字，空的为 `root`）；`op` 档在层区间里再嵌套每个节点一个区间，参数 `node`、`op`（算子全名）、`scope`（都登记成标签），没有 `step`（属于包住它的层区间那一步，参数最多 3 个）。区间名供人看（2026-12-15 与 Gemini Neon、Carbon 讨论后定，Perfetto 按名字去掉数字后的哈希上色）：列表元素 `layers.<N>` 显示为 `L<N>`（`blocks` 为 `B<N>`，外层前缀保留），同一列表的元素不一样时再接类型：只有部分元素才有的子模块名，没有就取只有部分元素才跑的算子里名字最长的一个（Qwen3.5 为 `L0 gated_delta_rule`、`L3 paged_attention`，30 个 GDN 层一种颜色、10 个全注意力层另一种）；其余层保留原名。算子区间名为“调用它的模块名 · 去掉 dtype 后缀的算子名”（`qkv · linear`、`experts · moe_gemm`），层直接跑的算子只写算子名（`add`）。按先外后内的顺序写出：只有一个节点的层，层区间与算子区间起止完全相同，查看器靠写出顺序定包含关系。各区间都从同一个起点加原始时间戳之差得出，首尾严格相接。区间名在启动时登记成 `static Site`，层与算子各一张表（参数格式不同），进程内按名字只登记一次。35B 的 `op` 档每步约 1070 个事件，录 100 步约 18 MB；每线程 16384 条的环足够。
- **`layer` / `op`**（第 ④ 步，2026-12-15 与 Gemini Neon、Carbon 讨论后定）：一步的节点分成 N 组连续的节点，共 N + 3 个时间戳：H2D 前、N + 1 个组边界（第一个在 H2D 后、最后一个在 D2H 前）、D2H 后；`step` 级就是 N = 1（整张图一组），三档走同一条代码路径。没有节点的图仍是 4 个时间戳。
  - 执行器不懂层与追踪：`ExecConfig::detail_groups` 给出每组起始的节点号（`layer` 由 `stage` 分段得出，`op` 是每个节点一组），`ExecPlan::new` 校验（从 0 开始、严格递增、不越界）。时间戳区按最多的个数分配（35B 的 `op` 档 1029 个，约 8 KiB，仍在计算 KV 池之前切出），每步只拷用到的那几个。
  - 每个桶在录完普通图之后、同一轮里紧接着再录一张带内部 N − 1 个时间戳的图（`prepare` 只做一次）；首尾两个边界仍在图外。内部时间戳为 0 个时不另录。逐个发射的步、以及假后端手动重放图时，用同一个函数在节点之间插时间戳。
  - 接口：`Stamps::{Step, Detail}` 与 `StepInputs::submit_stamped(stamps)`，没配置分组却要 `Detail` 时在发射前报错；`InFlight` 记下用的布局；`StepOutputs::stamps() -> Option<&[u64]>`。
  - 启动能力：`build_engine` 取启动时采集规格的 `gpu`（至少 `step`）；`layer` / `op` 才计算分组、多录图。`Engine::arm` 只接受 `none`、`step` 与启动时准备的那一档：准备了 `op` 的引擎不回答 `layer`，因为 op 图里每层多出几十个时间戳，测出的层时间会偏大 3–7%。
  - 每步选择：采集在 `gpu >= layer` 时另开内置位 `gpu_detail`（第 7 位，不能写进 `categories`）；`ExecutorDevice` 提交前同时读这一位与校准，决定 `Step` 还是 `Detail`，写出时用同一个决定。只在窗口边界切换。
- **显存**：时间戳区接在设备输入区末尾（输入区本来就在计算 KV 池大小之前切出；只有一条 stream，设备上一份就够），设备输入区加 256 字节；主机侧每个 slot 的输出区也加 256 字节，保持 256 字节对齐。主机输入槽不变（不能把时间戳加在 `input_slot_bytes` 上：主机输入槽也按它切）。主机锁页区的总量改由 `ExecPlan::host_bytes()` 给出，`build.rs` 不再自己重算。
- **发布原始区间**：图里两个相邻时间戳之间什么都不夹时约 0.67–0.70 μs（逐个发射时 2.1 μs），不减去这个常数——B=16 时 535 × 0.67 μs 已超过实际观测到的变慢幅度，减了反而失真。这些区间是 stream 上的区间，包含发射间隙与打点本身；拷贝与图在同一条 stream 上串行。
- `finish` 等到这一步完成后，`ExecutorDevice` 读出这个 slot 的时间戳、换算、写进录制器，之后 slot 才能复用。当前引擎 `submit` 之后紧接着 `finish`，等待时间与 GPU 时间不能相加。

**时钟**
- CPU 一律用 `CLOCK_MONOTONIC`（ns）。
- GPU `%globaltimer`：刻度 32 ns，相对 CPU 时钟漂移约 6.7 ppm，起点约为 REALTIME + 5 ms，不可信。
- 一次校准做 16 次夹逼采样（读 CPU 时间 → 发一个时间戳 kernel 并同步 stream → 再读 CPU 时间），取前后最接近的一次：偏移 = GPU 时间 − 中点，误差 = 半宽。把时间戳拷回主机的那次 8 字节拷贝放在夹逼区间之外，否则中点系统性偏晚。实测（PRO 6000）最窄一次 8.0 μs，即误差 ±4 μs。偏移用有符号 64 位整数。
- 由设备线程在 stream 空闲时校准：引擎在一轮开始之前调用设备的钩子 `Device::prepare_trace()`（默认什么都不做），`ExecutorDevice` 在 `gpu` 位打开、且窗口代号变了（`Tracer` 每次打开类别时加 1，两个采集紧挨着也能各校准一次）或距上次校准已超过 1 秒时，调用执行器的 `calibrate`（不持有 tracer），整段记为引擎线程上的 `gpu.calibrate` 区间，不算进任何一轮。每次校准写一个 `gpu.clock` 瞬时事件（偏移、误差）。两次校准之间只用偏移换算，不估漂移：6.7 ppm × 1 s ≈ 6.7 μs，与夹逼误差同一量级。
- 不在窗口首尾做两点拟合：窗口由写出线程开关，设备线程看不到边界；写出线程若在另一条 stream 上校准，会排在正跑着的 prefill 或 decode 后面，误差到毫秒级，还要缓存窗口内所有 GPU 原始时间戳。

**采集控制**
- 启动时决定 GPU 能力（时间戳缓冲、带时间戳的图），之后不变；采集窗口另行控制。
- 引擎提供 `arm(spec) -> CaptureId`、`disarm(id)`、`trace_status()`；`arm` 在已有窗口或粒度超过启动能力时拒绝，`disarm` 在文件没能写完整时报错。`oi.Engine(..., trace=).start()` 建好后直接 `arm`，Python 侧另有 `trace_status()` 与 `stop_trace()`（写不完整时抛 `OSError`）；服务的 worker 在报告就绪之前才 `arm`，录图时间不算进窗口。
- 窗口由采集的写出线程掌管：只有它开关类别、写文件。采集关闭时在 stderr 打一行结果（路径、事件数、丢弃数、截断数，或写不完整的原因）。
- `steps`：数的是真正提交到设备的步（含逐个发射的步）。最后一个被跳过的步返回后打开（跳过 0 步时在 `arm` 时打开），最后一个选中的步返回后关闭。`disarm` 后不再选中新的步，已在飞的步按提交时的布局完成，排空后收尾。
- `seconds`：写出线程睡到下一个截止时刻（或 10 ms 的排空节拍）自己开关窗口，与引擎是否在跑长的一步、是否空闲、同步引擎是否还有人调 `step` 都无关；两个时刻都从 `arm` 起算。延迟为 0 时 `arm` 返回前窗口已打开。
- 请求 id 在 HTTP 收到请求、tokenize 之前分配，经 `Submission` / `NewRequest` / `Reply` 一路带下去；直接用 `oi.Engine` 时取 `ReqId`。“第一个采样 token”标在引擎校验 `next_ids` 处（含 EOS）；“第一个内容 SSE”标在流第一次产出内容非空的 chunk 时（现有的 `first` 标志在只有思考内容的 chunk 之后也会清掉，不能直接用）。
- KV 计数器取调度器每轮已有的 `EngineView::budgets()`，不为打点去遍历前缀树。
- 以后要在运行中触发时，加一个仅属主可访问（0600）的 Unix socket，在现有命令通道里加一种命令，调用 `arm` / `disarm` / `trace_status`；不做 HTTP 管理端点。

**输出与汇总**
- Chrome trace JSON：完整区间（`X`）、瞬时事件、计数器、异步事件与轨道命名；时间是相对窗口起点的微秒。后台线程分块流式写出；`max_bytes` 按整条记录计，预留最后一条状态事件（丢弃计数、是否截断）与收尾的位置，太小的上限在启动时拒绝；第一条写不下之后后面一律不写（截断后的文件是完整的前缀，不会中间缺一条、后面又接上），线程名真正写进文件后才算已命名。写出部分收在一个私有模块里，只有这一种实现。
- 为在 Perfetto 里好读的布局（2026-12-15 与 Gemini Neon、Carbon 讨论，并在 ui.perfetto.dev 上逐条实测；格式细节以 `trace/json.rs` 的模块文档为准）：
  - 四个虚拟进程，按需出现并用排序元数据固定顺序：`openinfer`（引擎线程与 GPU 轨道上下相邻）、`openinfer · server`（其余线程）、`openinfer · requests`（每个请求一条异步轨道）、`openinfer · counters`（可整组折叠）。tid 由写出端从 1 连续编号，引擎线程固定为 1。引擎在自己的线程上调用 `Tracer::name_current_thread("engine")`，同步的 `oi.Engine` 跑在 Python 线程上也叫 `engine`。
  - 每轮一个区间，在轮末按实际执行的内容命名：`decode B=<真实行数>`、`prefill`、`mixed`、`idle`，参数 `now`、`t`、`b`（`t`、`b` 与 GPU 的 `gpu.graph B=<b>` 都是补齐到桶之后的大小，两者对照能看出补齐了多少）；不再有 `engine.step` 与 `engine.device` 两层包装。
  - 请求事件用 `id2.local` 归到请求进程（只用 `id` 会落到全局轨道）；Perfetto 按最早的事件给异步轨道命名，所以写出端在每个请求最早的事件前写一个名为 `request #<id>` 的瞬时标记（各线程的缓冲分别排空，后读到更早的事件时再补一个）。
  - 计数器里一直为 0 的序列在第一次非零之前不写（全为 0 时写第一个序列），读取端把缺失的序列当 0。
  - 写出端按 `step` 从 `exec.submit` 中点到 `gpu.h2d` 中点画 flow 箭头（选中区间时显示），不改打点接口。
  - 状态写成 Perfetto 不认识的元数据事件（`"ph":"M"`），不再在时间线顶上多出一条无名轨道。
- 以后若采集经常顶到 `max_bytes`，或 Perfetto UI 加载变慢，再换 Perfetto protobuf。验收时用约 55 万事件、约 65 MB 的文件在 Perfetto UI 里实测一次加载。
- 离线汇总（第 ⑤ 步，2026-12-15 与 Gemini Neon、Carbon 讨论后定）：Rust 实现、Python 暴露，自己读 JSON，不依赖 trace_processor（它要在运行时下载一个约 20 MB 的二进制，在 CI、Colab 上不稳；用户仍可自行用它查询）。
  - 接口：`openinfer_core::trace::summary` 的 `summarize(path)` 与 `summarize_reader(reader)`，返回 `Summary`（可序列化与反序列化，带 `schema_version`，耗时一律整数纳秒、字段带 `_ns`，键有序）；报表格式只在 Rust 的 `Display` 里实现一份。Python 的 `oi.summarize_trace(path)` 只解析一次，返回字典的子类，`print` 时输出这份报表（走 Python 自己的 stdout）；命令行 `python -m openinfer.summary TRACE.json [--json]`。`examples/qwen3_5/trace_round.py` 只保留采集、开销对比与基于汇总的验收断言。
  - 读取：只读本框架写出的格式，流式解析、边读边累加到各类统计（256 MiB 的文件只占十几 MB；整棵 JSON 树要 3–4 GiB）；时间戳是不带引号的数字，按浮点读入乘 1000 取整（tracer 启动后约 104 天内精确到纳秒）。事件按区间结束的顺序写出（子区间在父区间之前，多线程交错），读完后按线程、按请求排序。名字由结构识别：轮按名字（`decode B=` 开头、`prefill`、`mixed`、`idle`），GPU 轨道上带 `group` 的是层区间（层名取参数 `stage`）、带 `node` 的是算子区间（算子取参数 `op`），`kv.units <组>` 是计数器，类别带点的是外部组件；轨道命名标记与 flow 事件跳过；不认识的内置事件计数。JSON 在中途结束（采集没正常收尾）时报错；完整但没有状态事件时用首尾时间戳代替窗口。缺父区间、缺配对的事件不报错，计入质量统计。
  - 内容：窗口与数据质量（事件、丢弃、截断、不认识与外部事件、无法配对的步、时钟校准次数、耗时与最大误差）；每轮耗时与吞吐（全部、空闲、decode、prefill / 混合；decode 按桶统计真实行数与填充率）；CPU 各阶段（最细一层：`sched.decide`、`engine.admit`、`engine.lower`、`exec.stage`、`exec.submit`、`exec.wait`、`exec.read`、`engine.commit`，`kv.evict` 列在准入下面；占比 = 该阶段总时长 ÷ 所有轮的总时长；“其他” = 一轮减去最细区间的并集）；GPU（H2D、`gpu.graph` 与 `gpu.eager` 分开、D2H，带符号的发射与唤醒间隙，裁到窗口内的 stream 覆盖率，按步号匹配的每轮 GPU 占比，端到端未解释时间 U）；逐层、逐算子（占比按总和 ÷ GPU 计算总和，另给每步的均值与中位数；decode 与 prefill 都有时分开出表；最慢节点按总时长排，带节点号）；请求（完成原因、吞吐、排队时间、引擎 TTFT、TPOT、引擎延迟、prompt / 缓存 / 输出 token 与前缀命中率、抢占；只有 `serve()` 时另有服务端 TTFT、端到端延迟、模板渲染、tokenize、收到到提交、第一个采样 token 到第一个内容 SSE）；计数器（各缓存组的空闲 / 可驱逐单元、等待 / 运行中的请求，按采样点统计）。统计量为个数、最小、均值、p50、p90、p99、最大（最近秩）。不算随上下文的斜率。
  - 请求口径：引擎侧（`request` 的 b..e）与服务端（收到..完成）的完整性分开判断。某个指标只要自己的两个端点都在窗口内就计入（如 TTFT 要求开始与第一个 token），避免窗口短、回答长时只剩短回答；端到端延迟、TPOT、输出长度要求开头与结尾都在窗口内。排队时间与缓存 token 取第一次准入；被取消的请求计入完成原因，不计入延迟与输出长度；只输出思考、没有正文的请求算正常完成，只是不计入服务端 TTFT。不完整的请求按“只有开头 / 只有结尾 / 只有中间事件”计数。
  - 测试：3 个手写的小 trace（引擎侧混合 decode / prefill 与 op 档；服务端的抢占、取消、只有思考、跨窗口边界；丢弃、截断、孤立区间），与预期的 `Summary` 反序列化后逐字段比对（浮点字段留容差，不比对报表文字）；用假设备真实采集一次再汇总，断言不认识的事件为 0（事件改名时立刻失败）；读取端的边角情况写成内联的小测试。

**图格式 v2**
- 每个节点加 `scope`（从整个模型的根算起的模块路径，如 `layers.3.mlp.experts`）与 `stage`（层分组，如 `embed`、`layers.3`、`lm_head`），由 Python 的 tracer 填写。JSON 里两个字段可选（默认空串），手写的测试图只需改版本号。
- `scope`：`Module.__call__` 把模块的路径压进 tracer 的作用域栈；不经过 `__call__` 的代码用 `with oi.scope(...)`：给字符串是相对当前作用域加一段，给模块是切到该模块的路径（`LocalDispatcher.dispatch` / `combine` 在方法里写 `with oi.scope(self):`，调用方不用改）。一个模块能从多条路径访问到、或不在模型树里却被调用时，进入时报错（与参数的规则一致）。
- `stage`：从根往下走，只穿过“容器”（根，以及子树里含 ModuleList 的模块）；走进 ModuleList 的元素、普通子模块或 `oi.scope` 的那一段就停，停下的路径就是 `stage`；直接写在容器 `forward` 里、没标作用域的算子归容器自己（根为空串）。Qwen3.5 上得到 `embed`、`layers.0` … `layers.39`、`final_norm`、`lm_head`、`sample`（模型给 embedding、lm_head、采样各包一个 `oi.scope`）；视觉塔加文本塔的模型得到 `vision.patch_embed`、`vision.blocks.5`、`vision.merger`、`text.layers.3` 等；嵌套的 ModuleList（如专家列表）停在最外层的元素。
- Rust 只按 `stage` 连续相等的段分组，不解析名字；报错统一写成 `node 12 (linear_bf16 at layers.3.mlp.experts)`（作用域为空时省掉 `at ...`），覆盖创建算子实例、绑定时的 workspace 检查、捕获与逐个发射。
- `GRAPH_VERSION` 升到 2；读取时先只读版本号，旧图提示“请用当前版本重新 trace”（以前是先反序列化、后查版本，旧图会先因缺字段报错）。

**验收与实施顺序**
- 验收（2026-12-14 改用 Qwen3.5-35B-A3B：decode B=1 约 8.8 ms 一步，1% 即约 88 μs）：`examples/qwen3_5/trace_round.py` 跑预热后的 B=1 decode（普通 CUDA Graph），`steps=(16, 8)`、`gpu="step"`，对每个被录下的轮检查：
  - 有同一 `step` 的 `gpu.h2d`、`gpu.graph`（不是 `gpu.eager`）、`gpu.d2h`，trace 里至少一个 `gpu.clock`，误差小于 50 μs；
  - 时钟对齐：stamp0 不早于 `exec.submit` 开始、stamp3 不晚于 `exec.wait` 结束，各留 max(2 × 误差, 50 μs) 的容限；
  - 未解释 = 这一轮的时长 − （CPU 各阶段 `sched.decide`、`engine.admit`、`engine.lower`、`exec.stage`、`exec.submit`、`exec.read`、`engine.commit` 与 GPU 三段的并集），低于 1%。`exec.wait` 不算进并集，否则“发射间隙 + GPU 三段 + 唤醒间隙”首尾相接，恒等于整段等待，量不出任何东西；发射间隙（`exec.submit` 开始到 stamp0）与唤醒间隙（stamp3 到 `exec.wait` 结束）逐轮单独列出。
  - 开销：`gpu="step"` 与不采集交替跑，各至少 100 步，比较每步耗时。
- ① 录制器、采集规格、JSON 写出（Mac：关闭时参数不求值且不分配、溢出计数、截断后仍合法、微基准）；② CPU 与请求时间线，`oi.Trace` 接入引擎与服务，请求 id 提前分配，空闲等待加截止时刻（Mac：mock 设备跑 `steps=(2, 5)`，axum 测两个 TTFT 打点，输出不含文本）；③ 时间戳 kernel、`step` 级时间戳与时钟校准，在 Colab 上通过验收；④ 图 v2 的 `scope` / `stage`，`layer` / `op` 带时间戳的图（Colab：与普通图输出逐位一致）；⑤ 离线汇总（Mac：手写的 trace 文件做数值回归，假设备采集的 trace 做格式一致性检查）。

**M0 不做**
- 运行中触发采集；`/metrics`（指标名、标签、直方图分桶一旦暴露就成了契约，现在也没有引擎到 HTTP 的快照通道；以后作为另一个读取方，与追踪共用 `EngineView::budgets()` 等现有数据）。
- 只追踪某个请求（离线按请求 id 过滤）；出错时自动转存的常驻环形缓冲；多 rank 合并与 round id；每个请求一条的 flow 箭头（每步只连一条主线）。
- **事件录制**（M1 之后）：作为追踪的一个类别，录下策略组件收到的事件流，用于本地回放复现问题，默认关闭。

**第 ③ 步实测**（2026-12-14，RTX PRO 6000，Qwen3.5-35B-A3B，B=1 greedy decode，`steps=(150, 100)`）：
- 验收通过：100 轮的结构与时钟对齐检查全部通过；未解释时间中位 47.1 μs（0.46%），最大 0.56%，没有超过 1% 的轮；发射间隙中位 5.5 μs，唤醒间隙中位 8.9 μs；时钟误差 ±4.1 μs，窗口内两次校准（相隔约 1 s）的偏移只差 1.8 μs。
- 开销：同一步交替打与不打时间戳（小模型，CUDA Graph 桶）各 2800 次，每步 23.6 → 44.7 μs，即 +21 μs（4 个图外时间戳 kernel 与一次 32 字节拷贝串在 stream 上）；35B 上约 0.2%。若要再省，可让时间戳 kernel 直接写进锁页的主机槽，省掉那次拷贝。
- 时间线上看到的：`gpu.graph` 随上下文每个 token 增长约 11.4 μs（第 151 步 8.93 ms，第 250 步 10.07 ms），疑为 `paged_attention`（每（行，头）一个 block，B=1 时只有 16 个 block）；每步 H2D 30–37 μs（每个输入单独一次拷贝），D2H 约 13 μs。

**第 ④ 步实测**（2026-12-15，RTX PRO 6000，Qwen3.5-35B-A3B，B=1 greedy decode，`steps=(150, 100)`，三档各跑一次，greedy 确定所以按步号对比，上下文长度一致）：
- 三档的验收都通过：结构与时钟对齐 100/100，未解释时间中位 0.46%（step）、0.47%（layer）、0.44%（op），时钟误差 ±4.1 μs；层区间拼起来与 `gpu.graph` 的差中位为 0。
- 开销：layer 档每步 +38 μs（+0.38%，图内 +29 μs，约 44 个时间戳 × 0.66 μs），op 档 +814 μs（+7.9%，图内 +612 μs；其余是每步写出约 1070 个事件的 CPU 时间）。每张带时间戳的图第一次重放多约 0.5 ms（图在首次发射时上传），只影响窗口里的第一步。
- 每步 GPU 时间（第 151–250 步，中位 9.59 ms）：30 个 GDN 层合计 4.90 ms（每层约 163 μs，不随上下文变），10 个全注意力层 3.94 ms（每层约 394 μs，合计每多一个 token +11.6 μs），lm_head 0.68 ms（7.1%），采样 37 μs，embedding、gather、final_norm 合计约 11 μs。
- 按算子：`linear_bf16` 29%（320 个），`paged_attention_bf16` 24.8%（10 个，每个约 252 μs，每 token +1.16 μs），`moe_gemm` 16%（80 个），lm_head 的 `linear_bf16_f32` 6.7%，`gated_delta_rule_bf16` 5.5%，其余每类不到 3.1%。第 ③ 步看到的图时间随上下文增长全部来自 `paged_attention`：它每（行，头）一个 block，B=1 时只有 16 个 block 串行扫完整个上下文，是下一步优化的首要目标（拆分上下文并行，即 flash-decoding 式的 split-K）。
- 随后（2026-12-15，由 Gemini Neon 在 GPU 上实现，经审查与复测）`paged_attention` 改写为 split-K：每步不超过 32 行时把上下文切段并行，再用一个合并 kernel 汇总（workspace 封顶 36 MiB，放不下时退回单遍 kernel）；共享同一个 KV 头的查询头只读一次 KV，`cp.async` 双缓冲，每个位置只做 warp 内归约；prefill 两行一组共享 KV 读取。每行切几段、怎么分组合并只取决于这一行自己的可见长度，各条路径的归约顺序相同，结果与批次组成、桶大小逐位无关（测试覆盖 7 种执行方式）。单算子（35B 形状）：B=1 上下文 256 / 4096 / 32768 从 181 / 2856 / 22811 μs 降到 8.2 / 12.6 / 36.9 μs，2048 行的 prefill 从 29.8 ms 降到 1.25 ms；35B decode 中每次调用 252 → 7.8 μs，不再随上下文增长，一步的 GPU 时间 10.2 → 7.7 ms。已知限制：block table 2048 宽（32k 上下文）时 split-K 只覆盖到 8 行，16–32 行退回单遍。

**原型实测**（2026-12-13，脚本原型：每个节点之后插一个时间戳 kernel，框架未改；正式实现完成后复测）：
- decode B=1：linear（GEMV）占 GPU 时间 82%，带宽 1.2–1.4 TB/s，lm_head（248320×2560）单个 0.88 ms；主要受权重带宽限制，不是每个 kernel 的延迟。
- decode B=64：`gated_delta_rule` 每层 222 μs、占 36%，随 B 近似线性增长（B=1 / 16 / 64：18 / 58 / 222 μs）；`linear` 32×2560 在 B=16 时 15.8 μs，而 B=1 / 64 时为 3.7 / 5.0 μs，cuBLASLt 的选择可疑。
- 2048 token prefill：653 ms，`gated_delta_rule` 占 52%（每层 14.1 ms），`paged_attention` 占 36%（每层 29.6 ms，朴素的每（行，头）一个 block）；linear 只占约 6%。

**示例：SSD 做 KV pool**。实现一个 NVMe 的 `StorageTier`（或使用 NIXL 的 GPUDirect Storage 后端），配置 `tiers=[HBM(小暂存区), NVMe(...)]`，跑负载，看时间线中每层是否在等传输。粗估（Llama-3-8B，每 token KV ≈ 128 KB）：
- decode 时每步从 SSD 读全量 KV 需要 TB/s 级带宽，远超 NVMe，藏不住。可行条件是：每步需要从 SSD 读取的字节数 ÷ SSD 带宽 ≤ 这一步的计算时间（逐层流水时每层都要满足）。也就是说，HBM 要放得下每步的工作集，或者配合稀疏 attention 大幅减少读取量。
- 前缀复用时，从 SSD 读回 KV 很可能比重新计算便宜。

### 7.9 服务
- Rust 实现 HTTP / OpenAI 兼容接口、tokenizer、流式输出，请求路径上没有 GIL。
- **M0 的形态**：
  - 入口 `oi.Engine(graph, checkpoint, memory=..., max_seq_len=..., ...).serve(served_model_name=..., port=..., sampling_defaults=...)`：主进程（不碰 CUDA）把存档（2.3.2）写到临时文件，启动一个 worker（`python -m openinfer._worker`），worker 同时负责 HTTP 和引擎。worker 设 `PR_SET_PDEATHSIG`，主进程转发 Ctrl-C / SIGTERM 并回收。`oi.Engine(...).start()` 在当前线程上同步运行（`LocalEngine`）。`python -m openinfer serve run.json` 直接用存档起服务。构造都走核心库里的 `build_engine`。
  - 新 crate `openinfer-server`：axum + tokio（HTTP、SSE），`tokenizers`（onig），`minijinja` + `minijinja-contrib`；输出处理（增量解码、停止匹配、思考拆分）是同步模块，不需要 GPU 就能测试。
  - 线程：一条专用的引擎线程创建、运行、销毁 `Engine`；进引擎的通道无界，HTTP 入口用信号量限制在途请求数（满了返回 503 + `Retry-After`），取消和关闭永不阻塞、不丢；每个请求一条无界的出通道，引擎不会被慢客户端卡住。每个请求带取消标记（HTTP 侧守卫释放即置位，比如客户端断开）和从收到请求起算的墙钟截止时刻，引擎每步检查。引擎出致命错误时 `/health` 返回 503，在途请求以错误结束。
  - tokenizer：`tokenizers` 加载 tokenizer.json，聊天模板渲染出的文本不再加特殊 token；增量解码用 `DecodeStream`，结束时补齐半截 UTF-8；logprobs 的原始字节启动时预建查表。
  - 聊天模板：minijinja 开 `trim_blocks`、`lstrip_blocks`、`preserve_order`，pycompat 提供 Python 字符串方法，注册 `raise_exception`，`tojson` 与 Python `json.dumps` 一致；`chat_template_kwargs` 只放行 `enable_thinking`。用 HF 生成的固定样例（渲染出的字符串与 token id）逐字比对。
  - 思考内容：按 `</think>` 的 token id 拆出 `reasoning_content`（Qwen 的模板已在 prompt 末尾写了 `<think>\n`）。工具：`tools` 与历史工具消息交给模板渲染；把生成的工具调用解析成 `tool_calls` 以后再做。
  - 停止：EOS = tokenizer 的 eos ∪ config（含 `text_config`）的 `eos_token_id` ∪ `generation_config.json` ∪ 请求的 `stop_token_ids`（Qwen3.5：248046 与 248044）。停止字符串在引擎线程上判定：核心引擎提交每个 token 时调用服务层的钩子（核心库不依赖 tokenizer），钩子增量解码并匹配，只扣留可能是停止串前缀的末尾文本；命中时截掉停止串及其后内容，结束原因为 stop（优先于同一 token 上的 length）。
  - API：`/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions`，SSE 流式（chat 首包带 role；`include_usage` 时在结束包之后、`[DONE]` 之前单独发 usage 包）；completions 的 `logprobs` 是整数（0–5），chat 的是布尔加 `top_logprobs`（0–20）；扩展参数 `top_k`（0 与 -1 都是关闭）、`min_p`、`stop_token_ids`、`ignore_eos`、`chat_template_kwargs`；未知字段忽略，不支持的功能取了会生效的值才返回 400（`n > 1`、`echo`、惩罚项等）；不给 `max_tokens` 时用到上下文剩余长度；usage 的 `cached_tokens` 由引擎在接收请求、确定前缀后回报；请求体上限 32 MB。
  - 采样默认值，从高到低：请求 → `serve()` 传入（存档的 `serve` 块）→ `generation_config.json` → 框架兜底（与 OpenAI 一致）。Qwen 示例传 0.6 / 0.95 / 20，模型名 `Qwen/Qwen3.5-4B`（不给时取 checkpoint 目录名）。
  - 顺序：纯 CPU 的 tokenizer / 模板 / 输出处理（对照 HF 固定样例）→ `build_engine`、worker 与 HTTP，先用 greedy 跑通两个接口 → typed 输入、`sample.cu` 与 logprobs。
- **已实现（前两阶段）**：
  - `openinfer-server`：`tokenizer`（`TextTokenizer`、`Detokenizer`）、`template`（`ChatTemplate`）、`output`（`StopMatcher`、`ReasoningSplitter`、`RequestOutput`）、`protocol`（请求、校验、响应与流式数据包）、`backend`（引擎线程 `EngineHandle`）、`http`（`Server` / `serve`）。HF transformers 5.27.0 生成的固定样例（`tests/fixtures/make_qwen3_5.py`）逐字节对上：10 段对话的渲染字符串与 token id（含 3 个模板报错）、9 段文本的编码、10 组解码与逐 token 增量解码。
  - 核心库：`engine::build_engine`（同步绑定与 worker 共用）、`Engine::step_with`（每个 token 的停止钩子：先查停止 token，再调钩子，最后查长度）、`Output::cached_tokens`（第一次成功接收时命中的前缀长度，只报一次）。
  - Python：`oi.Engine.serve` 与 `openinfer._worker`；一个模型一个入口文件：`examples/qwen3_5/Qwen3.5-4B.py CHECKPOINT [PORT]` 只服务 Qwen3.5-4B（13 GiB、`max_rows=16`、48 个 state 单元：一个 Gated DeltaNet state 单元约 49 MiB，默认的 `4 × max_rows` 放不下），`Qwen3.5-35B-A3B.py` 只服务 Qwen3.5-35B-A3B（88 GiB、`max_rows=32`、64 个 state 单元）。每个文件写死自己模型的 `Config`，启动时与 checkpoint 的 config 比对，不是这个模型就拒绝启动；`qwen3_5.py` 只定义两者共用的 Qwen3.5 结构。
  - 在 RTX 5060 Ti 上：权重 7.83 GiB、激活 128 MiB、5608 个 KV 页（约 9 万 token）、decode 桶 1–16；思考开 / 关、流式、停止字符串、前缀命中（同一 300 token 的 prompt 第二次 `cached_tokens` 256）、错误格式、12 个并发请求都正确。图里还没有采样器，所以现在只做 greedy，带 temperature 的请求返回 400。

### 7.10 错误处理与故障恢复
- **组件非法决策或 panic**：debug 与 release 构建下都**直接崩溃**，由外部进程管理器重启。内核一旦发现不变量被破坏就立即停止，不带着可疑状态继续运行。因此**启动速度很重要**（权重预处理缓存、CUDA Graph 录制耗时等是后续优化点）。
- **请求超时与取消**（M0）：客户端断开、超时、主动取消时，从调度器移除请求；仍在 GPU 上执行或传输中的块延迟到该步结束 / 传输完成后再释放。
- **rank 故障**：通过心跳与 NCCL 操作超时检测，检测到即由主控停掉所有 rank 进程、整个实例以错误码退出，由外部重启，不做局部恢复。实例前面的路由层可以把失败请求重新发给其他实例。

### 7.11 构建与分发
- **框架发二进制 wheel**：`pip install openinfer` 不需要 Rust 工具链。按 CUDA 主版本发 wheel（先做 cu13）；CUDA 运行时来自 NVIDIA 的 pip 包，框架和各算子共用进程里同一份 `libcudart`，用户只需要装驱动。另发一个不带 CUDA 的 wheel，可以建图、校验，但不能执行（用于 Mac 等开发机）。
- **算子由框架编译**：`register_op` 的 `source` 指向算子源文件，框架调用 nvcc 把它单独编译成一个 `.so`。ABI 头文件编进框架、编译时写到缓存目录并加上 include 路径；架构由 `nvidia-smi` 查本机 GPU 得到（9.0 起用 `sm_XXa`，可以用架构专属指令），各卡架构不一致就报错。
  - 缓存：`~/.cache/openinfer/ops/<文件名>-<哈希>.so`。哈希覆盖 nvcc 版本、编译参数，以及 `nvcc -M` 列出的所有依赖文件的内容，所以改了公共头文件，用到它的算子会重新编译，其余的不会。
  - 多个算子并行编译；编到临时文件再改名，多个进程同时编译也不会读到半个文件。
  - 因此运行时需要 nvcc。可以用 `OPENINFER_NVCC`、`OPENINFER_CUDA_ARCH`、`OPENINFER_CACHE_DIR` 覆盖默认值。
- **相对路径以调用 `register_op` 的文件所在目录为准**，不依赖当前工作目录。
- 线上部署时，在构建容器镜像阶段跑一次 abc.py 的编译步骤，把缓存打进镜像，不影响服务启动速度。
- 扩展了 Rust 组件的人从源码构建自己的发行版（第 4 节）。NIXL 等依赖较重的组件放在可选 cargo feature 后面。

### 7.12 通信组（M0，2026-12-16）

M0 只有机制：一个 rank 进程拿到自己的位置后，能找到其他 rank、建好通信器、跑通信算子。拉起多个 rank、`ParallelConfig` 和并行模块是 M1。

**声明**：通信算子是普通算子，加 `comm=True`，调用时给出通信组。

```python
tp = oi.CommGroup("tp", [[0, 1]], world_rank=0)     # .rank、.size 是组内的编号和大小
all_reduce = oi.register_op("all_reduce", source="kernel/all_reduce.cu", inputs=[BF16], outputs=[BF16],
                            inplace={0: 0}, comm=True)
h = all_reduce(h, comm=tp)
```

- **组**：一个名字对应若干个互不相交的 rank 列表，每个 rank 最多在其中一个里；在列表中的位置就是组内编号。只有 1 个 rank 的组可以构造（`tp=1` 时模型照样读 `tp.size`），但不能传给通信算子。
- 通信算子的 `shape=` 函数会多收到一个 `comm` 参数，用来算输出形状（如 all_gather）。`oi_workspace` 拿不到通信组，需要组大小的算子把它声明成 attr（见 `examples/qwen3/kernel/all_gather.cu`）。
- **图只写组名**（`ops[i].comm`、`nodes[n].comm`）。组的成员表 `GroupTable` 放在图旁边，所有 rank 相同。
- **算子自己调通信库**：框架不包装集合通信，只把通信器放进 `ctx->comm`：`oi_comm_t {struct_size, rank, size, handle}`，`handle` 在 CUDA 上是 `ncclComm_t`。没声明 `comm` 的算子拿到空指针。

**框架不绑定 NCCL**（2026-12-16 定）：声明、图格式、ABI、编译和建引擎的流程里都没有它，只认“当前设备的通信库”。NCCL 是 CUDA 后端的实现，收在 `comm/nccl.rs` 一个文件里：加载、编译和链接参数、唯一 id、加入组、预热、查显存、销毁；Python 侧只有 `comm.find_library` 负责找到 pip 包。接 AMD 时加一个同样内容的 RCCL 文件，在 `comm/mod.rs` 里选用；到那时有了第二种实现，再决定要不要提取 trait。通信算子和其他算子一样，每种设备各写各的源文件。下面是 CUDA 后端的做法。

**rank 怎么互相找到**（`comm::rendezvous`）：rank 0 监听一个 TCP 地址，其他 rank 连上来，之后可以 `all_gather` 小数据（通信器的唯一 id、“大家都到这一步了吗”）。

- rank 只知道自己的编号、总数、rank 0 的地址和任务口令，**不知道机器**，所以单机和多机走同一套代码。
- 每次调用都有截止时间：谁没来、谁中途断开，其他 rank 都会报错并写明是哪个 rank，不会挂住。
- 口令用来挡住误连，流量不加密，只能在内网使用。

**建通信器**（`build_engine(resolved, device, Some(&mut job))`）：

1. **先加载 NCCL，再编译和加载算子**。算子库会绑定进程里已有的那份 `libnccl.so.2`；顺序反了，进程里会有两份 NCCL（实测）。所以 NCCL 没加载时，通信算子会被拒绝编译和加载。需要 2.30 以上，位置由 `OPENINFER_NCCL` 给出，Python 侧自动指向 pip 包 `nvidia-nccl-cu13`。图里没有通信算子就不需要 NCCL。单 rank 的引擎（目前的 `engine.start()` / `serve()`）遇到通信算子，在编译之前就报错。M1 接启动器时，每个 rank 进程进入 Rust 之前要自己调一次 `comm.find_library`：NCCL 的位置每台机器可能不同，不能由主控代查。
2. 各 rank 交换并比较组成员表和 NCCL 版本，不一致就报错。不比较的话，会在 NCCL 里互相等待。
3. 按组名顺序逐个创建通信器，各 rank 顺序相同，不会交叉等待。每建一个就跑一次 4 字节的 all_reduce，让 NCCL 把缓冲区分配完。
4. **显存**：从 `memory` 里减去各通信器的占用（`ncclCommMemStats`），剩下的才是框架的显存区。默认设置下每个通信器约 1.1 GiB（实测，同卡两个 rank）。每个进程另有约 220–290 MiB 的固定开销，和 CUDA context 一样不计入 `memory`。

**销毁顺序**：等 stream 跑完 → CUDA Graph → 算子实例 → 通信器。只要还有一张图包含某个通信器的操作，`ncclCommDestroy` 就会一直等（实测）。

**测试**（`tests/comm_gpu.rs`）：一张卡上起两个 rank 进程（NCCL 2.30 起支持，`NCCL_MULTI_RANK_GPU_ENABLE=1`），各自经 `build_engine` 建引擎，服务同一批请求，结果必须等于 CPU 算出的 token。覆盖逐个发射、各 decode 桶、带时间戳的图、原地 all_reduce 和退出。给两个 rank 设不同的 `NCCL_HOSTID`，同一个测试再以“两台机器”跑一遍，NCCL 此时走 socket。

**多机（M1 之后）：单控制器**。用户只运行一次 abc.py，由它指挥整个集群，模型代码里看不到机器和 rank。

- 每台机器常驻一个代理进程（`python -m openinfer agent`），启动后主动连控制器并报告自己有哪些卡。控制器等卡数够了就分配 rank，下发图、配置和算子，并负责监控和停止。单机时用内置的本地代理，走同一套代码。
- 每一步的决策仍在 rank 0 的控制线程里，控制器不在请求路径上。
- checkpoint 不下发，放在共享存储或各机器的本地盘。代理会执行控制器发来的代码，所以必须校验口令、只在内网运行。

---

## 8. Python 使用示例

```python
import openinfer as oi

gemm = oi.register_op("gemm_bf16_sm90", source="kernel/gemm.cu", ...)  # 模型自己的算子，框架编译
par = oi.ParallelConfig(tp=4)

class LlamaBlock(oi.Module):
    def __init__(self, cfg, par, layer, arch):
        nh, nkv = cfg.nh // par.tp, max(cfg.nkv // par.tp, 1)
        self.qkv  = oi.QKVParallelLinear(cfg, par, kernel=f"gemm_bf16_{arch}")
        self.attn = oi.ParallelAttention(cfg, par, layer,
                                         kernel=f"gqa_attn_nh{nh}_nkv{nkv}_hs{cfg.hs}_{arch}")
        self.o    = oi.RowParallelLinear(cfg, par, reduce="allreduce_nccl", group="tp")

engine = oi.Engine(
    trace(Llama(cfg, par, arch="sm90")), "/models/llama",        # 模型：建好的图 + checkpoint
    memory=70 << 30, max_seq_len=32768, max_tokens=8192, max_rows=256,
    scheduler = oi.SplitScheduler(decode_streak=8),
    kv        = oi.KVManager(index=oi.HashIndex()),
    executor  = oi.Serial(decode_buckets=[1, 2, 4, 8, 16, 32, 64, 128, 256]),
    trace     = oi.Trace("trace.json", steps=(16, 8), gpu="layer"),
)
engine.serve(port=8000, timeout=60.0)              # 起 worker，之后控制权在 Rust

with engine.start() as e:                          # 或者：在当前线程上同步运行，退出时释放显存
    e.generate(prompts, 16)
engine.save("run.json", port=8000)                 # 或者：存档，以后 python -m openinfer serve run.json
```

---

## 9. 路线图

| 阶段 | 内容 | 验证的是什么 |
|---|---|---|
| **M0 骨架** | 7 项原语 + 组合机制；统一时间线追踪；算子 C ABI + 加载器 + 注册表；Qwen3.5 算子（含采样算子）；PyO3 建图；权重运行时切分；显存规划（N 可配，跑 N=1）；decode CUDA Graph 分桶；分页 KV；分开发射的调度器；`Sampler`；请求超时与取消；Rust HTTP 服务；单卡跑通 Qwen3.5-4B（含多模态） | 整条链路；结果与 HuggingFace transformers 对齐 |
| **M1 单机多卡** | 多个计算与多 rank 启动（每个副本一张卡已完成，[stages.md](stages.md)）；副本内多 rank（原语和示例通信算子已在 M0 完成，7.12）；`ParallelConfig` + 显式并行模块；权重分片加载与预处理缓存；前缀索引 none / radix；合并式调度器（提取 `Scheduler` trait）；rank 故障检测 | 资源上下文与并行抽象；第一批提取出的组件 trait |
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
| `kernel/*` | 模型自带的算子（一个文件一个算子，C ABI 导出） |
| `tokenizer/*` | Rust 服务层 tokenizer |

---

## 11. 仍待细化的事项

以下事项方向已定，具体细节在实现过程中确定：

1. **原语接口**：7 项原语各自的函数签名，在 M0 实现时确定。
2. **组件的“需要 / 提供”声明**：机制与命名规则已定（2.3.1），具体的能力名在第一个需要它的组件出现时定义。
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
| 通信算子自己调通信库，框架只给通信器 | 框架不带算子；包一层集合通信的接口只会跟不上 NCCL、RCCL |
| 通用代码不出现 NCCL，算子只写 `comm=True` | 以后要支持 AMD；写进用户的算子声明和 ABI 之后就很难再改 |
| 图只写通信组名，成员表放在图旁边 | 不同 rank 用到的组可以不同；成员写进图里，各 rank 的图就没法比较和复用 |
| NCCL 在运行时加载，且早于任何算子 | 单卡用户不需要装 NCCL；顺序反了进程里会有两份 |
| rank 只认编号和地址，不认机器 | 单机和多机用同一套原语，机器由启动器（以后是单控制器 + 各机代理）管 |
| 传输收走租约、完成后归还 | “搬完之前两边都钉住”由类型保证，不靠调用方自觉 |
| trait 按需提取 | 扩展点无法提前预测；源码级重构代价低 |
| 组合机制：配置树 + Rust 工厂 | 第三方组件无需 Python 绑定；先整体校验再构造；配置可存档复现 |
| `oi.Engine` 只是描述，`start()` / `serve()` / `save()` 是用法 | 主进程不碰 CUDA；写错的配置在加载权重之前就报出来；同步运行、起服务、存档用同一份数据 |
| 引擎是配置树的根，不是组件；HTTP 服务也不是 | 引擎是保证不变量的协调者，不是策略；核心库不依赖服务层 |
| 还没有第二种实现的槽位先用具体类型占住 | 配置格式现在就定下来，以后提取 trait 时存档和用户代码不用改 |
| 组件用 `validate` 对照模型检查，`needs` / `provides` 只管组件之间 | M0 的检查要比较数值、按缓存组逐个报错，能力字符串表达不了 |
| 派生默认值在存档里保持 `null` | 写死之后只改 `max_rows` 就会和旧的桶、单元数冲突 |
| 用 `inventory` 注册，不用显式清单 | 加组件不用改任何清单；两种做法对第三方都是一行；实测写了 `use` 就不会被链接器丢掉 |
| 源码级扩展为主，自建发行版 | 二进制 ABI 维护成本高 |
| 二进制 ABI 只有算子一套 | 算子数量多、编译慢，需要独立分发；传输和存储交给 NIXL |
| 传输 / 存储的二进制扩展走 NIXL | NIXL 已有 UCX、GDS、Mooncake 等后端和插件机制，主流推理框架都在用 |
| 算子 ABI 带 `oi_context_t` 与可选 `init` / `destroy` | 通信器等需要多 rank 协调的资源由框架创建 |
| 采样在模型图里，参数是 `oi.sample.*` 输入，随机数由 seed 与 `seq_lens` 派生 | 可被 CUDA Graph 捕获，logits 不出显存；同一请求的抽样与批次组成、分块、抢占无关 |
| 停止字符串在引擎线程上经钩子判定，不在 HTTP 侧检测后取消 | 只有一个地方判定结束，不会与长度上限竞态，不多算 token，usage 准确；核心库仍不依赖 tokenizer |
| M0 就启动一个 worker 进程，worker 同时负责 HTTP 与引擎 | 主进程不碰 CUDA，与 M1 同构；退出可靠；`Engine` 不必跨线程移动 |
| cuBLASLt handle 由算子按设备共享，不经 `oi_context_t` | 框架核心不链接 cuBLAS；算子保持自包含；每个节点一个 handle 太多（约 250 个 linear 节点） |
| 可选的 `oi_prepare`，捕获每个桶之前调用 | 选 GEMM 算法这类主机端准备不能放在捕获期间；拿真实数据预热会写坏缓存 |
| M0 只拼 MLP 的 gate+up，其余投影分开 | 输出都是连续张量，现有算子不用改；唯一的跨步拆分（conv 之后的 q / k / v）用 `unflatten` |
| logits 用 f32 | 词表大，bf16 在常见幅值上间隔 0.125，容易并列；采样要 f32 |
| MoE 不改框架，路由信息留在显存由算子读 | 路由后行数恒为 `8T`；只有分组由数据决定，常驻 block 读 `offsets` 即可兼容静态规划与 CUDA Graph |
| 分组 GEMM 自己写 | 现成方案在 sm_120 上都不可用或要在主机上给分组大小；该卡上 MoE GEMM 受带宽限制，手写即可接近上限 |
| dispatch 时就按行搬运输入 | `moe_gemm` 的输入永远连续，gate_up 与 down 共用一个算子；专家并行时收到的数据本来就是连续的 |
| 8 个专家的结果在 f32 里按槽位顺序累加 | 更准，无原子操作，确定且与批次无关 |
| State checkpoint 由 kernel 在 chunk 中途写出，调度器不再为此切步 | 写一份约 34 μs；切步在 MoE 上要多读一遍大部分专家权重（约 20–40 ms），且共享前缀够不到唯一的 checkpoint |
| checkpoint 放在消息边界、分叉点和 prompt 末尾，每请求最多新存 2 个 | 一个 checkpoint 约等于 3000 个 token 的 KV，放在最可能被复用的位置 |
| 框架不带算子；算子由模型作者在 Python 侧声明，一个源文件一个算子，由框架编译 | 声明与模型放在一起，唯一依据清楚；用户不写构建文件和注册代码；只编译、加载模型用到的算子，改一个算子只重编这一个 |
| 框架只测框架，不测算子 | 框架不带算子，算子对不对由作者负责；算子测试占了大量代码，却不能说明框架对不对 |
| 推荐一个算子覆盖一次层级运算（整个 attention 层、整个 MLP） | 写模型的人只关心一层的输入和输出；算子作者可以合并 kernel、减少发射；算子内部的性能分析归 ncu |
| 显式并行模块 + `ParallelConfig` | 算子按形状特化，切分后的形状必须显式可见；不引入切分推导器 |
| PyO3 进程内建图，Rust 负责服务 | 开发调试顺手，请求路径上没有 GIL |
| 激活按区间上界静态规划，所有步共用一份布局 | 地址固定，兼容 CUDA Graph；区间运算保证 `T - B` 这类形状也不会越界 |
| 原地算子由规划器在合法时采用，图仍是 SSA | 用户代码里张量不可变，不会因为原地写出错；省下残差流这类显存 |
| 产品形态：一个文件夹（算子源码 + abc.py），`pip install openinfer` 后直接运行 | 写模型的人不需要碰框架仓库，也不需要 Rust 工具链 |
| abc.py 只选择和配置组件，不写策略 | Python 不进入每步循环；新策略作为 Rust 组件扩展 |
| 多模态不做成内置流水线：用户用 `Stage`、`Engine`、`oi.host` 和 `run` 自己串联，框架只管显存、生命周期、合批与搬运 | 框架不绑定任何模型；编码分离、omni 都只是摆法不同（[stages.md](stages.md)，2026-12-25） |
| 部署在启动时定死，扩容要停机重启 | 不需要代理、协议版本和跨实例的故障处理（[stages.md](stages.md)） |
| 算子由框架编译并缓存 | 用户只写 `.cu`，不写构建文件；只为本机架构编译 |
| abc.py 进程作为主控拉起各 rank 进程，rank 进程不执行用户 Python | 用户脚本无需 `__main__` 保护；各 rank 的图在主控统一校验；退出时由主控统一收尾 |
| 图以 JSON 跨过 Python / Rust 边界；形状符号 T/B/P 由框架定义 | 格式可存档、可手查；Rust 侧完整校验不依赖 Python；符号由执行器绑定，模型无需声明 |
| 一个 rank 一个进程、一张卡；进程内只有设备线程调用 CUDA | rank 进程之间互不影响，rank 故障时整个实例退出；CUDA 当前设备不用来回切换 |
| `KvLayout` 与 `PrefixIndex` 分开 | 分页和 radix tree 回答的是不同问题，可以组合 |
| 模型的全部缓存用一份 `CacheSpec` 声明：Paged 组 / State 组 + 可选的派生关系，组 → 条目 → part | 面向所有模型（Transformer、MLA、滑窗、SSM、混合）；框架不解读字节，量化、latent、稀疏摘要等研究只改 part |
| 调度器只做逻辑决策，校验、分配、补齐和翻译成张量归引擎 | 每个调度实验都继承同一套缓存与补齐的正确性；物理单元不泄漏给策略 |
| 进度靠启动容量检查 + 准入水位 + 后到先抢的重算抢占，不按最坏情况预留 | 很多请求不填 max_tokens，按最坏情况预留会把并发压得很低 |
| 框架定义输入，长度用包含本步的 `seq_lens`，lm_head 之前按 `sample_indices` 挑行 | 与现有 attention kernel 一致；大词表下 prefill 不必算整张 logits |
| M0 采样器在建图时接在主图后，多张图共用一条 stream | 执行器几乎不用改；replay 与主图之间不需要 CPU 同步 |
| 前缀索引只管拓扑，可恢复性、单元与淘汰归 KV 管理器 | 正确性规则只有一份，hash、radix 等实现只回答「怎么找边界」 |
| 前缀 key 用完整 256 位链式 SHA-256 | 链式 key 一旦截断碰撞，相同的后缀会一直碰撞；多 16 字节换跨实例共享的身份唯一 |
| 获取前缀时 retain，租约只给 GPU 步和传输 | 只有租约的单元被淘汰后进入待回收状态，无法再被持有 |
| State 的恢复方式（checkpoint / replay）是启动参数 | 运行时规则确定，只分配所需的池；replay 让混合模型的前缀命中粒度回到按块 |
| live state 与 checkpoint 共用一个池，kernel 收 `in_slot` / `out_slot` | 分叉和封存不拷贝几十 MB；显存在并发与缓存之间流动；同一个 CUDA Graph 通用 |
| 分组由作者显式命名，不按形状自动归组 | 形状相同的组生命周期可能不同，形状不同的层也可能需要共用一张表 |
| 采样是组件，结构化输出是 logits 处理器链 | 每个请求参数不同、语法掩码每步变化，不适合固化在模型图或内核中 |
| M0 分开发射 P/D，M1 加合并式调度器 | M0 便于与原型对照；合并式作为第二种实现，触发 trait 提取 |
| decode 按桶预录制 CUDA Graph，prefill 不用 graph | 避免线上录制造成延迟尖峰；prefill 计算密集，发射开销可忽略 |
| 权重默认运行时切分 + 可选预处理缓存 | 开箱即用，同时缩短重启时间 |
| 权重配方写在 `Parameter` 旁边，只有结构变换与 cast，扩展走 Rust 组件 | rank 进程不运行 Python；配方是可校验、可哈希的数据，不会长成一门语言；不做算术以免丢精度 |
| 一个 WeightStore 最先切出，执行器拆成规划与绑定两阶段 | 多张图共用权重和激活区；KV 能按真正剩下的显存来分 |
| 非法决策 / panic 一律崩溃，外部重启 | 不带着可疑状态继续运行；规则简单 |
| rank 故障整实例重启，不做局部恢复 | 局部恢复复杂度极高，收益有限 |
| 只发源码，安装时为本机架构编译 | 避免分发矩阵；生成原生代码 |
| 双 micro-batch 的阶段切分由执行器决定，默认在通信算子处 | 模型代码无需改动；切法可替换 |
| 策略为事件驱动，时间作为输入 | 支持回放，为将来的 SPMD 留余地 |
| 统一时间线追踪进入 M0 | 很多结论只能从时间线上读出来 |
| GPU 计时用单线程 `%globaltimer` 时间戳 kernel，不用 CUDA event、不用 CUPTI | 图里每个 event 节点 +3 μs 且区间被放大 3 μs；时间戳 kernel 每个 +0.6 μs，逐层打点在噪声内；Colab 没有 CUDA 13 的 CUPTI |
| GPU 时钟由设备线程在每个窗口开头与之后每秒校准一次，只用偏移换算；不做窗口首尾两点拟合 | 窗口由写出线程开关，设备线程看不到边界；在另一条 stream 上校准会排在正跑的步后面，误差到毫秒级；1 秒内漂移约 6.7 μs，与夹逼误差（±4 μs）同一量级 |
| 节点作用域由 `Module.__call__` 压栈加显式 `oi.scope(...)` 记录，不沿 Python 调用栈推断 | 沿调用栈找 `self` 与显式标注配不到一起，只认 `self` 这个名字也脆弱；不经过 `__call__` 的方法在方法里写 `with oi.scope(self):` 即可 |
| 准备了 `op` 档的引擎不回答 `layer` 档的采集 | op 图里每层多出几十个时间戳，测出的层时间偏大 3–7%，`layer` 档“开销在噪声内”的承诺就不成立；只准备一档也让每步的选择只需一个位 |
| 追踪全程运行时开关，不做编译期去除 | 只发一个 wheel；关闭的打点 ≤ 2–3 ns，由基准守住 |
| 每个引擎一个 `Tracer`，打点位置在调用处静态声明 | 并行测试、一个进程多个引擎时时间线互不混；组件不必另写打点清单 |
| M0 输出 Chrome JSON，汇总自己读，采集只在启动时配置，不做 `/metrics` | 窗口有界，JSON 够用、测试里可直接读；不依赖 trace_processor 二进制；服务默认监听 0.0.0.0，运行中触发与指标都要先想清楚暴露面与契约 |
| 第一版 = M0 + M1 | 先把原语、组合机制和 ABI 定对，再扩展功能 |

**已被推翻的早期方案**：策略做成预编译 .so 并用 pip 分发；策略接口设计成跨 .so 的 C 形态；传输和存储自定 C ABI；预先定好一份完整的维度清单；radix tree 与 paged table 二选一；第一版同时做 PD、跨实例共享、TP/PP/EP 和双 micro-batch。
