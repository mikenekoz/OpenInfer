# 用户通信算子、自定义流与本地多 rank 执行

> 2026-12-27 · 已实施，基线 `a7174e1`。范围限单机，保留原有单 rank 调用和多 rank 服务。产品约束见[产品形态](product.md)，现有路径见[架构](design.md)和[Stage 与跨 rank 传值](stages.md)。

交付标准是用户用 Python 和自己的 CUDA 文件就能运行并调试四个 rank 的模型。用户决定通信算法、数据布局和流。框架管理进程、通信组、依赖、显存和生命周期。同一个模型在本地和服务中使用相同的图、调度器和通信顺序。下文保留设计阶段的接口草案。实际使用见[本地多 rank 调试](stages.md)和 [Pass-Q 示例](../examples/pass_q/README.md)。

本地和服务共用一套 worker。本地手动步进通过 [Control](../crates/openinfer-server/src/ipc.rs) 发送，分片登记和结果归属见 [Remote](../crates/openinfer-server/src/remote.rs)。[多 rank Stage](../crates/openinfer-server/src/worker/groups.rs) 遇到输入未就绪或空间不足时缩到首个调用重试。若所有成员都已释放待生成的结果，先撤销临时分配，再取消该批次。

单卡四进程已对照 Pass-Q 的单流、双流、单 rank 完整 Attention 和 NumPy 参考结果。多张物理 GPU 上的计算与通信重叠时间尚未实测。

## 1. 用户怎样写

下例展示同一个副本内两个 rank 合作执行一个无状态 Stage。每个 rank 收到自己的输入分片。用户的 `exchange.cu` 在 `OI_OP` 中声明 `"comm"`，从 `ctx->comm` 取得组内编号、大小和通信器。三个算子的输入输出均为 `[P, 128]`，`combine` 接收两份输入。

```python
import openinfer as oi

exchange = oi.op("kernel/exchange.cu")
project = oi.op("kernel/project.cu")
combine = oi.op("kernel/combine.cu")

class Block(oi.Module):
    def __init__(self, cp):
        self.cp = cp

    def forward(self, x):
        with oi.stream("link"):
            peer = exchange(x, comm=self.cp) if self.cp.size > 1 else x
        local = project(x)
        return combine(local, peer)

def build(groups):
    return oi.trace(Block(groups["cp"]), inputs={"x": oi.Input([oi.P, 128], oi.bf16)})

block = oi.Stage(build, ckpt, ranks=[[0, 1]], groups={"cp": 2},
                 max_items=4096, memory=1 << 30)
with oi.start(devices=[0, 1], block=block) as p:
    y = p.block(x=oi.per_rank([x0, x1]))
    y0, y1 = y.numpy(rank=0), y.numpy(rank=1)
```

`ckpt`、`x0`、`x1` 由调用者传入。`exchange` 和 `project` 都只读 `x`，可以并行。主流在 `combine` 前等待 `peer`。用户无需创建 CUDA Event，退出 `oi.stream` 作用域也不触发同步。

有状态模型用 Engine。下面的 `lm` 和 `block` 使用相同的 rank 顺序，`lm` 声明了 `step.input("features", [oi.T, 128], oi.bf16)`。每份结果的行数不超过提示词长度。模型还返回要调试的命名输出。

```python
with oi.start(devices=[0, 1], block=block, lm=lm) as p:
    y = p.block(x=oi.per_rank([x0, x1]))
    req = p.lm.submit(tokens, max_new_tokens=4, inputs={"features": y.at(0)})
    events = p.lm.step()
    left = p.lm.last_outputs(rank=0)
    right = p.lm.last_outputs(rank=1)
```

第二段直接把对应分片交给同位置的 Engine。检查输出时才把指定 rank 的结果交回 Python。单独调试也可以用 `with lm.start(devices=[0, 1]) as e`。原有 `start(device=0)` 保留。本地交互在调用 Stage 或 `submit` 时提交，服务仍在完整请求计划通过检查后执行。

## 2. 追踪和放置怎样生成每个 rank 的图

**移出通信源码。** 先把 `python/openinfer/kernels/` 和 `collectives.py` 中的示例实现移到 `examples` 的共享目录。迁移 Qwen、Ring Attention、Python 用例、`comm_gpu` 和两份 README 后，删除包内源码和 `__init__.py` 的 `all_reduce`、`all_gather`、`shift` 导出。普通通信和计算一样用 `oi.op` 加载。用户实现单 rank 分支，框架保留 `CommGroup`、通信库发现、通信器创建、预热、预算和销毁。当前 CUDA 后端通过 `ctx->comm->handle` 交付 NCCL 通信器，算子只向 [ABI](../backends/cuda/include/openinfer/kernel_abi.h) 传入的流提交工作。

**自动搬运。** 保留 `Module.ranks`、`split_layers` 和 `oi.broadcast`。后者标明各份值相同，可以把任意一份完整值交给消费者。只有放置推导出跨 rank 搬运时才需要提供收发实现。全程显式通信的模型可以省略它。

```python
moves = oi.Transfer(send="kernel/send.cu", recv="kernel/recv.cu")
lm = oi.Engine(build_lm, ckpt, transfer=moves, **config)
```

`Transfer` 按调用文件解析两个路径，保存在组件上。将 [placement.py](../python/openinfer/placement.py) 的 `_place` 分成推导搬运和生成本地图两步。用现有 `need` 规则按根张量去重，按生产节点、张量号、源和目标排序，为每对收发分配图内编号。缺少源码时在建图期报出模块、张量和两端 rank。保留 `moves` 供用户检查。

`_exchange` 用用户源码和已知张量声明生成两个 `oi_run` 调用。发送读连续根张量，保留现有未写入的单元素占位输出。接收没有输入，写入同形同类型的张量。在接收端基于新根重建 view。两端使用保留组 `oi.ranks` 和生产节点的逻辑流。唯一的算子属性 `int32_t peer` 表示对端在副本内的位置。

**图格式。** [graph.py](../python/openinfer/graph.py) 的 `_Builder.add_node` 和 Rust [RawNode / Node](../crates/openinfer-api/src/graph/mod.rs) 增加三个字段。图版本升至 v3，普通 v2 图取下表默认值。对于依赖已删除包内源码的旧归档，提示迁移并重新追踪。

| 字段 | 写入与校验 |
|---|---|
| `stream` | 默认 `main`。追踪器在进入 `oi.stream(name)` 时压栈，在 `finally` 中恢复。流名在一张图内有效，现有 `stage` 仍用于层级追踪。 |
| `after` | 默认为空的前驱节点编号列表。`oi.stream("link", after=t)` 让该作用域内该流在每个 rank 上的首个保留节点等待 `t` 的生产者。只接受本图已有激活或其 view。只约束顺序，不延长张量寿命。 |
| `transfer` | 默认空，仅放置生成的节点填入 `{pair, direction}`。对端从 `attrs.peer` 读取，避免两份编号不一致。 |

追踪时在作用域内该流的每个节点附上控制前驱，放置后才合并被同流顺序覆盖的重复边。例如作用域内第一项只在 rank 0 运行，第二项两边都运行，rank 1 的第二项仍要等待。裁剪时维护旧节点到新节点的映射，将 `after` 重写为本图中的前驱。若消费者保留而显式等待的生产者在另一 rank，建图报错。Rust 拒绝指向自身或后续节点的边。[check_order](../crates/openinfer-api/src/comm.rs) 的 `exchange` 改读配对字段，去掉 `oi.send.`、`oi.recv.` 名字特判，校验组、配对号、方向、对端、顺序和张量规格。普通 `"comm"` 调用仍要求组内全员参与。框架只能检查声明，用户需保证 CUDA 内部的收发匹配。

## 3. 多流只做一次依赖分析

在 `crates/openinfer-core/src/exec` 增加 `Schedule`，只依赖解析后的 Graph。按首次出现顺序给流编号，0 留给 `Rank::stream()`。在 [ExecPlan::new](../crates/openinfer-core/src/exec/mod.rs) 中构造一次，显存规划读取每节点的开始和完成向量，执行器只需保留流号、等待列表和要记录的事件编号。`Graph.memory_plan` 调用同一分析函数，仍不含尚未编译的工作区。单流走原有区间算法。

**按追踪顺序扫描一次。** 先收集节点的所有读写，再更新状态。每个根激活只有一个生产者。图解析已保证同一缓存分量只声明一次，按其张量编号 记录最近写者和此后每条流的最后一个读者。缓存出现在 `out=` 时按读写处理。以下伪代码的向量初值为零，`max` 表示逐项取大。

```text
for n in graph.nodes:
    s = stream[n]
    pred = after[n] ∪ {tail[s]} ∪ producers(root(inputs[n]))
    for c in read_or_write[n]: pred += writer[c]
    for c in write[n]:        pred += readers[c].values()
    if comm[n]:               pred += last_comm
    begin[n] = max(done[p] for p in pred if p exists)
    done[n] = begin[n].copy()
    done[n][s] += 1
    waits[n] = 每条外部流在 pred 中的最后一个节点
    tail[s] = n
    if comm[n]: last_comm = n
    for c in write[n]: writer[c] = n, readers[c] = {}
    for c in read[n] - write[n]: readers[c][s] = n
```

`last_comm` 包括放置搬运。允许同组跨流切换，首版在每个 rank 上保持所有通信的既定顺序。两个读同一份 Q 的节点之间没有写依赖，通信可以与本地 Attention 并行。

**显存规划。** 在 [plan.rs](../crates/openinfer-core/src/memory/plan.rs) 为根激活记录生产节点的 `begin` 和所有使用节点（含生产者）的 `done` 的逐项最大值 `end`。把各流尾节点连到虚拟汇点，覆盖没有下游读取的发送操作。图输出及其 view 的根增记一次汇合后读取。每个工作区占用所属节点的完整执行区间。两块显存仅当 `end[A] <= begin[B]` 或反向成立时可复用，比较覆盖所有流。

`over` 要单独检查。排除当前输入位置后，同节点不能再读该根或别名，所有其他读者都要在当前节点开始前完成。满足原限制后再合并原地链，使用整条链的起点、结束向量和最大容量，否则保留独立输出。给 [layout.rs](../crates/openinfer-core/src/memory/layout.rs) 的选址函数增加冲突判定参数，保留原排序和对齐。串行拓扑序扫描的 `lower_bound` 只作下界。预算按实际布局 `size` 扣除，内存不足时报告缺口，不为降低峰值额外增加流间等待。

**设备执行。** `Executor::bind` 创建副流和无计时事件，复用已有 [Stream::wait / Event::record](../crates/openinfer-core/src/device/stream.rs)。跨流消费者共用生产节点的一个事件，与输入槽的完成事件分开。主流完成输入复制后记录入口事件，副流先等它。`enqueue` 依次发出等待、在指定流调用 `launch`、记录事件。结束时每条副流记录尾事件，主流逐一等待后才导出、保存跨入口结果和归还租约。整个过程不在节点之间等待 CPU。

直接执行和 CUDA Graph 捕获共用这段 `enqueue`，捕获范围包含分流与汇合。每个桶从主流捕获并回放一张图。捕获期间检查实际发射流的 `capture_status()`，只有 `Active` 可以继续，副流未加入捕获也要报错。遵循 [CUDA 跨流捕获规则](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#cross-stream-dependencies-and-events) 和 [NCCL 的图捕获约束](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)。

[build_device](../crates/openinfer-core/src/engine/build.rs) 在 `CommGroups::init` 后、创建 `ExecCtx` 前通过 `Job.rendezvous` 汇总各成员是否使用多流。只要有一方使用，整个副本的该 Engine 将 `Layer/Op` 计时降到 `Step` 并提示。`Engine::arm` 收到的追踪配置也要同步调整，否则会因请求的明细与已分配的时间戳区不匹配而启动失败。`slot.build` 得到实际计划后、`Executor::bind` 捕获前核对各入口的有序桶列表和捕获版本。全部绑定成功后再通过启动屏障，运行时禁止单边回退。

**失败与关闭。** 捕获失败先退出捕获。正常关闭和可恢复的发射错误共用排空函数，覆盖 `enqueue` 中途返回、`ExecutorDevice::run` 的 `launch_err` 和 `Executor::drop`。记录已启动的副流，漏掉汇合时补齐等待或逐流排空，再让 `Engine::run_rows` 归还缓存租约。先释放图，再销毁算子和通信器。若对端退出或通信已无法配对，前端从连接断开或失败消息唤醒等待者，由 `_Ranks.stop` 终止并回收整组进程，不能依赖阻塞中的设备线程完成清理。

## 4. 本地多 rank 怎样执行一步

**启动。** `oi.start`、`Engine.start`、`Stage.start` 增加与 `device=` 互斥的 `devices=`。列表下标是全局 rank，元素是设备号。`ranks=[[2, 0]]` 的副本内 0 号对应全局 2 号。用户 API 的 `rank=` 一律指副本内位置。首版本地每组件一个副本，服务仍支持多副本。两个多 rank 副本有交集时继续要求成员和顺序完全相同。

从 [program.py](../python/openinfer/program.py) 抽出共用的归档检查、通信库发现、`_Ranks` 和 [Front](../crates/openinfer-python/src/program.rs) 启停。每个全局 rank 一个进程，`device=` 保留原进程内路径。[ProgramSpec](../crates/openinfer-server/src/program.rs) 升至 v4，增加驱动模式，Stage 按副本位置保存归档数组。读取 v3 时沿用服务模式，把单张 Stage 归档包成数组。本地只要求存在组件，允许纯 Stage，不监听端口，不读取服务用 tokenizer。

**同一执行器，两种驱动。** [worker.rs](../crates/openinfer-server/src/worker.rs) 的 `build` 继续调用 `build_engine_on` 和 `build_follower_on`。按副本位置确定角色，即使通信组表为空也只有一个调度器。服务端由 [Requests](../crates/openinfer-server/src/backend.rs) 处理文本和超时。本地首 rank 直接持有 `Engine<ExecutorDevice>`、构建报告、计数器和取消事件队列。抽出共用的 `engine_mut()` 安装 `lead` 回调。沿用 [单卡绑定](../crates/openinfer-python/src/engine.rs) 的输入检查、优先级、采样参数、检查点提示和 `plan_json`，直接返回 token 和 logprobs。

[ipc.rs](../crates/openinfer-server/src/ipc.rs) 增加本地 `SubmitLocal`、`Advance`、`CancelLocal`、`Info` 和 `LastOutputs` 消息。[Remote](../crates/openinfer-server/src/remote.rs) 在 `Waiting` 增加按调用号匹配的回复表，由 `listen` 分发，`State::fail` 一并唤醒查询和步进等待者。Python 等待时释放 GIL。区分以下三个编号。

| 编号 | 作用域 | 何时产生 |
|---|---|---|
| `request` | 组件内一次请求 | 前端提交时分配。首 rank 建立到内部 `ReqId` 的映射。 |
| `turn` | 一次本地 `step` | 包括等待输入、仅抢占和仅取消的空轮。 |
| `seq` | 同一有序 rank 列表上的执行顺序 | 仅在真正发出 Engine Step 或 Stage Commit 时递增，跨组件共用。 |

1. `submit` 登记请求，不推进 Engine。`Worker::turn` 继续处理导入、Stage、读回、取消和 `unstick`。`idle` 忽略没有步进许可的本地 Engine，避免空转。
2. `Advance(part, turn)` 只给目标 Engine 一次许可。调用 [Engine::step](../crates/openinfer-core/src/engine/core.rs) 一次。比较调度前后的设备步数，不能按 token 事件是否为空判断。未发射就立即返回本轮事件和空快照号。输入仍在路上时继续处理 IPC，不能套用单进程连续两次未就绪即失败的判断。
3. 发射时由 `lead` 在本地 GPU 执行前向各成员发送 `Step(part, seq, ...)`。本地模式下 `Follower::run` 完成后确认 `StepDone(seq)`。单 rank 无需等待。首 rank 把本轮结果放入待回复表，回到事件循环收齐确认再回复，不能在处理消息的线程内阻塞等确认。服务模式省去逐步确认。两种模式下 `Step` 和 `Commit` 共用同一条对端发送队列，成员校验发件人、组件和下一个序号。
4. `cancel` 的终止事件排入下一轮，事件只由首 rank 给出一次。`step`、`step_detailed` 和 `generate` 共用同一套事件读取。`close`、进程退出或协议错误使未决调用得到明确结果，前端回收全部子进程。

**按 rank 调试。** `info(rank=r)` 报告本轮序号、入口、有效 T/B、填充后桶容量和执行方式。`last_outputs(rank=r)` 携带最近完成的 `seq` 去对应进程读取，空轮返回空字典，旧序号拒绝读取。有效 T/B 分别取原始行长度之和与行数，不能从已填充的 `bindings` 读取。结果保留填充行，按需回传，避免隐式聚合。采样协议输出仍交首 rank，额外命名输出在各自生产它的 rank 导出。`placement` 不因调试插入通信，也不能把 follower 的采样占位输出当成实测结果。

采样入口沿用 `ExecutorDevice::last_outputs`。非采样入口原有的 `keep_outputs_on_device` 继续服务跨入口传值。本地在 `StepInputs::submit` 后、`Executor::finish` 前通过 `device_output(ticket, "output")` 取得地址和形状，复制到可复用的主机快照区，等复制完成才应答。只保留该 Engine 最近一步，服务路径不增加这次复制。

## 5. 分片从 Python 到设备怎样传

**调用边界。** 图内 `oi.Tensor` 始终是当前 rank 的张量。在 [stage.py](../python/openinfer/stage.py) 和 [engine.py](../python/openinfer/engine.py) 共用参数归一化函数，输入为普通值或 `oi.per_rank(...)`，输出为按副本位置排列的参数。普通值向所有使用者提供同一份内容。显式分片的数量等于副本宽度，首版同形同类型。Stage 共用 P。Engine 的 T 维匹配提示词长度，B 维按单请求给一份。只把各位置实际使用的输入发给它。

每个命名输出对应一个 `Handle`，持有一组分片引用。本地的 `ready` 表示所需分片均已就绪。形状和类型表示单片。`h.numpy(rank=r)` 只读该片，多片时必须指定位置。`h.on(r)` 返回共享所有权的单片句柄。`h[a:b]` 和 `h.at(tokens)` 逐片保留行范围和位置。相同宽度按位置逐片连接，单片可提供给所有使用者，多片到不同宽度时要求显式选片或调用用户 Stage 做重排。

服务侧把宽度和选片记录在 [plan.py](../python/openinfer/plan.py) 的 Stage 签名、逻辑结果和输入绑定中。`finalize` 校验片数、行范围、类型、形状和程序归属，失败时尚未提交任何任务。`ValidatedPlan.execute`、`_build_stage_arrays`、`_wrap_stage_outputs` 和传给 Engine 的行引用都保留分片维度。本地在调用 Stage 或提交请求时执行相同校验。

**声明和数据分开。** 当前 `placement._place` 为首 rank 保留全部输入，[check_ranks](../crates/openinfer-core/src/config.rs) 又要求 follower 的输入是首 rank 的子集。这两处要一起改。对 `step.input`，由 `_model_inputs` 和 `EngineSpec` 读取所有位置的归档，按名合并成请求签名，检查同名输入的类型、形状、默认值和 `after` 一致。同时记录实际消费位置，裁掉首 rank 不读取的用户输入，避免为别人的分片分配输入槽。系统输入和跨入口参数继续按原规则校验。

**传值。** 复用前端已有的全局 `u64` 值编号，每片分配不同的编号。保持 `Remote.values[id] = Known { rank, part, info }`，`Worker.values[id]` 才映射到进程内 `ValueId`。前端先选完整副本，按位置展开后，对每个目标分别执行容量检查。全部通过后再发送借用和注册消息。

同一进程用 `bring_once` 直接持有本地值，沿主流执行设备内复制。不同进程在每次提交内按 `(来源, 目标, 值编号)` 去重借用，发送 `Lend` 后再允许原句柄释放。已有导入回 `Return`，否则 `Fetch → Data`。每个实际发生导入的进程计入 `transfer_memory`，包括 follower。切片、选片、请求和待执行调用各持有所需引用，前端对共享的编号计数，最后一个使用者才触发 `Remote::release`。IPC 中不发送设备地址或进程内编号。

**例子。** 生产副本和消费副本都是 `[2, 0]`，返回的两个前端编号分别为 41、42。把 `h.at(7)` 交给 Engine 时，全局 2 号从本地 41 所映射的值取行，全局 0 号从本地 42 取行。若改为 `h.on(1).at(7)`，两边都读 42，只有全局 2 号需要向 0 号借用。

## 6. Engine 如何使用不同分片执行同一步

原来的 [ExecutorDevice::portable](../crates/openinfer-core/src/engine/device.rs) 会把首 rank 的设备片段读到主机，再把相同内容发给所有成员。分片路径把这个过程拆成请求登记和按步取行。系统输入、跨入口 `retained` 和用户输入各走已有的专用路径。

**注册一次。** 多 rank 请求的自定义输入统一使用此路径，单 rank 继续直接打包。前端给每个位置发送 `RegisterInputs(part, request, prompt_len, inputs)`，用现有 `WireInput` 传该位置的数组或行引用。各成员按本地 `ModelInput` 列表创建 [RequestInputs](../crates/openinfer-core/src/engine/inputs.rs)，验证形状、默认值及行范围，调用 `fit_together` 并持有来源，回报输入摘要。首 rank 收齐注册结果才确认提交。首 rank 用位图记录哪些位置已答复。校验失败或提前取消时标记终止，仅向登记成功的位置发送释放消息，迟到的成功回执随到随释放。收齐全部回执后才清理登记记录，防止跨 socket 的释放先于注册。

**前缀。** 从 `namespace` 和 `spans` 提取可复用的摘要生成函数。各位置提供按请求的非默认值摘要、提示词的稀疏位置摘要和生成位置的延续摘要。最后一项直接取 `spans(prompt_len..prompt_len + 1)` 的摘要。提示词和生成位置都用同一个函数，将非空的 `(副本位置, 摘要)` 按位置升序合成一个 `ExtraSpan` 的摘要，全部默认则省略。这样 `after="last"` 的值下一轮作为显式输入再次出现时，前缀仍可命中。合成结果在 `submit_plan` 创建 `RequestPath` 前提供，追加生成 token 时继续使用延续摘要。修改某片第 k 行不能令之前的前缀失效，按请求给的 B 输入变化则改变整个请求的命名空间。

**统一就绪。** 首 rank 把已登记请求交给 Engine。对带设备引用的输入，先 `hold` 以保留值，暂不 `pin` 固定地址。为 `submit_plan` 提取接收已校验输入的内层方法，接管首 rank 的引用，避免二次登记。多 rank 设备输入在提交时显式标为 `blocked`，不能在 `submit_plan` 或 `unblock` 中单独调用本地 `resolve` 提前放行。首 rank 每次发起一个请求的 `TryPin`。在同一次 `Values` 可变借用中先检查全部来源当前都就绪，再固定并解析设备片段，不能凭之前的就绪消息直接 `pin`。任一方未准备好就全组解除临时固定，清空已解析的地址，把等待集合交给 `Rank::unstick`。全部成功才解除 `blocked` 并触发一次 `Arrived`。没有设备引用时，注册确认即就绪。

**等待顺序。** `Worker::unstick` 加入 follower 的等待集合。前端为请求和 Stage 调用分配同一序列的递增编号，各成员按这个编号处理共享池的等待项。即使两卡只能各放一片，且卡 0 已有 A、卡 1 已有 B，也会优先为同一请求腾空间。不能等全组数据齐备后才决定优先级。未就绪的老请求不妨碍已有完整输入的其他请求参与调度。

**按步取行。** 在 [Engine::lower](../crates/openinfer-core/src/engine/core.rs) 给每条有效行保存 `RowSpec { request, start, len }`。用 `ResolvedRow` 的原始位置和长度。填充行不产生记录，目标偏移 `packed` 由前面各行的长度累加得到。不能从补齐后的桶大小或已有上下文长度反推位置。

```text
Step(part, seq, entry, bindings, transfers, system_inputs, rows)
    bindings          实际使用的桶尺寸
    system_inputs     原来的 token、位置、采样和缓存槽
    transfers         原来的跨入口保留区读写指令
    rows              本步真实请求在各自输入里的取值范围
```

[lower.rs](../crates/openinfer-core/src/engine/lower.rs) 抽出按行打包的函数。首 rank 使用本地内容执行，给 `ExecutorDevice::lead` 增加按行发送模式。这个模式跳过 `portable`，只把系统输入连同 `rows` 交给 `ToPeer::step`，不把本机的 `HostInput::Own` 交给序列化函数。各成员在 `read_step` 后，按入口输入名映射到本地模型输入下标，用 `ModelInput::pack` 重建 `Own`。T 输入按 `packed` 写，B 输入按行序写，余量填默认值。入口参数仍从 [Retained](../crates/openinfer-core/src/engine/retained.rs) 读取。

输入在分块、抢占和重算期间保持有效。请求结束或取消时，首 rank 通过与 Step 相同的有序发送队列下发 `DropInputs(part, request)`。成员处理完此前的 Step 才能解除固定并释放。首 rank 的值由 `Engine::end` 释放，注册表不得再释放一次。

## 7. 多 rank Stage 怎样生成一个批次

**建图。** 保留 `Stage(graph, ...)`，多 rank 接受 `build(groups) -> Graph`。与 Engine 共用分组、放置、每位置一份归档和通信顺序检查。先对全图签名推导一次 P、B 和输出行数，再按放置裁剪。成员没有 P 输入时直接用批次描述的 P。Stage 不插入 `oi.seq_lens` 或采样占位输出。每个输出在各位置同名同形同类型，部分位置生产的值按放置规则补齐。禁止 T 和跨调用的模型缓存。

[stage.rs](../crates/openinfer-core/src/stage.rs) 的 `layout` 保留形状检查，把通信检查移到副本级。增加接受可选 `Job` 的构建入口，通过 `meet` 和 `CommGroups::init` 取得通信组。用 `memory - comm_bytes` 创建 arena，扣除权重、激活和输入后再分输出池，每个 rank 检查最大单次调用能放下。Stage 保持当前直接执行模式，复用多流 `enqueue`。

**登记和去重。** `Remote::call` 将目前对 `ranks.concat()` 的散列选卡改成按调用键选整个副本。`StageSignature::prepare` 先算每位置的输入摘要，包含数组内容或来源摘要及行范围。调用键包括按位置排列的图、参数、组布局和输入摘要，输出键再加输出名和位置。只要任一输入分片变化，该次计算的所有输出键都变。不同副本算出相同内容时可使用相同的逻辑键。

前端在同一副本内按调用键合并在途调用，给重复调用返回引用并共享同一个生产者。一个调用的所有注册消息按同一顺序发给成员，收齐 `Registered(call)` 后才允许选批，避免对端先收到经另一条 socket 发送的准备消息。所有位置都要登记调用，即使本地没有要填的输出。`Release` 只减引用。只有首 rank 确认全组无人使用、也无下游依赖，才能撤销尚未提交的调用。

`Values::open` 的第二个返回值表示是否新建。新建的输出由本次分配和填写，已有且就绪的输出保留，已有但还未就绪的值等待原生产者或主机暂存值重新导入，不能对其直接 `pin`。所有位置都已有结果时跳过计算，只有等各片真正可读才能返回就绪。部分位置命中时所有成员仍执行相同批次。

**提交。** 把 `StageRunner::step` 的选批、预留、`run`、发布拆开。单 rank 顺序调用原逻辑。多 rank 成员不参加本地 `run_stages` 选批、`retain` 删除或 `promote` 重排。首 rank 在每组最多保留一次未决准备，按就绪情况、`max_calls`、`max_items` 和 `check_items` 选择相同的有序调用列表。

| 消息 | 成员的操作 | 首 rank 的决定 |
|---|---|---|
| `Prepare(batch, calls, P, B, offsets)` | 校验本地调用已登记，检查输入并锁定位置，保护仍需保留的命中结果。对缺失输出一次调用 `Values::allocate`，回报预留结果。 | 全部成功才提交。某位置全部命中而其他位置仍需计算时，该位置也运行相同的批次。 |
| `Abort(batch)` | 归还本次预留，解除临时固定，保留已登记的调用和句柄。 | 收齐撤销确认后由首 rank 决定重试。永久超预算报出组件、rank 和缺口。 |
| `Commit(batch, seq)` | 不再选批。按给定偏移运行 `StageRunner::run`，只复制缺失输出，包含命中位置的偏移也要前进。 | 等全体完成后发布结果，解除本批引用。已提交批次即使被取消也要跑完。 |

[Values](../crates/openinfer-core/src/values.rs) 增加 `unallocate(ids)`，只释放本次给未就绪输出分配的单元，保留原编号、摘要索引和持有计数。`unfill` 要求值已经就绪，`drop_unfilled` 会删条目，两者都不适合撤销预留。

**空间不足时的处理。** 让 [Rank::unstick](../crates/openinfer-core/src/rank.rs) 接受首 rank 指定的目标，普通 `target` 不能按本地 `ValueId` 为其他多 rank 调用抢先预留。遇到 `NotReady`，先对全组发 `Abort`，再让依赖、导入和释放继续推进。遇到 `NoRoom`，先撤回所有成员的临时固定和未发布分配。若合批过大，由首 rank 缩到首个调用，统一指定这次重试的目标。各成员只为该目标的本地缺失值 `reserve`，保留它读取的值，按现有规则移出其他可移动值。等有空间或引用状态变化再重试。成功或取消时清除该目标。首 rank 决定取消时必须先撤回已有预留。

`StageRunner::run` 在 `step.submit()` 后才将结果复制到值池。原 ticket 的完成事件早于这些复制。最后一次复制后在主流再记录完成事件，确认后回报 `Done`。首 rank 收齐 `Done` 后通知成员发布 `fill`，避免下游请求读到尚未完整提交的批次。

## 8. 合入顺序与验收

每行可独立合入，接口变更和对应测试一起提交。下面的命令是实现后的验收入口。

| 顺序 | 主要改动 | 必须通过的用例 |
|---|---|---|
| 1 | 移出通信实现，接通 `Transfer` 和图 v3 | 现有 Qwen 和 Ring Attention 数值回归。无搬运不需要源码，缺少收发、对端错配和参与顺序错误在启动前失败。 |
| 2 | 共用本地 worker，接入手动调试 | 两个无通信 rank 读取各自编号，均能独立产出。验证空轮、执行但无 token、取消、按 rank 查输出、子进程退出。单独启动 Stage 不依赖 Engine。 |
| 3 | 多流依赖、显存、发射和图捕获 | 用小图枚举可达关系对照向量判定。覆盖只读并行、缓存先读后写、跨流 view、裁剪后保留 `after`、图输出不可覆盖、并行工作区、切换桶和重复回放。注入副流未完成时主流发射失败，验证先排空再回收。配置逐算子追踪时能正常降级启动。 |
| 4 | 分片输入、请求登记和取行 | 两个 rank 输入不同常量，比较分块及抢占重算结果。修改第二片第 k 行，验证前缀到 k 前仍命中。展开 `after="last"` 为下一轮提示词，验证整块命中。覆盖只在 follower 读取的输入、两卡反向持有 A/B 和先取消后登记时引用归零。 |
| 5 | 多 rank Stage 和服务请求计划 | 在内存消息队列里打乱注册和释放时序，构造单侧命中、相反的等待顺序和只能放下一次调用的池。验证撤销后空间恢复，同一目标最终提交。联调 Stage → Stage → Engine 并检查同位置的传值没有回主机。 |
| 6 | 新增 `examples/pass_q/`，只含 Python、用户 CUDA 和说明 | 用单流对照双流，用完整 Attention 对照分片结果。同步更新[架构](design.md)和[Stage 文档](stages.md)。 |

```bash
cargo test -p openinfer-api
cargo test -p openinfer-core
cargo test -p openinfer-server
scripts/test-python.sh
cargo test -p openinfer-core --features cuda --test comm_gpu
OPENINFER_FEATURES=cuda scripts/test-python.sh
```

### Pass-Q 端到端验收

用固定权重、小尺寸 GQA 和四个等长请求运行至少五个生成步。历史序列每四个位置各分给一个 rank。用 `step.input("batch_id", [oi.B], oi.i32)` 传入稳定编号，根据位置计算生成步。每步由 `(batch_id + decode_step) % 4` 所在 rank 做 QKV 投影、RoPE 和一次本地 KV 追加。用户算子只传 Q、编号、局部结果和最终 token，历史 KV 始终留在本地。

以下示意假设四个请求同时活跃，模型已经选出当前 rank 负责的 Q 和编号。为便于检查通信顺序，省略打包和权重参数。

```python
partials = [None] * cp.size
previous_output = None
for hop in range(cp.size):
    owner = (cp.rank - hop) % cp.size
    if hop + 1 < cp.size:
        with oi.stream("link", after=previous_output):
            next_q, next_id = exchange_q(q, batch_id, comm=cp)
    out, lse = local_attention(q, batch_id, local_k, local_v)
    partials[owner] = (out, lse)
    previous_output = out
    if hop + 1 < cp.size:
        q, batch_id = next_q, next_id

packed_o, packed_lse = pack_partials(partials)
outputs, lses = all_to_all(packed_o, packed_lse, comm=cp)
result = o_proj(merge(outputs, lses))
```

**双缓冲的判据。** `after=None` 表示没有额外等待。在最小测试图里，主流第一个节点生成 Q₀，之后每轮各有一次收发和一次 Attention，最后一轮只做 Attention。按 `(主流, link)` 记序号，Q₀ 的最后两个读者分别在 `(2, 0)` 和 `(1, 1)` 完成。其结束向量是 `(2, 1)`。

| 候选复用 | 旧 Q 结束 | 有 `after` 时新 Q 开始 | 无 `after` 时新 Q 开始 |
|---|---|---|---|
| Q₀ → Q₂ | (2, 1) | (2, 1)，可复用 | (1, 1)，不可复用 |
| Q₁ → Q₃ | (3, 2) | (3, 2)，可复用 | (1, 2)，不可复用 |

测试验证有等待时两份槽位足够，去掉等待后禁止提前复用。接收 Q₂ 只等 Attention₀，仍能与 Attention₁ 并行。用多 GPU 的外部时间线核实重叠区间，单 GPU 多进程只验正确性。

用户 AllToAll 把 BF16 局部输出和 FP32 LSE 送回原 rank。合并按头计算 `w = exp(lse - logsumexp(lse))`，用 FP32 加权求和后做输出投影。单测用局部值 10、20、30、40 和分母比 1∶2∶3∶4 验证结果为 30。逐步对照相同权重和输入下的完整 Attention，核对 KV 写入次数和轮转。示例用确定性采样头和用户通信算子收齐请求编号与 token，按批次行序返回 `oi.next_ids`，下一步由新的负责 rank 从 Engine 正常输入中取得 token。
