# OpenInfer 现有架构

本文记录请求计划的执行路径。产品目标见[产品形态](product.md)，实施顺序见[实施方案](plan.md)。旧版设计、实验数据与决策记录可用 `git show 452c9ed:docs/design.md` 查阅。

## 从模型到服务

1. 用户在 CUDA 源文件中用 `OI_OP` 和 `OI_ATTRS` 声明算子。Python 的 [ops.py](../python/openinfer/ops.py) 解析声明并检查调用。[算子 ABI](../backends/cuda/include/openinfer/kernel_abi.h) 约定了形状、步长、工作区、执行流和 CUDA Graph 捕获期间的限制。
2. [graph.py](../python/openinfer/graph.py) 追踪 `Module`，收集参数、缓存和节点。用同一模型作为 `root` 追踪子模块可保留统一名称。[weights.py](../python/openinfer/weights.py) 合并权重加载规则，跨图同名参数必须引用同一个对象。
3. [engine.py](../python/openinfer/engine.py) 为副本内的各 rank 建图，[placement.py](../python/openinfer/placement.py) 按模块放置裁剪图并插入搬运。[配置组件](../python/openinfer/config.py) 描述调度、缓存和执行策略，Rust 校验配置并构造相应组件。
4. [build.rs](../crates/openinfer-core/src/engine/build.rs) 编译算子、建立通信组、规划并加载权重、分配临时空间和缓存池，绑定执行器。一个 Engine 内各入口的图共享权重、激活区和缓存池，各有输入区。
5. [程序与 Stage](stages.md) 负责请求编排及跨 rank 传值。Engine 内部由 [sched.rs](../crates/openinfer-core/src/engine/sched.rs) 选择批次，[core.rs](../crates/openinfer-core/src/engine/core.rs) 管理请求进度，[lower.rs](../crates/openinfer-core/src/engine/lower.rs) 生成输入，[device.rs](../crates/openinfer-core/src/engine/device.rs) 提交计算。

## 入口和请求计划

- `@oi.entry` 标记方法。Engine 归档版本 2 记录有序入口表。各 rank 核对入口名称、位置规则、参数和通信顺序。调度器按入口和操作合批，主 rank 在每步下发入口编号、行范围和缓存槽。
- [Python 请求计划](../python/openinfer/plan.py) 在执行前验证依赖和形状。[Rust 请求计划](../crates/openinfer-core/src/engine/plan.rs) 控制入口切换、位置、采样、缓存恢复上限和抢占后的静默重算。操作分为可分块的 `scan`、完整的 `call` 和以首个采样结果启动的 `loop`。
- [跨步结果](../crates/openinfer-core/src/engine/retained.rs) 为每个 rank 在预算内预留 `max_tokens × 最宽中间行字节数`，没有中间结果的模型不预留。请求仅复制消费者范围的并集。每个 rank 读取自己的分片，跨 rank 共享完整结果需通过模型声明搬运。可从 `info()["retained_bytes"]` 查看预留字节数。
- `Graph.memory_plan` 只规划激活区，算子工作区要等实际构建才知道。比较显存开销时，应查看每个 rank 的构建结果。

## 缓存和状态

只有允许分块且能写入全部必要缓存组的 `scan` 才使用共享前缀。整段 `call` 的输出可能依赖后续位置，始终使用请求私有页。另一个入口启动的生成循环不向原入口发布新页。位置复用调用保留已提交上下文，分页写槽为 `-1`，局部定长状态使用私有槽。

[CacheGroup](../python/openinfer/cache.py) 声明一组共享分配规则和生命周期的缓存。分页组按 token 块存储，可指定滑动窗口。状态组按序列存储定长数据。每层注册自己的条目，每个条目包含有形状、类型和对齐要求的分量。[布局实现](../crates/openinfer-api/src/cache.rs) 支持按层和分量排列或按单元排列，算子按实际步长寻址。

[请求输入](../crates/openinfer-core/src/engine/inputs.rs) 把逐请求输入计入缓存命名空间，把逐位置输入计入对应的前缀。模型同时使用分页组和循环状态时，恢复位置要满足所有必需组。状态快照的选择、写入和淘汰见[检查点设计](state-checkpoints.md)，原始案例见[前缀缓存问题](prefix-cache-issues.md)。

[传输原语](../crates/openinfer-core/src/transfer.rs) 在同一进程内的缓存池之间搬运单元，复制完成前源和目标均持有租约。它与[跨 rank 传递 Stage 结果](stages.md) 的路径不同。当前两者都不能直接完成任意拓扑间的可写请求状态迁移。
