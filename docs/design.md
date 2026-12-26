# OpenInfer 现有架构

本文记录 `452c9ed` 的实现，供改造时查找代码。产品目标见[产品形态](product.md)，实施顺序见[实施方案](plan.md)。旧版设计、实验数据与决策记录可用 `git show 452c9ed:docs/design.md` 查阅。

## 从模型到服务

1. 用户在 CUDA 源文件中用 `OI_OP` 和 `OI_ATTRS` 声明算子。Python 的 [ops.py](../python/openinfer/ops.py) 解析声明并检查调用。[算子 ABI](../backends/cuda/include/openinfer/kernel_abi.h) 约定了形状、步长、工作区、执行流和 CUDA Graph 捕获期间的限制。
2. [graph.py](../python/openinfer/graph.py) 追踪 `Module`，收集参数、缓存和节点。用同一模型作为 `root` 追踪子模块可保留统一名称。[weights.py](../python/openinfer/weights.py) 合并权重加载规则，跨图同名参数必须引用同一个对象。
3. [engine.py](../python/openinfer/engine.py) 为副本内的各 rank 建图，[placement.py](../python/openinfer/placement.py) 按模块放置裁剪图并插入搬运。[配置组件](../python/openinfer/config.py) 描述调度、缓存和执行策略，Rust 校验配置并构造相应组件。
4. [build.rs](../crates/openinfer-core/src/engine/build.rs) 编译算子、建立通信组、规划并加载权重、分配临时空间和缓存池，绑定执行器。一个 Engine 内交替执行的两张图共享权重、激活区和缓存池，各有输入区。
5. [程序与 Stage](stages.md) 负责请求编排及跨 rank 传值。Engine 内部由 [sched.rs](../crates/openinfer-core/src/engine/sched.rs) 选择批次，[core.rs](../crates/openinfer-core/src/engine/core.rs) 管理请求进度，[lower.rs](../crates/openinfer-core/src/engine/lower.rs) 生成输入，[device.rs](../crates/openinfer-core/src/engine/device.rs) 提交计算。

## 改造前的限制

- 访问 `step.prefill` 会额外追踪一张图。存在第二张图时，执行器按本步 token 数是否等于行数来选图。当前 [Ring Attention 示例](../examples/ring_attention/ring.py) 依赖这个选择。
- 引擎按生成任务管理输出，围绕 `oi.next_ids` 处理采样与完成。无需采样的行使用 `sample_indices = -1`。Stage 可返回张量，但不维护跨步缓存。
- `Graph.memory_plan` 只规划激活区，算子工作区要等实际构建才知道。比较显存开销时，应查看每个 rank 的构建结果。

## 缓存和状态

[CacheGroup](../python/openinfer/cache.py) 声明一组共享分配规则和生命周期的缓存。分页组按 token 块存储，可指定滑动窗口。状态组按序列存储定长数据。每层注册自己的条目，每个条目包含有形状、类型和对齐要求的分量。[布局实现](../crates/openinfer-api/src/cache.rs) 支持按层和分量排列或按单元排列，算子按实际步长寻址。

[请求输入](../crates/openinfer-core/src/engine/inputs.rs) 把逐请求输入计入缓存命名空间，把逐位置输入计入对应的前缀。模型同时使用分页组和循环状态时，恢复位置要满足所有必需组。状态快照的选择、写入和淘汰见[检查点设计](state-checkpoints.md)，原始案例见[前缀缓存问题](prefix-cache-issues.md)。

[传输原语](../crates/openinfer-core/src/transfer.rs) 在同一进程内的缓存池之间搬运单元，复制完成前源和目标均持有租约。它与[跨 rank 传递 Stage 结果](stages.md) 的路径不同。当前两者都不能直接完成任意拓扑间的可写请求状态迁移。
