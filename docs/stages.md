# 当前的程序、Stage 与跨 rank 传值

本文说明 `452c9ed` 中已经运行的路径。请求计划的目标语义见[产品形态](product.md)，新旧接口的迁移见[实施方案](plan.md)。旧设计和隔离实验可用 `git show 452c9ed:docs/stages.md` 查阅。

## 一次请求怎样执行

[服务端 Python 入口](../python/openinfer/program.py) 为每个请求调用一次普通函数 `run(p, req)`。主控负责分词、编排与 HTTP。每个 rank 一个进程，执行用户已经追踪好的图。

| 当前调用 | 在 `run` 中发生的事 |
|---|---|
| `oi.host` 注册的函数 | 交给 [CPU 进程池](../python/openinfer/_host.py) 执行，等待结果后继续 |
| `oi.Stage` | 立即提交，返回已知形状和类型的 [Handle](../python/openinfer/stage.py) |
| `p.lm.generate(...)` | 构造生成描述，交回运行时持续合批并输出结果 |

当前[视频示例](../examples/qwen3_5/Qwen3.5-4B.py) 在预处理结束后遍历帧组。切换到延迟执行时，分组和位置必须来自建计划时已知的元数据。不能在尚未求值的结果上直接运行 Python 循环。

## 放置、合批与生命周期

- `ranks=[[0, 1], [2, 3]]` 表示两个副本，每个副本由两个 rank 协同执行。Engine 支持副本内多 rank，Stage 的每个副本目前只能用一个 rank。`devices` 将 rank 映射到物理卡。共享同一张卡的两个 rank 无法提供计算隔离。
- [Stage](../crates/openinfer-core/src/stage.rs) 按 `max_items` 和 `max_calls` 合批。`P` 表示本批条目数，`B` 表示调用数，调用边界由 `CallOffsets` 提供。传给下一张图时可取连续行切片，传给 Engine 时可用 `handle.at(first)` 指定起始 token。
- [值池](../crates/openinfer-core/src/values.rs) 按内容标识复用结果。[Rank](../crates/openinfer-core/src/rank.rs) 管理就绪、引用、换出和恢复。请求持有的结果可用于抢占重算。未就绪的输入不会占用 Engine 的推理批次。
- [主控路由](../crates/openinfer-server/src/remote.rs) 按输入内容选择 Stage 副本，结合排队情况和近期前缀选择 Engine 副本。路由信息只供选副本，实际能恢复多长由引擎检查缓存后决定。
- 跨 rank 时，[worker](../crates/openinfer-server/src/worker.rs) 通过 [IPC](../crates/openinfer-server/src/ipc.rs) 借用并传递值，当前经主机内存中转。接收池受 `transfer_memory` 限制。取消时仍需等在途读写结束才能回收。请求自身失败与 rank 故障分开处理，后者会结束整个程序。

## 验证记录

旧方案的原始结果见 `git show 452c9ed:docs/plan.md`。当时用一张 RTX 5060 Ti 模拟多个 rank。TP=2 的 192 次下一个 token 对比全部相同，按层分布的 32 条提示词对数概率逐位一致。这些结果只验证当时的计算路径。多张物理卡上的隔离、吞吐和搬运成本仍需单独测量。
