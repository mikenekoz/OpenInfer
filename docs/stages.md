# 当前的程序、Stage 与跨 rank 传值

程序归档 v4 同时支持服务与本地调试。读取 v3 时沿用服务模式，将旧版 Stage 作为单 rank 副本处理。请求计划的语义见[产品形态](product.md)，新旧接口的迁移见[实施方案](plan.md)。旧设计和隔离实验可用 `git show 452c9ed:docs/stages.md` 查阅。

## 一次请求怎样执行

[服务端 Python 入口](../python/openinfer/program.py) 为每个请求调用一次普通函数 `run(p, req)`。主控负责分词、编排与 HTTP。每个 rank 一个进程，执行用户已经追踪好的图。

| 调用 | 建计划时 | 校验通过后 |
|---|---|---|
| `oi.host(fn, out=describe)` | 根据输入元数据运行 `describe`，记录输出形状和类型 | [CPU 进程池](../python/openinfer/_host.py) 执行 `fn`，核对实际结果 |
| `oi.Stage` | 由 [StageSignature](../crates/openinfer-core/src/stage.rs) 推导形状，返回逻辑引用 | 输入就绪后提交。下游可使用结果句柄，不必将设备结果读回 Python |
| Engine 入口 | 记录调用、切片、输入位置和生成循环 | 将整段操作发给同一个副本，由引擎执行并输出 token |

[视频示例](../examples/qwen3_5/Qwen3.5-4B.py) 根据媒体元数据确定帧组、时间戳、占位位置和视觉调用次数。计划校验完成前不解码像素。不能在 `run` 中读取未计算的结果。普通 Python 函数仍立即执行，应将实际 CPU 计算注册为 `oi.host`。

## 放置、合批与生命周期

- `ranks=[[0, 1], [2, 3]]` 表示两个副本，每个副本由两个 rank 协同执行。Engine 和 Stage 都支持副本内多 rank。相交的多 rank 副本必须有相同的成员和顺序。`devices` 将 rank 映射到物理卡。共享同一张卡的两个 rank 无法提供计算隔离。
- [Stage](../crates/openinfer-core/src/stage.rs) 按 `max_items` 和 `max_calls` 合批。`P` 表示本批条目数，`B` 表示调用数，调用边界由 `CallOffsets` 提供。传给下一张图时可取连续行切片，传给 Engine 时可用 `handle.at(first)` 指定起始 token。
- [值池](../crates/openinfer-core/src/values.rs) 按内容标识复用结果。[Rank](../crates/openinfer-core/src/rank.rs) 管理就绪、引用、换出和恢复。请求持有的结果可用于抢占重算。未就绪的输入不会占用 Engine 的推理批次。
- [主控路由](../crates/openinfer-server/src/remote.rs) 按输入内容选择 Stage 副本，结合排队情况和近期前缀选择 Engine 副本。路由信息只供选副本，实际能恢复多长由引擎检查缓存后决定。
- 跨 rank 时，[worker](../crates/openinfer-server/src/worker.rs) 通过 [IPC](../crates/openinfer-server/src/ipc.rs) 借用并传递值，当前经主机内存中转。接收池受 `transfer_memory` 限制。取消时仍需等在途读写结束才能回收。请求自身失败与 rank 故障分开处理，后者会结束整个程序。

## 本地执行与分片

`oi.start(device=0, ...)` 在当前进程内运行。`devices=` 启用[本地 worker](../python/openinfer/local.py)，每个组件使用一个副本。设备列表用全局 rank 作下标。`rank=` 和 `on(r)` 都使用副本内的位置。例如 `ranks=[[2, 0]]` 时，`rank=0` 对应 `devices[2]`。同一设备号可以出现多次。

```python
with oi.start(devices=[0, 1], vision=vision, lm=lm) as p:
    y = p.vision(x=oi.per_rank([left, right]))
    req = p.lm.submit(tokens, 2, inputs={"features": y.at(0)})
    while p.lm.pending():
        events = p.lm.step()
        info = p.lm.info(rank=1)
        if info["seq"] is not None:
            outputs = p.lm.last_outputs(rank=1)
```

普通输入由所有需要它的位置共享。`oi.per_rank` 按副本顺序提供各位置的值。同宽的两个组件按位置连接，`y[a:b]` 和 `y.at(tokens)` 保留各片的行范围。用 `y.on(1)` 选一片供下游共享，`y.numpy(rank=1)` 只把所选分片读到主机。相同进程内的输入直接引用值池中的数据，跨进程才需要中转。

Stage 的首 rank 收齐登记后提出批次，所有成员都能为输出预留空间才执行。某个成员空间不足时，整组撤销临时分配并缩小批次。已有的结果可以继续使用，缺失部分在所有成员完成复制后发布。每个 Engine 请求登记一次各位置的输入，调度器只下发有效行范围和系统输入。各 rank 的输入摘要共同参与前缀缓存匹配。

`submit` 不推进本地 Engine。`step()` 运行一轮调度，等参与计算的成员完成再返回。没有生成 token 的轮次也可能执行过计算。空轮的 `seq` 为 `None`，`last_outputs()` 返回空字典。快照保留桶填充，`valid_t` 和 `valid_b` 标出有效范围，`bucket_t`、`bucket_b` 和 `used_graph` 标出实际执行形状及回放方式。

## 验证记录

旧方案的原始结果见 `git show 452c9ed:docs/plan.md`。当时用一张 RTX 5060 Ti 模拟多个 rank。TP=2 的 192 次下一个 token 对比全部相同，按层分布的 32 条提示词对数概率逐位一致。这些结果只验证当时的计算路径。多张物理卡上的隔离、吞吐和搬运成本仍需单独测量。
