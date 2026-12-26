# State checkpoint：当前设计、取舍与后续优化

> **这是需要后续着重优化的部分。** 混合模型（Gated DeltaNet、Mamba 这类带循环 state 的层）能命中多少前缀缓存，几乎全由这里决定，而现在的策略只经过了少量负载的验证。所以这一块的设计**尽量不写死**：放置与淘汰的参数要能配置，策略要能替换，决策要留下计数器可查。改动时请先读这份文档，并同步更新它。

起因与测试数据见[前缀缓存问题](prefix-cache-issues.md)。本文引用的旧设计章节可用 `git show 452c9ed:docs/design.md` 查阅。

## 1. 为什么需要它

- 注意力层的 KV 按 token 分页，任意块边界都能恢复；循环层的 state 是"读完前 p 个 token 之后的整个状态"，只能从**正好存在位置 p 的快照**（checkpoint）恢复。可命中长度 = KV 页覆盖到、且正好有 checkpoint 的最大位置。
- 一个 checkpoint 很大：Qwen3.5-35B-A3B（30 层 Gated DeltaNet）约 61 MiB，Qwen3.5-4B 约 49 MiB；35B 上相当于约 3000 个 token 的 KV。State 池只有几十个单元（35B 服务配置 64 个，4B 48 个），而且和正在运行的请求的 live state 共用。
- 所以核心问题是**把有限的 checkpoint 放在最可能被复用的位置**，而不是放得多。

## 2. 当前设计（M0）

**机制**
- 两个 GDN kernel 读框架输入 `oi.cache.<g>.ckpt_slots [T]`：第 t 个 token 算完后，值不是 -1 就把 state 写进那个单元。写一份约几十微秒；一步 prefill 内可以写多个，不为了存 checkpoint 切步。
- 引擎在发射前先完成必需的分配，再按优先级为 checkpoint 预留单元（一个位置的所有 State 组一起预留，拿不到就放弃，这一步照常执行）；同一步里多个请求要写同一（前缀，位置）只让一个写；GPU 完成后先发布 KV 页再发布 checkpoint。
- 可选的 checkpoint 不计入准入需求，永远不让请求等待或被抢占。预留时给每个 State 组留 1 个空闲或可淘汰的单元给下一个 live 请求（`reserve_checkpoints` 里的 `LIVE_HEADROOM`）。

**放置**（`engine/sched.rs` 的 `place_checkpoints`）
- 合法位置是 `checkpoint_align`（Qwen3.5 为 64）的倍数；候选向下取整到这个网格。
- 候选按优先级：
  1. 消息边界提示（受保护层）：服务层用聊天模板算出 system prompt（含工具定义）的结尾、最后一条用户消息之前的位置，经 `checkpoint_hints` 交给引擎（`ChatTemplate::branch_points`）。
  2. 分叉点（受保护层）：KV 匹配得比可恢复的 checkpoint 更深时，在 KV 匹配处补一个。没有消息结构的请求靠它：第 2 个请求补上，第 3 个起命中。
  3. prompt 末尾（观察层）：`align_down(L − 1)`，用于同一 prompt 重发与多轮续接。
- 每个请求最多新存 `per_request` 个；任意两个相隔至少 `spacing` 个 token，**请求恢复所用的那个也算在内**。decode 不写。

**淘汰**（`cache/manager.rs`）
- 两层：受保护层（来自提示或分叉点，或被真正用来恢复过）和观察层（末尾 checkpoint，被用来恢复一次就升层）。
- 层内按"最近一次被真正用来恢复"做 LRU：请求只是经过某个前缀、并没有用它的 state 恢复，不刷新它。
- 新 checkpoint 只能挤掉层级不高于自己的。

**可配置项**（模型入口文件里的 `oi.KVManager(state_units=..., checkpoints=oi.StateCheckpoints(per_request=..., spacing=...))`；Rust 侧是 `CheckpointPolicy`）

| 参数 | 默认 | 含义 |
|---|---|---|
| `checkpoints.per_request` | 2 | 每个请求最多新存几个（0 表示不存） |
| `checkpoints.spacing` | 256 | 一个请求的 checkpoint 之间（含它恢复所用的那个）至少相隔多少 token |
| `state_units` | 4 × `max_rows` | State 池的单元数，live state 与 checkpoint 共用 |

**计数器**（`Engine::stats()` / `engine.info()`）：`checkpoints_requested`、`checkpoints_reserved`、`checkpoints_dropped`（池子太紧放弃的）、`checkpoints_evicted_probation` / `_protected`、`checkpoint_tokens_lost`（KV 已经匹配、却因为缺 checkpoint 而重算的 token 数之和）。

## 3. 取舍与已知的不足

| 取舍 | 带来的结果 | 什么时候该调 |
|---|---|---|
| 间距 256、恢复点也计入 | 共享 system prompt 的兄弟请求不会各自再存一个只省几十 token 的末尾 checkpoint；但多轮对话每轮只多 100–200 个 token 时，后续轮次只能命中 system prompt 处，之后的历史每轮重算（实测思考模式三轮都命中 448） | 多轮对话多、State 池有余量时调小间距；看 `checkpoint_tokens_lost` |
| 每请求最多 2 个 | 长 prompt（RAG、长文档）只在两个位置可复用 | 长 prompt、共享模式复杂时调大，同时增加 `state_units` |
| 提示只给两个位置 | 中间轮次、同一条用户消息里的文档与问题之间没有提示；后者靠分叉点，第 2 个请求才补上 | 加更多提示种类（见第 4 节） |
| 分叉点要第 2 个请求才补 | 新出现的共享前缀，第 2 个请求仍然重算 | 冷启动重要时考虑主动探测或延迟准入 |
| 同一步只让一个请求写 | 省单元，但同一步进来的几个同前缀请求都会从头算一遍（冷启动"惊群"） | 并发冷启动多时，让后到的同前缀请求晚一步准入，直接吃刚发布的 checkpoint |
| 网格 64 | 命中位置最多比共享长度少 63 个 token；GDN 的 prefill 按 32 个 token 一块并行，块边界在绝对位置的 32 倍数上，64 的网格正好落在块边界 | 可评估 32；更细的网格会把块切碎 |
| 两层 LRU | 简单、可预测；没有考虑"省了多少 token"、也不识别被更深 checkpoint 取代的旧点 | 有负载数据后再上按边际收益淘汰、取代降级 |
| 首字延迟 | 少切一步在 MoE 上只省几毫秒（测量时 prefill 时间主要在当时逐 token 串行的 Gated DeltaNet），实测约持平 | 并行 GDN kernel 已换上，需要重测 |
| MoE 输出随批次与分块变化 | 命中与否、恢复点不同，greedy 输出可能在接近并列处分叉；结果本身正确 | 需要可复现时做可选的确定性模式（代价大） |

## 4. 后续优化方向

- **用数据调参**：在真实负载上看计数器，尤其 `checkpoint_tokens_lost` 与 `checkpoints_dropped`，再决定间距、每请求上限和 State 池大小。可以考虑按池子余量自适应间距。
- **更好的淘汰**：按"保留它能多省多少 token × 命中频率（带衰减）"排序；识别被同一路径更深 checkpoint 取代、又没有分支的旧点并优先淘汰；按 tenant 或 system prompt 分配份额。
- **更多提示来源**：工具定义单独成段、few-shot 示例的结尾、客户端显式标注（类似 Anthropic 的 `cache_control`），都经同一个 `checkpoint_hints` 接口。
- **冷启动**：同前缀的等待请求晚一步准入；或在 KV 匹配很深时主动补 checkpoint。
- **kernel**：Gated DeltaNet 的 prefill 已改为分块并行（`gated_delta_rule.cu`，块大小 32）。从块边界上的 checkpoint 续算与一次算完逐位相同；切在别处只差 f32 的舍入。需要重新评估切步与网格。
- **Replay / 稀疏 checkpoint + 中间段 replay**（design.md 7.4.2）：显存代价高，更适合推测解码的短距离回滚。
- **多卡（M1）**：checkpoint 是各 rank 的分片，预留、发布、淘汰必须所有 rank 一致；决策依据要保持确定性（逻辑步号而不是墙上时间）。

## 5. 还写死在代码里的地方

改策略时先看这些，需要时把它们变成配置或可替换的组件：

- 候选的种类与优先级（提示 > 分叉点 > 末尾）：`place_checkpoints`。
- 预留时给 live 请求留的余量（1 个单元）：`reserve_checkpoints` 的 `LIVE_HEADROOM`。
- 两层淘汰的规则与升层条件：`KvManager` 的 checkpoint 淘汰。
- 服务层给出的提示位置（system 结尾、最后一条用户消息之前）：`ChatTemplate::branch_points`。
