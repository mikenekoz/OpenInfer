# TODO

以后要支持的功能和已知的缺口。做完就勾掉，设计有变就改这里。

- 本轮范围以[产品形态](docs/product.md)和[实施方案](docs/plan.md)为准。下面保留历史进度和候选需求，旧里程碑见 `git show 452c9ed:docs/design.md` 第 9 节。
- 标「建议」的做法还没有最终确认。

## 1. Stage：用户摆放计算，框架管理资源

- [x] 自定义输入：`step.input`。
- [x] 同一 rank 上多个 Stage：`oi.Stage`、`oi.start`，句柄的生命周期与合批。
- [x] 服务：`oi.host`、`oi.serve`，HTTP 在主控进程，能用 HTTP 发图片。
- [x] 多 rank、每个副本一张卡：`ranks=[[...], ...]`，跨 rank 搬运，按前缀选副本。
- [ ] **在多卡机器上验证隔离效果**：开发机只有一张卡，只验证过正确性。测量脚本已从示例里清掉，在提交 3a84f37 的 `examples/qwen3_5/check_isolation.py`。
- [x] **副本内多 rank（TP）**：每一步的计划、停止与取消由副本的第一个 rank 决定，发给其他 rank；`oi.Engine` 接受按 rank 建图的函数。
- [ ] **Stage 之间流式传数据**：omni 的 Thinker → Talker，最难，需要单独设计。
- [ ] **追踪**：Stage 的批次、句柄的等待与跨 rank 搬运还没有出现在时间线上；`oi.serve` 下 `http.*` 事件也不在引擎的 trace 文件里。
- [ ] 跨 rank 搬运走 NCCL 或 GPU 直传，现在经过主机内存。

讨论具体部署（rank 0 解码与编码，rank 1–4 prefill，rank 5–7 decode）和 ring attention 时发现的缺口：

- [ ] **算子的通信 stream**：让一个算子能边算边传。
  - 现状：算子只拿到一条 stream，ABI 规定不能自己创建，所以只能传完再算。ring attention 的主要优化（算当前这段的同时传下一段）做不了，写成大算子也一样。
  - 建议：在 `oi_context_t` 末尾加一条由框架创建的通信 stream，算子内部用 event 表达两条 stream 的先后，结束前汇合回主 stream。要验证能被 CUDA Graph 捕获。
- [x] **按 token 切分的 KV**：context parallel 下每张卡只存自己那段 token 的 KV，而框架默认每张卡都有全部 token。用户要能声明切分方式，否则 P 传给 D 时不知道去哪张卡取哪一段。
- [ ] **在 GPU 上跑的 `oi.host`**：硬件视频解码（NVDEC）要绑定一张卡，又不能写成算子。建议加 `ranks=` 和 `memory=`，在绑定该卡的独立进程里运行，显存从这张卡的总预算里扣。
- [ ] **KV 句柄与 PD 分离**：`prefill()` 返回的句柄除了 KV，还要带循环层的 state、第一个 token 和位置的延续值。先只支持 P、D 的 TP 相同。
- [ ] **decode 副本被抢占后的恢复**：现在靠重算，但 D 上没有图片的编码结果，算不了。建议把 KV 换出到主机内存再换回来，传输原语已支持显存与锁页内存互搬。

## 2. 单机多卡（M1 的其余部分）

- [ ] `ParallelConfig` 与显式并行模块。
- [ ] 权重按 rank 分片的便捷写法、预处理缓存、加载时多线程求值。
- [ ] 合并式调度器（prefill 与 decode 同一步），同时提取 `Scheduler` trait。
- [ ] radix 前缀索引（现有 none 和 hash）。
- [ ] rank 故障检测：发现后停掉所有 rank，整个服务退出。

## 3. 性能

- [ ] **下一步支持 [ReplaySSM](https://arxiv.org/abs/2610.13778) 解码**。先在 Qwen3.5 的 Gated DeltaNet 上用短窗口缓存更新向量，定期写回完整状态。验证前缀恢复和抢占重算的正确性，比较不同并发下的解码速度和额外显存占用。
- [x] **Gated DeltaNet 的分块并行 prefill**：每层每 token 从 5.0 降到 1.4 μs（RTX 5060 Ti），4B 上 1024 token 的 prefill 从 321 降到 234 ms，其中 63% 是已接近算力上限的矩阵乘法。
- [x] **融合 `examples/qwen3_5` 的小算子**：每层两个大算子，矩阵乘法手写（`gemm.cuh`）。decode 16 行快 8%，prefill 1024 token 起快 2%。
- [ ] **`gemm.cuh` 在 64 到 256 行、输出窄（2560 列）时**比 cuBLASLt 慢 15% 到 25%，整步慢 4% 到 5%。
- [ ] **`moe_gemm` 的另外两档**：现在只有通用档，缺小 M（decode）和大 M（prefill）两档。
- [ ] **多步流水**：现在每一步都等上一步的采样结果回来（`input_slots` 固定为 1），CPU 与 GPU 不重叠。
- [ ] **state checkpoint 的放置与淘汰**：见 [docs/state-checkpoints.md](docs/state-checkpoints.md) 第 4 节。

## 4. 模型与服务

- [x] **图片输入**：Qwen3.5-4B 从 HTTP 到文字与 HuggingFace 对齐（`scripts/check_qwen3_5.py`）。
- [x] **视频输入**：按帧组调用编码器，时间戳写进 prompt。
- [x] **预处理归框架**：缩放、切块、排布 prompt 由 `oi.media` 提供，模型文件只写自己的规矩。
- [ ] **第二个多模态模型**：选一个结构差别大的（固定切片加普通位置，或音频），检验设计是否通用。
- [ ] **图内双向注意力**（如 Gemma 3）：一张图必须在同一步里算完，`ExtraSpan.atomic` 已预留，规则还没实现。
- [ ] **`LogitsProcessor`**：重复 / presence / frequency 惩罚、`logit_bias`、结构化输出（`response_format`）。
- [ ] `n > 1` 与批量 prompt。
- [ ] 可选的确定性模式：MoE 的 greedy 输出会随批次组成变化，见 [docs/prefix-cache-issues.md](docs/prefix-cache-issues.md) 问题 2。
- [ ] `Repack` 组件：特殊重排与量化权重。
- [ ] `Replay` 方式恢复循环层的 state。

## 5. 文档

- [x] 整理[现有架构](docs/design.md)和[程序与 Stage](docs/stages.md)，区分已实现行为与产品目标。
- [ ] `docs/stages.md` 补上 8 卡 PD 分离部署的完整示例，以及“哪个 rank 执行哪些算子、什么时候需要通信算子”的说明。

## 更远

跨机传输、分层缓存、规模化部署和多机单控制器，到时再拆成条目。
