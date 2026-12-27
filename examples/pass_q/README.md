# 四个 rank 上的 Ring Pass-Q Attention

从 [pass_q.py](pass_q.py) 的 `PassQAttention.forward` 开始看。模型用 Python 组图，所有计算和通信都在 [kernel/](kernel/) 下的用户 CUDA 文件中。运行时临时生成两层 GQA 的固定权重，4 个 Q 头、2 个 KV 头、头维度 16，无需下载模型。

安装 OpenInfer 和 NumPy 后，可先在 CPU 上运行 [NumPy 参考实现](reference.py)，查看四个请求各自生成的 token。

```bash
uv run --no-sync python examples/pass_q/pass_q.py --reference-only --steps 6
```

装好 CUDA 版 OpenInfer 和 NCCL 后，以下命令分别在四张卡和单卡四个进程上执行。每个 rank 的显存预算默认 2 GiB。

```bash
uv run --no-sync python examples/pass_q/pass_q.py --devices 0,1,2,3 --steps 6
NCCL_MULTI_RANK_GPU_ENABLE=1 uv run --no-sync python examples/pass_q/pass_q.py --devices 0,0,0,0 --steps 6
```

示例同时处理四个请求，提示词各 8 个 token。每个位置由 `(batch_id + position) % 4` 对应的 rank 完成 QKV 投影、RoPE 和本地 KV 追加。每个请求的历史 KV 分散在四个 rank 上，生成时每步轮换一次负责该请求的 rank。

每个查询先在本地计算，再经过三次[环形收发](kernel/exchange_q.cu)访问另外三个分片。主流计算[局部 Attention](kernel/local_attention.cu)，副流传递 Q 和请求编号。`oi.stream("link", after=previous_output)` 让第 2 次接收等第 0 轮计算结束，以便复用 Q₀ 的空间，同时保留与第 1 轮计算并行的机会。

[All-to-All](kernel/all_to_all.cu) 将局部 BF16 输出和 FP32 LSE 送回查询的负责 rank。[合并算子](kernel/merge_attention.cu) 按头计算 `exp(lse - logsumexp(lse))`，用 FP32 加权求和。随后执行输出投影、MLP 和采样，最后[按请求顺序收齐 token](kernel/gather_tokens.cu)。

运行下面的测试可以核对完整 Attention 与分片结果、KV 写入次数和归属，还可以在两层模型的实际执行图上检查 Q 缓冲槽从四个减到两个。装有 CUDA 和 NCCL 时，测试还会在单卡上比较四个 rank 的单流和双流结果、单 rank 完整 Attention 以及 NumPy 参考结果。实际重叠时间需要在多卡上采集时间线。

```bash
uv run --no-sync pytest -q python/tests/test_pass_q.py
```
