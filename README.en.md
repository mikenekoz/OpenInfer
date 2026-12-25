# OpenInfer

[中文](README.md) | **English**

OpenInfer is an LLM inference framework written in Rust, with a Python API for model definition and engine configuration.

It ships no built-in operators. You provide the model definition and CUDA kernels, and the runtime handles `nvcc` compilation, weight loading and layout transforms, static memory planning, paged KV caching with prefix reuse, continuous batching, CUDA Graph capture, and an OpenAI-compatible HTTP server.

See [docs/design.md](docs/design.md) for architecture and design details (in Chinese).

## Installation & Quick Start

Running models requires Linux, an NVIDIA GPU, the CUDA 13 toolkit (`nvcc`), Rust, and [uv](https://docs.astral.sh/uv/). Currently built from source:

```bash
uv sync --group dev
uv run --no-sync maturin develop --uv --release --features cuda
```

On machines without a GPU (such as macOS), omit `--features cuda` to build and install. You can still define models, run graph tracing, and validate configs, but cannot execute inference.

Launch an example model:

```bash
uv run --no-sync python examples/qwen3_5/Qwen3.5-4B.py /models/Qwen3.5-4B 8000
```

Send a request to the OpenAI-compatible endpoint:

```bash
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen/Qwen3.5-4B", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Adding a Model

Adding a new model does not require modifying the framework. A model typically lives in its own directory:

```text
my-model/
  model.py        # op declarations, model definition, engine setup
  kernel/*.cu     # CUDA operator implementations
```

The snippets below are taken from [examples/qwen3/Qwen3-0.6B.py](examples/qwen3/Qwen3-0.6B.py).

### 1. Implementing and Registering Ops

Each `.cu` file exports `oi_run` to enqueue work onto the provided CUDA stream. Optional hooks (`oi_workspace`, `oi_init`, `oi_prepare`, `oi_destroy`) are documented in [kernel_abi.h](backends/cuda/include/openinfer/kernel_abi.h).

```c
#include <openinfer/kernel_abi.h>

OI_EXPORT int32_t oi_run(
    const oi_context_t* ctx,
    const oi_tensor_t* inputs, int32_t n_inputs,
    oi_tensor_t* outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,
    void* workspace, size_t workspace_bytes,
    void* stream);
```

Bind the source file, type signature, linked libraries, and output shape inference in Python via `oi.register_op` (source paths are resolved relative to the current `.py` file):

```python
import openinfer as oi

BF16, F32, I32 = oi.bf16, oi.f32, oi.i32

mlp = oi.register_op(
    "mlp", source="kernel/mlp.cu",
    inputs=[BF16, BF16, BF16], outputs=[BF16],
    link=["cublasLt"],
    shape=lambda x, *rest: [x],
)

full_attention = oi.register_op(
    "full_attention", source="kernel/full_attention.cu",
    inputs=[BF16, BF16, BF16, BF16, I32, I32, I32, I32, I32],
    outputs=[BF16, BF16, BF16], writes=[1, 2],  # outputs 1 and 2 are in-place KV cache tensors
    link=["cublasLt"],
    shape=lambda x, *rest: [x],
)
```

### 2. Defining the Model

The API resembles PyTorch: declare parameters and caches in `__init__`, and wire ops together in `forward`. `forward` runs once during `oi.trace` to capture a static computation graph; actual inference executes entirely in Rust without re-entering Python.

```python
def weight(shape, *names):
    parts = [oi.src(name) for name in names]
    return oi.Parameter(shape, BF16, source=parts[0] if len(parts) == 1 else oi.concat(parts, dim=0))


class Layer(oi.Module):
    def __init__(self, layer: int, kv: oi.CacheGroup):
        p = f"model.layers.{layer}"
        attn, ffn = f"{p}.self_attn", f"{p}.mlp"
        self.attn_norm = weight([HIDDEN], f"{p}.input_layernorm.weight")
        self.qkv = weight([(HEADS + 2 * KV_HEADS) * HEAD_DIM, HIDDEN],
                          f"{attn}.q_proj.weight", f"{attn}.k_proj.weight", f"{attn}.v_proj.weight")
        self.o = weight([HIDDEN, HEADS * HEAD_DIM], f"{attn}.o_proj.weight")
        self.qk_norm = weight([2 * HEAD_DIM], f"{attn}.q_norm.weight", f"{attn}.k_norm.weight")
        self.mlp_norm = weight([HIDDEN], f"{p}.post_attention_layernorm.weight")
        self.gate_up = weight([2 * INTERMEDIATE, HIDDEN], f"{ffn}.gate_proj.weight", f"{ffn}.up_proj.weight")
        self.down = weight([HIDDEN, INTERMEDIATE], f"{ffn}.down_proj.weight")

        self.kv = kv
        block = [BLOCK, KV_HEADS, HEAD_DIM]
        self.cache = kv.entry(layers=[layer], k=oi.CachePart(block, BF16), v=oi.CachePart(block, BF16))

    def forward(self, h, step: oi.Step):
        pages = step.paged(self.kv)
        h = add(h, full_attention(
            norm(h, self.attn_norm), self.qkv, self.o, self.qk_norm,
            step.positions, step.cu_seqlens_q, step.seq_lens, pages.block_table, pages.write_slots,
            out=[self.cache.k, self.cache.v]))
        return add(h, mlp(norm(h, self.mlp_norm), self.gate_up, self.down))


class Qwen3(oi.Module):
    def __init__(self):
        kv = oi.CacheGroup.paged("kv", block_size=BLOCK)
        self.embed = weight([VOCAB, HIDDEN], "model.embed_tokens.weight")
        self.layers = oi.ModuleList(Layer(i, kv) for i in range(LAYERS))
        self.norm = weight([HIDDEN], "model.norm.weight")

    def forward(self, step: oi.Step):
        h = embedding(step.token_ids, self.embed)
        for layer in self.layers:
            h = layer(h, step)
        logits = linear_f32(norm(gather_rows(h, step.sample_indices), self.norm), self.embed)
        return {"oi.next_ids": argmax(logits)}
```

Key differences from PyTorch:

- Activations have no explicit batch dimension. All `T` tokens across `B` requests in a step are packed flat into `[T, ...]`.
- Dynamic per-step inputs are accessed from `step` as needed:

  | Field | Shape | Description |
  |---|---|---|
  | `step.token_ids`, `step.positions` | `[T]` | token IDs and their positions within each sequence |
  | `step.cu_seqlens_q` | `[B+1]` | token range `[cu_seqlens_q[b], cu_seqlens_q[b+1])` for request `b` in the current step |
  | `step.seq_lens` | `[B]` | total sequence length per request, including the current step |
  | `step.sample_indices` | `[B]` | row index to sample from for each request (`-1` if not sampling this step) |
  | `step.paged(kv).block_table` | `[B, max_blocks]` | KV block table per request |
  | `step.paged(kv).write_slots` | `[T]` | KV cache slot index for each token (`-1` to skip writing) |
  | `step.input(name, shape, dtype)` | has `T` or `B` | the model's own inputs, given with each request (e.g. image vectors, multi-axis positions) |
  | `step.sample.*` | `[B]` | sampling parameters (`temperature`, `top_p`, `top_k`, `min_p`, `seed`) |

- `forward` returns a dict that must contain `oi.next_ids`. Additional named keys can be returned to inspect intermediate tensors during debugging.
- Weight loading supports structural transforms (`slice`, `reshape`, `permute`, `cast` on `oi.src(...)`, plus `oi.concat`), with no arithmetic ops.
- Recurrent state (for Mamba, linear attention, etc.) can be declared via `oi.CacheGroup.state(...)`; see [examples/qwen3_5/qwen3_5.py](examples/qwen3_5/qwen3_5.py). The example above uses `argmax` (greedy only); for temperature/top-p sampling, see `sample_tokens` in `qwen3_5.py`.

### 3. Building and Running the Engine

```python
max_seq_len = 4096
graph = oi.trace(Qwen3(), inputs=oi.StepInputs(max_blocks=max_seq_len // BLOCK))
engine = oi.Engine(graph, checkpoint, memory=6 << 30, max_seq_len=max_seq_len, max_rows=16)
```

Constructing `oi.Engine` validates the graph and configuration without touching the GPU. From there, you can run it in three ways:

```python
# OpenAI-compatible HTTP server
engine.serve(port=8000, served_model_name="my-model")

# In-process generation (token IDs in/out); GPU memory is freed on exit
with engine.start() as e:
    print(e.generate([[1, 2, 3]], max_new_tokens=16))

# Save the traced graph and config to launch later via CLI without model.py
engine.save("run.json", port=8000)
```

```bash
python -m openinfer serve run.json --port 9000
```

`run.json` stores the graph and engine config, while op source files and checkpoints are stored by path and must remain in place.

## Writing Operators

Coarse-grained ops work best here: put an entire attention block or MLP in a single `.cu` file and pass inputs, weights, and caches from Python. Share common CUDA code via `.cuh` headers rather than splitting layers into many small ops. `examples/qwen3/kernel` follows this layout; `examples/qwen3_5` was written earlier and still uses smaller composed ops.

Because decode steps are captured into CUDA Graphs and replayed, ops must follow a few constraints:

- `oi_run` may only enqueue async work on the given `stream`: no device synchronization, dynamic device allocations, or blocking copies. Request scratch space through `oi_workspace`.
- Tensor shapes and `attrs` are baked into the captured graph; anything that varies per step (lengths, block tables, positions, etc.) must be read from device tensors.
- Host-side setup (such as cuBLASLt heuristic selection) belongs in `oi_prepare`, which runs before graph capture.
- Captured graphs may include padding rows; skip writing whenever `write_slots == -1`.

## Engine Configuration & Components

Main `oi.Engine` options:

| Parameter | Default | Description |
|---|---|---|
| `memory` | required | GPU memory budget in bytes; everything remaining after weights and activations goes to the KV cache |
| `max_seq_len` | required | maximum sequence length per request (including output); requires `max_blocks * block_size >= max_seq_len` |
| `max_rows` | `64` | maximum concurrent requests per step |
| `max_tokens` | `2048` | maximum tokens per step; longer prompts are automatically chunked |

Scheduling, KV cache management, and execution components can be swapped when creating the engine:

```python
engine = oi.Engine(
    graph, checkpoint, memory=6 << 30, max_seq_len=4096, max_rows=16,
    scheduler=oi.SplitScheduler(decode_streak=8),
    kv=oi.KVManager(index=oi.HashIndex()),              # prefix caching; use oi.NoIndex() to disable
    executor=oi.Serial(decode_buckets=[1, 2, 4, 8, 16]),  # batch sizes to capture as CUDA Graphs
)
```

Run `python -m openinfer components` to list all built-in components and their default parameters.

## Several Computations: Image Input and More

A deployment can have several parts, such as a vision encoder, a text model and preprocessing on the CPU. An `oi.Stage` is a graph that runs once per call, an `oi.host` a Python function in processes of its own; `run` decides what each request goes through, and `ranks=` which GPUs each part is on:

```python
async def run(p, req):
    if not req.media:
        return p.lm.generate(req.tokens)
    x = await p.prepare(req.tokens, req.media)
    media = [p.vision(**image).at(first) for image, first in zip(x.images, x.firsts)]   # handles, at once
    return p.lm.generate(x.tokens, media=media, position_offset=x.position_offset)

oi.serve(run, prepare=oi.host(prepare, workers=2), vision=vision, lm=lm, port=8000)
```

See [Qwen3.5-4B-vision.py](examples/qwen3_5/Qwen3.5-4B-vision.py) for a complete example and [docs/stages.md](docs/stages.md) for the design (in Chinese).

## Debugging & Profiling

The framework does not validate operator numerical accuracy. To verify outputs against HuggingFace, return extra intermediate tensors from `forward`, run a step via `engine.start()`, and read them from `e.last_outputs()`. See [compare_hf.py](examples/qwen3_5/compare_hf.py) for an example.

For end-to-end timing, attach `oi.Trace` to the engine and open the output file in [ui.perfetto.dev](https://ui.perfetto.dev) to inspect scheduling, step, layer, and op timings:

```python
trace = oi.Trace("trace.json", steps=(16, 8), gpu="op")  # skip 16 steps, record 8; gpu: step / layer / op
engine = oi.Engine(graph, checkpoint, memory=6 << 30, max_seq_len=4096, trace=trace)
```

Print a terminal summary with:

```bash
python -m openinfer.summary trace.json
```

For kernel-level profiling, use NVIDIA `ncu`. Ops are compiled with `-lineinfo` so metrics map back to source lines.

## Extending the Framework

Custom policies are implemented as Rust components (implement the trait and register a name) without modifying framework source, then selected in Python via `oi.Component("name", ...)`. Currently the prefix index extension point is open, with others opening as additional implementations are added. See [examples/third_party_component](examples/third_party_component) for a full example (including wheel packaging) and sections 2.3 and 4 of the design doc for details.

## Repository Layout & Tests

```text
crates/
  openinfer-api/        core traits and component composition
  openinfer-core/       executor, cache manager, scheduler, built-in components
  openinfer-server/     HTTP server, tokenizer, chat templates
  openinfer-python/     PyO3 bindings (openinfer._core)
  openinfer-cuda-sys/   FFI declarations for the CUDA shim
python/openinfer/       Python package
backends/cuda/          operator C ABI (kernel_abi.h) and CUDA shim
examples/               example models and third-party components
docs/                   design documents (in Chinese)
```

Tests cover the framework itself, not the example kernels:

```bash
cargo fmt --all --check && cargo clippy --workspace --all-targets
cargo test --workspace                            # runs without GPU using host memory emulation
scripts/test-python.sh

# on a GPU machine
cargo test --workspace --exclude openinfer-python --features openinfer-core/cuda
OPENINFER_FEATURES=cuda scripts/test-python.sh
```

## License

[Apache License 2.0](LICENSE)
