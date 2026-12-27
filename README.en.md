# OpenInfer

[中文](README.md) | **English**

OpenInfer is an LLM inference framework written in Rust, with a Python API for model definition and engine configuration.

It ships no built-in operators. You provide the model definition and CUDA kernels, and the runtime handles `nvcc` compilation, weight loading and layout transforms, static memory planning, paged KV caching with prefix reuse, continuous batching, CUDA Graph capture, and an OpenAI-compatible HTTP server.

The Chinese [user guide and Python API reference](docs/guide.md) covers local inference, model implementation, and HTTP serving. Open the [offline HTML edition](docs/guide.html) in a browser to search the guide. See [docs/design.md](docs/design.md) for architecture and design details (in Chinese).

## Installation & Quick Start

Running models requires Linux, an NVIDIA GPU, the CUDA 13 toolkit (`nvcc`), Rust, and [uv](https://docs.astral.sh/uv/). Currently built from source:

```bash
uv sync --group dev
uv run --no-sync maturin develop --uv --release --features cuda
```

On machines without a GPU (such as macOS), omit `--features cuda` to build and install. You can still define models, run graph tracing, and validate configs, but cannot execute inference.

Launch an example model:

```bash
uv run --no-sync python examples/qwen3_5/Qwen3.5-4B.py /models/Qwen3.5-4B --port 8000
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
  model.py        # model definition, engine setup
  kernel/*.cu     # CUDA ops: their declarations and code
```

The snippets below show the main parts for Qwen3-0.6B. Complete examples that run are in `examples/`.

### 1. Writing Ops

An op is one `.cu` file. `OI_OP` declares what it takes and returns, `OI_ATTRS` its attributes, and `oi_run` enqueues the work onto the CUDA stream it is given. Optional hooks (`oi_workspace`, `oi_init`, `oi_prepare`, `oi_destroy`) are documented in [kernel_abi.h](backends/cuda/include/openinfer/kernel_abi.h).

```cpp
#include <openinfer/kernel_abi.h>

OI_OP("T x[N, H], T weight[H], T bias[H] -> T y[N, H]")
OI_ATTRS {
    float eps;
};

OI_EXPORT int32_t oi_run(
    const oi_context_t* ctx,
    const oi_tensor_t* inputs, int32_t n_inputs,
    oi_tensor_t* outputs, int32_t n_outputs,
    const void* attrs, size_t attrs_len,        // const oi_attrs*
    void* workspace, size_t workspace_bytes,
    void* stream);
```

Python only names the file (relative to the current `.py` file):

```python
import openinfer as oi

layer_norm = oi.op("kernel/layer_norm.cu")
...
y = layer_norm(x, self.weight, self.bias, eps=1e-6)
```

This is the only declaration. The framework reads that line from the source text, infers the output shapes from it and checks every call while the model is traced: a mistake is reported at once, with the input and the length that do not match, without a GPU or a compiler. `oi_run` need not check it again.

| Written | Means |
|---|---|
| `bf16 x[N, 64]` | type, name, shape. A name is the same length everywhere, a number must match |
| `T x[N], T y[N]` | a capital letter is a type the call decides, the same everywhere. One that only outputs have is given by `oi.op(path, U=oi.f32)` |
| `y[N, H / 2]`, `offsets[B + 1]`, `top[B, top_n]` | lengths can be computed, also from integer attributes. `/` must come out even, `//` rounds down |
| `x[..., H]` | any number of dimensions in front |
| `T y[N] over x` | the output may be written over the input `x` |
| `strided T x[N, H]` | there may be gaps between the rows (a slice) |
| `cache T k[S, H]` | a part of the model's cache. As an output it is written, and passed as `out=[...]` |
| `OI_OP("...", "link cublasLt")` | a library to link with |
| `OI_OP("...", "comm")` | an op that communicates; calls take `comm=` |

All of it: `python -c "import openinfer.ops; help(openinfer.ops)"`.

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

Coarse-grained ops work best here. In `examples/qwen3_5` a layer is two ops: attention (or Gated DeltaNet) in one `.cu` file and the MLP in another, each with the norm before it and the residual sum after it. Python only passes inputs, weights and caches, and how a layer computes can be read from top to bottom in one file. Share common CUDA code via `.cuh` headers rather than splitting a layer into many small ops.

Each entry can capture and replay CUDA Graphs for selected shapes. Ops must follow these constraints.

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
    scheduler=oi.SplitScheduler(loop_streak=8),
    kv=oi.KVManager(index=oi.HashIndex()),              # prefix caching; use oi.NoIndex() to disable
    executor=oi.Serial(buckets=[1, 2, 4, 8, 16]),  # batch sizes to capture as CUDA Graphs
)
```

Run `python -m openinfer components` to list all built-in components and their default parameters.

Each bucket is a pair `(T, B)` or an integer `B` for `(B, B)`. Re-export older files from Python for Engine archive version 2 and program version 3. Stage archives remain at version 1.

## Planning a Request

For ordinary generation, return `oi.generate(p.lm.forward, req.tokens)` from `run(p, req)`. Several entries can share a model instance. This example omits layer initialization and uses `H` for the hidden dimension.

```python
class Model(oi.Module):
    @oi.entry(chunkable=True)
    def read(self, step):
        return self.backbone(step)

    @oi.entry(reuse=oi.Input([oi.T, H], oi.bf16))
    def refine(self, step, hidden):
        return self.head(step, self.refiner(step, hidden))

    @oi.entry
    def advance(self, step):
        return self.refine(step, self.read(step))

def run(p, req):
    h = p.lm.read.scan(req.tokens)
    first = p.lm.refine(h[-128:])
    return p.lm.advance.loop(first)

lm = oi.Engine(Model(), ckpt, memory=20 << 30, max_seq_len=8192)
oi.serve(run, lm=lm)
```

You choose the names and call order. OpenInfer records and validates the entire request before execution. Here `scan` reads all tokens and retains at most the last 128 rows. The second call reuses their original positions and produces the first token. If that token ends generation, the loop body never runs. Each position-reusing entry takes one `[T, ...]` tensor. The total retained rows per request must fit in `max_tokens`. Overlapping slices of the same result count once.

`reuse` describes the tensor passed after `step`. OpenInfer reads its name (`hidden` here) from the method signature. Type annotations are optional. If the hidden dimension depends on the model instance, use `@oi.entry(reuse=lambda m: oi.Input([oi.T, m.cfg.hidden], oi.bf16))`. OpenInfer calls the function once with the current model each time it traces that entry.

To migrate an existing model, remove the decorator's `positions` argument and move `oi.Input(...)` from the parameter annotation to `reuse=`. Existing archives still load without changes.

### Cache policy per entry

`oi.generate` uses `scan` for entries marked `chunkable=True` and a single call otherwise. By default, scans can share prefixes across requests and whole calls use private caches. Override this on the entry.

- `@oi.entry(prefix_cache=True)` lets a whole call skip a cached prefix. For a ten-token input with eight cached tokens, the entry runs once on positions 8 and 9. The full input must still fit in `max_tokens`. Use this only if later tokens cannot affect earlier results, the entry can resume at a suffix, and it writes every required cache group.
- `@oi.entry(chunkable=True, prefix_cache=False)` lets chunks reuse state within the same request and keeps that state private.
- `@oi.entry(reuse=oi.Input([oi.T, H], oi.bf16), rewrite_kv=True)` lets `refine` update the selected positions through `step.paged(kv).write_slots` without advancing the sequence. The runtime keeps pages private starting with the first page to be modified. Without `rewrite_kv`, the write slots are `-1`.

Each entry declares its own page writes. A kernel may use `write_slots` or address pages through `block_table` and declare the cache outputs with `out=[...]`. Reading the block table alone does not publish a prefix.

If the prompt feeds directly into a different loop entry that produces equivalent cache contents, set `prefix_cache=True` on that loop entry to extend the shared prefix. For recurrent state, the prompt entry needs `ckpt_slots` to save checkpoints. A dedicated loop entry can update the live state using `out_slots` and omit `ckpt_slots`. Use `oi.KVManager(index=oi.NoIndex())` to disable prefix reuse for the entire engine.

### Images and Video

This excerpt follows the [Qwen example](examples/qwen3_5/Qwen3.5-4B.py) for one media item. It uses the example's [vision module](examples/qwen3_5/vision.py) and `layout = vision.prompt_layout(cfg, tokenizer)`. Install Pillow and PyAV for media support.

```python
def run(p, req):
    if not req.media:
        return oi.generate(p.lm.forward, req.tokens)
    medium = req.media[0]
    spec = vision.probe(cfg, medium)
    cut = p.decode(medium, spec)
    features = [
        p.vision(patches=cut["patches"][s:e], hw=cut["hw"][s:e])
        for s, e in vision.group_items(cfg, spec)
    ]
    x = layout(req.tokens, [spec], [features])
    media = [call.inputs["out"].at(call.first) for call in x.calls]
    return oi.generate(p.lm.forward, x.tokens, media=media, is_media=x.is_media,
                       position_offset=vision.position_offset(x))

cut, describe = vision.cutter(cfg)
oi.serve(run, decode=oi.host(cut, out=describe, workers=2), vision=stage, lm=lm)
```

During planning, `out` describes the shapes and types using metadata. You can slice results, read shapes and bind positions. After validation, CPU workers decode the media and the framework submits stateless Stage calls as their inputs become available. Each frame group is one call. Batching preserves group boundaries.

### Multiple Ranks on One Host

One model can also take several GPUs. Give `Engine` a function that builds the graph; it is called once for each GPU. Communicating ops are loaded with `oi.op` like any compute op (declaring `"comm"` in `OI_OP`; see [examples/comm/](examples/comm/collectives.py)), with the single-rank branch handled in Python:

```python
all_reduce = oi.op("kernel/all_reduce.cu")

def reduce_tp(x, tp):
    return x if tp.size == 1 else all_reduce(x, comm=tp)

def build(groups):
    return oi.trace(Model(cfg, tp=groups["tp"]), oi.StepInputs(max_blocks=256))

lm = oi.Engine(build, ckpt, ranks=[[0, 1]], groups={"tp": 2}, memory=20 << 30, max_seq_len=8192)
```

To place some layers on another GPU, set `model.ranks = [0]`, then `oi.split_layers(model.layers, 2)`, or `layer.ranks = [1]` one by one. When placement deduces cross-rank copies, supply `transfer=oi.Transfer(send="kernel/send.cu", recv="kernel/recv.cu")`; models with no automatic cross-rank copies can omit `transfer`.

For local debugging, use `with lm.start(devices=[0, 1]) as e`. After `e.step()`, inspect `e.info(rank=1)` and `e.last_outputs(rank=1)`. Rank numbers are positions within the replica. Pass distinct inputs with `oi.per_rank([x0, x1])`. Stage outputs connect shard by shard, or you can select a single shard with `h.on(1)`.

The [Pass-Q example](examples/pass_q/pass_q.py) uses `oi.stream("link", after=previous_output)` for query exchange. The framework schedules events and buffer reuse from data dependencies and explicit waits.

[Ring Attention](examples/ring_attention/ring.py) uses two entries to partition and exchange tokens. Even a one-token final chunk runs the entry selected by the plan.

See [Qwen3.5-4B.py](examples/qwen3_5/Qwen3.5-4B.py) for a complete example.

## Debugging & Profiling

The framework does not validate operator numerical accuracy. To verify outputs against HuggingFace, return extra intermediate tensors from `forward`, run a step via `engine.start()`, and read them from `e.last_outputs()`. (`trace(..., debug=True)` of the example model returns every layer's output.) [check_qwen3_5.py](scripts/check_qwen3_5.py) compares end to end.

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

Custom policies are implemented as Rust components (implement the trait and register a name) without modifying framework source, then selected in Python via `oi.Component("name", ...)`. Currently the prefix index extension point is open, with others opening as additional implementations are added. See [custom_component.rs](crates/openinfer-core/tests/custom_component.rs) for one.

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
examples/               Qwen3.5-4B with images and videos, ring attention, Pass-Q, and shared comm ops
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
