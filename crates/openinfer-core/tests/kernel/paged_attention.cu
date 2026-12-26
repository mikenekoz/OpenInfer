// Causal attention of a step's queries over the paged cache: see paged_attention.cuh, which has the kernels
#include "../../../../examples/qwen3_5/kernel/paged_attention.cuh"

OI_OP("T q[N, Hq, D], cache T k[S, Hk, D], cache T v[S, Hk, D], i32 pages[B, M], i32 offsets[B + 1], i32 kv_lens[B]"
      " -> T y[N, Hq, D]")
OI_ATTRS {
    float scale;  // of the scores before the softmax (typically head_dim^-0.5)
};

OI_EXPORT size_t oi_workspace(const oi_tensor_t* in, int32_t, const void*, size_t) {
    const oi_tensor_t &q = in[0], &k = in[1], &pages = in[3];
    return oi::paged_attention_workspace(q.shape[0], q.shape[1], q.shape[2], pages.shape[1] * k.shape[1]);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t, oi_tensor_t* out, int32_t,
                         const void* attrs, size_t, void* ws, size_t ws_bytes, void* stream) {
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_paged_attention<decltype(t)>(in, out, static_cast<const oi_attrs*>(attrs)->scale, ws, ws_bytes,
                                                    static_cast<cudaStream_t>(stream));
    });
}
