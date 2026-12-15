// paged_attention (f32, f16, bf16) as a standalone op: see paged_attention.cuh
#include "paged_attention.cuh"

OI_EXPORT size_t oi_workspace(const oi_tensor_t* max_inputs, int32_t n_inputs, const void* attrs,
                              size_t attrs_len) {
    if (max_inputs == nullptr || n_inputs != 6 || attrs == nullptr ||
        attrs_len != sizeof(oi::AttentionAttrs)) {
        return 0;
    }
    const oi_tensor_t &q = max_inputs[0], &kc = max_inputs[1], &table = max_inputs[3];
    if (q.ndim != 3 || kc.ndim != 4 || table.ndim != 2) return 0;
    const int64_t max_rows = q.shape[0];
    const int64_t hq = q.shape[1];
    const int64_t dim = q.shape[2];
    const int64_t block_size = kc.shape[1];
    const int64_t table_width = table.shape[1];
    if (max_rows <= 0 || hq <= 0 || dim <= 0 || dim > 1024 || block_size <= 0 || table_width <= 0 ||
        table_width > INT64_MAX / block_size) {
        return 0;
    }
    return oi::paged_attention_workspace(max_rows, hq, dim, table_width * block_size);
}

OI_EXPORT int32_t oi_run(const oi_context_t*, const oi_tensor_t* in, int32_t n_in, oi_tensor_t* out,
                         int32_t n_out, const void* attrs, size_t attrs_len, void* ws,
                         size_t ws_bytes, void* stream) {
    if (n_in != 6 || n_out != 1 || attrs == nullptr || attrs_len != sizeof(oi::AttentionAttrs))
        return OI_ERR_INVALID_ARG;
    oi::AttentionAttrs a{};
    std::memcpy(&a, attrs, sizeof(a));
    return oi::dispatch_float(in[0].dtype, [&](auto t) {
        return oi::run_paged_attention<decltype(t)>(in, out, a.scale, ws, ws_bytes,
                                                    static_cast<cudaStream_t>(stream));
    });
}
