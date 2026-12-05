// Kernel package smoke test: dlopen the package, look kernels up by registered name and
// compare against CPU reference implementations.
// Usage: test_kernels <path to libopeninfer_kernels_cuda.so>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "openinfer/kernel_abi.h"
#include "openinfer/op_attrs.h"

#define CHECK_CUDA(x)                                                                    \
    do {                                                                                 \
        cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                         \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                \
        }                                                                                \
    } while (0)

static int g_failures = 0;
static std::map<std::string, const oi_op_entry_t*> g_ops;

// ---------- host-side conversions ----------

template <class T> struct Host;
template <> struct Host<float> {
    static constexpr const char* name = "f32";
    static constexpr int32_t code = OI_DTYPE_F32;
    static constexpr float tol = 1e-5f;
    static float to(float x) { return x; }
    static float from(float x) { return x; }
};
template <> struct Host<__half> {
    static constexpr const char* name = "f16";
    static constexpr int32_t code = OI_DTYPE_F16;
    static constexpr float tol = 2e-3f;
    static __half to(float x) { return __float2half(x); }
    static float from(__half x) { return __half2float(x); }
};
template <> struct Host<__nv_bfloat16> {
    static constexpr const char* name = "bf16";
    static constexpr int32_t code = OI_DTYPE_BF16;
    static constexpr float tol = 1.6e-2f;
    static __nv_bfloat16 to(float x) { return __float2bfloat16(x); }
    static float from(__nv_bfloat16 x) { return __bfloat162float(x); }
};

// ---------- device buffers and tensor descriptors ----------

template <class T> struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t n_) : n(n_) { CHECK_CUDA(cudaMalloc(&ptr, sizeof(T) * (n ? n : 1))); }
    DevBuf(const std::vector<T>& h) : DevBuf(h.size()) {
        CHECK_CUDA(cudaMemcpy(ptr, h.data(), sizeof(T) * n, cudaMemcpyHostToDevice));
    }
    ~DevBuf() { cudaFree(ptr); }
    std::vector<T> download() const {
        std::vector<T> h(n);
        CHECK_CUDA(cudaMemcpy(h.data(), ptr, sizeof(T) * n, cudaMemcpyDeviceToHost));
        return h;
    }
};

static oi_tensor_t tensor(void* data, std::vector<int64_t> shape, int32_t dtype) {
    oi_tensor_t t{};
    t.data = data;
    t.ndim = static_cast<int32_t>(shape.size());
    t.dtype = dtype;
    int64_t s = 1;
    for (int i = t.ndim - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = s;
        s *= shape[i];
    }
    return t;
}

static std::vector<float> randn(size_t n, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d;
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

template <class T> static std::vector<T> to_dev_type(const std::vector<float>& v) {
    std::vector<T> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = Host<T>::to(v[i]);
    return out;
}

// Round inputs to T first, so the reference works on the same values the kernel sees
template <class T> static std::vector<float> rounded(const std::vector<float>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = Host<T>::from(Host<T>::to(v[i]));
    return out;
}

static const oi_op_entry_t* op(const std::string& name) {
    auto it = g_ops.find(name);
    if (it == g_ops.end()) {
        std::printf("  FAIL  not registered: %s\n", name.c_str());
        ++g_failures;
        return nullptr;
    }
    return it->second;
}

static void run(const oi_op_entry_t* e, std::vector<oi_tensor_t> in, std::vector<oi_tensor_t> out,
                const void* attrs = nullptr, size_t attrs_len = 0) {
    oi_context_t ctx{};
    ctx.struct_size = sizeof(ctx);
    int32_t rc = e->run(&ctx, in.data(), (int32_t)in.size(), out.data(), (int32_t)out.size(), attrs,
                        attrs_len, nullptr, 0, nullptr);
    if (rc != OI_OK) {
        std::printf("  FAIL  %s returned %d\n", e->name, rc);
        ++g_failures;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

template <class T>
static void compare(const char* what, const std::vector<T>& got, const std::vector<float>& want) {
    float max_err = 0.f;
    for (size_t i = 0; i < want.size(); ++i) {
        float err = std::fabs(Host<T>::from(got[i]) - want[i]) / (1.f + std::fabs(want[i]));
        if (!(err <= max_err)) max_err = err;   // also catches NaN
    }
    bool ok = max_err <= Host<T>::tol;
    std::printf("  %s  %-16s max_rel_err=%.3g\n", ok ? "ok  " : "FAIL", what, max_err);
    if (!ok) ++g_failures;
}

// ---------- per-kernel tests ----------

template <class T> static void test_rmsnorm() {
    const std::string name = std::string("rmsnorm_") + Host<T>::name;
    const oi_op_entry_t* e = op(name);
    if (!e) return;
    const int64_t rows = 7, h = 2560;
    auto x = rounded<T>(randn(rows * h, 1)), w = rounded<T>(randn(h, 2));
    DevBuf<T> dx(to_dev_type<T>(x)), dw(to_dev_type<T>(w)), dy(rows * h);
    oi_rmsnorm_attrs_t a{sizeof(a), 1e-6f, 1};
    run(e, {tensor(dx.ptr, {rows, h}, Host<T>::code), tensor(dw.ptr, {h}, Host<T>::code)},
        {tensor(dy.ptr, {rows, h}, Host<T>::code)}, &a, sizeof(a));
    std::vector<float> want(rows * h);
    for (int64_t r = 0; r < rows; ++r) {
        double ss = 0;
        for (int64_t i = 0; i < h; ++i) ss += double(x[r * h + i]) * x[r * h + i];
        float inv = 1.f / std::sqrt(float(ss / h) + a.eps);
        for (int64_t i = 0; i < h; ++i) want[r * h + i] = x[r * h + i] * inv * (w[i] + 1.f);
    }
    compare(name.c_str(), dy.download(), want);
}

template <class T> static void test_add() {
    const std::string name = std::string("add_") + Host<T>::name;
    const oi_op_entry_t* e = op(name);
    if (!e) return;
    const int64_t n = 100003;
    auto a = rounded<T>(randn(n, 3)), b = rounded<T>(randn(n, 4));
    DevBuf<T> da(to_dev_type<T>(a)), db(to_dev_type<T>(b)), dc(n);
    run(e, {tensor(da.ptr, {n}, Host<T>::code), tensor(db.ptr, {n}, Host<T>::code)}, {tensor(dc.ptr, {n}, Host<T>::code)});
    std::vector<float> want(n);
    for (int64_t i = 0; i < n; ++i) want[i] = a[i] + b[i];
    compare(name.c_str(), dc.download(), want);
}

template <class T> static void test_silu_mul() {
    const std::string name = std::string("silu_mul_") + Host<T>::name;
    const oi_op_entry_t* e = op(name);
    if (!e) return;
    const int64_t rows = 5, inter = 9216;
    auto gu = rounded<T>(randn(rows * 2 * inter, 5));
    DevBuf<T> dgu(to_dev_type<T>(gu)), dy(rows * inter);
    run(e, {tensor(dgu.ptr, {rows, 2 * inter}, Host<T>::code)}, {tensor(dy.ptr, {rows, inter}, Host<T>::code)});
    std::vector<float> want(rows * inter);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < inter; ++c) {
            float g = gu[r * 2 * inter + c], u = gu[r * 2 * inter + inter + c];
            want[r * inter + c] = g / (1.f + std::exp(-g)) * u;
        }
    compare(name.c_str(), dy.download(), want);
}

template <class T> static void test_embedding() {
    const std::string name = std::string("embedding_") + Host<T>::name;
    const oi_op_entry_t* e = op(name);
    if (!e) return;
    const int64_t vocab = 1000, h = 2560;
    std::vector<int32_t> ids = {0, 999, 17, 17, 500};
    const int64_t n = ids.size();
    auto table = rounded<T>(randn(vocab * h, 6));
    DevBuf<int32_t> dids(ids);
    DevBuf<T> dt(to_dev_type<T>(table)), dy(n * h);
    run(e, {tensor(dids.ptr, {n}, OI_DTYPE_I32), tensor(dt.ptr, {vocab, h}, Host<T>::code)},
        {tensor(dy.ptr, {n, h}, Host<T>::code)});
    std::vector<float> want(n * h);
    for (int64_t t = 0; t < n; ++t)
        std::memcpy(&want[t * h], &table[int64_t(ids[t]) * h], sizeof(float) * h);
    compare(name.c_str(), dy.download(), want);
}

template <class T> static void test_argmax() {
    const std::string name = std::string("argmax_") + Host<T>::name;
    const oi_op_entry_t* e = op(name);
    if (!e) return;
    const int64_t n = 4, vocab = 248320;
    auto logits = rounded<T>(randn(n * vocab, 7));
    logits[0 * vocab + 248319] = 100.f;   // last
    logits[1 * vocab + 0] = 100.f;        // first
    logits[2 * vocab + 5] = 100.f;        // tie: smaller index wins
    logits[2 * vocab + 6] = 100.f;
    DevBuf<T> dl(to_dev_type<T>(logits));
    DevBuf<int32_t> dout(n);
    run(e, {tensor(dl.ptr, {n, vocab}, Host<T>::code)}, {tensor(dout.ptr, {n}, OI_DTYPE_I32)});
    auto got = dout.download();
    bool ok = true;
    for (int64_t r = 0; r < n; ++r) {
        int32_t best = 0;
        for (int64_t i = 1; i < vocab; ++i)
            if (logits[r * vocab + i] > logits[r * vocab + best]) best = (int32_t)i;
        if (got[r] != best) {
            ok = false;
            std::printf("        row %lld: got %d want %d\n", (long long)r, got[r], best);
        }
    }
    std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", name.c_str());
    if (!ok) ++g_failures;
}

template <class T> static void test_all() {
    test_rmsnorm<T>();
    test_add<T>();
    test_silu_mul<T>();
    test_embedding<T>();
    test_argmax<T>();
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <kernel package .so>\n", argv[0]);
        return 2;
    }
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    auto version = (uint32_t(*)())dlsym(lib, "oi_abi_version");
    auto package = (const oi_op_entry_t* (*)(uint32_t, int32_t*))dlsym(lib, "oi_kernel_package");
    if (!version || !package || version() != OPENINFER_KERNEL_ABI_VERSION) {
        std::fprintf(stderr, "missing ABI symbols or ABI version mismatch\n");
        return 2;
    }

    int32_t count = 0;
    const oi_op_entry_t* entries = package(OPENINFER_KERNEL_ABI_VERSION, &count);
    std::printf("kernel package exports %d kernels\n", count);
    for (int32_t i = 0; i < count; ++i) {
        const oi_op_entry_t& e = entries[i];
        if (e.struct_size < sizeof(oi_op_entry_t) || !e.name || !e.op_type || !e.run ||
            e.n_inputs <= 0 || !e.input_dtypes || e.n_outputs <= 0 || !e.output_dtypes) {
            std::printf("  FAIL  entry %d has incomplete metadata\n", i);
            ++g_failures;
            continue;
        }
        if (!g_ops.emplace(e.name, &e).second) {
            std::printf("  FAIL  duplicate registered name: %s\n", e.name);
            ++g_failures;
        }
    }

    test_all<float>();
    test_all<__half>();
    test_all<__nv_bfloat16>();

    std::printf(g_failures ? "%d failures\n" : "all passed\n", g_failures);
    return g_failures ? 1 : 0;
}
