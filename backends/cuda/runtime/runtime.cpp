// OpenInfer CUDA runtime shim: a thin wrapper over the CUDA runtime API.
#include "openinfer/runtime.h"

#include <cuda_runtime.h>

#include <cstring>

namespace {
inline int32_t rc(cudaError_t e) { return static_cast<int32_t>(e); }
inline cudaStream_t as_stream(void* s) { return static_cast<cudaStream_t>(s); }
inline cudaEvent_t as_event(void* e) { return static_cast<cudaEvent_t>(e); }
}  // namespace

extern "C" {

const char* oirt_error_string(int32_t code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

int32_t oirt_device_count(int32_t* count) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    *count = n;
    return rc(e);
}

int32_t oirt_device_info(int32_t device, oirt_device_info_t* info) {
    cudaDeviceProp prop;
    cudaError_t e = cudaGetDeviceProperties(&prop, device);
    if (e != cudaSuccess) return rc(e);
    std::memset(info, 0, sizeof(*info));
    std::strncpy(info->name, prop.name, sizeof(info->name) - 1);
    info->total_bytes = prop.totalGlobalMem;
    info->cc_major = prop.major;
    info->cc_minor = prop.minor;
    info->sm_count = prop.multiProcessorCount;
    return OIRT_OK;
}

int32_t oirt_set_device(int32_t device) { return rc(cudaSetDevice(device)); }

int32_t oirt_get_device(int32_t* device) {
    int d = 0;
    cudaError_t e = cudaGetDevice(&d);
    *device = d;
    return rc(e);
}

int32_t oirt_device_synchronize(void) { return rc(cudaDeviceSynchronize()); }

int32_t oirt_mem_info(uint64_t* free_bytes, uint64_t* total_bytes) {
    size_t f = 0, t = 0;
    cudaError_t e = cudaMemGetInfo(&f, &t);
    *free_bytes = f;
    *total_bytes = t;
    return rc(e);
}

int32_t oirt_device_malloc(void** ptr, uint64_t bytes) { return rc(cudaMalloc(ptr, bytes)); }

int32_t oirt_device_free(void* ptr) { return rc(cudaFree(ptr)); }

int32_t oirt_host_alloc(void** ptr, uint64_t bytes) {
    return rc(cudaHostAlloc(ptr, bytes, cudaHostAllocPortable));
}

int32_t oirt_host_free(void* ptr) { return rc(cudaFreeHost(ptr)); }

int32_t oirt_memcpy_async(void* dst, const void* src, uint64_t bytes, void* stream) {
    return rc(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, as_stream(stream)));
}

int32_t oirt_memset_async(void* dst, int32_t value, uint64_t bytes, void* stream) {
    return rc(cudaMemsetAsync(dst, value, bytes, as_stream(stream)));
}

int32_t oirt_stream_create(void** stream) {
    cudaStream_t s = nullptr;
    cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    *stream = s;
    return rc(e);
}

int32_t oirt_stream_destroy(void* stream) { return rc(cudaStreamDestroy(as_stream(stream))); }

int32_t oirt_stream_synchronize(void* stream) {
    return rc(cudaStreamSynchronize(as_stream(stream)));
}

int32_t oirt_stream_wait_event(void* stream, void* event) {
    return rc(cudaStreamWaitEvent(as_stream(stream), as_event(event), 0));
}

int32_t oirt_event_create(void** event, int32_t enable_timing) {
    cudaEvent_t ev = nullptr;
    unsigned flags = enable_timing ? cudaEventDefault : cudaEventDisableTiming;
    cudaError_t e = cudaEventCreateWithFlags(&ev, flags);
    *event = ev;
    return rc(e);
}

int32_t oirt_event_destroy(void* event) { return rc(cudaEventDestroy(as_event(event))); }

int32_t oirt_event_record(void* event, void* stream) {
    return rc(cudaEventRecord(as_event(event), as_stream(stream)));
}

int32_t oirt_event_query(void* event) { return rc(cudaEventQuery(as_event(event))); }

int32_t oirt_event_synchronize(void* event) { return rc(cudaEventSynchronize(as_event(event))); }

int32_t oirt_event_elapsed_ms(float* ms, void* start, void* end) {
    return rc(cudaEventElapsedTime(ms, as_event(start), as_event(end)));
}

int32_t oirt_stream_begin_capture(void* stream) {
    return rc(cudaStreamBeginCapture(as_stream(stream), cudaStreamCaptureModeThreadLocal));
}

int32_t oirt_stream_capture_status(void* stream, int32_t* status) {
    cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
    cudaError_t e = cudaStreamIsCapturing(as_stream(stream), &s);
    switch (s) {
        case cudaStreamCaptureStatusActive: *status = OIRT_CAPTURE_ACTIVE; break;
        case cudaStreamCaptureStatusInvalidated: *status = OIRT_CAPTURE_INVALIDATED; break;
        default: *status = OIRT_CAPTURE_NONE; break;
    }
    return rc(e);
}

int32_t oirt_stream_end_capture(void* stream, void** graph) {
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture(as_stream(stream), &g);
    *graph = g;
    return rc(e);
}

int32_t oirt_graph_instantiate(void** exec, void* graph) {
    cudaGraphExec_t x = nullptr;
    cudaError_t e = cudaGraphInstantiate(&x, static_cast<cudaGraph_t>(graph), 0);
    *exec = x;
    return rc(e);
}

int32_t oirt_graph_destroy(void* graph) { return rc(cudaGraphDestroy(static_cast<cudaGraph_t>(graph))); }

int32_t oirt_graph_launch(void* exec, void* stream) {
    return rc(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), as_stream(stream)));
}

int32_t oirt_graph_exec_destroy(void* exec) {
    return rc(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

int32_t oirt_get_last_error(void) { return rc(cudaGetLastError()); }

}  // extern "C"
