/* OpenInfer CUDA runtime shim: the framework's non-compute CUDA calls
 * (devices, memory, streams, events, CUDA Graphs, GPU timestamps).
 *
 * Linked into Rust at build time (openinfer-cuda-sys); not part of any kernel package.
 * Every function returns a cudaError_t value, 0 on success; see oirt_error_string().
 * Stream / event handles are opaque to Rust and passed as void*; a NULL stream is the
 * default stream.
 */
#ifndef OPENINFER_RUNTIME_H
#define OPENINFER_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OIRT_OK        0
#define OIRT_NOT_READY 600   /* cudaErrorNotReady */

typedef struct {
    char     name[256];
    uint64_t total_bytes;
    int32_t  cc_major;
    int32_t  cc_minor;
    int32_t  sm_count;
} oirt_device_info_t;

const char* oirt_error_string(int32_t code);

/* Devices */
int32_t oirt_device_count(int32_t* count);
int32_t oirt_device_info(int32_t device, oirt_device_info_t* info);
int32_t oirt_set_device(int32_t device);               /* applies to the calling thread */
int32_t oirt_get_device(int32_t* device);              /* the calling thread's device */
int32_t oirt_device_synchronize(void);
int32_t oirt_mem_info(uint64_t* free_bytes, uint64_t* total_bytes);   /* current device */

/* Device memory and pinned host memory: the framework calls each once, at startup */
int32_t oirt_device_malloc(void** ptr, uint64_t bytes);
int32_t oirt_device_free(void* ptr);
int32_t oirt_host_alloc(void** ptr, uint64_t bytes);    /* pinned, visible to all devices */
int32_t oirt_host_free(void* ptr);

/* Copies rely on UVA: the direction is inferred from the addresses */
int32_t oirt_memcpy_async(void* dst, const void* src, uint64_t bytes, void* stream);
int32_t oirt_memset_async(void* dst, int32_t value, uint64_t bytes, void* stream);

/* Streams */
int32_t oirt_stream_create(void** stream);              /* non-blocking */
int32_t oirt_stream_destroy(void* stream);
int32_t oirt_stream_synchronize(void* stream);
int32_t oirt_stream_wait_event(void* stream, void* event);

/* Events */
int32_t oirt_event_create(void** event, int32_t enable_timing);
int32_t oirt_event_destroy(void* event);
int32_t oirt_event_record(void* event, void* stream);
int32_t oirt_event_query(void* event);                  /* OIRT_OK done, OIRT_NOT_READY pending */
int32_t oirt_event_synchronize(void* event);
int32_t oirt_event_elapsed_ms(float* ms, void* start, void* end);

/* CUDA Graphs: record the work enqueued on a stream once, replay it with one launch.
 * Capture uses thread-local mode: only CUDA calls from the capturing thread can break it. */
#define OIRT_CAPTURE_NONE        0
#define OIRT_CAPTURE_ACTIVE      1
#define OIRT_CAPTURE_INVALIDATED 2   /* something unsafe ran during capture (a sync, ...) */

int32_t oirt_stream_begin_capture(void* stream);
int32_t oirt_stream_capture_status(void* stream, int32_t* status);   /* OIRT_CAPTURE_* */
int32_t oirt_stream_end_capture(void* stream, void** graph);         /* ends it even on error */
int32_t oirt_graph_instantiate(void** exec, void* graph);
int32_t oirt_graph_destroy(void* graph);
int32_t oirt_graph_launch(void* exec, void* stream);
int32_t oirt_graph_exec_destroy(void* exec);
int32_t oirt_get_last_error(void);   /* returns and clears the calling thread's last error */

/* GPU timestamps (tracing): enqueue a 1-thread kernel that writes the GPU's nanosecond timer
 * (%globaltimer) to `dst`, 8 bytes of device memory. Stream-ordered, capturable. The first call
 * in the process loads the kernel (embedded PTX, JIT-compiled by the driver), which must not
 * happen inside a capture: make the first call outside one. */
int32_t oirt_stamp(void* dst, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* OPENINFER_RUNTIME_H */
