/* Test-only observer for the pinned NeMo GGML runtime, loaded only in the probe.
 * Count the widths of index tensors. Never access or retain their contents. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

struct ggml_tensor;
struct ggml_backend;
extern const char *ggml_get_name(const struct ggml_tensor *);
typedef void (*upload_fn)(struct ggml_tensor *, const void *, size_t, size_t);
typedef void (*async_fn)(struct ggml_backend *, struct ggml_tensor *, const void *, size_t, size_t);
static upload_fn upload;
static async_fn upload_async;
static _Thread_local int nested;
/* Column zero accumulates unexpected widths, so an ABI drift fails the probe. */
static _Atomic uint64_t widths[2][5];

__attribute__((constructor)) static void initialize(void) {
    upload = (upload_fn)dlsym(RTLD_NEXT, "ggml_backend_tensor_set");
    upload_async = (async_fn)dlsym(RTLD_NEXT, "ggml_backend_tensor_set_async");
    if (!upload || !upload_async) abort();
}

static void observe(struct ggml_tensor *tensor, size_t offset, size_t bytes) {
    const char *name = ggml_get_name(tensor);
    int stage;
    if (strcmp(name, "encoder.slot_ids") == 0) {
        stage = 0;
        /* GGML_TYPE_I32 with two identical columns of B entries, for K and V. */
        if (bytes % (2 * sizeof(int32_t))) bytes = 0;
        bytes /= 2 * sizeof(int32_t);
    } else if (strcmp(name, "rnnt.slot_ids") == 0) {
        stage = 1;
        /* The predictor and joint graphs both use a single column. */
        if (bytes % sizeof(int32_t)) bytes = 0;
        bytes /= sizeof(int32_t);
    } else {
        return;
    }
    size_t width = !offset && bytes <= 4 ? bytes : 0;
    atomic_fetch_add_explicit(&widths[stage][width], 1, memory_order_relaxed);
}

uint64_t observed_uploads(unsigned stage, unsigned width) {
    return stage < 2 && width <= 4 ? atomic_load(&widths[stage][width]) : 0;
}

void ggml_backend_tensor_set(struct ggml_tensor *tensor, const void *data, size_t offset, size_t size) {
    if (!nested) observe(tensor, offset, size);
    upload(tensor, data, offset, size);
}

void ggml_backend_tensor_set_async(struct ggml_backend *backend, struct ggml_tensor *tensor,
                                   const void *data, size_t offset, size_t size) {
    if (!nested) observe(tensor, offset, size);
    nested++;
    upload_async(backend, tensor, data, offset, size);
    nested--;
}
