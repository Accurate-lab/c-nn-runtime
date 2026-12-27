#ifndef NN_TYPES_H
#define NN_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NN_MAX_DIMS 4

typedef enum nn_status {
    NN_OK = 0,
    NN_ERR_INVALID_ARGUMENT = -1,
    NN_ERR_OUT_OF_MEMORY = -2,
    NN_ERR_CAPACITY = -3,
    NN_ERR_SHAPE = -4,
    NN_ERR_FROZEN = -5,
    NN_ERR_NOT_FROZEN = -6,
    NN_ERR_NOT_FOUND = -7,
    NN_ERR_IO = -8,
    NN_ERR_PARSE = -9,
    NN_ERR_ABI_VERSION = -10,
    NN_ERR_LOAD = -11,
    NN_ERR_STATE = -12,
    NN_ERR_UNSUPPORTED = -13,
    NN_ERR_INTERNAL = -14
} nn_status_t;

typedef enum nn_dtype {
    NN_FLOAT32 = 1
} nn_dtype_t;

typedef struct nn_graph nn_graph_t;

/* Contiguous row-major tensor view. The view never owns data. */
typedef struct nn_tensor {
    float* data;
    nn_dtype_t dtype;
    int ndim;
    int64_t shape[NN_MAX_DIMS];
    size_t size;
} nn_tensor_t;

static inline nn_tensor_t nn_tensor_make(float* data, int ndim,
                                          int64_t d0, int64_t d1,
                                          int64_t d2, int64_t d3) {
    nn_tensor_t t;
    int i;
    int64_t dims[NN_MAX_DIMS];
    size_t size = 1;
    dims[0] = d0; dims[1] = d1; dims[2] = d2; dims[3] = d3;
    t.data = data;
    t.dtype = NN_FLOAT32;
    t.ndim = ndim;
    for (i = 0; i < NN_MAX_DIMS; ++i) {
        t.shape[i] = (i < ndim) ? dims[i] : 0;
        if (i < ndim) size *= (size_t)dims[i];
    }
    t.size = size;
    return t;
}

#ifdef __cplusplus
}
#endif

#endif
