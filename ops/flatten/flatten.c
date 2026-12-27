#include "nn/op_api.h"

#include <stdlib.h>
#include <string.h>

typedef struct flatten_ctx {
    nn_op_context_t base;
    int last_shape[NN_MAX_DIMS];
    int last_ndim;
    size_t last_size;
} flatten_ctx_t;

NN_API int NN_CALL op_api_version(void) { return (int)NN_OP_API_VERSION; }

NN_API int NN_CALL nn_flatten_init(void** out_ctx, const nn_op_init_desc_t* desc) {
    flatten_ctx_t* ctx;
    if (!out_ctx || !desc) return NN_ERR_INVALID_ARGUMENT;
    *out_ctx = NULL;
    ctx = (flatten_ctx_t*)calloc(1, sizeof(*ctx));
    if (!ctx) return NN_ERR_OUT_OF_MEMORY;
    ctx->base.op_code = desc->op_code;
    *out_ctx = ctx;
    return NN_OK;
}

NN_API int NN_CALL nn_flatten_forward(void* opaque, const nn_tensor_t* in,
                                      nn_tensor_t* out, nn_graph_t* g) {
    flatten_ctx_t* ctx = (flatten_ctx_t*)opaque;
    int i;
    size_t batch, features;
    if (!ctx || !in || !out || !in->data || !out->data || in->dtype != NN_FLOAT32 ||
        out->dtype != NN_FLOAT32) return NN_ERR_INVALID_ARGUMENT;
    if (in->ndim < 2 || in->ndim > NN_MAX_DIMS || in->shape[0] <= 0) return NN_ERR_SHAPE;
    batch = (size_t)in->shape[0];
    if (in->size == 0 || in->size % batch != 0) return NN_ERR_SHAPE;
    features = in->size / batch;
    if (out->ndim != 2 || out->shape[0] != (int64_t)batch || out->shape[1] != (int64_t)features ||
        out->size != in->size) return NN_ERR_SHAPE;
    memcpy(out->data, in->data, in->size * sizeof(float));
    ctx->last_ndim = in->ndim;
    ctx->last_size = in->size;
    for (i = 0; i < NN_MAX_DIMS; ++i) ctx->last_shape[i] = i < in->ndim ? (int)in->shape[i] : 0;
    if (g && !nn_graph_is_frozen(g)) return nn_graph_push(g, ctx, in, out);
    return NN_OK;
}

NN_API int NN_CALL nn_flatten_backward(void* opaque, const nn_tensor_t* grad_out,
                                       nn_tensor_t* grad_in, nn_graph_t* g) {
    flatten_ctx_t* ctx = (flatten_ctx_t*)opaque;
    int i;
    (void)g;
    if (!ctx || !grad_out || !grad_out->data || !ctx->last_ndim) return NN_ERR_STATE;
    if (grad_out->size != ctx->last_size) return NN_ERR_SHAPE;
    if (!grad_in) return NN_OK;
    if (!grad_in->data || grad_in->size != ctx->last_size || grad_in->ndim != ctx->last_ndim) return NN_ERR_SHAPE;
    for (i = 0; i < ctx->last_ndim; ++i) if (grad_in->shape[i] != ctx->last_shape[i]) return NN_ERR_SHAPE;
    memcpy(grad_in->data, grad_out->data, ctx->last_size * sizeof(float));
    return NN_OK;
}

NN_API int NN_CALL nn_flatten_get_params(void* opaque, nn_param_view_t** params, int* count) {
    if (!opaque || !params || !count) return NN_ERR_INVALID_ARGUMENT;
    *params = NULL;
    *count = 0;
    return NN_OK;
}

NN_API int NN_CALL nn_flatten_release(void* opaque) {
    free(opaque);
    return NN_OK;
}
